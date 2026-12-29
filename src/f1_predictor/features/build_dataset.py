"""Anti-leakage multi-checkpoint Gold feature store generator.

Combines Silver Parquet tables (``data/raw/*_{season}.parquet``), circuit metadata
(``data/external/circuits.csv``), clean session pace signals (:mod:`session_pace`),
and Dynamic Bayesian State-Space ratings (:mod:`bayesian_ratings`) into six
strictly causal Gold Parquet artifacts in ``data/processed/``:

- ``latent_ratings.parquet``
- ``features_cp0_preweekend.parquet``   (CP-0: Pre-Weekend, zero weekend data)
- ``features_cp_sprint_pole.parquet``   (CP-S1: Post-FP1, Sprint Weekends only)
- ``features_cp_sprint_win.parquet``    (CP-S2: Post-SQ, Sprint Weekends only)
- ``features_cp_main_pole.parquet``     (CP-Q: Post-FP3 Normal / Post-Sprint Sprint)
- ``features_cp_main_win.parquet``      (CP-R: Post-Q, Normal & Sprint Weekends)

Example CLI usage:
    python -m f1_predictor.features.build_dataset --start-season 2018 --end-season 2026
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

from f1_predictor.features.bayesian_ratings import (
    RegimeResetConfig,
    canonicalize_constructor,
    compute_bayesian_ratings,
)
from f1_predictor.features.session_pace import (
    aggregate_checkpoint_session_signals,
    detect_rookie_fp_replacements,
    extract_session_pace_features,
)

logger = logging.getLogger(__name__)

_INCIDENT_KEYWORDS = (
    "collision",
    "accident",
    "spun",
    "crash",
    "contact",
    "damage",
    "puncture",
    "debris",
    "off track",
)
_MECHANICAL_KEYWORDS = (
    "engine",
    "power unit",
    "gearbox",
    "hydraulic",
    "electrical",
    "brake",
    "oil",
    "water",
    "fuel",
    "turbo",
    "exhaust",
    "battery",
    "cooling",
    "mechanical",
    "suspension",
    "transmission",
    "driveshaft",
    "overheat",
    "ers",
    "mgu",
    "clutch",
    "steering",
    "throttle",
    "vibrations",
    "electronics",
    "wheel",
)

CHECKPOINT_OUTPUT_FILES: dict[str, str] = {
    "CP-0": "features_cp0_preweekend.parquet",
    "CP-S1": "features_cp_sprint_pole.parquet",
    "CP-S2": "features_cp_sprint_win.parquet",
    "CP-Q": "features_cp_main_pole.parquet",
    "CP-R": "features_cp_main_win.parquet",
}


@dataclass
class SilverBundle:
    """Container holding concatenated Silver Parquet tables across loaded seasons."""

    events: pd.DataFrame
    session_results: pd.DataFrame
    laps: pd.DataFrame
    weather: pd.DataFrame
    circuits: pd.DataFrame


def load_silver_bundle(
    raw_dir: Path | str = "data/raw",
    external_dir: Path | str = "data/external",
    *,
    start_season: int | None = None,
    end_season: int | None = None,
) -> SilverBundle:
    """Load and concatenate all available Silver Parquet tables within the season window."""
    raw_path = Path(raw_dir)
    ext_path = Path(external_dir)

    def _load_table(prefix: str) -> pd.DataFrame:
        files = sorted(raw_path.glob(f"{prefix}_*.parquet"))
        frames = []
        for f in files:
            try:
                yr = int(f.stem.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if start_season is not None and yr < start_season:
                continue
            if end_season is not None and yr > end_season:
                continue
            df = pd.read_parquet(f)
            if not df.empty:
                frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    events = _load_table("events")
    session_results = _load_table("session_results")
    laps = _load_table("laps")
    weather = _load_table("weather")

    circuits_path = ext_path / "circuits.csv"
    circuits = pd.read_csv(circuits_path) if circuits_path.exists() else pd.DataFrame()

    return SilverBundle(
        events=events,
        session_results=session_results,
        laps=laps,
        weather=weather,
        circuits=circuits,
    )


def _season_era(season: int) -> str:
    if season < 2022:
        return "pre_2022"
    if season < 2026:
        return "ground_effect_2022_2025"
    return "active_aero_2026_plus"


def build_weekend_roster(session_results: pd.DataFrame) -> pd.DataFrame:
    """Determine the competing Grand Prix driver-team roster per ``(season, round)``.

    Uses ``R`` (Race) entries primarily, falling back to ``Q`` -> ``S`` -> ``SQ`` -> ``FP1``
    so FP1-only rookie testers do not pollute competitive prediction rosters while live
    pre-Race weekends still resolve cleanly.
    """
    if session_results.empty:
        return pd.DataFrame(
            columns=["season", "round", "driver", "team_name", "constructor_lineage"]
        )

    priority = {"R": 1, "Q": 2, "S": 3, "SQ": 4, "FP3": 5, "FP2": 6, "FP1": 7}
    rows = []
    for (season, round_num), grp in session_results.groupby(["season", "round"]):
        available = sorted(
            grp["session_type"].dropna().unique(), key=lambda s: priority.get(str(s), 99)
        )
        # Prefer competitive sessions (R/Q/S/SQ) to exclude FP-only young drivers
        comp_sessions = [s for s in available if s in {"R", "Q", "S", "SQ"}]
        if comp_sessions:
            ref_ses = comp_sessions[0]
            sub = grp.loc[grp["session_type"] == ref_ses]
            # Union with Q drivers if someone DNS'd R or vice versa
            if ref_ses == "R" and "Q" in comp_sessions:
                q_extra = grp.loc[
                    (grp["session_type"] == "Q") & (~grp["driver"].isin(sub["driver"]))
                ]
                sub = pd.concat([sub, q_extra], ignore_index=True)
        else:
            sub = grp.loc[grp["session_type"] == available[0]]

        sub = sub[["season", "round", "driver", "team_name"]].drop_duplicates(
            subset=["season", "round", "driver"], keep="first"
        )
        rows.append(sub)

    roster = pd.concat(rows, ignore_index=True)
    roster["constructor_lineage"] = roster["team_name"].map(canonicalize_constructor)
    roster = roster.sort_values(["season", "round", "driver"]).reset_index(drop=True)
    return roster


def _classify_dnf_cause(status: object, is_dnf: bool) -> tuple[bool, bool]:
    """Return ``(is_mechanical_dnf, is_incident_dnf)`` from race status text."""
    if not is_dnf:
        return False, False
    text = str(status or "").strip().lower()
    if any(k in text for k in _INCIDENT_KEYWORDS):
        return False, True
    if any(k in text for k in _MECHANICAL_KEYWORDS):
        return True, False
    # Generic "Retired" or unspecified DNF: treat conservatively as mechanical-leaning
    return True, False


def compute_causal_historical_features(
    weekend_roster: pd.DataFrame,
    session_results: pd.DataFrame,
    session_pace_df: pd.DataFrame,
    events_with_circuits: pd.DataFrame,
    laps: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly causal pre-weekend historical form, circuit affinity, and risk features.

    Every feature at ``(season, round)`` is computed ONLY from strictly earlier rounds
    ``(prev_season, prev_round) < (season, round)``.
    """
    if weekend_roster.empty:
        return pd.DataFrame()

    # Map (season, round) -> circuit_key
    ev_circuit = (
        events_with_circuits[["season", "round", "circuit_key"]]
        .drop_duplicates()
        .set_index(["season", "round"])["circuit_key"]
        .to_dict()
    )

    # Pre-index race & qualifying outcomes per (season, round)
    race_res = session_results.loc[session_results["session_type"] == "R"].copy()
    quali_res = session_results.loc[session_results["session_type"] == "Q"].copy()

    # Determine per-round wet flag from race session_pace_df
    wet_race_map: dict[tuple[int, int], bool] = {}
    if not session_pace_df.empty:
        r_pace = session_pace_df.loc[session_pace_df["session_type"] == "R"]
        if not r_pace.empty:
            wet_race_map = (
                r_pace.groupby(["season", "round"])["is_wet_session"]
                .any()
                .to_dict()
            )

    # Determine per-round Safety Car / VSC occurrence from Race laps track_status
    sc_race_map: dict[tuple[int, int], bool] = {}
    if not laps.empty:
        r_laps = laps.loc[laps["session_type"] == "R", ["season", "round", "track_status"]]
        if not r_laps.empty:
            has_sc = r_laps["track_status"].fillna("").astype(str).str.contains(r"[46]", regex=True)
            sc_race_map = (
                r_laps.assign(_sc=has_sc)
                .groupby(["season", "round"])["_sc"]
                .any()
                .to_dict()
            )

    # Running causal accumulators (updated ONLY AFTER emitting round features!)
    # Driver state
    drv_finish_hist: dict[str, list[float]] = {}
    drv_quali_hist: dict[str, list[float]] = {}
    drv_starts: dict[str, int] = {}
    drv_all_dnfs: dict[str, int] = {}
    drv_inc_dnfs: dict[str, int] = {}
    drv_wet_scores: dict[str, list[float]] = {}
    drv_dry_scores: dict[str, list[float]] = {}
    drv_circuit_scores: dict[tuple[str, str], list[float]] = {}

    # Constructor lineage state
    team_starts: dict[str, int] = {}
    team_mech_dnfs: dict[str, int] = {}
    team_circuit_scores: dict[tuple[str, str], list[float]] = {}

    # Circuit SC state
    circuit_races_with_laps: dict[str, int] = {}
    circuit_sc_races: dict[str, int] = {}

    def _ewma(values: list[float], span: int, default: float = 0.5) -> float:
        if not values:
            return default
        alpha = 2.0 / (span + 1.0)
        ewm = values[0]
        for v in values[1:]:
            ewm = alpha * v + (1.0 - alpha) * ewm
        return float(ewm)

    rounds = sorted(
        weekend_roster[["season", "round"]].drop_duplicates().itertuples(index=False, name=None)
    )

    records: list[dict] = []
    for season, round_num in rounds:
        s_int, r_int = int(season), int(round_num)
        ckey = str(ev_circuit.get((s_int, r_int), "unknown"))

        # Empirical Bayes circuit SC rate prior (global ~50% prior, weight 3 races)
        c_n = circuit_races_with_laps.get(ckey, 0)
        c_sc = circuit_sc_races.get(ckey, 0)
        circuit_sc_rate_eb = (c_sc + 1.5) / (c_n + 3.0)

        rnd_roster = weekend_roster.loc[
            (weekend_roster["season"] == s_int) & (weekend_roster["round"] == r_int)
        ]

        # 1. EMIT strictly causal features BEFORE reading round (s_int, r_int) outcomes
        for row in rnd_roster.itertuples(index=False):
            drv = str(row.driver)
            lin = str(row.constructor_lineage)

            d_starts = drv_starts.get(drv, 0)
            d_all_dnf = drv_all_dnfs.get(drv, 0)
            d_inc_dnf = drv_inc_dnfs.get(drv, 0)

            t_starts = team_starts.get(lin, 0)
            t_mech_dnf = team_mech_dnfs.get(lin, 0)

            # Empirical Bayes shrunk rates
            team_mech_rate = (t_mech_dnf + 2.0) / (t_starts + 30.0)
            drv_inc_rate = (d_inc_dnf + 1.1) / (d_starts + 25.0)
            drv_dnf_rate = (d_all_dnf + 2.5) / (d_starts + 25.0)

            # Circuit affinity shrunk toward 0.50 (prior weight = 2 races)
            dc_hist = drv_circuit_scores.get((drv, ckey), [])
            tc_hist = team_circuit_scores.get((lin, ckey), [])
            drv_circuit_aff = (sum(dc_hist) + 2.0 * 0.50) / (len(dc_hist) + 2.0)
            team_circuit_aff = (sum(tc_hist) + 2.0 * 0.50) / (len(tc_hist) + 2.0)

            # Wet weather driver skill delta shrunk toward 0.0 (prior weight = 3 wet races)
            wet_vals = drv_wet_scores.get(drv, [])
            dry_vals = drv_dry_scores.get(drv, [])
            if wet_vals and dry_vals:
                raw_delta = float(np.mean(wet_vals) - np.mean(dry_vals))
                wet_skill_delta = raw_delta * (len(wet_vals) / (len(wet_vals) + 3.0))
            else:
                wet_skill_delta = 0.0

            records.append(
                {
                    "season": s_int,
                    "round": r_int,
                    "driver": drv,
                    "driver_career_starts": d_starts,
                    "driver_ewma_finish_3": _ewma(drv_finish_hist.get(drv, []), 3),
                    "driver_ewma_finish_5": _ewma(drv_finish_hist.get(drv, []), 5),
                    "driver_ewma_quali_3": _ewma(drv_quali_hist.get(drv, []), 3),
                    "driver_ewma_quali_5": _ewma(drv_quali_hist.get(drv, []), 5),
                    "driver_circuit_affinity_eb": float(drv_circuit_aff),
                    "team_circuit_affinity_eb": float(team_circuit_aff),
                    "team_mech_dnf_rate_eb": float(team_mech_rate),
                    "driver_incident_dnf_rate_eb": float(drv_inc_rate),
                    "driver_overall_dnf_rate_eb": float(drv_dnf_rate),
                    "driver_wet_skill_delta": float(wet_skill_delta),
                    "circuit_sc_rate_eb": float(circuit_sc_rate_eb),
                }
            )

        # 2. UPDATE accumulators AFTER emitting features for round (s_int, r_int)
        rnd_q = quali_res.loc[
            (quali_res["season"] == s_int) & (quali_res["round"] == r_int)
        ]
        if not rnd_q.empty:
            n_q = max(len(rnd_q), 2)
            for qr in rnd_q.itertuples(index=False):
                if pd.notna(qr.position):
                    pct = float(np.clip(1.0 - (float(qr.position) - 1.0) / (n_q - 1.0), 0.0, 1.0))
                    drv_quali_hist.setdefault(str(qr.driver), []).append(pct)

        rnd_r = race_res.loc[
            (race_res["season"] == s_int) & (race_res["round"] == r_int)
        ]
        if not rnd_r.empty:
            n_r = max(len(rnd_r), 2)
            is_wet_r = bool(wet_race_map.get((s_int, r_int), False))
            for rr in rnd_r.itertuples(index=False):
                drv = str(rr.driver)
                lin = canonicalize_constructor(rr.team_name)
                dnf_flag = bool(rr.is_dnf) if pd.notna(rr.is_dnf) else False
                is_mech, is_inc = _classify_dnf_cause(rr.status, dnf_flag)

                drv_starts[drv] = drv_starts.get(drv, 0) + 1
                team_starts[lin] = team_starts.get(lin, 0) + 1
                if dnf_flag:
                    drv_all_dnfs[drv] = drv_all_dnfs.get(drv, 0) + 1
                if is_inc:
                    drv_inc_dnfs[drv] = drv_inc_dnfs.get(drv, 0) + 1
                if is_mech:
                    team_mech_dnfs[lin] = team_mech_dnfs.get(lin, 0) + 1

                if pd.notna(rr.position):
                    pct = float(np.clip(1.0 - (float(rr.position) - 1.0) / (n_r - 1.0), 0.0, 1.0))
                    drv_finish_hist.setdefault(drv, []).append(pct)
                    drv_circuit_scores.setdefault((drv, ckey), []).append(pct)
                    team_circuit_scores.setdefault((lin, ckey), []).append(pct)
                    if is_wet_r:
                        drv_wet_scores.setdefault(drv, []).append(pct)
                    else:
                        drv_dry_scores.setdefault(drv, []).append(pct)

        if (s_int, r_int) in sc_race_map:
            circuit_races_with_laps[ckey] = circuit_races_with_laps.get(ckey, 0) + 1
            if sc_race_map[(s_int, r_int)]:
                circuit_sc_races[ckey] = circuit_sc_races.get(ckey, 0) + 1

    return pd.DataFrame(records)


def _attach_circuit_metadata(events: pd.DataFrame, circuits: pd.DataFrame) -> pd.DataFrame:
    """Join ``circuits.csv`` onto ``events`` using ``event_name`` (immune to location quirks)."""
    ev = events[["season", "round", "event_name", "event_format", "is_sprint_weekend"]].drop_duplicates().copy()
    if circuits.empty:
        ev["circuit_key"] = ev["event_name"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)
        ev["circuit_type"] = "permanent"
        ev["power_vs_downforce"] = "balanced"
        ev["overtaking_difficulty"] = "medium"
        ev["overtaking_difficulty_score"] = 3.0
        ev["lap_length_km"] = 5.0
        return ev

    c_cols = [
        "event_name",
        "circuit_key",
        "circuit_type",
        "power_vs_downforce",
        "overtaking_difficulty",
        "overtaking_difficulty_score",
        "lap_length_km",
    ]
    c_sub = circuits[[c for c in c_cols if c in circuits.columns]].drop_duplicates(
        subset=["event_name"], keep="first"
    )
    merged = ev.merge(c_sub, on="event_name", how="left")
    merged["circuit_key"] = merged["circuit_key"].fillna(
        merged["event_name"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)
    )
    merged["circuit_type"] = merged["circuit_type"].fillna("permanent")
    merged["power_vs_downforce"] = merged["power_vs_downforce"].fillna("balanced")
    merged["overtaking_difficulty"] = merged["overtaking_difficulty"].fillna("medium")
    merged["overtaking_difficulty_score"] = pd.to_numeric(
        merged["overtaking_difficulty_score"], errors="coerce"
    ).fillna(3.0)
    merged["lap_length_km"] = pd.to_numeric(merged["lap_length_km"], errors="coerce").fillna(5.0)
    return merged


def _build_targets_frame(session_results: pd.DataFrame) -> pd.DataFrame:
    """Build supervised binary targets & post-session starting grid lookups."""
    keys = ["season", "round", "driver"]

    def _winner_col(ses_type: str, target_name: str) -> pd.DataFrame:
        sub = session_results.loc[session_results["session_type"] == ses_type, keys + ["position"]].copy()
        if sub.empty:
            return pd.DataFrame(columns=keys + [target_name])
        sub[target_name] = (sub["position"] == 1.0).astype("Int8")
        return sub[keys + [target_name]].drop_duplicates(subset=keys, keep="first")

    t_mp = _winner_col("Q", "target_main_pole")
    t_mw = _winner_col("R", "target_main_win")
    t_sp = _winner_col("SQ", "target_sprint_pole")
    t_sw = _winner_col("S", "target_sprint_win")

    # Actual Race & Sprint starting grids (ONLY joined at CP-R and CP-S2 respectively!)
    r_grid = session_results.loc[
        session_results["session_type"] == "R", keys + ["grid_position"]
    ].rename(columns={"grid_position": "race_grid_position"}).drop_duplicates(subset=keys)
    s_grid = session_results.loc[
        session_results["session_type"] == "S", keys + ["grid_position"]
    ].rename(columns={"grid_position": "sprint_grid_position"}).drop_duplicates(subset=keys)

    base = session_results[keys].drop_duplicates()
    for part in (t_mp, t_mw, t_sp, t_sw, r_grid, s_grid):
        if not part.empty:
            base = base.merge(part, on=keys, how="left")
        else:
            for col in part.columns:
                if col not in base.columns:
                    base[col] = np.nan
    return base


def build_all_checkpoint_datasets(
    bundle: SilverBundle,
    *,
    regime_config: RegimeResetConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build ``latent_ratings`` and all 5 strictly causal checkpoint feature tables.

    Args:
        bundle: Loaded :class:`SilverBundle` (Silver tables + circuits metadata).
        regime_config: Optional :class:`RegimeResetConfig` for Bayesian State-Space model.

    Returns:
        ``(latent_ratings_df, checkpoint_datasets)`` where ``checkpoint_datasets`` maps
        ``"CP-0"``, ``"CP-S1"``, ``"CP-S2"``, ``"CP-Q"``, ``"CP-R"`` to their DataFrames.
    """
    if bundle.session_results.empty or bundle.events.empty:
        return pd.DataFrame(), {cp: pd.DataFrame() for cp in CHECKPOINT_OUTPUT_FILES}

    events_meta = _attach_circuit_metadata(bundle.events, bundle.circuits)
    weekend_roster = build_weekend_roster(bundle.session_results)
    session_pace_df = extract_session_pace_features(
        bundle.session_results, bundle.laps, bundle.weather
    )

    # 1. Strictly causal Dynamic Bayesian State-Space ratings (pre-round priors)
    ratings_df, _, _ = compute_bayesian_ratings(
        session_pace_df, weekend_roster, config=regime_config
    )

    # 2. Strictly causal historical rolling form & Empirical Bayes reliability/SC features
    hist_df = compute_causal_historical_features(
        weekend_roster,
        bundle.session_results,
        session_pace_df,
        events_meta,
        bundle.laps,
    )

    # 3. Rookie FP1 replacement flags (only joined at checkpoints AFTER FP1!)
    rookie_fp_df = detect_rookie_fp_replacements(bundle.session_results, weekend_roster)

    # 4. Supervised targets & starting grids
    targets_df = _build_targets_frame(bundle.session_results)

    # Shared pre-weekend backbone (CP-0 safe!)
    drv_keys = ["season", "round", "driver"]
    backbone = (
        weekend_roster
        .merge(events_meta, on=["season", "round"], how="left")
        .merge(
            ratings_df.drop(columns=["team_name", "constructor_lineage"], errors="ignore"),
            on=drv_keys,
            how="left",
        )
        .merge(hist_df, on=drv_keys, how="left")
    )
    backbone["n_drivers_in_session"] = (
        backbone.groupby(["season", "round"])["driver"].transform("nunique").astype("int32")
    )
    backbone["season_era"] = backbone["season"].astype(int).map(_season_era)
    backbone["is_post_2026_era"] = (backbone["season"].astype(int) >= 2026).astype("int8")
    backbone["round_of_season"] = backbone["round"].astype("int32")

    checkpoint_datasets: dict[str, pd.DataFrame] = {}

    for cp in ("CP-0", "CP-S1", "CP-S2", "CP-Q", "CP-R"):
        cp_base = backbone.copy()
        if cp in {"CP-S1", "CP-S2"}:
            cp_base = cp_base.loc[cp_base["is_sprint_weekend"] == True].copy()

        if cp_base.empty:
            checkpoint_datasets[cp] = pd.DataFrame()
            continue

        cp_base["checkpoint_stage"] = cp
        # Flag Sprint CP-Q Split Parc Ferme (FIA 2027 Art. B3.5.1: setup unlocked after Sprint)
        cp_base["is_split_parc_ferme_cp"] = (
            (cp == "CP-Q") & cp_base["is_sprint_weekend"].fillna(False).astype(bool)
        ).astype("int8")

        # Attach strictly causal weekend session signals
        sig_df = aggregate_checkpoint_session_signals(
            session_pace_df, cp_base, bundle.events, cp
        )
        df = cp_base.merge(sig_df, on=drv_keys, how="left")

        # Attach Rookie FP1 replacement flag ONLY after FP1 has happened (not at CP-0!)
        if cp != "CP-0":
            df = df.merge(rookie_fp_df, on=drv_keys, how="left")
            df["driver_missed_fp1_rookie"] = (
                df["driver_missed_fp1_rookie"].fillna(False).astype(bool)
            )
        else:
            df["driver_missed_fp1_rookie"] = False

        # Attach checkpoint-valid starting grid & targets (ZERO leakage of future targets/grids!)
        if cp == "CP-0":
            df = df.merge(
                targets_df[
                    drv_keys
                    + [
                        "target_main_pole",
                        "target_main_win",
                        "target_sprint_pole",
                        "target_sprint_win",
                    ]
                ],
                on=drv_keys,
                how="left",
            )
        elif cp == "CP-S1":
            df = df.merge(
                targets_df[drv_keys + ["target_sprint_pole"]], on=drv_keys, how="left"
            )
            # Only keep rounds that actually held a Sprint Qualifying session (2023+)
            df = df.loc[df["target_sprint_pole"].notna()].copy()
        elif cp == "CP-S2":
            df = df.merge(
                targets_df[drv_keys + ["target_sprint_win", "sprint_grid_position"]],
                on=drv_keys,
                how="left",
            )
            df = df.loc[df["target_sprint_win"].notna()].copy()
            if "sq_position" in df.columns:
                df["sprint_grid_position"] = df["sprint_grid_position"].fillna(df["sq_position"])
            df["grid_x_overtaking_diff"] = (
                df["sprint_grid_position"] * df["overtaking_difficulty_score"]
            )
            df["grid_x_overtaking_x_wet"] = (
                df["grid_x_overtaking_diff"] * df["any_wet_weekend_session"].astype(float)
            )
        elif cp == "CP-Q":
            df = df.merge(
                targets_df[drv_keys + ["target_main_pole"]], on=drv_keys, how="left"
            )
            df = df.loc[df["target_main_pole"].notna()].copy()
        elif cp == "CP-R":
            df = df.merge(
                targets_df[drv_keys + ["target_main_win", "race_grid_position"]],
                on=drv_keys,
                how="left",
            )
            df = df.loc[df["target_main_win"].notna()].copy()
            df = df.rename(columns={"race_grid_position": "grid_position"})
            if "quali_position" in df.columns:
                df["grid_position"] = df["grid_position"].fillna(df["quali_position"])
                df["grid_penalty_places"] = (
                    df["grid_position"] - df["quali_position"]
                ).fillna(0.0)
            else:
                df["grid_penalty_places"] = 0.0

            # Key domain interactions (including 2027 Art. B7.2.2d wet Overtake-disabled effect)
            df["grid_x_overtaking_diff"] = (
                df["grid_position"] * df["overtaking_difficulty_score"]
            )
            df["grid_x_overtaking_x_wet"] = (
                df["grid_x_overtaking_diff"] * df["any_wet_weekend_session"].astype(float)
            )

            # Qualifying surprise relative to pre-weekend Bayesian Qualifying prior
            if "q_gap_to_pole_pct" in df.columns and "total_quali_mu" in df.columns:
                best_prior = df.groupby(["season", "round"])["total_quali_mu"].transform("max")
                expected_gap = (best_prior - df["total_quali_mu"]).clip(lower=0.0)
                df["quali_vs_bayesian_surprise_pct"] = (
                    expected_gap - df["q_gap_to_pole_pct"]
                ).clip(-4.0, 4.0)

        df = df.sort_values(drv_keys).reset_index(drop=True)
        checkpoint_datasets[cp] = df

    return ratings_df, checkpoint_datasets


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, compression="snappy")
    os.replace(tmp, path)


def _load_regime_config_from_yaml(config_path: Path | str) -> RegimeResetConfig:
    path = Path(config_path)
    if not path.exists():
        return RegimeResetConfig()
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    data_cfg = cfg.get("data", {})
    major = frozenset(int(y) for y in data_cfg.get("major_reset_seasons", [2022, 2026]))
    moderate = frozenset(int(y) for y in data_cfg.get("moderate_reset_seasons", [2027]))
    return RegimeResetConfig(
        major_reset_seasons=major,
        moderate_reset_seasons=moderate,
    )


def build_and_save_feature_store(
    *,
    raw_dir: Path | str = "data/raw",
    external_dir: Path | str = "data/external",
    processed_dir: Path | str = "data/processed",
    config_path: Path | str = "configs/config.yaml",
    start_season: int | None = None,
    end_season: int | None = None,
) -> dict[str, int]:
    """End-to-end build and atomic persistence of Gold ratings & checkpoint feature tables."""
    regime_cfg = _load_regime_config_from_yaml(config_path)
    bundle = load_silver_bundle(
        raw_dir=raw_dir,
        external_dir=external_dir,
        start_season=start_season,
        end_season=end_season,
    )
    ratings_df, cp_datasets = build_all_checkpoint_datasets(bundle, regime_config=regime_cfg)

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, int] = {}

    if not ratings_df.empty:
        _write_parquet_atomic(ratings_df, out_dir / "latent_ratings.parquet")
        row_counts["latent_ratings.parquet"] = len(ratings_df)
        logger.info("Saved latent_ratings.parquet (%d rows)", len(ratings_df))

    for cp, filename in CHECKPOINT_OUTPUT_FILES.items():
        df = cp_datasets.get(cp, pd.DataFrame())
        if not df.empty:
            _write_parquet_atomic(df, out_dir / filename)
            row_counts[filename] = len(df)
            logger.info("Saved %s (%d rows, %d cols)", filename, len(df), len(df.columns))
        else:
            row_counts[filename] = 0
            logger.warning("Checkpoint %s produced 0 rows; skipped writing %s", cp, filename)

    return row_counts


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building the Gold Checkpoint Feature Store."""
    parser = argparse.ArgumentParser(
        prog="python -m f1_predictor.features.build_dataset",
        description="Build Bayesian latent ratings and anti-leakage checkpoint feature tables.",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--external-dir", type=str, default="data/external")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--start-season", type=int, default=None)
    parser.add_argument("--end-season", type=int, default=None)
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    counts = build_and_save_feature_store(
        raw_dir=args.raw_dir,
        external_dir=args.external_dir,
        processed_dir=args.processed_dir,
        config_path=args.config,
        start_season=args.start_season,
        end_season=args.end_season,
    )
    logger.info("Feature store build complete: %s", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
