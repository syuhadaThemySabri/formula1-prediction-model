"""Strictly causal circuit physics, compound tyre degradation, and lap-by-lap pace modeling.

All historical estimates use only races strictly prior to ``(target_season, target_round)``,
and any current-weekend adjustments only consume sessions explicitly passed in
``allowed_weekend_sessions`` (never peeking at the target Race session).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

DRY_COMPOUNDS: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD")

# Baseline Pirelli dry-tyre weekend allocations (FIA Sporting Regulations)
CONVENTIONAL_TYRE_ALLOCATION: dict[str, int] = {"SOFT": 8, "MEDIUM": 3, "HARD": 2}
SPRINT_TYRE_ALLOCATION: dict[str, int] = {"SOFT": 6, "MEDIUM": 4, "HARD": 2}

# Default physics priors when a circuit has limited historical data (e.g., new 2026+ venue)
DEFAULT_COMPOUND_PRIORS: dict[str, dict[str, float]] = {
    "SOFT": {
        "pace_offset_sec": -0.62,
        "deg_linear_sec_per_lap": 0.088,
        "deg_quadratic_sec_per_lap2": 0.0022,
        "max_stint_frac": 0.36,
        "warm_up_penalty_sec": 0.35,
    },
    "MEDIUM": {
        "pace_offset_sec": 0.00,
        "deg_linear_sec_per_lap": 0.052,
        "deg_quadratic_sec_per_lap2": 0.0010,
        "max_stint_frac": 0.56,
        "warm_up_penalty_sec": 0.55,
    },
    "HARD": {
        "pace_offset_sec": 0.44,
        "deg_linear_sec_per_lap": 0.029,
        "deg_quadratic_sec_per_lap2": 0.00045,
        "max_stint_frac": 0.78,
        "warm_up_penalty_sec": 0.85,
    },
}


@dataclass(frozen=True)
class CircuitPhysicsProfile:
    """Physical race-day parameters for a specific Grand Prix circuit."""

    circuit_key: str
    event_name: str
    race_laps: int
    lap_length_km: float
    pit_lane_loss_sec: float
    sc_pit_lane_loss_sec: float
    sc_vsc_race_prob: float
    sc_vsc_lap_prob: float
    fuel_burn_sec_per_lap: float
    base_race_lap_sec: float
    overtaking_difficulty_score: float
    circuit_type: str
    track_temp_c: float
    historical_races_used: int


@dataclass(frozen=True)
class CompoundModel:
    """Pace and degradation curve for a single dry tyre compound at a circuit."""

    compound: str
    pace_offset_sec: float
    deg_linear_sec_per_lap: float
    deg_quadratic_sec_per_lap2: float
    max_stint_laps: int
    warm_up_penalty_sec: float
    sample_laps: int


@dataclass(frozen=True)
class DriverTyreProfile:
    """Per-driver race pace, tyre preservation, pit crew execution, and remaining tyre sets."""

    driver: str
    team_name: str
    grid_position: int
    base_pace_delta_sec: float
    deg_multiplier: float
    team_pit_delta_sec: float
    dnf_prob: float
    fresh_sets_remaining: dict[str, int]
    weekend_long_run_laps: int


@dataclass(frozen=True)
class StintSpec:
    """Specification of a single race stint."""

    compound: str
    start_lap: int
    end_lap: int

    @property
    def length(self) -> int:
        return max(1, self.end_lap - self.start_lap + 1)


@dataclass
class WeekendPhysicsBundle:
    """Complete causal physics, compound models, and driver profiles for a race weekend."""

    season: int
    round_number: int
    event_name: str
    is_wet: bool
    physics: CircuitPhysicsProfile
    compounds: dict[str, CompoundModel]
    drivers: list[DriverTyreProfile]


def _default_race_laps(event_name: str, lap_length_km: float) -> int:
    """Compute FIA regulation race lap count (>= 305 km; Monaco >= 260 km)."""
    if "monaco" in event_name.lower():
        return 78
    if lap_length_km <= 0.5 or not np.isfinite(lap_length_km):
        return 57
    return int(math.ceil(305.0 / lap_length_km))


def _filter_historical_laps(
    laps_df: pd.DataFrame,
    target_season: int,
    target_round: int,
) -> pd.DataFrame:
    """Return strictly prior rows `(season < target_season) | (same season & round < target_round)`."""
    if laps_df.empty:
        return laps_df
    mask = (laps_df["season"] < target_season) | (
        (laps_df["season"] == target_season) & (laps_df["round"] < target_round)
    )
    return laps_df.loc[mask]


def _event_rounds_lookup(
    events_df: pd.DataFrame | None,
    event_name: str,
    target_season: int,
    target_round: int,
) -> set[tuple[int, int]]:
    """Return strictly prior `(season, round)` pairs matching ``event_name``."""
    if events_df is None or events_df.empty:
        return set()
    ev_lower = event_name.strip().lower()
    mask = (
        (events_df["event_name"].astype(str).str.strip().str.lower() == ev_lower)
        & (
            (events_df["season"] < target_season)
            | ((events_df["season"] == target_season) & (events_df["round"] < target_round))
        )
    )
    sub = events_df.loc[mask, ["season", "round"]].drop_duplicates()
    return {(int(r["season"]), int(r["round"])) for _, r in sub.iterrows()}


def _estimate_pit_loss_and_team_deltas(
    hist_race_laps: pd.DataFrame,
    circuit_race_laps: pd.DataFrame,
) -> tuple[float, dict[str, float]]:
    """Estimate green-flag circuit pit-lane time loss and per-constructor execution deltas."""
    if hist_race_laps.empty:
        return 21.5, {}

    def _extract_pit_events(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "is_pit_in_lap" not in df.columns:
            return pd.DataFrame()
        # Clean green-flag reference lap per (season, round, driver)
        green = df[
            (df["track_status"].astype(str) == "1")
            & (~df["is_pit_in_lap"].fillna(False))
            & (~df["is_pit_out_lap"].fillna(False))
            & (df["lap_time_sec"].notna())
            & (df["lap_number"] >= 3)
        ]
        if green.empty:
            return pd.DataFrame()
        ref = (
            green.groupby(["season", "round", "driver"], as_index=False)["lap_time_sec"]
            .median()
            .rename(columns={"lap_time_sec": "ref_lap_sec"})
        )
        pit_in = df[
            (df["is_pit_in_lap"].fillna(False))
            & (df["track_status"].astype(str) == "1")
            & (df["lap_time_sec"].notna())
        ][["season", "round", "driver", "team_name", "lap_number", "lap_time_sec"]].rename(
            columns={"lap_time_sec": "in_lap_sec"}
        )
        pit_out = df[
            (df["is_pit_out_lap"].fillna(False))
            & (df["track_status"].astype(str) == "1")
            & (df["lap_time_sec"].notna())
        ][["season", "round", "driver", "lap_number", "lap_time_sec"]].rename(
            columns={"lap_time_sec": "out_lap_sec"}
        )
        pit_out["lap_number"] = pit_out["lap_number"] - 1
        merged = pit_in.merge(pit_out, on=["season", "round", "driver", "lap_number"], how="inner")
        if merged.empty:
            return pd.DataFrame()
        merged = merged.merge(ref, on=["season", "round", "driver"], how="inner")
        merged["pit_loss_sec"] = (merged["in_lap_sec"] + merged["out_lap_sec"]) - (2.0 * merged["ref_lap_sec"])
        # Filter extreme outliers (red flags, front-wing changes, penalties)
        merged = merged[(merged["pit_loss_sec"] >= 14.0) & (merged["pit_loss_sec"] <= 34.0)].copy()
        return merged

    circ_pits = _extract_pit_events(circuit_race_laps)
    if len(circ_pits) >= 8:
        pit_loss_sec = float(np.clip(circ_pits["pit_loss_sec"].median(), 16.5, 29.0))
    else:
        pit_loss_sec = 21.5

    # Constructor pit execution delta vs session median (strictly prior seasons/rounds)
    all_pits = _extract_pit_events(hist_race_laps)
    team_deltas: dict[str, float] = {}
    if not all_pits.empty:
        sess_med = all_pits.groupby(["season", "round"])["pit_loss_sec"].transform("median")
        all_pits["delta_vs_grid"] = all_pits["pit_loss_sec"] - sess_med
        # Recent seasons carry more weight
        max_yr = int(all_pits["season"].max())
        all_pits["w"] = np.where(all_pits["season"] >= max_yr - 1, 1.5, 0.7)
        for team, grp in all_pits.groupby("team_name"):
            w_sum = float(grp["w"].sum())
            raw_mean = float((grp["delta_vs_grid"] * grp["w"]).sum() / max(w_sum, 1e-6))
            # Empirical Bayes shrinkage toward 0.0 (prior strength = 25 pit stops)
            shrunk = raw_mean * (w_sum / (w_sum + 25.0))
            team_deltas[str(team)] = float(np.clip(shrunk, -1.1, 1.4))

    return pit_loss_sec, team_deltas


def _estimate_compound_models(
    circuit_race_laps: pd.DataFrame,
    weekend_fp_laps: pd.DataFrame,
    race_laps: int,
    fuel_burn_sec_per_lap: float,
    track_temp_c: float,
) -> dict[str, CompoundModel]:
    """Fit fuel-corrected pace offsets and degradation slopes for SOFT, MEDIUM, HARD."""
    temp_deg_factor = float(np.clip(1.0 + 0.008 * (track_temp_c - 32.0), 0.85, 1.25))

    def _clean_stint_df(df: pd.DataFrame, is_race: bool) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        sub = df[
            (df["compound"].isin(DRY_COMPOUNDS))
            & (df["lap_time_sec"].notna())
            & (df["tyre_life"].notna())
            & (df["track_status"].astype(str) == "1")
            & (~df["is_pit_in_lap"].fillna(False))
            & (~df["is_pit_out_lap"].fillna(False))
        ].copy()
        if is_race:
            sub = sub[sub["lap_number"] >= 3]
        if sub.empty:
            return sub
        # Remove severe traffic / outlier laps (> 106% of session median)
        med = sub.groupby(["season", "round", "session_type"])["lap_time_sec"].transform("median")
        sub = sub[sub["lap_time_sec"] <= med * 1.06].copy()
        if sub.empty:
            return sub
        if is_race:
            # Fuel correction: subtract remaining-fuel time penalty relative to final lap
            rem_laps = np.clip(race_laps - sub["lap_number"].to_numpy(dtype=float), 0.0, float(race_laps))
            sub["fuel_corr_sec"] = sub["lap_time_sec"].to_numpy(dtype=float) - rem_laps * fuel_burn_sec_per_lap
        else:
            # Practice stints have shorter fuel burn within stint
            sub["fuel_corr_sec"] = sub["lap_time_sec"].to_numpy(dtype=float)
        return sub

    hist_clean = _clean_stint_df(circuit_race_laps, is_race=True)
    fp_clean = _clean_stint_df(weekend_fp_laps, is_race=False)

    # Estimate relative pace offset vs MEDIUM from same-race residuals
    raw_offsets: dict[str, list[float]] = {c: [] for c in DRY_COMPOUNDS}
    raw_slopes: dict[str, list[float]] = {c: [] for c in DRY_COMPOUNDS}
    sample_counts: dict[str, int] = {c: 0 for c in DRY_COMPOUNDS}

    for source_df, weight_mult in [(hist_clean, 1.0), (fp_clean, 1.4)]:
        if source_df.empty:
            continue
        # Estimate within-stint degradation slope (fuel-corrected lap time vs tyre_life)
        for (s, r, stype, drv, stint_id, comp), grp in source_df.groupby(
            ["season", "round", "session_type", "driver", "stint", "compound"]
        ):
            if comp not in DRY_COMPOUNDS or len(grp) < 4:
                continue
            g = grp.sort_values("tyre_life")
            x = g["tyre_life"].to_numpy(dtype=float)
            y = g["fuel_corr_sec"].to_numpy(dtype=float)
            if np.ptp(x) < 3.0:
                continue
            slope = float(np.polyfit(x, y, 1)[0])
            if -0.02 <= slope <= 0.35:
                repeats = max(1, int(round(weight_mult)))
                raw_slopes[str(comp)].extend([max(0.012, slope)] * repeats)
                sample_counts[str(comp)] += len(g)

        # Estimate pace offset at fresh tyre (tyre_life <= 8) vs session MEDIUM median
        fresh = source_df[source_df["tyre_life"] <= 8]
        if not fresh.empty:
            for (s, r, stype), sgrp in fresh.groupby(["season", "round", "session_type"]):
                med_rows = sgrp[sgrp["compound"] == "MEDIUM"]
                if len(med_rows) < 4:
                    continue
                med_base = float(med_rows["fuel_corr_sec"].median())
                for comp in ("SOFT", "HARD"):
                    c_rows = sgrp[sgrp["compound"] == comp]
                    if len(c_rows) >= 3:
                        diff = float(c_rows["fuel_corr_sec"].median() - med_base)
                        if -1.8 <= diff <= 1.8:
                            raw_offsets[comp].append(diff)

    models: dict[str, CompoundModel] = {}
    for comp in DRY_COMPOUNDS:
        prior = DEFAULT_COMPOUND_PRIORS[comp]
        n_slope = len(raw_slopes[comp])
        if n_slope > 0:
            emp_slope = float(np.median(raw_slopes[comp]))
            # Bayesian shrinkage toward circuit-temp adjusted prior
            w = n_slope / (n_slope + 10.0)
            deg_lin = (w * emp_slope + (1.0 - w) * prior["deg_linear_sec_per_lap"]) * temp_deg_factor
        else:
            deg_lin = prior["deg_linear_sec_per_lap"] * temp_deg_factor

        n_off = len(raw_offsets[comp])
        if comp == "MEDIUM":
            pace_off = 0.0
        elif n_off > 0:
            emp_off = float(np.median(raw_offsets[comp]))
            w_o = n_off / (n_off + 4.0)
            pace_off = w_o * emp_off + (1.0 - w_o) * prior["pace_offset_sec"]
        else:
            pace_off = prior["pace_offset_sec"]

        models[comp] = CompoundModel(
            compound=comp,
            pace_offset_sec=round(float(pace_off), 4),
            deg_linear_sec_per_lap=round(float(np.clip(deg_lin, 0.015, 0.22)), 4),
            deg_quadratic_sec_per_lap2=round(float(prior["deg_quadratic_sec_per_lap2"] * temp_deg_factor), 5),
            max_stint_laps=max(10, int(round(race_laps * prior["max_stint_frac"]))),
            warm_up_penalty_sec=float(prior["warm_up_penalty_sec"]),
            sample_laps=int(sample_counts[comp]),
        )

    # Enforce physical ordering: SOFT faster & degrades faster than MEDIUM faster than HARD
    s_m, m_m, h_m = models["SOFT"], models["MEDIUM"], models["HARD"]
    s_off = min(s_m.pace_offset_sec, -0.25)
    h_off = max(h_m.pace_offset_sec, 0.20)
    s_deg = max(s_m.deg_linear_sec_per_lap, m_m.deg_linear_sec_per_lap + 0.018)
    h_deg = min(h_m.deg_linear_sec_per_lap, max(0.015, m_m.deg_linear_sec_per_lap - 0.012))

    models["SOFT"] = CompoundModel(
        compound="SOFT",
        pace_offset_sec=round(s_off, 4),
        deg_linear_sec_per_lap=round(s_deg, 4),
        deg_quadratic_sec_per_lap2=s_m.deg_quadratic_sec_per_lap2,
        max_stint_laps=s_m.max_stint_laps,
        warm_up_penalty_sec=s_m.warm_up_penalty_sec,
        sample_laps=s_m.sample_laps,
    )
    models["HARD"] = CompoundModel(
        compound="HARD",
        pace_offset_sec=round(h_off, 4),
        deg_linear_sec_per_lap=round(h_deg, 4),
        deg_quadratic_sec_per_lap2=h_m.deg_quadratic_sec_per_lap2,
        max_stint_laps=h_m.max_stint_laps,
        warm_up_penalty_sec=h_m.warm_up_penalty_sec,
        sample_laps=h_m.sample_laps,
    )
    return models


def _infer_remaining_fresh_tyres(
    weekend_laps: pd.DataFrame,
    driver: str,
    is_sprint_weekend: bool,
) -> dict[str, int]:
    """Infer remaining fresh dry tyre sets causally from pre-race weekend sessions."""
    base = dict(SPRINT_TYRE_ALLOCATION if is_sprint_weekend else CONVENTIONAL_TYRE_ALLOCATION)
    if weekend_laps.empty:
        return base
    sub = weekend_laps[
        (weekend_laps["driver"] == driver)
        & (weekend_laps["compound"].isin(DRY_COMPOUNDS))
    ]
    if sub.empty:
        return base

    # Count distinct (session_type, stint) where fresh_tyre == True (or tyre_life <= 1)
    for comp in DRY_COMPOUNDS:
        c_df = sub[sub["compound"] == comp]
        if c_df.empty:
            continue
        fresh_mask = c_df["fresh_tyre"].fillna(False) | (c_df["tyre_life"].fillna(99) <= 1.0)
        used_sets = int(c_df.loc[fresh_mask, ["session_type", "stint"]].drop_duplicates().shape[0])
        # Pirelli requires returning used sets after FP, leaving at least 1 set per race compound typically
        rem = max(0, base[comp] - used_sets)
        base[comp] = rem

    # Ensure at least 1 MEDIUM or HARD set is modelled if data is incomplete
    if base["HARD"] == 0 and base["MEDIUM"] == 0:
        base["HARD"] = 1
        base["MEDIUM"] = 1
    return base


def extract_weekend_physics(
    *,
    checkpoint_frame: pd.DataFrame,
    laps_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
    weather_df: pd.DataFrame | None,
    circuits_df: pd.DataFrame | None,
    target_season: int,
    target_round: int,
    event_name: str,
    allowed_weekend_sessions: Sequence[str] = (),
    is_wet: bool = False,
) -> WeekendPhysicsBundle:
    """Build a strictly causal ``WeekendPhysicsBundle`` for strategy & lap-by-lap simulation."""
    row0 = checkpoint_frame.iloc[0]
    circuit_key = str(row0.get("circuit_key", event_name.lower().replace(" ", "_")))
    lap_length_km = float(row0.get("lap_length_km", 5.2)) if pd.notna(row0.get("lap_length_km", np.nan)) else 5.2
    overtaking_score = float(row0.get("overtaking_difficulty_score", 3.0)) if pd.notna(row0.get("overtaking_difficulty_score", np.nan)) else 3.0
    circuit_type = str(row0.get("circuit_type", "permanent"))
    is_sprint = bool(row0.get("is_sprint_weekend", False))

    if circuits_df is not None and not circuits_df.empty:
        c_match = circuits_df[circuits_df["event_name"].astype(str).str.lower() == event_name.strip().lower()]
        if not c_match.empty:
            lap_length_km = float(c_match.iloc[0]["lap_length_km"])
            overtaking_score = float(c_match.iloc[0]["overtaking_difficulty_score"])
            circuit_type = str(c_match.iloc[0]["circuit_type"])

    # Strictly prior historical race laps
    hist_laps = _filter_historical_laps(laps_df, target_season, target_round)
    hist_race_laps = hist_laps[hist_laps["session_type"] == "R"] if not hist_laps.empty else pd.DataFrame()

    prior_circuit_keys = _event_rounds_lookup(events_df, event_name, target_season, target_round)
    if prior_circuit_keys and not hist_race_laps.empty:
        pair_idx = pd.MultiIndex.from_arrays([hist_race_laps["season"], hist_race_laps["round"]])
        circuit_race_laps = hist_race_laps.loc[pair_idx.isin(prior_circuit_keys)].copy()
    else:
        circuit_race_laps = pd.DataFrame()

    # Current-weekend allowed pre-race sessions ONLY (strictly causal)
    if allowed_weekend_sessions and not laps_df.empty:
        wk_mask = (
            (laps_df["season"] == target_season)
            & (laps_df["round"] == target_round)
            & (laps_df["session_type"].isin(list(allowed_weekend_sessions)))
        )
        weekend_laps = laps_df.loc[wk_mask].copy()
    else:
        weekend_laps = pd.DataFrame()

    weekend_fp_laps = (
        weekend_laps[weekend_laps["session_type"].isin(["FP1", "FP2", "FP3", "S"])].copy()
        if not weekend_laps.empty
        else pd.DataFrame()
    )

    # Race distance in laps
    if not circuit_race_laps.empty:
        max_laps_per_race = circuit_race_laps.groupby(["season", "round"])["lap_number"].max()
        race_laps = int(round(float(max_laps_per_race.median())))
        n_hist_races = int(len(max_laps_per_race))
    else:
        race_laps = _default_race_laps(event_name, lap_length_km)
        n_hist_races = 0

    # Fuel burn slope scaled by lap length (heavier cars burn ~1.6-1.9 kg/lap -> ~0.045s/lap baseline)
    fuel_burn_sec_per_lap = float(np.clip(0.044 * (lap_length_km / 5.2), 0.030, 0.062))

    # Track temperature (from checkpoint frame or latest allowed weather)
    track_temp_c = 33.0
    if "latest_track_temp" in checkpoint_frame.columns and checkpoint_frame["latest_track_temp"].notna().any():
        track_temp_c = float(checkpoint_frame["latest_track_temp"].dropna().median())
    elif weather_df is not None and not weather_df.empty and allowed_weekend_sessions:
        w_sub = weather_df[
            (weather_df["season"] == target_season)
            & (weather_df["round"] == target_round)
            & (weather_df["session_type"].isin(list(allowed_weekend_sessions)))
            & (weather_df["track_temp"].notna())
        ]
        if not w_sub.empty:
            track_temp_c = float(w_sub["track_temp"].median())

    # Pit loss & constructor pit execution deltas
    pit_loss_sec, team_pit_deltas = _estimate_pit_loss_and_team_deltas(hist_race_laps, circuit_race_laps)
    sc_pit_loss_sec = round(pit_loss_sec * 0.58, 2)

    # Historical Safety Car / VSC probability
    sc_race_prob = float(row0.get("circuit_sc_rate_eb", 0.45)) if pd.notna(row0.get("circuit_sc_rate_eb", np.nan)) else 0.45
    if not circuit_race_laps.empty and "track_status" in circuit_race_laps.columns:
        sc_flags = circuit_race_laps.groupby(["season", "round"])["track_status"].apply(
            lambda s: bool(s.astype(str).str.contains("4|6|7", regex=True).any())
        )
        if len(sc_flags) >= 2:
            # Blend historical circuit SC incidence with prior
            emp_sc = float(sc_flags.mean())
            sc_race_prob = float(np.clip((len(sc_flags) * emp_sc + 3.0 * sc_race_prob) / (len(sc_flags) + 3.0), 0.12, 0.88))
    # Convert race-level SC probability into per-lap hazard rate: 1 - (1 - p_lap)^L = p_race
    sc_vsc_lap_prob = float(1.0 - (1.0 - np.clip(sc_race_prob, 0.05, 0.92)) ** (1.0 / max(race_laps, 1)))

    # Reference low-fuel clean race lap time (seconds)
    base_race_lap_sec = 92.0 * (lap_length_km / 5.2)
    if not circuit_race_laps.empty:
        clean_r = circuit_race_laps[
            (circuit_race_laps["track_status"].astype(str) == "1")
            & (~circuit_race_laps["is_pit_in_lap"].fillna(False))
            & (~circuit_race_laps["is_pit_out_lap"].fillna(False))
            & (circuit_race_laps["lap_time_sec"].notna())
            & (circuit_race_laps["lap_number"] >= 3)
        ]
        if not clean_r.empty:
            # Use 25th percentile of most recent prior season at this venue for low-fuel benchmark
            latest_s = int(clean_r["season"].max())
            recent = clean_r[clean_r["season"] == latest_s]["lap_time_sec"]
            base_race_lap_sec = float(np.nanpercentile(recent, 22))
    elif not weekend_fp_laps.empty:
        valid_fp = weekend_fp_laps[weekend_fp_laps["lap_time_sec"].notna()]["lap_time_sec"]
        if len(valid_fp) >= 5:
            base_race_lap_sec = float(np.nanpercentile(valid_fp, 30)) + 2.2

    compounds = _estimate_compound_models(
        circuit_race_laps=circuit_race_laps,
        weekend_fp_laps=weekend_fp_laps,
        race_laps=race_laps,
        fuel_burn_sec_per_lap=fuel_burn_sec_per_lap,
        track_temp_c=track_temp_c,
    )

    physics = CircuitPhysicsProfile(
        circuit_key=circuit_key,
        event_name=event_name,
        race_laps=race_laps,
        lap_length_km=round(lap_length_km, 3),
        pit_lane_loss_sec=round(pit_loss_sec, 2),
        sc_pit_lane_loss_sec=round(sc_pit_loss_sec, 2),
        sc_vsc_race_prob=round(sc_race_prob, 3),
        sc_vsc_lap_prob=round(sc_vsc_lap_prob, 5),
        fuel_burn_sec_per_lap=round(fuel_burn_sec_per_lap, 4),
        base_race_lap_sec=round(base_race_lap_sec, 3),
        overtaking_difficulty_score=round(overtaking_score, 2),
        circuit_type=circuit_type,
        track_temp_c=round(track_temp_c, 1),
        historical_races_used=n_hist_races,
    )

    # Build DriverTyreProfile list
    df_grid = checkpoint_frame.copy().reset_index(drop=True)

    def _safe_num_arr(col: str, default: float) -> np.ndarray:
        if col in df_grid.columns:
            s = pd.to_numeric(df_grid[col], errors="coerce")
            return s.fillna(default).to_numpy(dtype=float) if np.isfinite(default) else s.to_numpy(dtype=float)
        return np.full(len(df_grid), default, dtype=float)

    # Normalize race pace mu so leader = 0.0 s/lap delta (higher total_race_mu = faster!)
    race_mu = _safe_num_arr("total_race_mu", 0.0)
    best_mu = float(np.nanmax(race_mu)) if len(race_mu) else 0.0
    # 1.0% pace rating ≈ 0.01 * base_race_lap_sec (~0.85s/lap), dampened for realistic race pace spreads
    mu_delta_sec = np.clip((best_mu - race_mu) * (base_race_lap_sec / 100.0) * 0.72, 0.0, 2.8)

    # Weekend long-run & qualifying signals (strictly from checkpoint_frame)
    lr_gap = _safe_num_arr("long_run_pace_gap_pct", np.nan)
    q_gap = _safe_num_arr("q_gap_to_pole_pct", np.nan)
    fp_q_gap = _safe_num_arr("best_quali_sim_gap_pct", np.nan)
    deg_slope_arr = _safe_num_arr("tyre_deg_slope_s_per_lap", np.nan)
    med_deg_slope = float(np.nanmedian(deg_slope_arr)) if np.isfinite(deg_slope_arr).any() else 0.055

    # Grid positions (fall back to quali_position or rank by total_quali_mu)
    if "grid_position" in df_grid.columns and df_grid["grid_position"].notna().any():
        grid_arr = pd.to_numeric(df_grid["grid_position"], errors="coerce")
        fallback_rank = pd.Series(race_mu).rank(ascending=False, method="first")
        grid_arr = grid_arr.fillna(fallback_rank).astype(int).to_numpy()
    elif "quali_position" in df_grid.columns and df_grid["quali_position"].notna().any():
        grid_arr = pd.to_numeric(df_grid["quali_position"], errors="coerce").fillna(15).astype(int).to_numpy()
    else:
        q_mu = pd.Series(_safe_num_arr("total_quali_mu", 0.0))
        grid_arr = q_mu.rank(ascending=False, method="first").astype(int).to_numpy()

    drivers: list[DriverTyreProfile] = []
    for idx, r in df_grid.iterrows():
        drv = str(r["driver"])
        team = str(r["team_name"])
        # Blend Bayesian race pace + FP long-run pace + Quali pace (weights depend on data availability)
        pace_terms: list[tuple[float, float]] = [(float(mu_delta_sec[idx]), 0.50)]
        if np.isfinite(lr_gap[idx]):
            lr_sec = float(np.clip(lr_gap[idx] * (base_race_lap_sec / 100.0), 0.0, 2.8))
            pace_terms.append((lr_sec, 0.35))
        if np.isfinite(q_gap[idx]):
            q_sec = float(np.clip(q_gap[idx] * (base_race_lap_sec / 100.0) * 0.55, 0.0, 2.5))
            pace_terms.append((q_sec, 0.25))
        elif np.isfinite(fp_q_gap[idx]):
            fpq_sec = float(np.clip(fp_q_gap[idx] * (base_race_lap_sec / 100.0) * 0.50, 0.0, 2.5))
            pace_terms.append((fpq_sec, 0.18))

        w_tot = sum(w for _, w in pace_terms)
        base_delta = sum(v * w for v, w in pace_terms) / max(w_tot, 1e-6)

        # Driver/car tyre degradation multiplier (shrunk toward 1.0)
        deg_mult = 1.0
        if np.isfinite(deg_slope_arr[idx]) and med_deg_slope > 0.01:
            raw_ratio = float(deg_slope_arr[idx] / max(med_deg_slope, 0.02))
            # Shrink heavily because FP deg samples are noisy
            deg_mult = float(np.clip(1.0 + 0.28 * (raw_ratio - 1.0), 0.80, 1.24))

        dnf_val = float(r.get("driver_overall_dnf_rate_eb", 0.08))
        if not np.isfinite(dnf_val):
            dnf_val = 0.08
        dnf_val = float(np.clip(dnf_val, 0.02, 0.28))

        wk_lr_laps = 0
        if not weekend_fp_laps.empty:
            wk_lr_laps = int((weekend_fp_laps["driver"] == drv).sum())

        drivers.append(
            DriverTyreProfile(
                driver=drv,
                team_name=team,
                grid_position=int(grid_arr[idx]),
                base_pace_delta_sec=round(float(base_delta), 4),
                deg_multiplier=round(float(deg_mult), 4),
                team_pit_delta_sec=round(float(team_pit_deltas.get(team, 0.0)), 3),
                dnf_prob=round(dnf_val, 4),
                fresh_sets_remaining=_infer_remaining_fresh_tyres(weekend_laps, drv, is_sprint),
                weekend_long_run_laps=wk_lr_laps,
            )
        )

    # Re-zero base_pace_delta_sec so fastest projected race-pace car = 0.000s
    if drivers:
        min_delta = min(d.base_pace_delta_sec for d in drivers)
        drivers = [
            DriverTyreProfile(
                driver=d.driver,
                team_name=d.team_name,
                grid_position=d.grid_position,
                base_pace_delta_sec=round(d.base_pace_delta_sec - min_delta, 4),
                deg_multiplier=d.deg_multiplier,
                team_pit_delta_sec=d.team_pit_delta_sec,
                dnf_prob=d.dnf_prob,
                fresh_sets_remaining=d.fresh_sets_remaining,
                weekend_long_run_laps=d.weekend_long_run_laps,
            )
            for d in drivers
        ]

    return WeekendPhysicsBundle(
        season=int(target_season),
        round_number=int(target_round),
        event_name=event_name,
        is_wet=bool(is_wet),
        physics=physics,
        compounds=compounds,
        drivers=drivers,
    )


def predict_lap_time_curve(
    physics: CircuitPhysicsProfile,
    compounds: Mapping[str, CompoundModel],
    driver_profile: DriverTyreProfile,
    stints: Sequence[StintSpec],
    *,
    include_pit_loss: bool = True,
) -> pd.DataFrame:
    """Project lap-by-lap race times from Lap 1 to ``physics.race_laps`` for a given stint plan."""
    rows: list[dict[str, object]] = []
    n_laps = physics.race_laps

    for stint_idx, stint in enumerate(stints, start=1):
        c_mod = compounds[stint.compound]
        for lap in range(stint.start_lap, min(stint.end_lap, n_laps) + 1):
            tyre_age = lap - stint.start_lap + 1
            rem_laps = max(0, n_laps - lap)
            fuel_pen = rem_laps * physics.fuel_burn_sec_per_lap
            deg_pen = (
                driver_profile.deg_multiplier
                * (
                    c_mod.deg_linear_sec_per_lap * max(0, tyre_age - 1)
                    + c_mod.deg_quadratic_sec_per_lap2 * (max(0, tyre_age - 1) ** 2)
                )
            )
            # Soft cliff penalty if exceeding recommended max stint length
            if tyre_age > c_mod.max_stint_laps:
                over = tyre_age - c_mod.max_stint_laps
                deg_pen += 0.14 * over + 0.015 * (over ** 2)

            warmup_pen = c_mod.warm_up_penalty_sec if (tyre_age == 1 and stint_idx > 1) else 0.0
            lap1_start_pen = 3.2 + 0.18 * (driver_profile.grid_position - 1) if lap == 1 else 0.0
            pit_pen = 0.0
            if include_pit_loss and stint_idx < len(stints) and lap == stint.end_lap:
                pit_pen = physics.pit_lane_loss_sec + driver_profile.team_pit_delta_sec

            lap_sec = (
                physics.base_race_lap_sec
                + driver_profile.base_pace_delta_sec
                + c_mod.pace_offset_sec
                + fuel_pen
                + deg_pen
                + warmup_pen
                + lap1_start_pen
                + pit_pen
            )
            rows.append(
                {
                    "driver": driver_profile.driver,
                    "team_name": driver_profile.team_name,
                    "lap_number": int(lap),
                    "stint": int(stint_idx),
                    "compound": stint.compound,
                    "tyre_age": int(tyre_age),
                    "fuel_penalty_sec": round(float(fuel_pen), 3),
                    "tyre_deg_sec": round(float(deg_pen), 3),
                    "pit_loss_sec": round(float(pit_pen), 3),
                    "pred_lap_time_sec": round(float(lap_sec), 3),
                    "clean_pace_sec": round(float(lap_sec - pit_pen - lap1_start_pen), 3),
                }
            )
    return pd.DataFrame(rows)
