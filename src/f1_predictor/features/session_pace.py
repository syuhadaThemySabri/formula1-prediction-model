"""Clean lap pace extraction, fuel correction, and unified checkpoint session signals.

Transforms raw Silver tables (``laps``, ``session_results``, ``weather``) into
scale-invariant, regulation-proof per-session and per-checkpoint features:
- Green-flag clean lap filtering (removes pit in/out laps, SC/VSC/Yellow/Red, traffic).
- Fuel-corrected race/sprint lap times scaled dynamically by actual race lap count
  (handles 305 km pre-2026 races, 290 km 2026–2027 races, 260 km Monaco, and 100 km Sprints).
- Backend-agnostic speed trap & aero/PU efficiency ratios (``speed_st``, ``speed_i1``,
  ``speed_i2``; zero reliance on legacy ``DRS`` or OpenF1-absent ``speed_fl``).
- Unified canonical session signals across Normal Weekends (3 FP) and Sprint Weekends (1 FP)
  with strict causal session allowlists per checkpoint.
- Detection of mandatory Rookie FP1/FP2 replacements (FIA 2027 Sporting Regs Art. B1.7.3).
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

# Strict causal allowlist of weekend sessions available BEFORE each checkpoint.
# Key: (checkpoint_name, is_sprint_weekend) -> ordered tuple of allowed session_types.
CHECKPOINT_ALLOWED_SESSIONS: Mapping[tuple[str, bool], tuple[str, ...]] = {
    ("CP-0", False): (),
    ("CP-0", True): (),
    ("CP-S1", True): ("FP1",),
    ("CP-S2", True): ("FP1", "SQ"),
    ("CP-Q", False): ("FP1", "FP2", "FP3"),
    ("CP-Q", True): ("FP1", "SQ", "S"),
    ("CP-R", False): ("FP1", "FP2", "FP3", "Q"),
    ("CP-R", True): ("FP1", "SQ", "S", "Q"),
}

# Total fuel-weight lap-time delta from lap 1 to checkered flag (seconds).
_RACE_FUEL_WEIGHT_EFFECT_SEC = 1.65
_SPRINT_FUEL_WEIGHT_EFFECT_SEC = 0.55

_WET_COMPOUNDS = frozenset({"INTERMEDIATE", "WET"})


def allowed_sessions_for_checkpoint(
    checkpoint: str,
    is_sprint_weekend: bool,
) -> tuple[str, ...]:
    """Return the strictly causal tuple of weekend sessions allowed before ``checkpoint``."""
    key = (checkpoint, bool(is_sprint_weekend))
    if key not in CHECKPOINT_ALLOWED_SESSIONS:
        raise ValueError(
            f"Invalid (checkpoint={checkpoint!r}, is_sprint_weekend={is_sprint_weekend!r}) combination."
        )
    return CHECKPOINT_ALLOWED_SESSIONS[key]


def _robust_zscore(series: pd.Series, clip: float = 4.0) -> pd.Series:
    """Compute within-session z-score with std fallback and outlier clipping."""
    valid = series.dropna()
    if len(valid) < 2:
        return pd.Series(np.nan, index=series.index, dtype="float64")
    med = float(valid.median())
    mad = float((valid - med).abs().median())
    scale = 1.4826 * mad if mad > 1e-6 else float(valid.std(ddof=0))
    if scale <= 1e-6 or np.isnan(scale):
        return pd.Series(0.0, index=series.index, dtype="float64")
    z = (series - med) / scale
    return z.clip(-clip, clip).astype("float64")


def filter_clean_laps(
    laps: pd.DataFrame,
    *,
    short_run_cutoff: float = 1.07,
    long_run_cutoff: float = 1.12,
) -> pd.DataFrame:
    """Filter raw laps to clean, representative green-flag flying laps.

    Removes:
    - Missing or non-positive ``lap_time_sec``
    - Pit out-laps and pit in-laps
    - Deleted laps (track limits)
    - Non-green ``track_status`` laps (Yellow/SC/Red/VSC)
    - Traffic / cool-down / formation-lap outliers exceeding ``cutoff * session_fastest``
    """
    if laps.empty:
        return laps.copy()

    df = laps.copy()
    lap_time = pd.to_numeric(df["lap_time_sec"], errors="coerce")
    is_pit_out = df["is_pit_out_lap"].fillna(False).astype(bool)
    is_pit_in = df["is_pit_in_lap"].fillna(False).astype(bool)
    is_deleted = df["deleted"].fillna(False).astype(bool)
    track_status = df["track_status"].fillna("1").astype(str).str.strip()
    is_green = track_status.isin({"1", ""})
    # If Fast-F1/OpenF1 flagged is_accurate explicitly as False, exclude unless needed
    is_acc = df["is_accurate"].fillna(True).astype(bool)

    mask = (
        lap_time.notna()
        & (lap_time > 30.0)
        & (~is_pit_out)
        & (~is_pit_in)
        & (~is_deleted)
        & is_green
        & is_acc
    )
    clean = df.loc[mask].copy()
    if clean.empty:
        return clean

    # Compute session fastest clean lap and apply session-aware outlier cutoff
    group_cols = ["season", "round", "session_type"]
    session_min = clean.groupby(group_cols)["lap_time_sec"].transform("min")
    is_race_like = clean["session_type"].isin({"R", "S"})
    cutoff = np.where(is_race_like, long_run_cutoff, short_run_cutoff)
    clean = clean.loc[clean["lap_time_sec"] <= session_min * cutoff].copy()
    return clean.reset_index(drop=True)


def compute_fuel_corrected_laps(clean_laps: pd.DataFrame) -> pd.DataFrame:
    """Add ``fuel_corrected_lap_sec`` to clean laps using actual race/sprint lap count.

    Adjusts Race (``R``) and Sprint (``S``) lap times to an equivalent zero-fuel-remaining
    baseline using the actual maximum lap count completed in that session (so 290 km
    races in 2026–2027, 305 km races in 2018–2025, 260 km Monaco, and 100 km Sprints
    are each scaled accurately). Non-race sessions retain raw ``lap_time_sec``.
    """
    if clean_laps.empty:
        out = clean_laps.copy()
        out["fuel_corrected_lap_sec"] = pd.Series(dtype="float64")
        return out

    df = clean_laps.copy()
    group_cols = ["season", "round", "session_type"]
    max_lap = df.groupby(group_cols)["lap_number"].transform("max").clip(lower=1)
    frac_remaining = ((max_lap - df["lap_number"]).clip(lower=0) / max_lap).astype("float64")

    fuel_effect = np.where(
        df["session_type"] == "R",
        _RACE_FUEL_WEIGHT_EFFECT_SEC,
        np.where(df["session_type"] == "S", _SPRINT_FUEL_WEIGHT_EFFECT_SEC, 0.0),
    )
    df["fuel_corrected_lap_sec"] = df["lap_time_sec"] - fuel_effect * frac_remaining
    return df


def _stint_degradation_slope(group: pd.DataFrame, min_stint_laps: int = 5) -> float:
    """Estimate weighted average tyre degradation slope (sec/lap) across valid stints."""
    slopes: list[tuple[float, int]] = []
    if "stint" not in group.columns or "tyre_life" not in group.columns:
        return float("nan")

    for _, stint_df in group.groupby("stint", dropna=True):
        sub = stint_df[["tyre_life", "fuel_corrected_lap_sec"]].dropna()
        if len(sub) < min_stint_laps:
            continue
        x = sub["tyre_life"].to_numpy(dtype=float)
        y = sub["fuel_corrected_lap_sec"].to_numpy(dtype=float)
        x_centered = x - x.mean()
        denom = float(np.dot(x_centered, x_centered))
        if denom <= 1e-6:
            continue
        slope = float(np.dot(x_centered, y - y.mean()) / denom)
        slopes.append((float(np.clip(slope, -0.3, 0.5)), len(sub)))

    if not slopes:
        return float("nan")
    total_w = sum(w for _, w in slopes)
    return sum(s * w for s, w in slopes) / total_w


def summarize_session_weather(
    weather: pd.DataFrame,
    laps: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-session weather aggregates and a reliable ``is_wet_session`` indicator."""
    keys = ["season", "round", "session_type"]
    if weather.empty:
        w_agg = pd.DataFrame(
            columns=keys
            + [
                "air_temp_median",
                "track_temp_median",
                "humidity_median",
                "wind_speed_median",
                "rainfall_any",
            ]
        )
    else:
        w_agg = (
            weather.groupby(keys, as_index=False)
            .agg(
                air_temp_median=("air_temp", "median"),
                track_temp_median=("track_temp", "median"),
                humidity_median=("humidity", "median"),
                wind_speed_median=("wind_speed", "median"),
                rainfall_any=("rainfall", lambda s: bool(s.fillna(False).any())),
            )
        )

    if laps.empty:
        w_agg["wet_tyre_frac"] = 0.0
        w_agg["is_wet_session"] = w_agg["rainfall_any"].fillna(False).astype(bool)
        return w_agg

    lap_wet = (
        laps.assign(
            _is_wet_tyre=laps["compound"].fillna("").str.upper().isin(_WET_COMPOUNDS)
        )
        .groupby(keys, as_index=False)
        .agg(wet_tyre_frac=("_is_wet_tyre", "mean"))
    )
    merged = w_agg.merge(lap_wet, on=keys, how="outer")
    merged["rainfall_any"] = merged["rainfall_any"].fillna(False).astype(bool)
    merged["wet_tyre_frac"] = merged["wet_tyre_frac"].fillna(0.0).astype("float64")
    merged["is_wet_session"] = (
        merged["rainfall_any"] | (merged["wet_tyre_frac"] >= 0.10)
    ).astype(bool)
    return merged


def extract_session_pace_features(
    session_results: pd.DataFrame,
    laps: pd.DataFrame,
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Compute scale-invariant per-(season, round, session_type, driver) pace features.

    Works seamlessly for both full-telemetry seasons (2021–2026) and results-only
    warm-start seasons (2018–2020) without relying on ``DRS`` or ``speed_fl``.
    """
    if session_results.empty:
        return pd.DataFrame()

    keys = ["season", "round", "session_type"]
    drv_keys = keys + ["driver"]

    base = session_results[
        drv_keys
        + [
            "team_name",
            "position",
            "grid_position",
            "q1_sec",
            "q2_sec",
            "q3_sec",
            "time_sec",
            "status",
            "is_dnf",
            "laps_completed",
        ]
    ].copy()

    # Best official qualifying lap from Q1/Q2/Q3 (available even in 2018–2020!)
    base["best_quali_official_sec"] = base[["q1_sec", "q2_sec", "q3_sec"]].min(axis=1)
    base["reached_q3"] = base["q3_sec"].notna()

    # Lap-level aggregations (when laps are present)
    if not laps.empty:
        total_lap_counts = (
            laps.groupby(drv_keys, as_index=False)
            .agg(
                n_laps_total=("lap_number", "count"),
                speed_st_max=("speed_st", "max"),
                speed_st_p90=("speed_st", lambda s: float(s.quantile(0.9)) if s.notna().any() else np.nan),
                speed_i1_p90=("speed_i1", lambda s: float(s.quantile(0.9)) if s.notna().any() else np.nan),
                speed_i2_p90=("speed_i2", lambda s: float(s.quantile(0.9)) if s.notna().any() else np.nan),
            )
        )

        clean_laps = compute_fuel_corrected_laps(filter_clean_laps(laps))
        if not clean_laps.empty:
            clean_agg = (
                clean_laps.groupby(drv_keys, as_index=False)
                .agg(
                    n_clean_laps=("lap_number", "count"),
                    best_clean_lap_sec=("lap_time_sec", "min"),
                    median_clean_fc_sec=("fuel_corrected_lap_sec", "median"),
                )
            )
            # Long-run pace: in FP require stints >= 5 clean laps; in R/S use all clean laps
            stint_sizes = clean_laps.groupby(drv_keys + ["stint"])["lap_number"].transform("count")
            is_long_run = clean_laps["session_type"].isin({"R", "S"}) | (stint_sizes >= 5)
            lr_laps = clean_laps.loc[is_long_run]
            if not lr_laps.empty:
                lr_agg = (
                    lr_laps.groupby(drv_keys, as_index=False)
                    .agg(
                        n_long_run_laps=("lap_number", "count"),
                        long_run_median_fc_sec=("fuel_corrected_lap_sec", "median"),
                    )
                )
            else:
                lr_agg = pd.DataFrame(columns=drv_keys + ["n_long_run_laps", "long_run_median_fc_sec"])

            deg_rows = []
            for key_vals, grp in clean_laps.groupby(drv_keys):
                deg_rows.append((*key_vals, _stint_degradation_slope(grp)))
            deg_df = pd.DataFrame(deg_rows, columns=drv_keys + ["tyre_deg_slope_s_per_lap"])
        else:
            clean_agg = pd.DataFrame(
                columns=drv_keys + ["n_clean_laps", "best_clean_lap_sec", "median_clean_fc_sec"]
            )
            lr_agg = pd.DataFrame(columns=drv_keys + ["n_long_run_laps", "long_run_median_fc_sec"])
            deg_df = pd.DataFrame(columns=drv_keys + ["tyre_deg_slope_s_per_lap"])

        base = (
            base.merge(total_lap_counts, on=drv_keys, how="left")
            .merge(clean_agg, on=drv_keys, how="left")
            .merge(lr_agg, on=drv_keys, how="left")
            .merge(deg_df, on=drv_keys, how="left")
        )
    else:
        for col in [
            "n_laps_total",
            "n_clean_laps",
            "n_long_run_laps",
            "best_clean_lap_sec",
            "median_clean_fc_sec",
            "long_run_median_fc_sec",
            "tyre_deg_slope_s_per_lap",
            "speed_st_max",
            "speed_st_p90",
            "speed_i1_p90",
            "speed_i2_p90",
        ]:
            base[col] = np.nan

    base["n_laps_total"] = base["n_laps_total"].fillna(base["laps_completed"]).fillna(0.0)
    base["n_clean_laps"] = base["n_clean_laps"].fillna(0.0)
    base["n_long_run_laps"] = base["n_long_run_laps"].fillna(0.0)

    # Canonical single-lap pace (for Q/SQ prefer official min(Q1,Q2,Q3); fallback to clean lap)
    is_quali = base["session_type"].isin({"Q", "SQ"})
    base["best_lap_sec"] = np.where(
        is_quali & base["best_quali_official_sec"].notna(),
        base["best_quali_official_sec"],
        base["best_clean_lap_sec"],
    )

    # Straight-line vs cornering speed ratio proxy (Aero/Hybrid deployment signal)
    corner_speed = base[["speed_i1_p90", "speed_i2_p90"]].mean(axis=1)
    base["straight_to_corner_ratio"] = np.where(
        corner_speed.notna() & (corner_speed > 50.0) & base["speed_st_p90"].notna(),
        base["speed_st_p90"] / corner_speed,
        np.nan,
    )

    # Within-session scale-invariant relative normalizations
    sess_grp = base.groupby(keys)
    base["n_drivers_in_session"] = sess_grp["driver"].transform("nunique").astype("int32")

    sess_fastest_best = sess_grp["best_lap_sec"].transform("min")
    base["best_lap_gap_pct"] = (
        (base["best_lap_sec"] / sess_fastest_best - 1.0) * 100.0
    ).clip(lower=0.0, upper=15.0)
    base["best_lap_zscore"] = sess_grp["best_lap_gap_pct"].transform(_robust_zscore)

    sess_fastest_lr = sess_grp["long_run_median_fc_sec"].transform("min")
    base["long_run_gap_pct"] = (
        (base["long_run_median_fc_sec"] / sess_fastest_lr - 1.0) * 100.0
    ).clip(lower=0.0, upper=15.0)
    base["long_run_zscore"] = sess_grp["long_run_gap_pct"].transform(_robust_zscore)

    base["speed_st_zscore"] = sess_grp["speed_st_max"].transform(_robust_zscore)
    base["straight_to_corner_zscore"] = sess_grp["straight_to_corner_ratio"].transform(
        _robust_zscore
    )

    # Within-team teammate pace delta (negative = faster than teammate!)
    team_keys = keys + ["team_name"]
    team_sum = base.groupby(team_keys)["best_lap_gap_pct"].transform("sum")
    team_cnt = base.groupby(team_keys)["best_lap_gap_pct"].transform("count")
    teammate_avg = np.where(
        (team_cnt >= 2) & base["best_lap_gap_pct"].notna(),
        (team_sum - base["best_lap_gap_pct"]) / (team_cnt - 1),
        np.nan,
    )
    base["teammate_pace_delta_pct"] = (base["best_lap_gap_pct"] - teammate_avg).clip(-5.0, 5.0)

    # Merge weather summary
    weather_summary = summarize_session_weather(weather, laps)
    if not weather_summary.empty:
        base = base.merge(weather_summary, on=keys, how="left")
    else:
        base["air_temp_median"] = np.nan
        base["track_temp_median"] = np.nan
        base["humidity_median"] = np.nan
        base["wind_speed_median"] = np.nan
        base["rainfall_any"] = False
        base["wet_tyre_frac"] = 0.0
        base["is_wet_session"] = False

    base["is_wet_session"] = base["is_wet_session"].fillna(False).astype(bool)
    return base


def detect_rookie_fp_replacements(
    session_results: pd.DataFrame,
    weekend_drivers: pd.DataFrame,
) -> pd.DataFrame:
    """Flag regular drivers replaced by a young/rookie driver in FP1/FP2 (Art. B1.7.3).

    Args:
        session_results: Raw ``session_results`` table.
        weekend_drivers: DataFrame with ``(season, round, driver, team_name)`` of the
            competitors who contest Qualifying/Race at each round.

    Returns:
        DataFrame with ``(season, round, driver, driver_missed_fp1_rookie)``.
    """
    if weekend_drivers.empty:
        return pd.DataFrame(columns=["season", "round", "driver", "driver_missed_fp1_rookie"])

    fp1 = session_results.loc[session_results["session_type"] == "FP1", [
        "season", "round", "driver", "team_name"
    ]].drop_duplicates()

    if fp1.empty:
        out = weekend_drivers[["season", "round", "driver"]].drop_duplicates().copy()
        out["driver_missed_fp1_rookie"] = False
        return out

    fp1_drivers_by_team = (
        fp1.groupby(["season", "round", "team_name"])["driver"].apply(set).to_dict()
    )
    flags = []
    for row in weekend_drivers[["season", "round", "driver", "team_name"]].drop_duplicates().itertuples(index=False):
        team_fp1 = fp1_drivers_by_team.get((row.season, row.round, row.team_name))
        # Regular driver missed FP1 while their team still fielded at least 1 other driver in FP1
        missed = bool(team_fp1 is not None and len(team_fp1) > 0 and row.driver not in team_fp1)
        flags.append((row.season, row.round, row.driver, missed))

    return pd.DataFrame(
        flags, columns=["season", "round", "driver", "driver_missed_fp1_rookie"]
    )


def aggregate_checkpoint_session_signals(
    session_pace_df: pd.DataFrame,
    weekend_roster: pd.DataFrame,
    events: pd.DataFrame,
    checkpoint: str,
) -> pd.DataFrame:
    """Aggregate weekend session signals strictly available BEFORE ``checkpoint``.

    Enforces ``CHECKPOINT_ALLOWED_SESSIONS`` per ``(season, round)`` based on
    ``is_sprint_weekend`` so future sessions can NEVER leak into a checkpoint snapshot.

    Args:
        session_pace_df: Output of :func:`extract_session_pace_features`.
        weekend_roster: DataFrame with ``(season, round, driver, team_name)`` rows to score.
        events: Canonical ``events`` table with ``is_sprint_weekend``.
        checkpoint: One of ``"CP-0"``, ``"CP-S1"``, ``"CP-S2"``, ``"CP-Q"``, ``"CP-R"``.

    Returns:
        DataFrame keyed by ``(season, round, driver)`` containing unified checkpoint signals.
    """
    roster = weekend_roster[["season", "round", "driver", "team_name"]].drop_duplicates().copy()
    ev_fmt = events[["season", "round", "is_sprint_weekend"]].drop_duplicates()
    roster = roster.merge(ev_fmt, on=["season", "round"], how="left")
    roster["is_sprint_weekend"] = roster["is_sprint_weekend"].fillna(False).astype(bool)

    # Filter roster to Sprint Weekends only for Sprint checkpoints
    if checkpoint in {"CP-S1", "CP-S2"}:
        roster = roster.loc[roster["is_sprint_weekend"]].copy()

    # For CP-0 (Pre-Weekend), zero weekend session signals are allowed!
    if checkpoint == "CP-0" or roster.empty or session_pace_df.empty:
        out = roster[["season", "round", "driver"]].copy()
        for col in [
            "best_quali_sim_gap_pct",
            "best_quali_sim_zscore",
            "best_quali_sim_teammate_delta_pct",
            "long_run_pace_gap_pct",
            "long_run_pace_zscore",
            "tyre_deg_slope_s_per_lap",
            "speed_st_zscore",
            "straight_to_corner_zscore",
            "latest_track_temp",
            "latest_air_temp",
        ]:
            out[col] = np.nan
        out["n_practice_laps_completed"] = 0.0
        out["n_clean_laps_completed"] = 0.0
        out["n_sessions_completed"] = 0
        out["any_wet_weekend_session"] = False
        return out

    # Strictly keep ONLY rows whose session_type is in CHECKPOINT_ALLOWED_SESSIONS
    pace = session_pace_df.merge(ev_fmt, on=["season", "round"], how="left")
    pace["is_sprint_weekend"] = pace["is_sprint_weekend"].fillna(False).astype(bool)

    allowed_mask = [
        st in CHECKPOINT_ALLOWED_SESSIONS.get((checkpoint, bool(is_sp)), ())
        for st, is_sp in zip(pace["session_type"], pace["is_sprint_weekend"])
    ]
    pace = pace.loc[allowed_mask].copy()

    if pace.empty:
        return aggregate_checkpoint_session_signals(
            pd.DataFrame(), roster, events, "CP-0"
        )

    # Priority order for short-run qualifying simulation signal (most recent / representative first)
    quali_priority = {"Q": 5, "SQ": 4, "FP3": 3, "FP2": 2, "FP1": 1, "S": 0}
    # Priority order for long-run race pace signal
    lr_priority = {"S": 4, "FP2": 3, "FP3": 2, "FP1": 1, "Q": 0, "SQ": 0}
    # Recency order for weather/track temp
    recency_order = {"Q": 6, "S": 5, "SQ": 4, "FP3": 3, "FP2": 2, "FP1": 1}

    pace["_q_prio"] = pace["session_type"].map(quali_priority).fillna(-1)
    pace["_lr_prio"] = pace["session_type"].map(lr_priority).fillna(-1)
    pace["_rec_prio"] = pace["session_type"].map(recency_order).fillna(-1)

    drv_keys = ["season", "round", "driver"]

    # 1. Best qualifying simulation signal (latest available with valid best_lap_gap_pct)
    q_valid = (
        pace.loc[pace["best_lap_gap_pct"].notna()]
        .sort_values(drv_keys + ["_q_prio"], ascending=[True, True, True, False])
        .drop_duplicates(subset=drv_keys, keep="first")
    )[
        drv_keys
        + ["best_lap_gap_pct", "best_lap_zscore", "teammate_pace_delta_pct"]
    ].rename(
        columns={
            "best_lap_gap_pct": "best_quali_sim_gap_pct",
            "best_lap_zscore": "best_quali_sim_zscore",
            "teammate_pace_delta_pct": "best_quali_sim_teammate_delta_pct",
        }
    )

    # 2. Best long-run signal (latest available with valid long_run_gap_pct)
    lr_valid = (
        pace.loc[pace["long_run_gap_pct"].notna()]
        .sort_values(drv_keys + ["_lr_prio"], ascending=[True, True, True, False])
        .drop_duplicates(subset=drv_keys, keep="first")
    )[
        drv_keys + ["long_run_gap_pct", "long_run_zscore", "tyre_deg_slope_s_per_lap"]
    ].rename(
        columns={
            "long_run_gap_pct": "long_run_pace_gap_pct",
            "long_run_zscore": "long_run_pace_zscore",
        }
    )

    # 3. Aggregate exposure, speed trap, and weather across all allowed sessions
    agg_all = (
        pace.groupby(drv_keys, as_index=False)
        .agg(
            n_practice_laps_completed=("n_laps_total", "sum"),
            n_clean_laps_completed=("n_clean_laps", "sum"),
            n_sessions_completed=("session_type", "nunique"),
            speed_st_zscore=("speed_st_zscore", "mean"),
            straight_to_corner_zscore=("straight_to_corner_zscore", "mean"),
            any_wet_weekend_session=("is_wet_session", "any"),
        )
    )

    # 4. Latest weekend session temperature
    latest_w = (
        pace.sort_values(["season", "round", "_rec_prio"], ascending=[True, True, False])
        .drop_duplicates(subset=["season", "round"], keep="first")[
            ["season", "round", "track_temp_median", "air_temp_median"]
        ]
        .rename(
            columns={
                "track_temp_median": "latest_track_temp",
                "air_temp_median": "latest_air_temp",
            }
        )
    )

    out = (
        roster[drv_keys]
        .merge(q_valid, on=drv_keys, how="left")
        .merge(lr_valid, on=drv_keys, how="left")
        .merge(agg_all, on=drv_keys, how="left")
        .merge(latest_w, on=["season", "round"], how="left")
    )
    out["n_practice_laps_completed"] = out["n_practice_laps_completed"].fillna(0.0)
    out["n_clean_laps_completed"] = out["n_clean_laps_completed"].fillna(0.0)
    out["n_sessions_completed"] = out["n_sessions_completed"].fillna(0).astype("int32")
    out["any_wet_weekend_session"] = out["any_wet_weekend_session"].fillna(False).astype(bool)

    # 5. Checkpoint-specific Qualifying / Sprint Qualifying explicit signals
    if checkpoint == "CP-S2":
        sq = pace.loc[pace["session_type"] == "SQ", drv_keys + [
            "position", "best_lap_gap_pct", "teammate_pace_delta_pct", "reached_q3"
        ]].rename(
            columns={
                "position": "sq_position",
                "best_lap_gap_pct": "sq_gap_to_pole_pct",
                "teammate_pace_delta_pct": "sq_teammate_delta_pct",
                "reached_q3": "reached_sq3",
            }
        )
        out = out.merge(sq, on=drv_keys, how="left")
        out["reached_sq3"] = out["reached_sq3"].fillna(False).astype(bool)

    if checkpoint == "CP-Q":
        # On Sprint Weekends, add Sprint Race & Sprint Quali pace explicitly
        sp = pace.loc[pace["session_type"] == "S", drv_keys + [
            "position", "long_run_gap_pct"
        ]].rename(
            columns={
                "position": "sprint_finish_position",
                "long_run_gap_pct": "sprint_race_pace_gap_pct",
            }
        )
        out = out.merge(sp, on=drv_keys, how="left")

    if checkpoint == "CP-R":
        q = pace.loc[pace["session_type"] == "Q", drv_keys + [
            "position", "best_lap_gap_pct", "teammate_pace_delta_pct", "reached_q3"
        ]].rename(
            columns={
                "position": "quali_position",
                "best_lap_gap_pct": "q_gap_to_pole_pct",
                "teammate_pace_delta_pct": "q_teammate_delta_pct",
            }
        )
        out = out.merge(q, on=drv_keys, how="left")
        out["reached_q3"] = out["reached_q3"].fillna(False).astype(bool)

    return out
