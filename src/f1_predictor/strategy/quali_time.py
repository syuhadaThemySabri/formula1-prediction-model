"""Strictly causal Qualifying Lap-Time Predictor (Q1/Q2/Q3 & Pole Time with P10-P90 intervals).

Predicts absolute qualifying lap times in seconds (e.g. ``1:30.642``) for every driver
on the grid using only information available at the target checkpoint:
- Historical circuit pole/median qualifying times from strictly prior seasons,
- Current-weekend FP1-FP3 / SQ pace and calibrated track-evolution speedup factors,
- Bayesian driver+constructor qualifying pace rating (``total_quali_mu`` & ``total_quali_sigma``),
- Track temperature sensitivity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QualiTimePredictionSummary:
    """Structured output of Qualifying lap-time predictions for a Grand Prix."""

    season: int
    round_number: int
    event_name: str
    benchmark_pole_sec: float
    track_evolution_pct: float
    anchor_source: str
    predictions: pd.DataFrame


def format_lap_time(sec: float | None) -> str:
    """Format a lap time in seconds as ``M:SS.mmm`` (e.g. ``90.642 -> '1:30.642'``)."""
    if sec is None or not np.isfinite(float(sec)):
        return "-"
    val = float(sec)
    mins = int(val // 60)
    rem = val - mins * 60.0
    return f"{mins}:{rem:06.3f}"


def _prior_circuit_rounds(
    events_df: pd.DataFrame | None,
    event_name: str,
    target_season: int,
    target_round: int,
) -> set[tuple[int, int]]:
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


def _best_quali_time_series(res_df: pd.DataFrame) -> pd.Series:
    q_cols = [c for c in ("q3_sec", "q2_sec", "q1_sec") if c in res_df.columns]
    if not q_cols:
        return pd.Series(np.nan, index=res_df.index, dtype="float64")
    return res_df[q_cols].min(axis=1, skipna=True)


def _estimate_causal_track_evolution(
    laps_df: pd.DataFrame,
    session_results_df: pd.DataFrame,
    target_season: int,
    target_round: int,
    latest_fp_session: str,
) -> float:
    """Estimate median fractional speedup `(Q_pole - best_FP) / best_FP` from strictly prior rounds."""
    default_map = {
        "FP1": -0.022,
        "FP2": -0.015,
        "FP3": -0.011,
        "SQ": -0.004,
        "S": -0.014,
    }
    default_evo = default_map.get(latest_fp_session, -0.013)
    if laps_df.empty or session_results_df.empty:
        return default_evo

    prior_mask_r = (session_results_df["season"] < target_season) | (
        (session_results_df["season"] == target_season) & (session_results_df["round"] < target_round)
    )
    q_res = session_results_df.loc[prior_mask_r & (session_results_df["session_type"] == "Q")].copy()
    if q_res.empty:
        return default_evo
    q_res["best_q"] = _best_quali_time_series(q_res)
    q_pole = q_res.groupby(["season", "round"])["best_q"].min().dropna()

    prior_mask_l = (laps_df["season"] < target_season) | (
        (laps_df["season"] == target_season) & (laps_df["round"] < target_round)
    )
    fp_sub = laps_df.loc[
        prior_mask_l
        & (laps_df["session_type"] == latest_fp_session)
        & (laps_df["lap_time_sec"].notna())
        & (~laps_df["deleted"].fillna(False))
    ]
    if fp_sub.empty:
        return default_evo
    fp_best = fp_sub.groupby(["season", "round"])["lap_time_sec"].min().dropna()
    joined = pd.concat([q_pole.rename("q_pole"), fp_best.rename("fp_best")], axis=1).dropna()
    if len(joined) < 5:
        return default_evo
    ratios = (joined["q_pole"] - joined["fp_best"]) / joined["fp_best"]
    ratios = ratios[(ratios >= -0.06) & (ratios <= 0.02)]
    if ratios.empty:
        return default_evo
    return float(np.clip(ratios.median(), -0.045, 0.005))


def predict_qualifying_lap_times(
    *,
    checkpoint_frame: pd.DataFrame,
    laps_df: pd.DataFrame,
    session_results_df: pd.DataFrame,
    events_df: pd.DataFrame | None,
    target_season: int,
    target_round: int,
    event_name: str,
    allowed_weekend_sessions: Sequence[str] = (),
    is_wet: bool = False,
) -> QualiTimePredictionSummary:
    """Predict expected Qualifying lap time and P10-P90 interval for every car on the grid.

    Strictly causal: never reads session ``Q`` or ``R`` of ``(target_season, target_round)``.
    """
    df = checkpoint_frame.copy().reset_index(drop=True)
    lap_len_km = float(df["lap_length_km"].iloc[0]) if "lap_length_km" in df.columns and pd.notna(df["lap_length_km"].iloc[0]) else 5.2

    # 1. Historical circuit pole benchmark (strictly prior seasons/rounds)
    prior_keys = _prior_circuit_rounds(events_df, event_name, target_season, target_round)
    hist_pole_sec: float | None = None
    if prior_keys and not session_results_df.empty:
        q_hist = session_results_df[session_results_df["session_type"] == "Q"].copy()
        if not q_hist.empty:
            idx_pairs = pd.MultiIndex.from_arrays([q_hist["season"], q_hist["round"]])
            q_circ = q_hist.loc[idx_pairs.isin(prior_keys)].copy()
            if not q_circ.empty:
                q_circ["best_q"] = _best_quali_time_series(q_circ)
                per_yr = q_circ.groupby("season")["best_q"].min().dropna().sort_index()
                if not per_yr.empty:
                    # Exponentially weight recent seasons (most recent year carries highest weight)
                    yrs = per_yr.index.to_numpy(dtype=float)
                    weights = np.exp(0.65 * (yrs - yrs.max()))
                    hist_pole_sec = float(np.sum(per_yr.to_numpy(dtype=float) * weights) / np.sum(weights))

    # 2. Current-weekend fastest allowed pre-Q session anchor (FP1/FP2/FP3/SQ)
    pre_q_sessions = [s for s in allowed_weekend_sessions if s in ("FP1", "FP2", "FP3", "SQ")]
    wk_anchor_sec: float | None = None
    evo_pct = 0.0
    latest_sess = ""
    if pre_q_sessions and not laps_df.empty:
        wk_laps = laps_df[
            (laps_df["season"] == target_season)
            & (laps_df["round"] == target_round)
            & (laps_df["session_type"].isin(pre_q_sessions))
            & (laps_df["lap_time_sec"].notna())
            & (~laps_df["deleted"].fillna(False))
        ]
        # Prefer latest available pace-relevant session in order SQ -> FP3 -> FP2 -> FP1
        for candidate in ("SQ", "FP3", "FP2", "FP1"):
            sub_s = wk_laps[wk_laps["session_type"] == candidate]
            if len(sub_s) >= 10:
                latest_sess = candidate
                # Use 2nd-fastest clean lap to avoid single-lap timing glitches
                sorted_times = np.sort(sub_s["lap_time_sec"].to_numpy(dtype=float))
                best_sess_time = float(sorted_times[min(1, len(sorted_times) - 1)])
                evo_pct = _estimate_causal_track_evolution(
                    laps_df=laps_df,
                    session_results_df=session_results_df,
                    target_season=target_season,
                    target_round=target_round,
                    latest_fp_session=candidate,
                )
                wk_anchor_sec = best_sess_time * (1.0 + evo_pct)
                break

    # 3. Blend weekend anchor and historical circuit benchmark
    if wk_anchor_sec is not None and hist_pole_sec is not None:
        # Weekend telemetry dominates (captures 2026/2027 reg pace & current track grip/weather)
        w_wk = 0.86 if latest_sess in ("SQ", "FP3") else (0.76 if latest_sess == "FP2" else 0.62)
        pole_benchmark = w_wk * wk_anchor_sec + (1.0 - w_wk) * hist_pole_sec
        anchor_source = f"{latest_sess} + Track Evolution ({evo_pct * 100:+.2f}%) & Historical Benchmark"
        base_uncert_sec = 0.78 if latest_sess in ("SQ", "FP3") else 1.05
    elif wk_anchor_sec is not None:
        pole_benchmark = wk_anchor_sec
        anchor_source = f"{latest_sess} + Track Evolution ({evo_pct * 100:+.2f}%)"
        base_uncert_sec = 0.92
    elif hist_pole_sec is not None:
        pole_benchmark = hist_pole_sec
        anchor_source = "Historical Circuit Pole Benchmark (Pre-Weekend)"
        base_uncert_sec = 1.35
    else:
        pole_benchmark = 88.0 * (lap_len_km / 5.2)
        anchor_source = "Circuit Length Baseline Estimate"
        base_uncert_sec = 1.65

    if is_wet:
        pole_benchmark *= 1.075
        base_uncert_sec *= 1.6

    # 4. Per-driver relative gap to pole (strictly causal: FP Quali-Sim + Bayesian total_quali_mu)
    def _safe_arr(col: str, default: float) -> np.ndarray:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            return s.fillna(default).to_numpy(dtype=float) if np.isfinite(default) else s.to_numpy(dtype=float)
        return np.full(len(df), default, dtype=float)

    q_mu = _safe_arr("total_quali_mu", 0.0)
    q_sig = _safe_arr("total_quali_sigma", 0.45)
    best_q_mu = float(np.nanmax(q_mu)) if len(q_mu) else 0.0
    # Bayesian mu is in % pace above median; convert gap from leader into seconds
    bayes_gap_pct = np.clip((best_q_mu - q_mu) * 0.78, 0.0, 3.8)

    fp_gap_pct = _safe_arr("best_quali_sim_gap_pct", np.nan)
    has_fp_gap = np.isfinite(fp_gap_pct)

    # Blend FP Quali-Sim gap with Bayesian gap where available
    if pre_q_sessions and has_fp_gap.any():
        w_fp = 0.62 if latest_sess in ("SQ", "FP3") else 0.45
        eff_gap_pct = np.where(has_fp_gap, w_fp * np.clip(fp_gap_pct, 0.0, 4.5) + (1.0 - w_fp) * bayes_gap_pct, bayes_gap_pct)
    else:
        eff_gap_pct = bayes_gap_pct

    # Re-anchor leader to 0.0% gap
    eff_gap_pct = eff_gap_pct - float(np.nanmin(eff_gap_pct))
    pred_sec = pole_benchmark * (1.0 + eff_gap_pct / 100.0)

    # Individual uncertainty scaled by epistemic sigma (P10-P90 half-width ≈ 1.28 * sigma)
    ind_sigma = np.sqrt(base_uncert_sec ** 2 + (0.28 * np.clip(q_sig, 0.15, 1.5)) ** 2)
    half_width_80 = 1.2816 * ind_sigma

    out = pd.DataFrame(
        {
            "driver": df["driver"].astype(str),
            "team_name": df["team_name"].astype(str),
            "pred_quali_time_sec": np.round(pred_sec, 3),
            "pred_quali_p10_sec": np.round(pred_sec - half_width_80, 3),
            "pred_quali_p90_sec": np.round(pred_sec + half_width_80, 3),
            "pred_gap_to_pole_sec": np.round(pred_sec - float(np.min(pred_sec)), 3),
        }
    )
    out["pred_quali_formatted"] = out["pred_quali_time_sec"].map(format_lap_time)
    out["pred_quali_range"] = [
        f"{format_lap_time(lo)} - {format_lap_time(hi)}"
        for lo, hi in zip(out["pred_quali_p10_sec"], out["pred_quali_p90_sec"])
    ]
    out = out.sort_values("pred_quali_time_sec", ascending=True).reset_index(drop=True)
    out["pred_quali_rank"] = np.arange(1, len(out) + 1)

    return QualiTimePredictionSummary(
        season=int(target_season),
        round_number=int(target_round),
        event_name=event_name,
        benchmark_pole_sec=round(float(pole_benchmark), 3),
        track_evolution_pct=round(float(evo_pct * 100.0), 3),
        anchor_source=anchor_source,
        predictions=out,
    )
