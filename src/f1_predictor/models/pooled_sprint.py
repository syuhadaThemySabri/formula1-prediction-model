"""Pooled Main + Sprint Transfer Learning for Small-Sample Sprint Checkpoints.

Sprint 3 empirically revealed that Sprint Qualifying / Sprint Shootout only began in
2023 (only 6–23 training sprints across the expanding window), causing Sprint-only
models (``Listwise-LGBM``, ``Plackett-Luce``) to overfit compared to the zero-variance
``Heuristic`` baseline.

This module resolves that small-sample variance bottleneck via **strictly causal
Main + Sprint Transfer Learning**:

1. **``CP-S1`` (Sprint Pole):** Pools historical ``CP-Q`` (Main Pole, ~153 weekends)
   with ``CP-S1`` (Sprint Pole, ~24 weekends) on their canonical shared pre-qualifying
   features + an explicit ``is_sprint_session`` indicator, upweighting Sprint rounds.
2. **``CP-S2`` (Sprint Winner):** Aligns ``CP-R`` (Main Race Win, ~153 weekends) with
   ``CP-S2`` (Sprint Race Win, ~27 weekends) by mapping session-specific grid/quali
   columns onto unified canonical names (``unified_grid_position``,
   ``unified_quali_position``, ``unified_quali_gap_pct``, ``unified_reached_q3``)
   + ``is_sprint_session`` indicator.

**Zero-Leakage Guarantee:**
When predicting Sprint target at ``(season, round)``, ONLY pooled rows with
``(season', round') < (season, round)`` are visible during training — Sunday's Main
Qualifying or Main Race from the *same* weekend is strictly excluded!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from f1_predictor.models.baselines import group_softmax, make_group_ids
from f1_predictor.models.calibration import DNFProbabilityAdjuster, TemperatureScaler


@dataclass(frozen=True)
class PooledTransferConfig:
    """Configuration for Main + Sprint pooled transfer learning."""

    sprint_sample_weight: float = 2.0
    main_sample_weight: float = 1.0
    min_eval_season: int = 2024
    min_sprint_train_sessions: int = 4
    min_cal_oof_sessions: int = 6


def build_pooled_sprint_pole_dataset(
    cp_q_df: pd.DataFrame,
    cp_s1_df: pd.DataFrame,
    *,
    sprint_weight: float = 2.0,
    main_weight: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Harmonize ``CP-Q`` (Main Pole) & ``CP-S1`` (Sprint Pole) into a pooled schema.

    Returns ``(pooled_train_source_df, sprint_eval_df)`` with unified target column
    ``target_pooled_pole`` and binary indicator ``is_sprint_session``.
    """
    q = cp_q_df.loc[cp_q_df["target_main_pole"].notna()].copy()
    s1 = cp_s1_df.loc[cp_s1_df["target_sprint_pole"].notna()].copy()

    # Keep only canonical columns present in BOTH checkpoints (no Sprint-race features from CP-Q!)
    shared_cols = [
        c
        for c in s1.columns
        if c in q.columns and not c.startswith("target_") and c != "checkpoint_stage"
    ]

    q_part = q[shared_cols].copy()
    q_part["is_sprint_session"] = 0.0
    q_part["sample_weight"] = float(main_weight)
    q_part["target_pooled_pole"] = q["target_main_pole"].astype(np.int64).to_numpy()
    # Disambiguate session keys inside pooled training so Main & Sprint from same round never collide
    q_part["_orig_round"] = q_part["round"].astype(np.int64)
    q_part["_is_target_eval"] = 0

    s1_part = s1[shared_cols].copy()
    s1_part["is_sprint_session"] = 1.0
    s1_part["sample_weight"] = float(sprint_weight)
    s1_part["target_pooled_pole"] = s1["target_sprint_pole"].astype(np.int64).to_numpy()
    s1_part["_orig_round"] = s1_part["round"].astype(np.int64)
    s1_part["_is_target_eval"] = 1

    # Give Main rows a distinct synthetic round offset (*2) and Sprint rows (*2 + 1) ONLY for grouping
    q_part["_pool_round"] = q_part["_orig_round"] * 2
    s1_part["_pool_round"] = s1_part["_orig_round"] * 2 + 1

    pooled = pd.concat([q_part, s1_part], ignore_index=True)
    return pooled, s1_part.reset_index(drop=True)


def build_pooled_sprint_win_dataset(
    cp_r_df: pd.DataFrame,
    cp_s2_df: pd.DataFrame,
    *,
    sprint_weight: float = 2.0,
    main_weight: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Harmonize ``CP-R`` (Main Race Win) & ``CP-S2`` (Sprint Win) into a pooled schema.

    Aligns grid/qualifying columns (``grid_position`` ↔ ``sprint_grid_position``,
    ``q_gap_to_pole_pct`` ↔ ``sq_gap_to_pole_pct``, etc.) onto unified canonical names
    so knowledge of grid-to-win + overtaking dynamics transfers directly from 153 Main
    races to Sprint races!
    """
    r = cp_r_df.loc[cp_r_df["target_main_win"].notna()].copy()
    s2 = cp_s2_df.loc[cp_s2_df["target_sprint_win"].notna()].copy()

    # Map session-specific qualifying/grid columns to unified canonical names
    r_rename = {
        "grid_position": "unified_grid_position",
        "quali_position": "unified_quali_position",
        "q_gap_to_pole_pct": "unified_quali_gap_pct",
        "q_teammate_delta_pct": "unified_teammate_delta_pct",
        "reached_q3": "unified_reached_q3",
    }
    s2_rename = {
        "sprint_grid_position": "unified_grid_position",
        "sq_position": "unified_quali_position",
        "sq_gap_to_pole_pct": "unified_quali_gap_pct",
        "reached_sq3": "unified_reached_q3",
    }
    r = r.rename(columns={k: v for k, v in r_rename.items() if k in r.columns})
    s2 = s2.rename(columns={k: v for k, v in s2_rename.items() if k in s2.columns})

    shared_cols = [
        c
        for c in s2.columns
        if c in r.columns and not c.startswith("target_") and c != "checkpoint_stage"
    ]

    r_part = r[shared_cols].copy()
    r_part["is_sprint_session"] = 0.0
    r_part["sample_weight"] = float(main_weight)
    r_part["target_pooled_win"] = r["target_main_win"].astype(np.int64).to_numpy()
    r_part["_orig_round"] = r_part["round"].astype(np.int64)
    r_part["_is_target_eval"] = 0
    r_part["_pool_round"] = r_part["_orig_round"] * 2

    s2_part = s2[shared_cols].copy()
    s2_part["is_sprint_session"] = 1.0
    s2_part["sample_weight"] = float(sprint_weight)
    s2_part["target_pooled_win"] = s2["target_sprint_win"].astype(np.int64).to_numpy()
    s2_part["_orig_round"] = s2_part["round"].astype(np.int64)
    s2_part["_is_target_eval"] = 1
    s2_part["_pool_round"] = s2_part["_orig_round"] * 2 + 1

    pooled = pd.concat([r_part, s2_part], ignore_index=True)
    return pooled, s2_part.reset_index(drop=True)


def run_pooled_sprint_backtest(
    pooled_df: pd.DataFrame,
    sprint_eval_df: pd.DataFrame,
    *,
    target_col: str,
    orig_target_name: str,
    model_factory: Callable[[], object],
    config: PooledTransferConfig | None = None,
    apply_temperature_scaling: bool = True,
    apply_dnf_adjustment: bool = False,
) -> pd.DataFrame:
    """Strictly causal expanding-window backtest using pooled Main+Sprint past rounds.

    Crucially enforces ``(season', _orig_round') < (season, round)`` so NO Main session
    from the same weekend ever leaks into Sprint prediction!
    """
    cfg = config or PooledTransferConfig()
    eval_rounds = (
        sprint_eval_df.loc[sprint_eval_df["season"] >= cfg.min_eval_season, ["season", "_orig_round"]]
        .drop_duplicates()
        .sort_values(["season", "_orig_round"])
        .reset_index(drop=True)
    )

    oof_frames: list[pd.DataFrame] = []
    past_oof_logits: list[np.ndarray] = []
    past_oof_y: list[np.ndarray] = []
    past_oof_df_rows: list[pd.DataFrame] = []

    drop_internal = ["_orig_round", "_is_target_eval", "_pool_round", "sample_weight"]

    for season, rnd in eval_rounds.itertuples(index=False, name=None):
        # STRICT CAUSAL FILTER: strictly earlier weekend (season', orig_round') < (season, rnd)
        is_past = (pooled_df["season"] < season) | (
            (pooled_df["season"] == season) & (pooled_df["_orig_round"] < rnd)
        )
        tr_raw = pooled_df.loc[is_past].copy()
        n_past_sprints = int(
            tr_raw.loc[tr_raw["is_sprint_session"] == 1.0, ["season", "_orig_round"]]
            .drop_duplicates()
            .shape[0]
        )
        if n_past_sprints < cfg.min_sprint_train_sessions:
            continue

        # Swap `round` -> `_pool_round` inside training so Main & Sprint sessions form separate groups
        tr_fit = tr_raw.copy()
        tr_fit["round"] = tr_fit["_pool_round"].astype(np.int64)
        # Keep sample_weight only if model supports it; exclude internal helper columns from features
        feat_drop = [c for c in ["_orig_round", "_is_target_eval", "_pool_round"] if c in tr_fit.columns]
        tr_fit = tr_fit.drop(columns=feat_drop)

        te_raw = sprint_eval_df.loc[
            (sprint_eval_df["season"] == season) & (sprint_eval_df["_orig_round"] == rnd)
        ].copy()
        if te_raw.empty or int(te_raw[target_col].sum()) != 1:
            continue
        te_pred = te_raw.drop(columns=[c for c in drop_internal if c in te_raw.columns]).copy()

        model = model_factory()
        # Pass sample_weight_col if accepted, else drop sample_weight before fit
        fit_kwargs = {}
        try:
            import inspect
            sig = inspect.signature(model.fit)
            if "sample_weight_col" in sig.parameters:
                fit_kwargs["sample_weight_col"] = "sample_weight"
                model.fit(tr_fit, target_col, **fit_kwargs)
            else:
                model.fit(tr_fit.drop(columns=["sample_weight"], errors="ignore"), target_col)
        except Exception:
            model.fit(tr_fit.drop(columns=["sample_weight"], errors="ignore"), target_col)

        raw_logits = np.asarray(model.predict_logits(te_pred), dtype=np.float64)
        te_gids = make_group_ids(te_pred)
        raw_probs = group_softmax(raw_logits, te_gids, temperature=1.0)

        # Strictly causal calibration on past Sprint OOF rounds ONLY
        fitted_temp = 1.0
        cal_probs = raw_probs.copy()
        if apply_temperature_scaling and len(past_oof_logits) >= cfg.min_cal_oof_sessions:
            past_df_cat = pd.concat(past_oof_df_rows, ignore_index=True)
            past_logits_cat = np.concatenate(past_oof_logits)
            past_y_cat = np.concatenate(past_oof_y)
            ts = TemperatureScaler().fit(past_logits_cat, past_y_cat, make_group_ids(past_df_cat))
            fitted_temp = ts.temperature_
            cal_probs = ts.transform_proba(raw_logits, te_gids)

        final_probs = cal_probs.copy()
        fitted_alpha, fitted_sc_eps = 0.0, 0.0
        if apply_dnf_adjustment and len(past_oof_logits) >= max(cfg.min_cal_oof_sessions, 8):
            past_df_cat = pd.concat(past_oof_df_rows, ignore_index=True)
            past_logits_cat = np.concatenate(past_oof_logits)
            past_y_cat = np.concatenate(past_oof_y)
            past_gids = make_group_ids(past_df_cat)
            past_cal_p = group_softmax(past_logits_cat, past_gids, temperature=fitted_temp)
            dnf_adj = DNFProbabilityAdjuster().fit(past_df_cat, past_cal_p, past_y_cat)
            final_probs = dnf_adj.transform(te_pred, cal_probs)
            fitted_alpha = dnf_adj.params_.dnf_alpha
            fitted_sc_eps = dnf_adj.params_.sc_chaos_eps

        keep_cols = [
            c
            for c in (
                "season",
                "round",
                "driver",
                "team_name",
                "is_sprint_weekend",
                "driver_overall_dnf_rate_eb",
                "team_mech_dnf_rate_eb",
                "circuit_sc_rate_eb",
            )
            if c in te_pred.columns
        ]
        out_r = te_pred[keep_cols].copy()
        out_r[orig_target_name] = te_raw[target_col].astype(np.int64).to_numpy()
        out_r["raw_logit"] = raw_logits
        out_r["raw_prob"] = raw_probs
        out_r["cal_prob"] = cal_probs
        out_r["final_prob"] = final_probs
        out_r["fitted_temperature"] = fitted_temp
        out_r["fitted_dnf_alpha"] = fitted_alpha
        out_r["fitted_sc_eps"] = fitted_sc_eps
        oof_frames.append(out_r)

        past_oof_logits.append(raw_logits)
        past_oof_y.append(te_raw[target_col].astype(np.int64).to_numpy())
        past_oof_df_rows.append(out_r[keep_cols].copy())

    return pd.concat(oof_frames, ignore_index=True) if oof_frames else pd.DataFrame()
