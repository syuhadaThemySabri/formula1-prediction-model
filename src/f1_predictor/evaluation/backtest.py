"""Strict expanding-window temporal backtesting & probabilistic evaluation engine.

Guarantees zero temporal data leakage:
- Predicting round ``(Y, r)`` trains ONLY on rounds ``(Y', r') < (Y, r)``.
- Calibration (``TemperatureScaler`` & ``DNFProbabilityAdjuster``) is fit ONLY on
  strictly past out-of-fold (OOF) predictions accumulated prior to ``(Y, r)``.
- Computes full probabilistic & ranking metrics: Multi-Class Log-Loss, Brier Score,
  Expected Calibration Error (ECE), Top-1 Accuracy, Top-3 Accuracy, and MRR.
- Provides dedicated Regime-Shift Stress Test diagnostics for **2022** & **2026**
  (comparing early adaptation Rounds 1–5 vs converged Rounds 6+).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from f1_predictor.models.baselines import group_softmax, make_group_ids
from f1_predictor.models.calibration import (
    DNFProbabilityAdjuster,
    TemperatureScaler,
    compute_ece_and_reliability,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Aggregated probabilistic & ranking metrics across evaluated sessions."""

    n_sessions: int
    log_loss: float
    brier_score: float
    ece: float
    top1_acc: float
    top3_acc: float
    mrr: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_sessions": self.n_sessions,
            "log_loss": self.log_loss,
            "brier_score": self.brier_score,
            "ece": self.ece,
            "top1_acc": self.top1_acc,
            "top3_acc": self.top3_acc,
            "mrr": self.mrr,
        }


def evaluate_predictions(
    df: pd.DataFrame,
    prob_col: str,
    target_col: str,
) -> tuple[EvaluationMetrics, pd.DataFrame]:
    """Evaluate session-normalized probability predictions on all valid rounds in ``df``.

    Returns:
        ``(summary_metrics, per_round_df)`` where ``per_round_df`` contains round-level
        Log-Loss, Brier Score, winner rank, and Top-1/Top-3 indicators.
    """
    valid = df.loc[df[target_col].notna() & df[prob_col].notna()].copy()
    if valid.empty:
        empty_m = EvaluationMetrics(0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
        return empty_m, pd.DataFrame()

    round_rows = []
    all_p = []
    all_y = []

    for (season, rnd), grp in valid.groupby(["season", "round"], sort=True):
        y = grp[target_col].astype(np.int64).to_numpy()
        if int(np.sum(y == 1)) != 1 or len(y) < 2:
            continue
        p = np.clip(grp[prob_col].astype(np.float64).to_numpy(), 1e-12, 1.0)
        p = p / float(np.sum(p))

        win_idx = int(np.flatnonzero(y == 1)[0])
        p_win = float(p[win_idx])
        ll = float(-np.log(p_win))
        brier = float(np.sum((p - y) ** 2))

        # Rank of the actual winner (1 = highest predicted probability)
        order = np.argsort(-p, kind="mergesort")
        winner_rank = int(np.flatnonzero(order == win_idx)[0]) + 1

        top_pred_idx = int(order[0])
        round_rows.append(
            {
                "season": int(season),
                "round": int(rnd),
                "n_drivers": len(y),
                "winner_driver": str(grp["driver"].iloc[win_idx]) if "driver" in grp.columns else "",
                "predicted_driver": str(grp["driver"].iloc[top_pred_idx]) if "driver" in grp.columns else "",
                "winner_prob": p_win,
                "top1_prob": float(p[top_pred_idx]),
                "winner_rank": winner_rank,
                "log_loss": ll,
                "brier_score": brier,
                "top1_hit": int(winner_rank == 1),
                "top3_hit": int(winner_rank <= 3),
                "reciprocal_rank": 1.0 / winner_rank,
            }
        )
        all_p.append(p)
        all_y.append(y)

    if not round_rows:
        empty_m = EvaluationMetrics(0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
        return empty_m, pd.DataFrame()

    per_round = pd.DataFrame(round_rows)
    ece, _ = compute_ece_and_reliability(
        np.concatenate(all_p), np.concatenate(all_y), n_bins=10
    )
    summary = EvaluationMetrics(
        n_sessions=len(per_round),
        log_loss=float(per_round["log_loss"].mean()),
        brier_score=float(per_round["brier_score"].mean()),
        ece=ece,
        top1_acc=float(per_round["top1_hit"].mean()),
        top3_acc=float(per_round["top3_hit"].mean()),
        mrr=float(per_round["reciprocal_rank"].mean()),
    )
    return summary, per_round


def run_expanding_window_backtest(
    dataset: pd.DataFrame,
    target_col: str,
    model_factory: Callable[[], object],
    *,
    eval_seasons: Sequence[int] = (2022, 2023, 2024, 2025, 2026),
    min_train_rounds: int = 12,
    apply_temperature_scaling: bool = True,
    apply_dnf_adjustment: bool = False,
    oof_warmup_rounds: int = 15,
) -> pd.DataFrame:
    """Execute strict round-by-round expanding-window chronological backtesting.

    For each evaluation round ``(season, round)`` in chronological order:
    1. Trains a fresh model from ``model_factory()`` on ALL rounds strictly earlier
       than ``(season, round)``.
    2. Predicts raw session logits for ``(season, round)``.
    3. Fits ``TemperatureScaler`` (and optional ``DNFProbabilityAdjuster``) ONLY on
       strictly past OOF predictions accumulated prior to ``(season, round)``.
    4. Records ``raw_logit``, ``raw_prob``, ``cal_prob``, and ``final_prob`` for
       ``(season, round)`` before appending it to the past OOF buffer.

    Returns:
        DataFrame of out-of-sample predictions across all evaluated rounds.
    """
    df = dataset.loc[dataset[target_col].notna()].sort_values(
        ["season", "round", "driver"]
    ).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame()

    # Keep only valid single-winner rounds
    round_winner_counts = df.groupby(["season", "round"])[target_col].sum()
    valid_rounds = set(round_winner_counts.loc[round_winner_counts == 1].index)
    df = df.loc[
        [(int(s), int(r)) in valid_rounds for s, r in zip(df["season"], df["round"])]
    ].reset_index(drop=True)

    ordered_rounds = sorted(valid_rounds)
    eval_set = set(int(s) for s in eval_seasons)

    # Pre-seed strictly past OOF buffer from pre-eval rounds (e.g. tail of 2018-2020)
    # so early 2022 calibration already has strictly past OOF logits!
    first_eval_idx = next(
        (i for i, (s, _) in enumerate(ordered_rounds) if s in eval_set), len(ordered_rounds)
    )
    warmup_start = max(min_train_rounds, first_eval_idx - oof_warmup_rounds)

    oof_frames: list[pd.DataFrame] = []
    eval_outputs: list[pd.DataFrame] = []

    for idx, (season, rnd) in enumerate(ordered_rounds):
        is_eval = season in eval_set
        is_warmup = (not is_eval) and (idx >= warmup_start) and (idx < first_eval_idx)
        if not is_eval and not is_warmup:
            continue
        if idx < min_train_rounds:
            continue

        past_rounds = set(ordered_rounds[:idx])
        train_mask = np.array(
            [(int(s), int(r)) in past_rounds for s, r in zip(df["season"], df["round"])]
        )
        test_mask = (df["season"] == season) & (df["round"] == rnd)

        train_df = df.loc[train_mask].reset_index(drop=True)
        test_df = df.loc[test_mask].reset_index(drop=True)

        model = model_factory()
        model.fit(train_df, target_col)
        raw_logits = np.asarray(model.predict_logits(test_df), dtype=np.float64)
        test_gids = make_group_ids(test_df)
        raw_probs = group_softmax(raw_logits, test_gids, temperature=1.0)

        # Fit calibration ONLY on strictly past OOF predictions!
        cal_probs = raw_probs.copy()
        fitted_temp = 1.0
        fitted_alpha = 0.0
        fitted_sc_eps = 0.0

        if oof_frames and (apply_temperature_scaling or apply_dnf_adjustment):
            past_oof = pd.concat(oof_frames, ignore_index=True)
            past_y = past_oof[target_col].astype(np.int64).to_numpy()
            past_gids = make_group_ids(past_oof)
            past_logits = past_oof["raw_logit"].to_numpy(dtype=np.float64)

            if apply_temperature_scaling:
                scaler = TemperatureScaler().fit(past_logits, past_y, past_gids)
                fitted_temp = scaler.temperature_
                cal_probs = scaler.transform_proba(raw_logits, test_gids)
                past_cal_probs = scaler.transform_proba(past_logits, past_gids)
            else:
                past_cal_probs = group_softmax(past_logits, past_gids, temperature=1.0)

            final_probs = cal_probs.copy()
            if apply_dnf_adjustment:
                adj = DNFProbabilityAdjuster().fit(past_oof, past_cal_probs, past_y)
                fitted_alpha = adj.params_.dnf_alpha
                fitted_sc_eps = adj.params_.sc_chaos_eps
                final_probs = adj.transform(test_df, cal_probs)
        else:
            final_probs = cal_probs.copy()

        # Store round result (preserving columns needed for DNF adjuster & audit)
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
                target_col,
            )
            if c in test_df.columns
        ]
        out_part = test_df[keep_cols].copy()
        out_part["raw_logit"] = raw_logits
        out_part["raw_prob"] = raw_probs
        out_part["cal_prob"] = cal_probs
        out_part["final_prob"] = final_probs
        out_part["fitted_temperature"] = fitted_temp
        out_part["fitted_dnf_alpha"] = fitted_alpha
        out_part["fitted_sc_eps"] = fitted_sc_eps

        # Append to past OOF buffer AFTER predicting this round
        oof_frames.append(out_part)
        if is_eval:
            eval_outputs.append(out_part)

    if not eval_outputs:
        return pd.DataFrame()
    return pd.concat(eval_outputs, ignore_index=True)


def summarize_regime_stress_tests(
    pred_df: pd.DataFrame,
    prob_col: str,
    target_col: str,
) -> pd.DataFrame:
    """Break down backtest performance across regime eras & early vs converged rounds."""
    if pred_df.empty:
        return pd.DataFrame()

    slices: list[tuple[str, pd.DataFrame]] = [
        ("Overall (All Eval)", pred_df),
        ("Stress Test 2022 (All)", pred_df.loc[pred_df["season"] == 2022]),
        ("Stress Test 2022 (R1–5 Early)", pred_df.loc[(pred_df["season"] == 2022) & (pred_df["round"] <= 5)]),
        ("Stress Test 2022 (R6+ Converged)", pred_df.loc[(pred_df["season"] == 2022) & (pred_df["round"] >= 6)]),
        ("Steady Era (2023–2025)", pred_df.loc[pred_df["season"].isin([2023, 2024, 2025])]),
        ("Stress Test 2026 (All)", pred_df.loc[pred_df["season"] == 2026]),
        ("Stress Test 2026 (R1–5 Early)", pred_df.loc[(pred_df["season"] == 2026) & (pred_df["round"] <= 5)]),
        ("Stress Test 2026 (R6+ Converged)", pred_df.loc[(pred_df["season"] == 2026) & (pred_df["round"] >= 6)]),
    ]

    rows = []
    for label, sub in slices:
        if sub.empty:
            continue
        metrics, _ = evaluate_predictions(sub, prob_col, target_col)
        if metrics.n_sessions == 0:
            continue
        rows.append({"regime_slice": label, **metrics.to_dict()})
    return pd.DataFrame(rows)
