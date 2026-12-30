"""Strictly Causal Out-of-Fold Log-Opinion Pool Ensemble & Production Guardrail.

Combines calibrated probability distributions from diverse listwise model families:
- ``Heuristic`` (zero-variance domain anchor)
- ``Plackett-Luce`` (smooth parametric linear listwise model)
- ``Listwise-LGBM`` (non-linear tree interactions)
- ``Neural Set-Ranker`` (permutation-equivariant cross-driver self-attention)

Formulation (Simplex-Constrained Log-Linear Opinion Pool with Temperature Scaling):

    z_ens(g, i) = (1 / T) * sum_m w_m * log(clip(p_m(g, i), 1e-6, 1.0))
    p_ens(g)    = softmax(z_ens(g))
    subject to: w_m >= 0, sum_m w_m = 1, T in [0.5, 2.5]

With mild L2 regularization toward uniform weights (shrinkage) so rolling causal
weights remain stable on early rounds without overfitting.

Also implements the **Production Promotion Guardrail** from ``PROJECT_PLAN.md §5.2``:
only promotes the ensemble over the best single model for a checkpoint if it reduces
out-of-fold Log-Loss on the expanding-window backtest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from f1_predictor.models.baselines import group_softmax, make_group_ids


@dataclass(frozen=True)
class EnsembleConfig:
    """Hyperparameters for causal OOF Log-Opinion Pool optimization."""

    weight_shrinkage_l2: float = 0.08
    temp_shrinkage_l2: float = 0.03
    min_oof_rounds: int = 12
    fit_temperature: bool = True
    prob_floor: float = 1e-6


def _log_opinion_pool_probs(
    prob_matrix: np.ndarray,
    weights: np.ndarray,
    gids: np.ndarray,
    temperature: float = 1.0,
    prob_floor: float = 1e-6,
) -> np.ndarray:
    """Compute group-normalized Log-Opinion Pool probabilities from ``(N, M)`` matrix."""
    log_p = np.log(np.clip(prob_matrix, prob_floor, 1.0))
    blended_logits = log_p @ weights
    return group_softmax(blended_logits, gids, temperature=temperature)


def _session_nll(probs: np.ndarray, y: np.ndarray, gids: np.ndarray) -> float:
    codes, uniques = pd.factorize(gids, sort=False)
    n_g = len(uniques)
    win_cnt = np.zeros(n_g, dtype=np.int64)
    np.add.at(win_cnt, codes, (y == 1).astype(np.int64))
    mask = (y == 1) & (win_cnt[codes] == 1)
    if not np.any(mask):
        return 0.0
    return float(-np.mean(np.log(np.clip(probs[mask], 1e-15, 1.0))))


class CausalLogOpinionEnsemble:
    """Simplex-constrained Log-Opinion Pool blender fit strictly on past OOF data."""

    def __init__(
        self,
        model_names: Sequence[str],
        config: EnsembleConfig | None = None,
    ) -> None:
        self.model_names = list(model_names)
        self.config = config or EnsembleConfig()
        n = len(self.model_names)
        self.weights_: np.ndarray = np.full(n, 1.0 / max(n, 1), dtype=np.float64)
        self.temperature_: float = 1.0

    def fit(
        self,
        prob_matrix: np.ndarray,
        y_true: np.ndarray,
        group_ids: np.ndarray,
    ) -> "CausalLogOpinionEnsemble":
        """Optimize simplex weights ``w`` (and optional temperature ``T``) on OOF data."""
        M = prob_matrix.shape[1]
        if M == 0:
            return self
        if M == 1:
            self.weights_ = np.array([1.0], dtype=np.float64)
            self.temperature_ = 1.0
            return self

        y = np.asarray(y_true, dtype=np.int64)
        gids = np.asarray(group_ids)
        n_groups = len(pd.unique(gids))
        if n_groups < self.config.min_oof_rounds:
            self.weights_ = np.full(M, 1.0 / M, dtype=np.float64)
            self.temperature_ = 1.0
            return self

        cfg = self.config
        log_p = np.log(np.clip(prob_matrix, cfg.prob_floor, 1.0))
        uniform_w = np.full(M, 1.0 / M, dtype=np.float64)

        # Optimize unconstrained softmax weight logits alpha (sum(softmax(alpha)) == 1) + log_T
        def _unpack(theta: np.ndarray) -> tuple[np.ndarray, float]:
            a = theta[:M]
            a_s = a - np.max(a)
            w = np.exp(np.clip(a_s, -30.0, 30.0))
            w = w / float(np.sum(w))
            temp = float(np.exp(np.clip(theta[M], -0.7, 0.9))) if cfg.fit_temperature else 1.0
            return w, temp

        def _obj(theta: np.ndarray) -> float:
            w, temp = _unpack(theta)
            logits = log_p @ w
            probs = group_softmax(logits, gids, temperature=temp)
            nll = _session_nll(probs, y, gids)
            reg_w = cfg.weight_shrinkage_l2 * float(np.sum((w - uniform_w) ** 2))
            reg_t = cfg.temp_shrinkage_l2 * (np.log(temp) ** 2) if cfg.fit_temperature else 0.0
            return nll + reg_w + reg_t

        x0 = np.zeros(M + (1 if cfg.fit_temperature else 0), dtype=np.float64)
        res = minimize(_obj, x0=x0, method="L-BFGS-B", options={"maxiter": 150})
        w_opt, t_opt = _unpack(res.x)
        self.weights_ = w_opt
        self.temperature_ = t_opt
        return self

    def predict_proba(
        self, prob_matrix: np.ndarray, group_ids: np.ndarray
    ) -> np.ndarray:
        return _log_opinion_pool_probs(
            prob_matrix,
            self.weights_,
            group_ids,
            temperature=self.temperature_,
            prob_floor=self.config.prob_floor,
        )

    def weights_dict(self) -> dict[str, float]:
        return {name: float(w) for name, w in zip(self.model_names, self.weights_)}


def align_oof_predictions(
    oof_by_model: dict[str, pd.DataFrame],
    target_col: str,
    prob_col: str = "final_prob",
) -> tuple[pd.DataFrame, list[str]]:
    """Inner-join OOF DataFrames across models on exact ``(season, round, driver)`` keys."""
    model_names = list(oof_by_model.keys())
    if not model_names:
        return pd.DataFrame(), []

    first = model_names[0]
    base_cols = [
        c
        for c in ("season", "round", "driver", "team_name", "is_sprint_weekend", target_col)
        if c in oof_by_model[first].columns
    ]
    merged = oof_by_model[first][base_cols + [prob_col]].rename(
        columns={prob_col: f"prob__{first}"}
    )

    for mname in model_names[1:]:
        rhs = oof_by_model[mname][["season", "round", "driver", prob_col]].rename(
            columns={prob_col: f"prob__{mname}"}
        )
        merged = merged.merge(rhs, on=["season", "round", "driver"], how="inner")

    merged = merged.sort_values(["season", "round", "driver"]).reset_index(drop=True)
    return merged, model_names


def run_causal_ensemble_backtest(
    oof_by_model: dict[str, pd.DataFrame],
    target_col: str,
    *,
    config: EnsembleConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, CausalLogOpinionEnsemble]:
    """Run strictly causal expanding-window ensemble evaluation on aligned OOF tables.

    For each round ``(season, round)``:
    - Fits ``CausalLogOpinionEnsemble`` ONLY on strictly past rounds ``< (season, round)``.
    - Predicts blended probabilities on ``(season, round)``.
    - Also fits a final ensemble on 100% of OOF rounds for Sprint 5 production export.

    Returns:
        ``(oof_ens_df, weight_history_df, final_fitted_ensemble)``
    """
    cfg = config or EnsembleConfig()
    aligned, model_names = align_oof_predictions(oof_by_model, target_col=target_col)
    if aligned.empty:
        raise ValueError(f"Aligned OOF table is empty for target `{target_col}`.")

    prob_cols = [f"prob__{m}" for m in model_names]
    rounds = (
        aligned[["season", "round"]]
        .drop_duplicates()
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )

    out_frames: list[pd.DataFrame] = []
    weight_rows: list[dict] = []

    for season, rnd in rounds.itertuples(index=False, name=None):
        is_past = (aligned["season"] < season) | (
            (aligned["season"] == season) & (aligned["round"] < rnd)
        )
        is_cur = (aligned["season"] == season) & (aligned["round"] == rnd)

        past = aligned.loc[is_past]
        cur = aligned.loc[is_cur].copy()
        if cur.empty:
            continue

        ens = CausalLogOpinionEnsemble(model_names, config=cfg)
        if not past.empty:
            ens.fit(
                past[prob_cols].to_numpy(dtype=np.float64),
                past[target_col].to_numpy(dtype=np.int64),
                make_group_ids(past),
            )

        p_cur = ens.predict_proba(
            cur[prob_cols].to_numpy(dtype=np.float64),
            make_group_ids(cur),
        )
        # Equal-weight uncalibrated baseline for comparison
        p_eq = _log_opinion_pool_probs(
            cur[prob_cols].to_numpy(dtype=np.float64),
            np.full(len(model_names), 1.0 / len(model_names)),
            make_group_ids(cur),
            temperature=1.0,
        )

        cur["raw_prob"] = p_eq
        cur["cal_prob"] = p_cur
        cur["final_prob"] = p_cur
        cur["fitted_temperature"] = ens.temperature_
        out_frames.append(cur)

        w_rec = {"season": int(season), "round": int(rnd), "temperature": round(ens.temperature_, 4)}
        for mname, w in zip(model_names, ens.weights_):
            w_rec[f"w_{mname}"] = round(float(w), 4)
        weight_rows.append(w_rec)

    oof_ens = pd.concat(out_frames, ignore_index=True)

    # Fit final ensemble on all historical OOF rounds for 2027 live deployment
    final_ens = CausalLogOpinionEnsemble(model_names, config=cfg).fit(
        aligned[prob_cols].to_numpy(dtype=np.float64),
        aligned[target_col].to_numpy(dtype=np.int64),
        make_group_ids(aligned),
    )
    return oof_ens, pd.DataFrame(weight_rows), final_ens


def build_promotion_decision(
    task_name: str,
    model_metrics: dict[str, dict[str, float]],
    ensemble_key: str = "Causal-Ensemble",
) -> dict[str, object]:
    """Apply PROJECT_PLAN.md §5.2 guardrail: promote ensemble only if it beats best single model."""
    singles = {k: v for k, v in model_metrics.items() if k != ensemble_key}
    best_single_name = min(singles, key=lambda k: singles[k]["log_loss"])
    best_single_ll = float(singles[best_single_name]["log_loss"])
    ens_ll = float(model_metrics[ensemble_key]["log_loss"])
    delta = best_single_ll - ens_ll  # positive = ensemble improved Log-Loss

    if delta > 0.0:
        promoted = ensemble_key
        decision = "PROMOTE_ENSEMBLE"
    else:
        promoted = best_single_name
        decision = "KEEP_BEST_SINGLE"

    return {
        "task": task_name,
        "best_single_model": best_single_name,
        "best_single_ll": round(best_single_ll, 4),
        "ensemble_ll": round(ens_ll, 4),
        "ensemble_gain_ll": round(delta, 4),
        "promoted_model": promoted,
        "decision": decision,
    }
