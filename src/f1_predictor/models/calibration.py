"""Probabilistic calibration (Temperature Scaling) & DNF/SC post-processing.

All calibrators in this module are designed to be fit **strictly on past out-of-fold
(OOF) predictions** and never on future/test rounds, preventing calibration leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from f1_predictor.models.baselines import group_softmax, make_group_ids


def _session_log_loss(
    probs: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
) -> float:
    """Vectorized mean per-session multi-class log-loss over valid single-winner sessions."""
    codes, uniques = pd.factorize(group_ids, sort=False)
    n_g = len(uniques)
    win_counts = np.zeros(n_g, dtype=np.int64)
    np.add.at(win_counts, codes, (y == 1).astype(np.int64))
    valid_winner = (y == 1) & (win_counts[codes] == 1)
    if not np.any(valid_winner):
        return float("nan")
    p_win = np.clip(probs[valid_winner], 1e-12, 1.0)
    return float(-np.mean(np.log(p_win)))


class TemperatureScaler:
    """Single-parameter softmax temperature calibration fit on out-of-fold session logits.

    Preserves exact rank ordering (Top-1, Top-3, MRR) while reducing Log-Loss, Brier
    Score, and Expected Calibration Error (ECE) by correcting over-/under-confidence.
    """

    def __init__(self, min_temp: float = 0.25, max_temp: float = 5.0) -> None:
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.temperature_: float = 1.0

    def fit(
        self,
        oof_logits: np.ndarray,
        oof_y: np.ndarray,
        oof_group_ids: np.ndarray,
    ) -> "TemperatureScaler":
        logits = np.asarray(oof_logits, dtype=np.float64)
        y = np.asarray(oof_y, dtype=np.int64)
        gids = np.asarray(oof_group_ids)

        if len(pd.unique(gids)) < 5 or np.sum(y == 1) < 5:
            self.temperature_ = 1.0
            return self

        def _obj(log_t: np.ndarray) -> float:
            t = float(np.exp(log_t[0]))
            p = group_softmax(logits, gids, temperature=t)
            return _session_log_loss(p, y, gids)

        res = minimize(
            _obj,
            x0=np.array([0.0]),
            bounds=[(np.log(self.min_temp), np.log(self.max_temp))],
            method="L-BFGS-B",
        )
        self.temperature_ = float(np.exp(res.x[0])) if res.success else 1.0
        return self

    def transform_proba(
        self,
        logits: np.ndarray,
        group_ids: np.ndarray,
    ) -> np.ndarray:
        """Map raw logits to calibrated group-normalized probabilities."""
        return group_softmax(logits, group_ids, temperature=self.temperature_)


@dataclass
class DNFAdjustmentParams:
    """Fitted post-processing parameters for race survival & Safety-Car chaos smoothing."""

    dnf_alpha: float = 0.0
    sc_chaos_eps: float = 0.0


class DNFProbabilityAdjuster:
    """Race/Sprint DNF-survival & Safety-Car aleatoric probability post-processor.

    Models two physical F1 race realities:
    1. **Survival Redistribution:** A fast car with DNF risk ``d_i`` only wins if it
       finishes (``s_i = 1 - alpha * d_i``); when favorites DNF, their probability mass
       redistributes proportionally to surviving rivals:
           p_surv_i ∝ s_i * q_i / (q_i + sum_{j != i} s_j * q_j)
    2. **Safety-Car Aleatoric Floor:** High-SC circuits inject irreducible lottery variance
       modeled as a gentle mixture ``(1 - w_sc) * p_surv + w_sc * (1 / N_g)`` where
       ``w_sc = eps * circuit_sc_rate_eb``.

    Parameters ``(dnf_alpha, sc_chaos_eps)`` are fit strictly on past OOF probabilities
    and fall back to identity ``(0.0, 0.0)`` if they do not strictly reduce OOF Log-Loss.
    """

    def __init__(self, max_alpha: float = 1.5, max_sc_eps: float = 0.18) -> None:
        self.max_alpha = max_alpha
        self.max_sc_eps = max_sc_eps
        self.params_ = DNFAdjustmentParams()

    @staticmethod
    def _extract_risk_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = len(df)
        if "driver_overall_dnf_rate_eb" in df.columns and "team_mech_dnf_rate_eb" in df.columns:
            d_drv = pd.to_numeric(df["driver_overall_dnf_rate_eb"], errors="coerce").fillna(0.10).to_numpy(dtype=np.float64)
            d_team = pd.to_numeric(df["team_mech_dnf_rate_eb"], errors="coerce").fillna(0.07).to_numpy(dtype=np.float64)
            dnf_risk = np.clip(0.5 * d_drv + 0.5 * d_team, 0.0, 0.45)
        elif "driver_overall_dnf_rate_eb" in df.columns:
            dnf_risk = np.clip(
                pd.to_numeric(df["driver_overall_dnf_rate_eb"], errors="coerce").fillna(0.10).to_numpy(dtype=np.float64),
                0.0,
                0.45,
            )
        else:
            dnf_risk = np.full(n, 0.09, dtype=np.float64)

        if "circuit_sc_rate_eb" in df.columns:
            sc_rate = np.clip(
                pd.to_numeric(df["circuit_sc_rate_eb"], errors="coerce").fillna(0.50).to_numpy(dtype=np.float64),
                0.0,
                1.0,
            )
        else:
            sc_rate = np.full(n, 0.50, dtype=np.float64)
        return dnf_risk, sc_rate

    @staticmethod
    def _apply_params(
        base_probs: np.ndarray,
        group_ids: np.ndarray,
        dnf_risk: np.ndarray,
        sc_rate: np.ndarray,
        alpha: float,
        sc_eps: float,
    ) -> np.ndarray:
        if len(base_probs) == 0:
            return np.empty(0, dtype=np.float64)
        codes, uniques = pd.factorize(group_ids, sort=False)
        n_g = len(uniques)

        q = np.clip(base_probs, 1e-12, 1.0)
        q_sum = np.zeros(n_g, dtype=np.float64)
        np.add.at(q_sum, codes, q)
        q = q / np.maximum(q_sum[codes], 1e-15)

        s = np.clip(1.0 - alpha * dnf_risk, 0.15, 1.0)
        sq = s * q
        total_sq = np.zeros(n_g, dtype=np.float64)
        np.add.at(total_sq, codes, sq)

        denom_i = q + np.maximum(total_sq[codes] - sq, 1e-12)
        raw = s * (q / denom_i)
        raw_sum = np.zeros(n_g, dtype=np.float64)
        np.add.at(raw_sum, codes, raw)
        p_surv = raw / np.maximum(raw_sum[codes], 1e-15)

        g_counts = np.zeros(n_g, dtype=np.float64)
        np.add.at(g_counts, codes, 1.0)
        sc_sum = np.zeros(n_g, dtype=np.float64)
        np.add.at(sc_sum, codes, sc_rate)
        w_sc = np.clip(sc_eps * (sc_sum / np.maximum(g_counts, 1.0)), 0.0, 0.25)

        p_final = (1.0 - w_sc[codes]) * p_surv + w_sc[codes] * (1.0 / np.maximum(g_counts[codes], 1.0))
        fin_sum = np.zeros(n_g, dtype=np.float64)
        np.add.at(fin_sum, codes, p_final)
        return p_final / np.maximum(fin_sum[codes], 1e-15)

    def fit(
        self,
        oof_df: pd.DataFrame,
        oof_probs: np.ndarray,
        oof_y: np.ndarray,
    ) -> "DNFProbabilityAdjuster":
        gids = make_group_ids(oof_df)
        y = np.asarray(oof_y, dtype=np.int64)
        base_p = np.asarray(oof_probs, dtype=np.float64)

        if len(pd.unique(gids)) < 10 or np.sum(y == 1) < 10:
            self.params_ = DNFAdjustmentParams(0.0, 0.0)
            return self

        dnf_risk, sc_rate = self._extract_risk_arrays(oof_df)
        baseline_loss = _session_log_loss(base_p, y, gids)

        def _obj(theta: np.ndarray) -> float:
            adj = self._apply_params(
                base_p, gids, dnf_risk, sc_rate, float(theta[0]), float(theta[1])
            )
            return _session_log_loss(adj, y, gids)

        res = minimize(
            _obj,
            x0=np.array([0.35, 0.02]),
            bounds=[(0.0, self.max_alpha), (0.0, self.max_sc_eps)],
            method="L-BFGS-B",
        )
        if res.success and float(res.fun) < baseline_loss - 1e-5:
            self.params_ = DNFAdjustmentParams(
                dnf_alpha=float(res.x[0]), sc_chaos_eps=float(res.x[1])
            )
        else:
            self.params_ = DNFAdjustmentParams(0.0, 0.0)
        return self

    def transform(self, df: pd.DataFrame, base_probs: np.ndarray) -> np.ndarray:
        """Apply fitted DNF survival & SC chaos adjustment, preserving group sum == 1.0."""
        gids = make_group_ids(df)
        dnf_risk, sc_rate = self._extract_risk_arrays(df)
        return self._apply_params(
            np.asarray(base_probs, dtype=np.float64),
            gids,
            dnf_risk,
            sc_rate,
            self.params_.dnf_alpha,
            self.params_.sc_chaos_eps,
        )


def compute_ece_and_reliability(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and reliability-diagram bin summary."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    if len(p) == 0:
        return float("nan"), pd.DataFrame()

    # Use quantile-aware / fine low-probability edges since F1 win probs concentrate in [0, 0.6]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges, right=False) - 1, 0, n_bins - 1)

    rows = []
    ece = 0.0
    n_total = len(p)
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        ece += (cnt / n_total) * abs(acc - conf)
        rows.append(
            {
                "bin": b,
                "bin_low": float(edges[b]),
                "bin_high": float(edges[b + 1]),
                "count": cnt,
                "mean_predicted_prob": conf,
                "empirical_win_rate": acc,
                "abs_gap": abs(acc - conf),
            }
        )
    return float(ece), pd.DataFrame(rows)
