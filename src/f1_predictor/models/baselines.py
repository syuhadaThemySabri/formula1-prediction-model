"""Strong listwise probabilistic baselines: Domain Heuristic & Plackett-Luce Logistic.

All models in ``f1_predictor.models`` operate on **variable-size race/session grids**
(20 cars in 2018–2025; 22 cars in 2026–2027) and output strictly normalized probability
distributions summing to 1.0 within every ``(season, round)`` group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Metadata, identifier, and non-feature columns excluded automatically from ML inputs.
NON_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "season",
        "round",
        "driver",
        "team_name",
        "constructor_lineage",
        "event_name",
        "event_format",
        "circuit_key",
        "checkpoint_stage",
        "overtaking_difficulty",
        "target_main_pole",
        "target_main_win",
        "target_sprint_pole",
        "target_sprint_win",
        "target_pooled_pole",
        "target_pooled_win",
        "sample_weight",
    }
)

CATEGORICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "circuit_type",
    "power_vs_downforce",
    "season_era",
)


def group_softmax(
    logits: np.ndarray,
    group_ids: pd.Series | np.ndarray,
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute vectorized, numerically stable softmax probabilities within each session group.

    Args:
        logits: 1-D array of raw scores (length ``n_rows``).
        group_ids: Session group identifier per row (e.g. integer session index).
        temperature: Positive softmax temperature (``T > 1`` softens, ``T < 1`` sharpens).

    Returns:
        1-D float64 array of probabilities summing to 1.0 within every group.
    """
    scores = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    if len(scores) == 0:
        return np.empty(0, dtype=np.float64)
    scores = np.where(np.isfinite(scores), scores, -20.0)
    codes, uniques = pd.factorize(np.asarray(group_ids), sort=False)
    n_groups = len(uniques)

    max_per_g = np.full(n_groups, -np.inf, dtype=np.float64)
    np.maximum.at(max_per_g, codes, scores)
    exp_s = np.exp(np.clip(scores - max_per_g[codes], -50.0, 50.0))

    sum_per_g = np.zeros(n_groups, dtype=np.float64)
    np.add.at(sum_per_g, codes, exp_s)
    probs = exp_s / np.maximum(sum_per_g[codes], 1e-15)
    return probs


def make_group_ids(df: pd.DataFrame) -> np.ndarray:
    """Build deterministic integer session group IDs from ``(season, round)``."""
    return (
        df["season"].astype(np.int64).to_numpy() * 100
        + df["round"].astype(np.int64).to_numpy()
    )


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered list of valid numeric + known categorical feature columns."""
    cols: list[str] = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS or col.startswith("target_"):
            continue
        if col in CATEGORICAL_FEATURE_COLUMNS:
            cols.append(col)
        elif pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            cols.append(col)
    return cols


class TabularFeaturePreprocessor:
    """Leakage-free feature encoder, imputer, and optional scaler fit strictly on train data."""

    def __init__(self, *, standardize: bool = True, clip_z: float = 5.0) -> None:
        self.standardize = standardize
        self.clip_z = clip_z
        self.raw_columns_: list[str] = []
        self.encoded_columns_: list[str] = []
        self.cat_categories_: dict[str, list[str]] = {}
        self.medians_: np.ndarray = np.array([], dtype=np.float64)
        self.means_: np.ndarray = np.array([], dtype=np.float64)
        self.stds_: np.ndarray = np.array([], dtype=np.float64)

    def _encode_raw(self, df: pd.DataFrame, fit_cats: bool) -> pd.DataFrame:
        parts: dict[str, np.ndarray] = {}
        for col in self.raw_columns_:
            if col in CATEGORICAL_FEATURE_COLUMNS:
                s = df[col].fillna("unknown").astype(str) if col in df.columns else pd.Series(["unknown"] * len(df))
                if fit_cats:
                    cats = sorted(s.unique().tolist())
                    self.cat_categories_[col] = cats
                for cat in self.cat_categories_.get(col, []):
                    parts[f"{col}__{cat}"] = (s == cat).to_numpy(dtype=np.float64)
            else:
                if col in df.columns:
                    vals = pd.to_numeric(df[col].astype("float64") if pd.api.types.is_bool_dtype(df[col]) else df[col], errors="coerce")
                    parts[col] = vals.to_numpy(dtype=np.float64)
                else:
                    parts[col] = np.full(len(df), np.nan, dtype=np.float64)
        return pd.DataFrame(parts, index=df.index)

    def fit(self, df: pd.DataFrame, feature_cols: Sequence[str] | None = None) -> "TabularFeaturePreprocessor":
        self.raw_columns_ = list(feature_cols) if feature_cols is not None else select_feature_columns(df)
        enc = self._encode_raw(df, fit_cats=True)
        # Drop columns that are 100% NaN or zero-variance in training fold
        keep_cols = []
        for col in enc.columns:
            vals = enc[col].to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                continue
            if float(np.nanstd(finite)) <= 1e-12:
                continue
            keep_cols.append(col)
        enc = enc[keep_cols]
        self.encoded_columns_ = keep_cols

        mat = enc.to_numpy(dtype=np.float64)
        self.medians_ = np.nanmedian(mat, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)

        filled = np.where(np.isfinite(mat), mat, self.medians_[None, :])
        self.means_ = np.mean(filled, axis=0)
        stds = np.std(filled, axis=0)
        self.stds_ = np.where(stds > 1e-8, stds, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        enc = self._encode_raw(df, fit_cats=False)
        mat = np.empty((len(df), len(self.encoded_columns_)), dtype=np.float64)
        for j, col in enumerate(self.encoded_columns_):
            if col in enc.columns:
                mat[:, j] = enc[col].to_numpy(dtype=np.float64)
            else:
                mat[:, j] = np.nan
        filled = np.where(np.isfinite(mat), mat, self.medians_[None, :])
        if not self.standardize:
            return filled
        scaled = (filled - self.means_[None, :]) / self.stds_[None, :]
        return np.clip(scaled, -self.clip_z, self.clip_z)


def _listwise_nll_from_logits(
    logits: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    temperature: float = 1.0,
) -> float:
    """Mean per-session negative log-likelihood (multi-class cross-entropy)."""
    probs = group_softmax(logits, group_ids, temperature=temperature)
    winner_mask = y == 1
    if not np.any(winner_mask):
        return float("nan")
    p_win = np.clip(probs[winner_mask], 1e-12, 1.0)
    return float(-np.mean(np.log(p_win)))


class HeuristicListwiseBaseline:
    """Domain-informed heuristic baseline (Grid / Quali Sim / Bayesian Prior + Softmax).

    Uses a single transparent score per checkpoint with softmax temperature tuned
    strictly on the training split:
    - ``CP-R`` / ``CP-S2``: negative starting grid position (front row advantage)
    - ``CP-Q`` / ``CP-S1``: Bayesian pace rating minus qualifying-sim gap
    - ``CP-0``: Bayesian Quali or Race total prior ``mu``
    """

    def __init__(self, target_col: str = "target_main_win") -> None:
        self.target_col = target_col
        self.temperature_: float = 1.0

    def _raw_score(self, df: pd.DataFrame) -> np.ndarray:
        is_pole = "pole" in self.target_col
        prior_col = "total_quali_mu" if is_pole else "total_race_mu"
        prior = (
            pd.to_numeric(df[prior_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if prior_col in df.columns
            else np.zeros(len(df), dtype=np.float64)
        )

        # Post-Qualifying race targets: starting grid is the classic strong F1 heuristic
        if not is_pole and "grid_position" in df.columns and df["grid_position"].notna().any():
            grid = pd.to_numeric(df["grid_position"], errors="coerce")
            grid_filled = grid.fillna(grid.median() if grid.notna().any() else 11.0).to_numpy(dtype=np.float64)
            return -0.35 * grid_filled + 0.50 * prior
        if not is_pole and "sprint_grid_position" in df.columns and df["sprint_grid_position"].notna().any():
            grid = pd.to_numeric(df["sprint_grid_position"], errors="coerce")
            grid_filled = grid.fillna(grid.median() if grid.notna().any() else 11.0).to_numpy(dtype=np.float64)
            return -0.45 * grid_filled + 0.45 * prior

        # Pre-Qualifying checkpoints: blend Bayesian prior with weekend qualifying-sim gap
        if "best_quali_sim_gap_pct" in df.columns and df["best_quali_sim_gap_pct"].notna().any():
            gap = pd.to_numeric(df["best_quali_sim_gap_pct"], errors="coerce")
            gap_filled = gap.fillna(gap.median() if gap.notna().any() else 1.0).to_numpy(dtype=np.float64)
            return 0.70 * prior - 0.50 * gap_filled

        return prior

    def fit(self, train_df: pd.DataFrame, target_col: str | None = None) -> "HeuristicListwiseBaseline":
        if target_col is not None:
            self.target_col = target_col
        y = pd.to_numeric(train_df[self.target_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        gids = make_group_ids(train_df)
        raw = self._raw_score(train_df)

        res = minimize(
            lambda log_t: _listwise_nll_from_logits(raw, y, gids, temperature=float(np.exp(log_t[0]))),
            x0=np.array([0.0]),
            bounds=[(-3.0, 3.0)],
            method="L-BFGS-B",
        )
        self.temperature_ = float(np.exp(res.x[0]))
        return self

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        return self._raw_score(df) / max(self.temperature_, 1e-4)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return group_softmax(self.predict_logits(df), make_group_ids(df), temperature=1.0)


@dataclass
class PlackettLuceConfig:
    """Hyperparameters for the L2-regularized Plackett-Luce conditional logit model."""

    l2_penalty: float = 1.5
    max_iter: int = 250
    clip_z: float = 5.0


class PlackettLuceModel:
    """Plackett-Luce / Conditional Multinomial Logistic listwise linear baseline.

    Directly minimizes L2-regularized per-session multi-class cross-entropy:

        L(w) = - (1 / |G|) * sum_g log softmax(X_g @ w)_{winner_g} + 0.5 * lambda * ||w||^2

    Provides a fast, transparent, well-calibrated linear listwise benchmark that any
    complex model (GBDT or Neural Set-Ranker) must beat on Log-Loss & Brier Score.
    """

    def __init__(self, config: PlackettLuceConfig | None = None) -> None:
        self.config = config or PlackettLuceConfig()
        self.preprocessor = TabularFeaturePreprocessor(
            standardize=True, clip_z=self.config.clip_z
        )
        self.weights_: np.ndarray = np.array([], dtype=np.float64)

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        feature_cols: Sequence[str] | None = None,
    ) -> "PlackettLuceModel":
        valid = train_df.loc[train_df[target_col].notna()].copy()
        y = valid[target_col].astype(np.int64).to_numpy()
        gids = make_group_ids(valid)

        # Keep only sessions that contain exactly 1 winner
        valid_groups = []
        group_slices: list[tuple[np.ndarray, int]] = []
        X = self.preprocessor.fit(valid, feature_cols).transform(valid)
        n_features = X.shape[1]

        for g in pd.unique(gids):
            idx = np.flatnonzero(gids == g)
            winners = np.flatnonzero(y[idx] == 1)
            if len(winners) == 1 and len(idx) >= 2:
                valid_groups.append(g)
                group_slices.append((idx, int(winners[0])))

        n_groups = len(group_slices)
        if n_groups == 0 or n_features == 0:
            self.weights_ = np.zeros(n_features, dtype=np.float64)
            return self

        lam = self.config.l2_penalty

        def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            total_loss = 0.0
            grad = np.zeros_like(w)
            for idx, win_local in group_slices:
                Xg = X[idx]
                s = Xg @ w
                s_shift = s - np.max(s)
                exp_s = np.exp(np.clip(s_shift, -50.0, 50.0))
                p = exp_s / float(np.sum(exp_s))
                total_loss -= float(np.log(max(p[win_local], 1e-15)))
                diff = p
                diff[win_local] -= 1.0
                grad += Xg.T @ diff

            loss = total_loss / n_groups + 0.5 * lam * float(np.dot(w, w))
            grad = grad / n_groups + lam * w
            return loss, grad

        res = minimize(
            _loss_and_grad,
            x0=np.zeros(n_features, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.config.max_iter},
        )
        self.weights_ = res.x.astype(np.float64)
        return self

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        if len(self.weights_) == 0:
            return np.zeros(len(df), dtype=np.float64)
        X = self.preprocessor.transform(df)
        return (X @ self.weights_).astype(np.float64)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return group_softmax(self.predict_logits(df), make_group_ids(df), temperature=1.0)

    def feature_weights(self) -> pd.Series:
        """Return learned linear weights indexed by encoded feature name."""
        return pd.Series(
            self.weights_, index=self.preprocessor.encoded_columns_, name="weight"
        ).sort_values(key=np.abs, ascending=False)
