"""Listwise LightGBM model with exact custom Softmax Cross-Entropy loss & TreeSHAP.

Unlike naive binary classification (which scores each driver independently without
enforcing competition across the 20–22 cars on the grid), this module trains LightGBM
with a custom **Listwise Multi-Class Cross-Entropy objective** computed per session group:

    p_{g,i}   = exp(s_{g,i}) / sum_{j in g} exp(s_{g,j})
    grad_{g,i} = p_{g,i} - y_{g,i}
    hess_{g,i} = max(p_{g,i} * (1 - p_{g,i}), 1e-6)

Also provides:
- Within-session relative feature augmentation (delta to session best & normalized rank)
  so every tree split directly sees relative grid strength.
- Strict chronological internal validation split for early stopping (zero leakage).
- Exact native TreeSHAP attributions via LightGBM ``pred_contrib=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from f1_predictor.models.baselines import (
    CATEGORICAL_FEATURE_COLUMNS,
    NON_FEATURE_COLUMNS,
    group_softmax,
    make_group_ids,
    select_feature_columns,
)

# High-signal continuous columns augmented with within-session relative deltas
_RELATIVE_AUGMENT_COLS: tuple[str, ...] = (
    "total_quali_mu",
    "total_race_mu",
    "car_quali_mu",
    "car_race_mu",
    "driver_quali_mu",
    "driver_race_mu",
    "best_quali_sim_gap_pct",
    "long_run_pace_gap_pct",
    "q_gap_to_pole_pct",
    "sq_gap_to_pole_pct",
    "grid_position",
    "sprint_grid_position",
)


@dataclass
class ListwiseGBDTConfig:
    """Regularized LightGBM hyperparameters tailored to F1's ~150-race scale."""

    learning_rate: float = 0.035
    num_leaves: int = 7
    max_depth: int = 3
    min_child_samples: int = 30
    subsample: float = 0.80
    subsample_freq: int = 1
    colsample_bytree: float = 0.75
    reg_alpha: float = 1.2
    reg_lambda: float = 6.0
    n_estimators: int = 260
    early_stopping_rounds: int = 35
    val_fraction: float = 0.15
    min_val_rounds: int = 6
    random_state: int = 42


def _augment_within_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-free within-session relative deltas (car vs best in session)."""
    out = df.copy()
    grp = out.groupby(["season", "round"])

    for col in _RELATIVE_AUGMENT_COLS:
        if col not in out.columns:
            continue
        vals = pd.to_numeric(out[col], errors="coerce")
        if not vals.notna().any():
            continue
        # Higher-is-better signals -> gap below session best (<= 0; 0 for best)
        if col.endswith("_mu"):
            best = grp[col].transform("max")
            out[f"{col}__rel_to_best"] = (vals - best).astype("float64")
        else:
            # Lower-is-better signals (gap_pct, grid_position) -> excess over best (>= 0)
            best = grp[col].transform("min")
            out[f"{col}__rel_to_best"] = (vals - best).astype("float64")
    return out


def _make_listwise_objective(
    df: pd.DataFrame,
    target_col: str,
    sample_weight_col: str | None = None,
):
    """Build vectorized LightGBM custom objective (grad, hess) for session Softmax NLL."""
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    sw = (
        pd.to_numeric(df[sample_weight_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        if sample_weight_col and sample_weight_col in df.columns
        else np.ones(len(df), dtype=np.float64)
    )
    gids = make_group_ids(df)
    codes, uniques = pd.factorize(gids, sort=False)
    n_g = len(uniques)
    win_cnt = np.zeros(n_g, dtype=np.float64)
    np.add.at(win_cnt, codes, (y == 1.0).astype(np.float64))
    valid_row = (win_cnt[codes] == 1.0)

    def _objective(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        max_g = np.full(n_g, -np.inf, dtype=np.float64)
        np.maximum.at(max_g, codes, preds)
        exp_s = np.exp(np.clip(preds - max_g[codes], -50.0, 50.0))
        sum_g = np.zeros(n_g, dtype=np.float64)
        np.add.at(sum_g, codes, exp_s)
        p = exp_s / np.maximum(sum_g[codes], 1e-15)

        grad = np.where(valid_row, sw * (p - y), 0.0)
        hess = np.where(valid_row, np.maximum(sw * p * (1.0 - p), 1e-6), 1e-6)
        return grad, hess

    return _objective


def _make_listwise_eval(df: pd.DataFrame, target_col: str):
    """Build vectorized LightGBM custom eval metric for session Softmax Log-Loss."""
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    gids = make_group_ids(df)
    codes, uniques = pd.factorize(gids, sort=False)
    n_g = len(uniques)
    win_cnt = np.zeros(n_g, dtype=np.int64)
    np.add.at(win_cnt, codes, (y == 1).astype(np.int64))
    valid_winner = (y == 1) & (win_cnt[codes] == 1)
    has_valid = bool(np.any(valid_winner))

    def _feval(preds: np.ndarray, eval_data: lgb.Dataset) -> tuple[str, float, bool]:
        if not has_valid:
            return "listwise_logloss", 0.0, False
        max_g = np.full(n_g, -np.inf, dtype=np.float64)
        np.maximum.at(max_g, codes, preds)
        exp_s = np.exp(np.clip(preds - max_g[codes], -50.0, 50.0))
        sum_g = np.zeros(n_g, dtype=np.float64)
        np.add.at(sum_g, codes, exp_s)
        p = exp_s / np.maximum(sum_g[codes], 1e-15)
        loss = float(-np.mean(np.log(np.clip(p[valid_winner], 1e-15, 1.0))))
        return "listwise_logloss", loss, False

    return _feval


def _extract_valid_group_slices(
    df: pd.DataFrame,
    target_col: str,
) -> list[tuple[np.ndarray, int]]:
    """Return ``(row_indices, winner_local_offset)`` for every valid session."""
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    gids = make_group_ids(df)
    slices: list[tuple[np.ndarray, int]] = []
    for g in pd.unique(gids):
        idx = np.flatnonzero(gids == g)
        winners = np.flatnonzero(y[idx] == 1)
        if len(winners) == 1 and len(idx) >= 2:
            slices.append((idx, int(winners[0])))
    return slices


class ListwiseLightGBMModel:
    """Listwise Softmax LightGBM model with native exact TreeSHAP explanations."""

    def __init__(self, config: ListwiseGBDTConfig | None = None) -> None:
        self.config = config or ListwiseGBDTConfig()
        self.booster_: lgb.Booster | None = None
        self.feature_names_: list[str] = []
        self.cat_categories_: dict[str, list[str]] = {}
        self.best_iteration_: int = 0

    def _prepare_matrix(self, df: pd.DataFrame, *, fit: bool) -> pd.DataFrame:
        use_aug = getattr(self, "augment_relative_", True)
        aug = _augment_within_session_features(df) if use_aug else df.copy()
        if fit:
            raw_cols = select_feature_columns(aug)
            # Keep all numeric/bool + categorical columns with at least 1 non-null value
            selected = []
            for col in raw_cols:
                if col in CATEGORICAL_FEATURE_COLUMNS:
                    cats = sorted(aug[col].fillna("unknown").astype(str).unique().tolist())
                    self.cat_categories_[col] = cats
                    selected.append(col)
                else:
                    s = pd.to_numeric(
                        aug[col].astype("float64") if pd.api.types.is_bool_dtype(aug[col]) else aug[col],
                        errors="coerce",
                    )
                    if s.notna().any():
                        selected.append(col)
            self.feature_names_ = selected

        cols_data: dict[str, pd.Series] = {}
        for col in self.feature_names_:
            if col in CATEGORICAL_FEATURE_COLUMNS:
                cats = self.cat_categories_.get(col, ["unknown"])
                s = (
                    aug[col].fillna("unknown").astype(str)
                    if col in aug.columns
                    else pd.Series(["unknown"] * len(aug), index=aug.index)
                )
                s_clean = s.where(s.isin(cats), other=np.nan)
                cols_data[col] = pd.Categorical(s_clean, categories=cats)
            else:
                if col in aug.columns:
                    raw_s = aug[col]
                    s = pd.to_numeric(
                        raw_s.astype("float64") if pd.api.types.is_bool_dtype(raw_s) else raw_s,
                        errors="coerce",
                    )
                    cols_data[col] = s.astype("float64")
                else:
                    cols_data[col] = pd.Series(np.nan, index=aug.index, dtype="float64")
        return pd.DataFrame(cols_data, index=df.index)

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        feature_cols: Sequence[str] | None = None,
        *,
        sample_weight_col: str | None = None,
        augment_relative: bool = True,
    ) -> "ListwiseLightGBMModel":
        """Train Listwise Softmax LightGBM with chronological internal early stopping."""
        self.augment_relative_ = bool(augment_relative)
        valid = train_df.loc[train_df[target_col].notna()].sort_values(
            ["season", "round", "driver"]
        ).reset_index(drop=True)

        if feature_cols is not None:
            # Restrict to allowed subset + metadata needed for grouping
            meta = [
                c
                for c in ("season", "round", "driver", target_col, sample_weight_col)
                if c and c in valid.columns
            ]
            keep = list(dict.fromkeys(meta + [c for c in feature_cols if c in valid.columns]))
            valid = valid[keep].copy()

        rounds_ordered = valid[["season", "round"]].drop_duplicates().reset_index(drop=True)
        n_rounds = len(rounds_ordered)
        if n_rounds < 3:
            self.booster_ = None
            return self

        X_all = self._prepare_matrix(valid, fit=True)
        y_all = valid[target_col].astype(np.float64).to_numpy()
        cat_cols = [c for c in self.feature_names_ if c in CATEGORICAL_FEATURE_COLUMNS]

        cfg = self.config
        n_val_rounds = int(round(n_rounds * cfg.val_fraction))
        use_early_stopping = (
            n_val_rounds >= cfg.min_val_rounds and (n_rounds - n_val_rounds) >= 12
        )

        params = {
            "boosting_type": "gbdt",
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "max_depth": cfg.max_depth,
            "min_child_samples": min(cfg.min_child_samples, max(8, len(valid) // 10)),
            "subsample": cfg.subsample,
            "subsample_freq": cfg.subsample_freq,
            "colsample_bytree": cfg.colsample_bytree,
            "reg_alpha": cfg.reg_alpha,
            "reg_lambda": cfg.reg_lambda,
            "verbose": -1,
            "seed": cfg.random_state,
            "force_col_wise": True,
            "objective": None,
        }

        if use_early_stopping:
            # Strictly chronological split: last val_fraction rounds as internal validation
            val_keys = set(
                rounds_ordered.iloc[-n_val_rounds:].itertuples(index=False, name=None)
            )
            is_val = np.array(
                [(int(s), int(r)) in val_keys for s, r in zip(valid["season"], valid["round"])]
            )
            tr_df = valid.loc[~is_val].reset_index(drop=True)
            va_df = valid.loc[is_val].reset_index(drop=True)
            X_tr, y_tr = X_all.loc[~is_val].reset_index(drop=True), y_all[~is_val]
            X_va, y_va = X_all.loc[is_val].reset_index(drop=True), y_all[is_val]

            dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols, free_raw_data=False)
            dval = lgb.Dataset(X_va, label=y_va, reference=dtrain, categorical_feature=cat_cols, free_raw_data=False)

            params_es = dict(params)
            params_es["objective"] = _make_listwise_objective(tr_df, target_col, sample_weight_col)
            booster_es = lgb.train(
                params_es,
                dtrain,
                num_boost_round=cfg.n_estimators,
                valid_sets=[dval],
                feval=_make_listwise_eval(va_df, target_col),
                callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
            )
            best_iter = max(int(booster_es.best_iteration or cfg.n_estimators // 3), 25)
        else:
            # Small-sample regime (e.g. Sprint checkpoints): conservative fixed iteration budget
            best_iter = min(max(n_rounds * 3, 30), 90)

        # Final refit on 100% of strictly past training rounds using tuned best_iter!
        d_full = lgb.Dataset(X_all, label=y_all, categorical_feature=cat_cols, free_raw_data=False)
        params_full = dict(params)
        params_full["objective"] = _make_listwise_objective(valid, target_col, sample_weight_col)
        self.booster_ = lgb.train(
            params_full,
            d_full,
            num_boost_round=best_iter,
        )
        self.best_iteration_ = best_iter
        return self

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        if self.booster_ is None or df.empty:
            return np.zeros(len(df), dtype=np.float64)
        X = self._prepare_matrix(df, fit=False)
        return np.asarray(self.booster_.predict(X, raw_score=True), dtype=np.float64)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return group_softmax(self.predict_logits(df), make_group_ids(df), temperature=1.0)

    def compute_shap_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute exact native TreeSHAP attributions (logit space) for every row.

        Returns a DataFrame with one column per feature plus ``shap_bias`` whose row-wise
        sum equals ``predict_logits(df)`` to floating-point precision.
        """
        if self.booster_ is None or df.empty:
            return pd.DataFrame()
        X = self._prepare_matrix(df, fit=False)
        contrib = np.asarray(self.booster_.predict(X, pred_contrib=True), dtype=np.float64)
        cols = list(self.feature_names_) + ["shap_bias"]
        return pd.DataFrame(contrib, columns=cols, index=df.index)

    def global_shap_importance(self, df: pd.DataFrame) -> pd.Series:
        """Return mean absolute TreeSHAP value per feature sorted descending."""
        shap_df = self.compute_shap_values(df)
        if shap_df.empty:
            return pd.Series(dtype="float64")
        return (
            shap_df.drop(columns=["shap_bias"], errors="ignore")
            .abs()
            .mean(axis=0)
            .sort_values(ascending=False)
        )
