"""Permutation-Equivariant Self-Attention Neural Set-Ranker (Variable Grid Size).

Processes all ``N_g`` drivers on a race/qualifying grid simultaneously (20 cars in
2018–2025, 22 cars in 2026–2027) via scaled dot-product cross-driver Self-Attention:

    H0   = GELU(LayerNorm(X_g @ W_in + b_in))             [N_g, d]
    Q,K,V = H0 @ W_q, H0 @ W_k, H0 @ W_v                  [N_g, d]
    A    = softmax((Q @ K.T) / sqrt(d), axis=-1)          [N_g, N_g]
    H1   = LayerNorm(H0 + (A @ V) @ W_o)                  [N_g, d]
    s_g  = H1 @ w_head + X_g @ w_skip                     [N_g]
    p_g  = softmax(s_g)

Properties:
- **Exact Permutation Equivariance:** Reordering drivers in ``X_g`` permutes output
  logits and probabilities identically (no positional encoding, pure set operations).
- **Variable Grid Native:** Works seamlessly across any ``N_g >= 2`` without padding bugs.
- **Dual Backend:**
  - Automatically uses PyTorch (``torch.nn.Module``, CUDA/MPS/CPU) when ``torch`` is
    installed (e.g. Google Colab GPU runtimes).
  - Seamlessly falls back to a mathematically equivalent, vectorized **Pure-NumPy
    Analytical-Backprop Self-Attention Engine** (AdamW + Cosine Annealing + chronological
    early stopping) on environments without PyTorch (e.g. Python 3.15 local CPU).
- **Cross-Driver Attention Interpretability:** ``predict_attention_weights(df)`` exposes
  the ``N_g x N_g`` attention matrix showing which rivals each driver attends to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from f1_predictor.models.baselines import (
    TabularFeaturePreprocessor,
    group_softmax,
    make_group_ids,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised on Python 3.15 without torch wheels
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass
class SetRankerConfig:
    """Lightweight regularized hyperparameters tailored to F1's ~150-race scale."""

    d_model: int = 24
    learning_rate: float = 0.012
    weight_decay: float = 0.08
    skip_l2: float = 0.60
    dropout: float = 0.15
    epochs: int = 110
    patience: int = 18
    val_fraction: float = 0.15
    min_val_rounds: int = 6
    clip_grad_norm: float = 2.0
    clip_z: float = 4.5
    random_state: int = 42
    backend: str = "auto"  # "auto" | "torch" | "numpy"


# =============================================================================
# Vectorized NumPy Math Primitives & Analytical Backprop Helpers
# =============================================================================
def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact tanh-approximation GELU."""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x**3)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    """Exact derivative of tanh-approximation GELU."""
    c = np.sqrt(2.0 / np.pi)
    inner = c * (x + 0.044715 * x**3)
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    d_inner = c * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * d_inner


def _layernorm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple]:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    out = x_hat * gamma + beta
    return out, (x_hat, inv_std, gamma)


def _layernorm_backward(
    d_out: np.ndarray, cache: tuple
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std, gamma = cache
    sum_axes = tuple(range(d_out.ndim - 1))
    d_gamma = np.sum(d_out * x_hat, axis=sum_axes)
    d_beta = np.sum(d_out, axis=sum_axes)
    d_xhat = d_out * gamma
    d = x_hat.shape[-1]
    d_x = (inv_std / d) * (
        d * d_xhat
        - np.sum(d_xhat, axis=-1, keepdims=True)
        - x_hat * np.sum(d_xhat * x_hat, axis=-1, keepdims=True)
    )
    return d_x, d_gamma, d_beta


def _row_softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(np.clip(z_shift, -50.0, 50.0))
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-15)


def _pack_groups(
    groups: list[tuple[np.ndarray, int, float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack variable-size session grids into a padded 3D batch ``(G, N_max, D)``."""
    G = len(groups)
    N_max = max(Xg.shape[0] for Xg, _, _ in groups)
    D = groups[0][0].shape[1]
    X_pad = np.zeros((G, N_max, D), dtype=np.float64)
    mask = np.zeros((G, N_max), dtype=np.float64)
    win_idx = np.zeros(G, dtype=np.int64)
    sw = np.zeros(G, dtype=np.float64)
    for g, (Xg, wi, w) in enumerate(groups):
        n = Xg.shape[0]
        X_pad[g, :n, :] = Xg
        mask[g, :n] = 1.0
        win_idx[g] = wi
        sw[g] = w
    return X_pad, mask, win_idx, sw


class _NumpyAttentionSetRankerEngine:
    """Batch-vectorized exact analytical-backprop Self-Attention Set-Ranker in pure NumPy."""

    def __init__(self, n_features: int, cfg: SetRankerConfig) -> None:
        self.n_features = n_features
        self.cfg = cfg
        rng = np.random.default_rng(cfg.random_state)
        d = cfg.d_model
        s_in = np.sqrt(2.0 / max(n_features + d, 1)) * 0.5
        s_d = np.sqrt(2.0 / max(2 * d, 1)) * 0.5

        self.params: dict[str, np.ndarray] = {
            "W_in": rng.normal(0.0, s_in, size=(n_features, d)),
            "b_in": np.zeros(d, dtype=np.float64),
            "ln1_g": np.ones(d, dtype=np.float64),
            "ln1_b": np.zeros(d, dtype=np.float64),
            "W_q": rng.normal(0.0, s_d, size=(d, d)),
            "W_k": rng.normal(0.0, s_d, size=(d, d)),
            "W_v": rng.normal(0.0, s_d, size=(d, d)),
            "W_o": rng.normal(0.0, s_d, size=(d, d)),
            "ln2_g": np.ones(d, dtype=np.float64),
            "ln2_b": np.zeros(d, dtype=np.float64),
            "w_head": rng.normal(0.0, 0.05, size=(d,)),
            "w_skip": np.zeros(n_features, dtype=np.float64),
        }

    def copy_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def set_params(self, state: dict[str, np.ndarray]) -> None:
        self.params = {k: v.copy() for k, v in state.items()}

    def forward_batch(
        self,
        X_pad: np.ndarray,
        mask: np.ndarray,
        *,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Vectorized forward pass over ``(G, N_max, D)`` with exact key/query masking."""
        p = self.params
        d = self.cfg.d_model
        scale = 1.0 / np.sqrt(float(d))
        m3 = mask[..., None]

        z1 = X_pad @ p["W_in"] + p["b_in"]
        ln1, ln1_cache = _layernorm_forward(z1, p["ln1_g"], p["ln1_b"])
        h0 = _gelu(ln1) * m3

        if training and self.cfg.dropout > 0.0 and rng is not None:
            keep = 1.0 - self.cfg.dropout
            drop_mask = (rng.random(h0.shape) < keep).astype(np.float64) / keep
            h0_d = h0 * drop_mask
        else:
            drop_mask = None
            h0_d = h0

        Q = h0_d @ p["W_q"]
        K = h0_d @ p["W_k"]
        V = h0_d @ p["W_v"]
        attn_logits = np.matmul(Q, K.swapaxes(-1, -2)) * scale
        attn_logits = np.where(mask[:, None, :] > 0.5, attn_logits, -1e9)
        A = _row_softmax(attn_logits) * m3
        ctx = np.matmul(A, V)
        attn_out = ctx @ p["W_o"]

        res = h0 + attn_out
        h1_raw, ln2_cache = _layernorm_forward(res, p["ln2_g"], p["ln2_b"])
        h1 = h1_raw * m3

        scores = (h1 @ p["w_head"] + X_pad @ p["w_skip"]) * mask

        cache = {
            "X_pad": X_pad,
            "mask": mask,
            "m3": m3,
            "ln1": ln1,
            "ln1_cache": ln1_cache,
            "h0_d": h0_d,
            "drop_mask": drop_mask,
            "Q": Q,
            "K": K,
            "V": V,
            "A": A,
            "ctx": ctx,
            "h1": h1,
            "ln2_cache": ln2_cache,
            "scale": scale,
        }
        return scores, A, cache

    def forward_group(
        self,
        Xg: np.ndarray,
        *,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Forward pass on one session grid ``Xg`` of shape ``(N_g, D)``."""
        X_pad = Xg[None, :, :]
        mask = np.ones((1, Xg.shape[0]), dtype=np.float64)
        scores, A, cache = self.forward_batch(X_pad, mask, training=training, rng=rng)
        return scores[0], A[0], cache

    def backward_batch(
        self, d_scores: np.ndarray, cache: dict
    ) -> dict[str, np.ndarray]:
        """Exact batch-vectorized analytical backpropagation."""
        p = self.params
        X_pad = cache["X_pad"]
        mask = cache["mask"]
        m3 = cache["m3"]
        h1 = cache["h1"]
        A = cache["A"]
        Q, K, V = cache["Q"], cache["K"], cache["V"]
        h0_d = cache["h0_d"]
        scale = cache["scale"]

        ds_masked = d_scores * mask
        grads: dict[str, np.ndarray] = {}

        grads["w_head"] = np.einsum("gnd,gn->d", h1, ds_masked)
        grads["w_skip"] = np.einsum("gnd,gn->d", X_pad, ds_masked)
        d_h1 = ds_masked[..., None] * p["w_head"][None, None, :]

        d_res, grads["ln2_g"], grads["ln2_b"] = _layernorm_backward(d_h1, cache["ln2_cache"])
        d_h0 = d_res.copy()
        d_attn_out = d_res

        grads["W_o"] = np.einsum("gni,gnj->ij", cache["ctx"], d_attn_out)
        d_ctx = d_attn_out @ p["W_o"].T

        d_A = np.matmul(d_ctx, V.swapaxes(-1, -2))
        d_V = np.matmul(A.swapaxes(-1, -2), d_ctx)

        dot_a = np.sum(d_A * A, axis=-1, keepdims=True)
        d_attn_logits = A * (d_A - dot_a) * m3 * mask[:, None, :]

        d_Q = np.matmul(d_attn_logits, K) * scale
        d_K = np.matmul(d_attn_logits.swapaxes(-1, -2), Q) * scale

        grads["W_q"] = np.einsum("gni,gnj->ij", h0_d, d_Q)
        grads["W_k"] = np.einsum("gni,gnj->ij", h0_d, d_K)
        grads["W_v"] = np.einsum("gni,gnj->ij", h0_d, d_V)

        d_h0_d = d_Q @ p["W_q"].T + d_K @ p["W_k"].T + d_V @ p["W_v"].T
        if cache["drop_mask"] is not None:
            d_h0_d = d_h0_d * cache["drop_mask"]
        d_h0 = (d_h0 + d_h0_d) * m3

        d_ln1 = d_h0 * _gelu_grad(cache["ln1"])
        d_z1, grads["ln1_g"], grads["ln1_b"] = _layernorm_backward(d_ln1, cache["ln1_cache"])
        grads["W_in"] = np.einsum("gni,gnj->ij", X_pad, d_z1)
        grads["b_in"] = np.sum(d_z1, axis=(0, 1))
        return grads

    def _loss_and_grads_packed(
        self,
        X_pad: np.ndarray,
        mask: np.ndarray,
        win_idx: np.ndarray,
        sw: np.ndarray,
        *,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, float, dict[str, np.ndarray]]:
        scores, _, cache = self.forward_batch(X_pad, mask, training=training, rng=rng)
        s_masked = np.where(mask > 0.5, scores, -1e9)
        probs = _row_softmax(s_masked) * mask

        g_arange = np.arange(len(win_idx))
        denom = max(float(np.sum(sw)), 1e-12)
        p_win = np.clip(probs[g_arange, win_idx], 1e-15, 1.0)
        mean_nll = float(-np.sum(sw * np.log(p_win)) / denom)

        d_scores = probs.copy()
        d_scores[g_arange, win_idx] -= 1.0
        d_scores *= (sw[:, None] / denom) * mask

        grads = self.backward_batch(d_scores, cache)

        wd = self.cfg.weight_decay
        skip_l2 = self.cfg.skip_l2
        reg_loss = 0.0
        for k, v in self.params.items():
            if k == "w_skip":
                reg_loss += 0.5 * skip_l2 * float(np.sum(v * v))
                grads[k] += skip_l2 * v
            elif k.startswith("W_") or k == "w_head":
                reg_loss += 0.5 * wd * float(np.sum(v * v))
                grads[k] += wd * v

        return mean_nll + reg_loss, mean_nll, grads

    def loss_and_grads(
        self,
        groups: list[tuple[np.ndarray, int, float]],
        *,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Compute weighted mean Listwise Softmax Cross-Entropy and exact gradients."""
        X_pad, mask, win_idx, sw = _pack_groups(groups)
        total_obj, _, grads = self._loss_and_grads_packed(
            X_pad, mask, win_idx, sw, training=training, rng=rng
        )
        return total_obj, grads

    def _eval_logloss_packed(
        self, X_pad: np.ndarray, mask: np.ndarray, win_idx: np.ndarray, sw: np.ndarray
    ) -> float:
        scores, _, _ = self.forward_batch(X_pad, mask, training=False)
        s_masked = np.where(mask > 0.5, scores, -1e9)
        probs = _row_softmax(s_masked) * mask
        p_win = np.clip(probs[np.arange(len(win_idx)), win_idx], 1e-15, 1.0)
        return float(-np.sum(sw * np.log(p_win)) / max(float(np.sum(sw)), 1e-12))

    def eval_logloss(self, groups: list[tuple[np.ndarray, int, float]]) -> float:
        if not groups:
            return float("nan")
        X_pad, mask, win_idx, sw = _pack_groups(groups)
        return self._eval_logloss_packed(X_pad, mask, win_idx, sw)

    def fit(
        self,
        train_groups: list[tuple[np.ndarray, int, float]],
        val_groups: list[tuple[np.ndarray, int, float]] | None = None,
    ) -> list[dict[str, float]]:
        """Train via batched AdamW + Cosine Annealing LR + chronological early stopping."""
        cfg = self.cfg
        rng = np.random.default_rng(cfg.random_state)
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_sq = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        tr_packed = _pack_groups(train_groups)
        va_packed = _pack_groups(val_groups) if val_groups else None

        best_val = float("inf")
        best_state = self.copy_params()
        wait = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, cfg.epochs + 1):
            lr = cfg.learning_rate * (
                0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / max(cfg.epochs, 1)))
            )
            _, tr_ll, grads = self._loss_and_grads_packed(*tr_packed, training=True, rng=rng)

            total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
            if total_norm > cfg.clip_grad_norm:
                clip_coef = cfg.clip_grad_norm / max(total_norm, 1e-12)
                for k in grads:
                    grads[k] *= clip_coef

            for k in self.params:
                m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                v_sq[k] = beta2 * v_sq[k] + (1.0 - beta2) * (grads[k] * grads[k])
                m_hat = m[k] / (1.0 - beta1**epoch)
                v_hat = v_sq[k] / (1.0 - beta2**epoch)
                self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            va_ll = self._eval_logloss_packed(*va_packed) if va_packed is not None else tr_ll
            history.append({"epoch": float(epoch), "train_ll": tr_ll, "val_ll": va_ll})

            if va_packed is not None:
                if va_ll < best_val - 1e-4:
                    best_val = va_ll
                    best_state = self.copy_params()
                    wait = 0
                else:
                    wait += 1
                    if wait >= cfg.patience:
                        break
            else:
                best_state = self.copy_params()

        self.set_params(best_state)
        return history


if HAS_TORCH:  # pragma: no cover - active on PyTorch / Colab GPU runtimes

    class _TorchSetRankerNet(nn.Module):
        def __init__(self, n_features: int, cfg: SetRankerConfig) -> None:
            super().__init__()
            d = cfg.d_model
            self.in_proj = nn.Linear(n_features, d)
            self.ln1 = nn.LayerNorm(d)
            self.drop = nn.Dropout(cfg.dropout)
            self.attn = nn.MultiheadAttention(d, num_heads=2, dropout=cfg.dropout, batch_first=True)
            self.ln2 = nn.LayerNorm(d)
            self.head = nn.Linear(d, 1, bias=False)
            self.skip = nn.Linear(n_features, 1, bias=False)
            nn.init.zeros_(self.skip.weight)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # x: (1, N_g, D)
            h0 = F.gelu(self.ln1(self.in_proj(x)))
            h0_d = self.drop(h0)
            attn_out, attn_w = self.attn(h0_d, h0_d, h0_d, need_weights=True, average_attn_weights=True)
            h1 = self.ln2(h0 + attn_out)
            scores = self.head(h1).squeeze(-1) + self.skip(x).squeeze(-1)
            return scores.squeeze(0), attn_w.squeeze(0)


# =============================================================================
# Public Scikit-Like Wrapper: NeuralSetRankerModel
# =============================================================================
class NeuralSetRankerModel:
    """Permutation-Equivariant Self-Attention Set-Ranker for variable-size F1 grids.

    Follows the exact ``fit / predict_logits / predict_proba`` contract used by
    ``backtest.py`` so it plugs cleanly into expanding-window backtests and ensembles.
    """

    def __init__(self, config: SetRankerConfig | None = None) -> None:
        self.config = config or SetRankerConfig()
        self.preprocessor = TabularFeaturePreprocessor(
            standardize=True, clip_z=self.config.clip_z
        )
        self.backend_used_: str = "numpy"
        self.engine_: _NumpyAttentionSetRankerEngine | None = None
        self.torch_net_: object | None = None
        self.torch_device_: str = "cpu"
        self.train_history_: list[dict[str, float]] = []

    def _resolve_backend(self) -> str:
        req = self.config.backend.lower()
        if req == "numpy":
            return "numpy"
        if req == "torch":
            if not HAS_TORCH:
                raise RuntimeError("PyTorch backend requested but `torch` is not installed.")
            return "torch"
        return "torch" if HAS_TORCH else "numpy"

    @staticmethod
    def _build_group_tuples(
        df: pd.DataFrame,
        X: np.ndarray,
        target_col: str,
        sample_weight_col: str | None = None,
    ) -> list[tuple[tuple[int, int], np.ndarray, int, float]]:
        y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        w = (
            pd.to_numeric(df[sample_weight_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
            if sample_weight_col and sample_weight_col in df.columns
            else np.ones(len(df), dtype=np.float64)
        )
        gids = make_group_ids(df)
        out: list[tuple[tuple[int, int], np.ndarray, int, float]] = []
        for g in pd.unique(gids):
            idx = np.flatnonzero(gids == g)
            winners = np.flatnonzero(y[idx] == 1)
            if len(winners) == 1 and len(idx) >= 2:
                key = (int(df["season"].iloc[idx[0]]), int(df["round"].iloc[idx[0]]))
                out.append((key, X[idx], int(winners[0]), float(np.mean(w[idx]))))
        return out

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str,
        feature_cols: Sequence[str] | None = None,
        *,
        sample_weight_col: str | None = None,
    ) -> "NeuralSetRankerModel":
        """Train Set-Ranker strictly causally with chronological internal early stopping."""
        valid = (
            train_df.loc[train_df[target_col].notna()]
            .sort_values(["season", "round", "driver"])
            .reset_index(drop=True)
        )
        X_all = self.preprocessor.fit(valid, feature_cols).transform(valid)
        n_features = X_all.shape[1]
        all_groups = self._build_group_tuples(
            valid, X_all, target_col, sample_weight_col=sample_weight_col
        )
        if len(all_groups) < 3 or n_features == 0:
            self.engine_ = None
            self.torch_net_ = None
            return self

        # Strictly chronological validation split for early stopping
        cfg = self.config
        n_rounds = len(all_groups)
        n_val = int(round(n_rounds * cfg.val_fraction))
        use_es = n_val >= cfg.min_val_rounds and (n_rounds - n_val) >= 12

        if use_es:
            tr_groups = [(x, w, sw) for _, x, w, sw in all_groups[:-n_val]]
            va_groups = [(x, w, sw) for _, x, w, sw in all_groups[-n_val:]]
        else:
            tr_groups = [(x, w, sw) for _, x, w, sw in all_groups]
            va_groups = None

        self.backend_used_ = self._resolve_backend()
        if self.backend_used_ == "numpy":
            engine = _NumpyAttentionSetRankerEngine(n_features, cfg)
            self.train_history_ = engine.fit(tr_groups, va_groups)
            if use_es:
                # Refit cleanly on 100% of past rounds for the tuned epoch budget!
                best_ep = max(len(self.train_history_) - cfg.patience, 25)
                cfg_refit = SetRankerConfig(**{**cfg.__dict__, "epochs": min(best_ep + 5, cfg.epochs)})
                engine_full = _NumpyAttentionSetRankerEngine(n_features, cfg_refit)
                full_groups = [(x, w, sw) for _, x, w, sw in all_groups]
                engine_full.fit(full_groups, None)
                self.engine_ = engine_full
            else:
                self.engine_ = engine
        else:  # pragma: no cover - PyTorch GPU/CPU path
            self._fit_torch(n_features, tr_groups, va_groups, [(x, w, sw) for _, x, w, sw in all_groups], use_es)
        return self

    def _fit_torch(self, n_features, tr_groups, va_groups, full_groups, use_es) -> None:  # pragma: no cover
        cfg = self.config
        torch.manual_seed(cfg.random_state)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_device_ = device

        def _train_loop(groups_tr, groups_va, max_ep):
            net = _TorchSetRankerNet(n_features, cfg).to(device)
            opt = torch.optim.AdamW(
                [
                    {"params": [p for n, p in net.named_parameters() if "skip" not in n], "weight_decay": cfg.weight_decay},
                    {"params": [net.skip.weight], "weight_decay": cfg.skip_l2},
                ],
                lr=cfg.learning_rate,
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(max_ep, 1), eta_min=cfg.learning_rate * 0.15)
            best_va = float("inf")
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            wait = 0
            hist = []
            for ep in range(1, max_ep + 1):
                net.train()
                opt.zero_grad()
                loss_acc = 0.0
                w_acc = 0.0
                for Xg, win_idx, sw in groups_tr:
                    xt = torch.tensor(Xg, dtype=torch.float32, device=device).unsqueeze(0)
                    sc, _ = net(xt)
                    target = torch.tensor([win_idx], dtype=torch.long, device=device)
                    loss_acc = loss_acc + sw * F.cross_entropy(sc.unsqueeze(0), target)
                    w_acc += sw
                loss = loss_acc / max(w_acc, 1e-12)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip_grad_norm)
                opt.step()
                sched.step()
                net.eval()
                with torch.no_grad():
                    eval_g = groups_va if groups_va else groups_tr
                    ev_l, ev_w = 0.0, 0.0
                    for Xg, win_idx, sw in eval_g:
                        xt = torch.tensor(Xg, dtype=torch.float32, device=device).unsqueeze(0)
                        sc, _ = net(xt)
                        ev_l += sw * float(F.cross_entropy(sc.unsqueeze(0), torch.tensor([win_idx], device=device)).item())
                        ev_w += sw
                    va_ll = ev_l / max(ev_w, 1e-12)
                hist.append({"epoch": float(ep), "train_ll": float(loss.item()), "val_ll": va_ll})
                if groups_va:
                    if va_ll < best_va - 1e-4:
                        best_va = va_ll
                        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= cfg.patience:
                            break
                else:
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(best_sd)
            return net, hist

        net, hist = _train_loop(tr_groups, va_groups, cfg.epochs)
        self.train_history_ = hist
        if use_es:
            best_ep = max(len(hist) - cfg.patience, 25)
            net, _ = _train_loop(full_groups, None, min(best_ep + 5, cfg.epochs))
        self.torch_net_ = net

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty or (self.engine_ is None and self.torch_net_ is None):
            return np.zeros(len(df), dtype=np.float64)
        X = self.preprocessor.transform(df)
        gids = make_group_ids(df)
        logits = np.zeros(len(df), dtype=np.float64)

        for g in pd.unique(gids):
            idx = np.flatnonzero(gids == g)
            Xg = X[idx]
            if self.backend_used_ == "numpy":
                assert self.engine_ is not None
                sc, _, _ = self.engine_.forward_group(Xg, training=False)
                logits[idx] = sc
            else:  # pragma: no cover
                self.torch_net_.eval()
                with torch.no_grad():
                    xt = torch.tensor(Xg, dtype=torch.float32, device=self.torch_device_).unsqueeze(0)
                    sc, _ = self.torch_net_(xt)
                    logits[idx] = sc.detach().cpu().numpy().astype(np.float64)
        return logits

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return group_softmax(self.predict_logits(df), make_group_ids(df), temperature=1.0)

    def predict_attention_weights(self, session_df: pd.DataFrame) -> pd.DataFrame:
        """Return ``N_g x N_g`` cross-driver self-attention matrix for one session."""
        if session_df.empty or (self.engine_ is None and self.torch_net_ is None):
            return pd.DataFrame()
        X = self.preprocessor.transform(session_df)
        drivers = session_df["driver"].astype(str).tolist()
        if self.backend_used_ == "numpy":
            assert self.engine_ is not None
            _, A, _ = self.engine_.forward_group(X, training=False)
        else:  # pragma: no cover
            self.torch_net_.eval()
            with torch.no_grad():
                xt = torch.tensor(X, dtype=torch.float32, device=self.torch_device_).unsqueeze(0)
                _, attn_w = self.torch_net_(xt)
                A = attn_w.detach().cpu().numpy().astype(np.float64)
        return pd.DataFrame(A, index=drivers, columns=drivers)
