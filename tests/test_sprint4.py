"""Unit & mathematical integrity tests for Sprint 4 (Neural Set-Ranker, Pooled Sprint, Ensemble)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from f1_predictor.models.baselines import group_softmax, make_group_ids
from f1_predictor.models.ensemble import (
    CausalLogOpinionEnsemble,
    EnsembleConfig,
    build_promotion_decision,
    run_causal_ensemble_backtest,
)
from f1_predictor.models.pooled_sprint import (
    PooledTransferConfig,
    build_pooled_sprint_pole_dataset,
    build_pooled_sprint_win_dataset,
    run_pooled_sprint_backtest,
)
from f1_predictor.models.set_ranker import (
    NeuralSetRankerModel,
    SetRankerConfig,
    _NumpyAttentionSetRankerEngine,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_grid_df(n_rounds: int = 24, grid_sizes: tuple[int, ...] = (20, 22)) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    for idx in range(n_rounds):
        season = 2022 + (idx // 8)
        rnd = (idx % 8) + 1
        n_cars = grid_sizes[idx % len(grid_sizes)]
        skill = rng.normal(0.0, 1.0, size=n_cars)
        grid = np.argsort(-skill) + 1
        quali_gap = np.maximum(0.0, -skill * 0.4 + rng.normal(0.3, 0.15, size=n_cars))
        true_logits = 2.0 * skill - 0.15 * grid
        p = np.exp(true_logits - np.max(true_logits))
        p /= p.sum()
        winner = int(rng.choice(n_cars, p=p))
        for i in range(n_cars):
            rows.append({
                "season": season,
                "round": rnd,
                "driver": f"D{i:02d}",
                "team_name": f"T{i // 2}",
                "total_race_mu": float(skill[i]),
                "total_quali_mu": float(skill[i] + rng.normal(0, 0.1)),
                "grid_position": float(grid[i]),
                "q_gap_to_pole_pct": float(quali_gap[i]),
                "best_quali_sim_zscore": float(-quali_gap[i]),
                "overtaking_difficulty_score": 0.5,
                "circuit_type": "permanent",
                "target_main_win": 1 if i == winner else 0,
            })
    return pd.DataFrame(rows)


def test_numpy_attention_analytical_gradients_match_finite_differences() -> None:
    """Verify exact analytical backprop through Self-Attention, LayerNorm, & GELU."""
    rng = np.random.default_rng(7)
    cfg = SetRankerConfig(d_model=6, dropout=0.0, weight_decay=0.05, skip_l2=0.1, random_state=7, backend="numpy")
    engine = _NumpyAttentionSetRankerEngine(n_features=5, cfg=cfg)
    groups = [
        (rng.normal(size=(8, 5)), 2, 1.0),
        (rng.normal(size=(10, 5)), 5, 1.5),
    ]
    _, analytical = engine.loss_and_grads(groups, training=False)

    eps = 1e-6
    for pname, arr in engine.params.items():
        # Sample up to 6 entries per parameter tensor for fast thorough finite-diff verification
        flat_indices = np.linspace(0, arr.size - 1, min(6, arr.size), dtype=int)
        for fi in flat_indices:
            orig = float(arr.flat[fi])
            arr.flat[fi] = orig + eps
            l_plus, _ = engine.loss_and_grads(groups, training=False)
            arr.flat[fi] = orig - eps
            l_minus, _ = engine.loss_and_grads(groups, training=False)
            arr.flat[fi] = orig

            num_g = (l_plus - l_minus) / (2.0 * eps)
            ana_g = float(analytical[pname].flat[fi])
            rel_err = abs(num_g - ana_g) / max(1.0, abs(num_g), abs(ana_g))
            assert rel_err < 1e-5, f"Grad mismatch on {pname}[{fi}]: num={num_g}, ana={ana_g}"


def test_set_ranker_is_permutation_equivariant_and_beats_uniform() -> None:
    """Shuffling drivers on a 22-car grid must produce identical per-driver probabilities."""
    df = _make_synthetic_grid_df(n_rounds=28, grid_sizes=(20, 22))
    train = df[df["season"] < 2025].reset_index(drop=True)
    test = df[df["season"] == 2025].reset_index(drop=True)

    cfg = SetRankerConfig(d_model=16, epochs=45, dropout=0.0, backend="numpy", random_state=42)
    model = NeuralSetRankerModel(cfg).fit(train, "target_main_win")

    # 1. Beat uniform random baseline cleanly
    probs = model.predict_proba(test)
    gids = make_group_ids(test)
    for g in pd.unique(gids):
        assert np.isclose(probs[gids == g].sum(), 1.0, atol=1e-9)
    win_probs = probs[test["target_main_win"] == 1]
    model_ll = float(-np.mean(np.log(np.clip(win_probs, 1e-12, 1.0))))
    uniform_ll = float(np.log(20.0))
    assert model_ll < uniform_ll - 0.5

    # 2. Exact Permutation Equivariance on a single 22-car session
    sess = test[test["round"] == test["round"].iloc[0]].reset_index(drop=True)
    p_orig = pd.Series(model.predict_proba(sess), index=sess["driver"])
    perm = sess.sample(frac=1.0, random_state=99).reset_index(drop=True)
    p_perm = pd.Series(model.predict_proba(perm), index=perm["driver"]).reindex(p_orig.index)
    assert np.allclose(p_orig.to_numpy(), p_perm.to_numpy(), atol=1e-11)

    # 3. Cross-driver attention matrix rows sum strictly to 1.0
    attn = model.predict_attention_weights(sess)
    assert attn.shape == (len(sess), len(sess))
    assert np.allclose(attn.sum(axis=1).to_numpy(), 1.0, atol=1e-9)


def test_pooled_sprint_transfer_has_zero_same_weekend_leakage() -> None:
    """Ensure pooled Main+Sprint backtest NEVER sees same-weekend Sunday Main results."""
    seen_train_keys: list[tuple[int, int, int, int]] = []

    class _AuditModel:
        def fit(self, tr_df, target_col, sample_weight_col=None):
            # Track max (season, orig_round) seen; remember _pool_round = orig_round*2 (+1 for sprint)
            self._tr_max = (
                int(tr_df["season"].max()),
                int((tr_df.loc[tr_df["season"] == tr_df["season"].max(), "round"] // 2).max()),
            )
            return self

        def predict_logits(self, te_df):
            cur_s = int(te_df["season"].iloc[0])
            cur_r = int(te_df["round"].iloc[0])
            seen_train_keys.append((self._tr_max[0], self._tr_max[1], cur_s, cur_r))
            return np.zeros(len(te_df), dtype=np.float64)

    base = _make_synthetic_grid_df(n_rounds=24, grid_sizes=(20,))
    cp_r = base.copy()
    cp_s2 = base[base["round"] % 2 == 0].copy()
    cp_s2 = cp_s2.rename(columns={"grid_position": "sprint_grid_position", "q_gap_to_pole_pct": "sq_gap_to_pole_pct", "target_main_win": "target_sprint_win"})
    cp_s2["sq_position"] = cp_s2["sprint_grid_position"]
    cp_s2["reached_sq3"] = (cp_s2["sprint_grid_position"] <= 10).astype(int)
    cp_r["quali_position"] = cp_r["grid_position"]
    cp_r["reached_q3"] = (cp_r["grid_position"] <= 10).astype(int)

    pooled, ev = build_pooled_sprint_win_dataset(cp_r, cp_s2)
    run_pooled_sprint_backtest(
        pooled,
        ev,
        target_col="target_pooled_win",
        orig_target_name="target_sprint_win",
        model_factory=_AuditModel,
        config=PooledTransferConfig(min_eval_season=2024, min_sprint_train_sessions=2),
        apply_temperature_scaling=False,
        apply_dnf_adjustment=False,
    )
    assert len(seen_train_keys) > 0
    for tr_s, tr_r, cur_s, cur_r in seen_train_keys:
        assert (tr_s, tr_r) < (cur_s, cur_r), f"Leakage! Saw ({tr_s},{tr_r}) when predicting ({cur_s},{cur_r})"


def test_causal_ensemble_simplex_and_promotion_guardrail() -> None:
    """Verify simplex weights, normalization, and promotion guardrail behavior."""
    df = _make_synthetic_grid_df(n_rounds=24, grid_sizes=(20,))
    gids = make_group_ids(df)
    p_good = group_softmax(2.0 * df["total_race_mu"].to_numpy(), gids)
    p_weak = group_softmax(0.2 * df["total_race_mu"].to_numpy(), gids)

    oof_a = df[["season", "round", "driver", "target_main_win"]].copy()
    oof_a["final_prob"] = p_good
    oof_b = df[["season", "round", "driver", "target_main_win"]].copy()
    oof_b["final_prob"] = p_weak

    oof_ens, w_hist, final_ens = run_causal_ensemble_backtest(
        {"Good": oof_a, "Weak": oof_b},
        target_col="target_main_win",
        config=EnsembleConfig(min_oof_rounds=6, weight_shrinkage_l2=0.02),
    )
    assert np.isclose(final_ens.weights_.sum(), 1.0, atol=1e-9)
    assert np.all(final_ens.weights_ >= 0.0)
    assert final_ens.weights_dict()["Good"] > final_ens.weights_dict()["Weak"]
    assert not w_hist.empty
    for g in pd.unique(make_group_ids(oof_ens)):
        sub = oof_ens[make_group_ids(oof_ens) == g]
        assert np.isclose(sub["final_prob"].sum(), 1.0, atol=1e-9)

    p1 = build_promotion_decision("T1", {"A": {"log_loss": 1.25}, "Causal-Ensemble": {"log_loss": 1.20}})
    assert p1["decision"] == "PROMOTE_ENSEMBLE" and p1["promoted_model"] == "Causal-Ensemble"
    p2 = build_promotion_decision("T2", {"A": {"log_loss": 1.15}, "Causal-Ensemble": {"log_loss": 1.18}})
    assert p2["decision"] == "KEEP_BEST_SINGLE" and p2["promoted_model"] == "A"


def test_real_sprint4_metrics_and_production_bundle_integrity() -> None:
    """Validate real Sprint 4 metrics JSON & production bundle when generated."""
    metrics_path = PROJECT_ROOT / "reports" / "sprint4_metrics.json"
    bundle_path = PROJECT_ROOT / "models" / "sprint4_production_bundle.pkl"
    if not metrics_path.exists():
        pytest.skip("Sprint 4 experiment runner not yet executed.")

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert len(data["promotion_decisions"]) == 6
    assert len(data["ablation_study"]) >= 10
    assert bundle_path.exists() and bundle_path.stat().st_size > 10_000
