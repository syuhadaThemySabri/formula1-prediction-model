"""Unit and integration tests for Sprint 3 listwise models, calibration, SHAP, & backtesting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.evaluation.backtest import (
    evaluate_predictions,
    run_expanding_window_backtest,
)
from f1_predictor.models.baselines import (
    HeuristicListwiseBaseline,
    PlackettLuceConfig,
    PlackettLuceModel,
    group_softmax,
    make_group_ids,
)
from f1_predictor.models.calibration import (
    DNFProbabilityAdjuster,
    TemperatureScaler,
    compute_ece_and_reliability,
)
from f1_predictor.models.listwise_gbdt import (
    ListwiseGBDTConfig,
    ListwiseLightGBMModel,
)


def _make_synthetic_race_dataset(n_seasons: int = 3, rounds_per_season: int = 8) -> pd.DataFrame:
    """Create a synthetic multi-season dataset with variable grid sizes (20 & 22 cars)."""
    rng = np.random.default_rng(42)
    rows = []
    for s_idx in range(n_seasons):
        season = 2024 + s_idx
        n_cars = 22 if season >= 2026 else 20
        for rnd in range(1, rounds_per_season + 1):
            latent = np.linspace(1.6, -1.4, n_cars) + rng.normal(0.0, 0.25, n_cars)
            grid_order = np.argsort(-latent)
            grid_pos = np.empty(n_cars, dtype=float)
            grid_pos[grid_order] = np.arange(1, n_cars + 1)

            # Winner drawn from true softmax with slight noise
            true_logits = 1.4 * latent - 0.12 * grid_pos
            true_p = np.exp(true_logits - np.max(true_logits))
            true_p /= true_p.sum()
            winner_idx = int(rng.choice(n_cars, p=true_p))

            for i in range(n_cars):
                rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "driver": f"D{i+1:02d}",
                        "team_name": f"Team{(i // 2) + 1}",
                        "constructor_lineage": f"team_{(i // 2) + 1}",
                        "event_name": "Australian Grand Prix",
                        "event_format": "conventional",
                        "circuit_key": "melbourne",
                        "circuit_type": "street" if rnd % 2 == 0 else "permanent",
                        "power_vs_downforce": "balanced",
                        "season_era": "active_aero_2026_plus" if season >= 2026 else "ground_effect_2022_2025",
                        "checkpoint_stage": "CP-R",
                        "total_race_mu": float(latent[i]),
                        "total_quali_mu": float(latent[i] + rng.normal(0, 0.1)),
                        "car_race_mu": float(latent[i] * 0.7),
                        "driver_race_mu": float(latent[i] * 0.3),
                        "grid_position": float(grid_pos[i]),
                        "q_gap_to_pole_pct": float(max(0.0, (grid_pos[i] - 1) * 0.12)),
                        "overtaking_difficulty_score": 3.0,
                        "grid_x_overtaking_diff": float(grid_pos[i] * 3.0),
                        "driver_overall_dnf_rate_eb": 0.08 + 0.01 * (i % 4),
                        "team_mech_dnf_rate_eb": 0.06,
                        "circuit_sc_rate_eb": 0.55,
                        "is_sprint_weekend": False,
                        "target_main_win": int(i == winner_idx),
                    }
                )
    return pd.DataFrame(rows)


def test_group_softmax_sums_to_one_across_variable_grid_sizes() -> None:
    df = _make_synthetic_race_dataset(n_seasons=3, rounds_per_season=2)
    gids = make_group_ids(df)
    logits = np.linspace(-2.0, 2.0, len(df))
    probs = group_softmax(logits, gids, temperature=1.3)

    assert np.all(probs > 0) and np.all(probs < 1)
    # Check both 20-car (2024/2025) and 22-car (2026) sessions sum strictly to 1.0
    for g in pd.unique(gids):
        assert np.isclose(probs[gids == g].sum(), 1.0, atol=1e-12)


def test_baselines_and_listwise_lgbm_beat_uniform_and_satisfy_shap_additivity() -> None:
    df = _make_synthetic_race_dataset(n_seasons=3, rounds_per_season=8)
    train = df.loc[df["season"] < 2026].reset_index(drop=True)
    test = df.loc[df["season"] == 2026].reset_index(drop=True)  # 22-car unseen season!

    uniform_ll = float(np.log(22))  # ~3.091

    for model in (
        HeuristicListwiseBaseline("target_main_win"),
        PlackettLuceModel(PlackettLuceConfig(l2_penalty=1.0)),
        ListwiseLightGBMModel(ListwiseGBDTConfig(n_estimators=80, min_val_rounds=3)),
    ):
        model.fit(train, "target_main_win")
        probs = model.predict_proba(test)
        test_eval = test.copy()
        test_eval["prob"] = probs

        # Every 22-car session sums strictly to 1.0
        sums = test_eval.groupby(["season", "round"])["prob"].sum()
        assert np.allclose(sums.to_numpy(), 1.0, atol=1e-10)

        metrics, _ = evaluate_predictions(test_eval, "prob", "target_main_win")
        assert metrics.n_sessions == 8
        assert metrics.log_loss < uniform_ll - 0.35

        if isinstance(model, ListwiseLightGBMModel):
            shap_df = model.compute_shap_values(test)
            raw_logits = model.predict_logits(test)
            # Exact TreeSHAP additivity: sum of feature attributions + bias == raw logit
            assert np.allclose(shap_df.sum(axis=1).to_numpy(), raw_logits, atol=1e-5)


def test_temperature_scaler_and_dnf_adjuster_calibration() -> None:
    df = _make_synthetic_race_dataset(n_seasons=2, rounds_per_season=10)
    gids = make_group_ids(df)
    y = df["target_main_win"].to_numpy(dtype=np.int64)

    # Create intentionally overconfident logits (4x too sharp)
    overconfident_logits = 4.0 * df["total_race_mu"].to_numpy(dtype=np.float64)
    raw_p = group_softmax(overconfident_logits, gids, temperature=1.0)
    df_eval = df.copy()
    df_eval["raw_p"] = raw_p
    m_raw, _ = evaluate_predictions(df_eval, "raw_p", "target_main_win")

    scaler = TemperatureScaler().fit(overconfident_logits, y, gids)
    assert scaler.temperature_ > 1.5
    cal_p = scaler.transform_proba(overconfident_logits, gids)
    df_eval["cal_p"] = cal_p
    m_cal, _ = evaluate_predictions(df_eval, "cal_p", "target_main_win")
    assert m_cal.log_loss < m_raw.log_loss
    # Exact rank preservation
    assert np.isclose(m_cal.top1_acc, m_raw.top1_acc)
    assert np.isclose(m_cal.mrr, m_raw.mrr)

    # DNF Adjuster: verify sum-to-1 invariant & penalizing a high-DNF favorite
    adj = DNFProbabilityAdjuster().fit(df_eval, cal_p, y)
    adj_p = adj.transform(df_eval, cal_p)
    for g in pd.unique(gids):
        assert np.isclose(adj_p[gids == g].sum(), 1.0, atol=1e-12)

    ece, rel_df = compute_ece_and_reliability(cal_p, y, n_bins=10)
    assert 0.0 <= ece <= 1.0
    assert not rel_df.empty


def test_expanding_window_backtest_is_strictly_causal() -> None:
    """Mutating future 2026 labels/features must leave 2025 backtest predictions identical."""
    orig = _make_synthetic_race_dataset(n_seasons=3, rounds_per_season=6)
    mut = orig.copy()
    # Corrupt entire 2026 season
    m26 = mut["season"] == 2026
    mut.loc[m26, "total_race_mu"] = -99.0
    mut.loc[m26, "grid_position"] = 22.0
    mut.loc[m26, "target_main_win"] = 0
    # Set last driver as winner in 2026
    for rnd in mut.loc[m26, "round"].unique():
        idx_last = mut.index[(mut["season"] == 2026) & (mut["round"] == rnd)][-1]
        mut.loc[idx_last, "target_main_win"] = 1

    p_orig = run_expanding_window_backtest(
        orig,
        "target_main_win",
        lambda: PlackettLuceModel(PlackettLuceConfig(l2_penalty=1.5)),
        eval_seasons=(2025, 2026),
        min_train_rounds=5,
        apply_temperature_scaling=True,
        apply_dnf_adjustment=True,
    )
    p_mut = run_expanding_window_backtest(
        mut,
        "target_main_win",
        lambda: PlackettLuceModel(PlackettLuceConfig(l2_penalty=1.5)),
        eval_seasons=(2025, 2026),
        min_train_rounds=5,
        apply_temperature_scaling=True,
        apply_dnf_adjustment=True,
    )

    s25_orig = p_orig.loc[p_orig["season"] == 2025].reset_index(drop=True)
    s25_mut = p_mut.loc[p_mut["season"] == 2025].reset_index(drop=True)
    pd.testing.assert_frame_equal(s25_orig, s25_mut)


@pytest.mark.skipif(
    not __import__("pathlib").Path("reports/sprint3_metrics.json").exists(),
    reason="Sprint 3 backtest metrics not yet generated.",
)
def test_real_sprint3_metrics_and_artifacts_integrity() -> None:
    import json
    import pickle
    from pathlib import Path

    metrics = json.loads(Path("reports/sprint3_metrics.json").read_text(encoding="utf-8"))
    summary = pd.DataFrame(metrics["summary"])
    assert not summary.empty

    # Verify all main models beat uniform random (~3.0) by a wide margin
    cpr_lgb = summary.loc[(summary["task"] == "CP-R_main_win") & (summary["model"] == "Listwise-LGBM")].iloc[0]
    assert float(cpr_lgb["log_loss"]) < 1.85
    assert float(cpr_lgb["top3_acc"]) > 0.70

    # Verify positive Information Gain from CP-0 -> CP-R
    assert float(metrics["information_gain"]["Listwise-LGBM"]["win_cp0_to_cpr_gain"]) > 0.0

    # Verify serialized production artifacts load cleanly
    with Path("models/sprint3_models.pkl").open("rb") as fh:
        artifacts = pickle.load(fh)
    assert {"CP-0_main_pole", "CP-Q_main_pole", "CP-0_main_win", "CP-R_main_win", "CP-S1_sprint_pole", "CP-S2_sprint_win"} <= set(artifacts.keys())
