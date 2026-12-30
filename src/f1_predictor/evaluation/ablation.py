"""Formal Scientific Ablation Study Engine for Sprint 4.

Quantifies the exact causal expanding-window Log-Loss & Regime-Shift Stress Test
impact of each core architectural pillar:

1. **Bayesian State-Space Ratings** (Full vs dropping all ``*_mu/*_sigma`` features)
2. **Two-Tier Regime-Reset Variance Inflation** (Full vs flat reset ``inflation=0.0`` on 2022 & 2026)
3. **Fuel-Corrected Practice Telemetry** (Full vs dropping FP quali-sim / long-run / speed features)
4. **Within-Session Relative Features** (Full vs disabling ``__rel_to_best`` augmentation)
5. **Pooled Main+Sprint Transfer Learning** (Sprint-Only vs Pooled Main+Sprint on ``CP-S1`` & ``CP-S2``)
6. **Multi-Family Causal Ensemble** (Best Single Model vs Causal Log-Opinion Pool)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from f1_predictor.evaluation.backtest import (
    evaluate_predictions,
    run_expanding_window_backtest,
    summarize_regime_stress_tests,
)
from f1_predictor.features.bayesian_ratings import (
    RegimeResetConfig,
    compute_bayesian_ratings,
)
from f1_predictor.features.build_dataset import (
    build_weekend_roster,
    load_silver_bundle,
)
from f1_predictor.features.session_pace import extract_session_pace_features
from f1_predictor.models.listwise_gbdt import ListwiseGBDTConfig, ListwiseLightGBMModel

BAYESIAN_FEATURE_PREFIXES: tuple[str, ...] = (
    "driver_quali_mu",
    "driver_quali_sigma",
    "car_quali_mu",
    "car_quali_sigma",
    "total_quali_mu",
    "total_quali_sigma",
    "driver_race_mu",
    "driver_race_sigma",
    "car_race_mu",
    "car_race_sigma",
    "total_race_mu",
    "total_race_sigma",
    "quali_vs_bayesian_surprise_pct",
)

FP_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "best_quali_sim_gap_pct",
    "best_quali_sim_zscore",
    "best_quali_sim_teammate_delta_pct",
    "long_run_pace_gap_pct",
    "long_run_pace_zscore",
    "tyre_deg_slope_s_per_lap",
    "speed_st_zscore",
    "straight_to_corner_zscore",
    "n_practice_laps_completed",
    "n_clean_laps_completed",
)


def make_flat_reset_feature_frame(
    cp_df: pd.DataFrame,
    raw_dir: Path,
    ext_dir: Path,
) -> pd.DataFrame:
    """Replace Bayesian rating columns in ``cp_df`` with a no-regime-reset ablation.

    Re-runs ``compute_bayesian_ratings`` with zero major/moderate reset inflation
    (treating 2022 & 2026 like an ordinary off-season) so we measure the exact causal
    benefit of Two-Tier Regime Reset variance inflation on 2022 & 2026 R1–R5!
    """
    bundle = load_silver_bundle(raw_dir, ext_dir)
    roster = build_weekend_roster(bundle.session_results)
    pace = extract_session_pace_features(bundle.session_results, bundle.laps, bundle.weather)

    flat_cfg = RegimeResetConfig(
        major_reset_seasons=frozenset(),
        moderate_reset_seasons=frozenset(),
        car_major_reset_decay=0.85,
        car_major_reset_noise_std=0.35,
        car_moderate_reset_decay=0.85,
        car_moderate_reset_noise_std=0.35,
    )
    flat_ratings, _, _ = compute_bayesian_ratings(pace, roster, config=flat_cfg)

    bayesian_cols = [
        c
        for c in flat_ratings.columns
        if c not in ("season", "round", "driver", "team_name", "constructor_lineage")
        and c in cp_df.columns
    ]
    out = cp_df.drop(columns=bayesian_cols).merge(
        flat_ratings[["season", "round", "driver"] + bayesian_cols],
        on=["season", "round", "driver"],
        how="left",
    )
    return out


def run_feature_ablation_suite(
    cp_df: pd.DataFrame,
    *,
    target_col: str,
    task_label: str,
    raw_dir: Path,
    ext_dir: Path,
    eval_seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
    flat_reset_df: pd.DataFrame | None = None,
    ref_oof_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run controlled Listwise-LGBM ablations on a checkpoint (strictly causal).

    Variants:
    1. ``Full System (Reference)``
    2. ``w/o Bayesian State-Space Ratings``
    3. ``w/o Regime-Reset Variance Inflation`` (flat offseason across 2022 & 2026)
    4. ``w/o FP Practice Telemetry``
    5. ``w/o Within-Session Relative Features``
    """
    flat_df = (
        flat_reset_df
        if flat_reset_df is not None
        else make_flat_reset_feature_frame(cp_df, raw_dir, ext_dir)
    )

    drop_bayes = [
        c for c in cp_df.columns if any(c.startswith(p) for p in BAYESIAN_FEATURE_PREFIXES)
    ]
    drop_fp = [c for c in FP_TELEMETRY_COLUMNS if c in cp_df.columns]

    class _NoRelListwiseLGBM(ListwiseLightGBMModel):
        def fit(self, train_df, target_col, feature_cols=None, **kwargs):
            return super().fit(train_df, target_col, feature_cols=feature_cols, augment_relative=False, **kwargs)

    variants = [
        ("Full System (Reference)", cp_df, lambda: ListwiseLightGBMModel(ListwiseGBDTConfig())),
        ("w/o Bayesian State-Space Ratings", cp_df.drop(columns=drop_bayes), lambda: ListwiseLightGBMModel(ListwiseGBDTConfig())),
        ("w/o Regime-Reset Inflation (Flat)", flat_df, lambda: ListwiseLightGBMModel(ListwiseGBDTConfig())),
        ("w/o FP Practice Telemetry", cp_df.drop(columns=drop_fp), lambda: ListwiseLightGBMModel(ListwiseGBDTConfig())),
        ("w/o Within-Session Relative Feats", cp_df, lambda: _NoRelListwiseLGBM(ListwiseGBDTConfig())),
    ]

    rows: list[dict] = []
    ref_ll: float | None = None
    ref_26_early: float | None = None
    ref_22_early: float | None = None

    for vname, vdf, factory in variants:
        if vname == "Full System (Reference)" and ref_oof_df is not None:
            oof_df = ref_oof_df
        else:
            oof_df = run_expanding_window_backtest(
                vdf,
                target_col=target_col,
                model_factory=factory,
                eval_seasons=eval_seasons,
                min_train_rounds=12,
                apply_temperature_scaling=True,
                apply_dnf_adjustment=(target_col == "target_main_win"),
            )
        fin_m, _ = evaluate_predictions(oof_df, "final_prob", target_col)
        stress = summarize_regime_stress_tests(oof_df, "final_prob", target_col)
        s_map = {r["regime_slice"]: r["log_loss"] for r in stress.to_dict(orient="records")}

        ov_ll = float(fin_m.log_loss)
        ll_22_all = float(s_map.get("Stress Test 2022 (All)", float("nan")))
        ll_22_e = float(s_map.get("Stress Test 2022 (R1–5 Early)", float("nan")))
        ll_26_all = float(s_map.get("Stress Test 2026 (All)", float("nan")))
        ll_26_e = float(s_map.get("Stress Test 2026 (R1–5 Early)", float("nan")))

        if ref_ll is None:
            ref_ll = ov_ll
            ref_26_early = ll_26_e
            ref_22_early = ll_22_e

        rows.append({
            "task": task_label,
            "ablation_variant": vname,
            "overall_ll": round(ov_ll, 4),
            "delta_ll_vs_full": round(ov_ll - ref_ll, 4),
            "brier_score": round(float(fin_m.brier_score), 4),
            "top3_acc": round(float(fin_m.top3_acc), 4),
            "stress_2022_all_ll": round(ll_22_all, 4),
            "stress_2022_r1_5_ll": round(ll_22_e, 4),
            "delta_2022_r1_5": round(ll_22_e - ref_22_early, 4),
            "stress_2026_all_ll": round(ll_26_all, 4),
            "stress_2026_r1_5_ll": round(ll_26_e, 4),
            "delta_2026_r1_5": round(ll_26_e - ref_26_early, 4),
        })

    return pd.DataFrame(rows)
