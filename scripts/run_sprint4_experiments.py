"""Sprint 4 Full Benchmark Runner: Neural Set-Ranker, Pooled Sprint Transfer,
Causal OOF Ensemble Stacking, Formal Ablation Study, & 2027 Production Bundle Export.

Run via:
    .\\.venv\\Scripts\\python.exe scripts/run_sprint4_experiments.py
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from f1_predictor.evaluation.ablation import (
    make_flat_reset_feature_frame,
    run_feature_ablation_suite,
)
from f1_predictor.evaluation.backtest import (
    evaluate_predictions,
    run_expanding_window_backtest,
    summarize_regime_stress_tests,
)
from f1_predictor.models.baselines import (
    HeuristicListwiseBaseline,
    PlackettLuceConfig,
    PlackettLuceModel,
    make_group_ids,
)
from f1_predictor.models.calibration import DNFProbabilityAdjuster, TemperatureScaler
from f1_predictor.models.ensemble import (
    EnsembleConfig,
    build_promotion_decision,
    run_causal_ensemble_backtest,
)
from f1_predictor.models.listwise_gbdt import ListwiseGBDTConfig, ListwiseLightGBMModel
from f1_predictor.models.pooled_sprint import (
    PooledTransferConfig,
    build_pooled_sprint_pole_dataset,
    build_pooled_sprint_win_dataset,
    run_pooled_sprint_backtest,
)
from f1_predictor.models.set_ranker import (
    HAS_TORCH,
    NeuralSetRankerModel,
    SetRankerConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EXT_DIR = PROJECT_ROOT / "data" / "external"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def _fit_full_calibrators(
    oof_df: pd.DataFrame,
    target_col: str,
    *,
    apply_dnf: bool,
) -> tuple[TemperatureScaler, DNFProbabilityAdjuster | None]:
    ts = TemperatureScaler().fit(
        oof_df["raw_logit"].to_numpy(dtype=np.float64),
        oof_df[target_col].to_numpy(dtype=np.int64),
        make_group_ids(oof_df),
    )
    dnf_adj = None
    if apply_dnf:
        p_cal = ts.transform_proba(
            oof_df["raw_logit"].to_numpy(dtype=np.float64),
            make_group_ids(oof_df),
        )
        dnf_adj = DNFProbabilityAdjuster().fit(
            oof_df, p_cal, oof_df[target_col].to_numpy(dtype=np.int64)
        )
    return ts, dnf_adj


def run_sprint4() -> dict:
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("SPRINT 4: Neural Set-Ranker, Pooled Sprint Transfer, Ensemble & Ablations")
    print(f"PyTorch Installed: {HAS_TORCH} (Active Set-Ranker Backend: {'torch' if HAS_TORCH else 'numpy'})")
    print("=" * 78)

    # Load Gold checkpoint feature tables
    cp0 = pd.read_parquet(PROC_DIR / "features_cp0_preweekend.parquet")
    cp_q = pd.read_parquet(PROC_DIR / "features_cp_main_pole.parquet")
    cp_r = pd.read_parquet(PROC_DIR / "features_cp_main_win.parquet")
    cp_s1 = pd.read_parquet(PROC_DIR / "features_cp_sprint_pole.parquet")
    cp_s2 = pd.read_parquet(PROC_DIR / "features_cp_sprint_win.parquet")

    # Load Sprint 3 summary metrics for reference comparison
    s3_metrics = json.loads((REPORTS_DIR / "sprint3_metrics.json").read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # 1. Neural Set-Ranker Expanding-Window Backtest (All 4 Main Tasks)
    # -------------------------------------------------------------------------
    print("\n[Phase 4.1] Running Permutation-Equivariant Neural Set-Ranker on Main Tasks...")
    main_tasks = [
        ("CP-0_main_pole", cp0, "target_main_pole", False),
        ("CP-Q_main_pole", cp_q, "target_main_pole", False),
        ("CP-0_main_win", cp0, "target_main_win", True),
        ("CP-R_main_win", cp_r, "target_main_win", True),
    ]
    eval_seasons_main = (2022, 2023, 2024, 2025, 2026)
    sr_cfg_main = SetRankerConfig(
        d_model=24,
        learning_rate=0.012,
        weight_decay=0.08,
        skip_l2=0.60,
        dropout=0.15,
        epochs=95,
        patience=16,
        random_state=42,
    )

    set_ranker_oofs: dict[str, pd.DataFrame] = {}
    set_ranker_results: dict[str, dict] = {}
    for task_name, df, tcol, apply_dnf in main_tasks:
        t0 = time.perf_counter()
        oof_path = PROC_DIR / f"oof_{task_name}_set_ranker.parquet"
        if oof_path.exists():
            oof_df = pd.read_parquet(oof_path)
            src_tag = "cached"
        else:
            oof_df = run_expanding_window_backtest(
                df,
                target_col=tcol,
                model_factory=lambda: NeuralSetRankerModel(sr_cfg_main),
                eval_seasons=eval_seasons_main,
                min_train_rounds=12,
                apply_temperature_scaling=True,
                apply_dnf_adjustment=apply_dnf,
            )
            oof_df.to_parquet(oof_path, index=False)
            src_tag = f"{time.perf_counter()-t0:.1f}s"
        set_ranker_oofs[task_name] = oof_df
        raw_m, _ = evaluate_predictions(oof_df, "raw_prob", tcol)
        cal_m, _ = evaluate_predictions(oof_df, "cal_prob", tcol)
        fin_m, _ = evaluate_predictions(oof_df, "final_prob", tcol)
        rec = {
            "task": task_name,
            "target": tcol,
            "model": "Neural-SetRanker",
            "raw_log_loss": float(raw_m.log_loss),
            "cal_log_loss": float(cal_m.log_loss),
            **fin_m.to_dict(),
        }
        set_ranker_results[task_name] = rec
        print(
            f"  {task_name:18s} | LL={rec['log_loss']:.4f} (raw={rec['raw_log_loss']:.4f}) "
            f"| Brier={rec['brier_score']:.4f} | Top1={rec['top1_acc']*100:.1f}% "
            f"| Top3={rec['top3_acc']*100:.1f}% | ECE={rec['ece']:.4f} ({src_tag})"
        )

    # -------------------------------------------------------------------------
    # 2. Pooled Main + Sprint Transfer Learning (CP-S1 & CP-S2)
    # -------------------------------------------------------------------------
    print("\n[Phase 4.2] Running Pooled Main+Sprint Transfer Learning on CP-S1 & CP-S2...")
    pooled_cfg = PooledTransferConfig(
        sprint_sample_weight=2.0,
        main_sample_weight=1.0,
        min_eval_season=2024,
        min_sprint_train_sessions=4,
    )
    pooled_s1, eval_s1 = build_pooled_sprint_pole_dataset(cp_q, cp_s1, sprint_weight=2.0, main_weight=1.0)
    pooled_s2, eval_s2 = build_pooled_sprint_win_dataset(cp_r, cp_s2, sprint_weight=2.0, main_weight=1.0)

    pooled_tasks = [
        ("CP-S1_sprint_pole", pooled_s1, eval_s1, "target_pooled_pole", "target_sprint_pole", False),
        ("CP-S2_sprint_win", pooled_s2, eval_s2, "target_pooled_win", "target_sprint_win", True),
    ]
    pooled_model_specs = [
        ("Pooled-PlackettLuce", "pooled_plackett_luce", lambda: PlackettLuceModel(PlackettLuceConfig(l2_penalty=1.5))),
        ("Pooled-ListwiseLGBM", "pooled_listwise_lgbm", lambda: ListwiseLightGBMModel(ListwiseGBDTConfig())),
        ("Pooled-SetRanker", "pooled_set_ranker", lambda: NeuralSetRankerModel(sr_cfg_main)),
    ]

    pooled_oofs: dict[str, dict[str, pd.DataFrame]] = {"CP-S1_sprint_pole": {}, "CP-S2_sprint_win": {}}
    pooled_summary_rows: list[dict] = []

    for task_name, p_df, e_df, p_tcol, orig_tcol, apply_dnf in pooled_tasks:
        for mlabel, slug, factory in pooled_model_specs:
            t0 = time.perf_counter()
            oof_path = PROC_DIR / f"oof_{task_name}_{slug}.parquet"
            if oof_path.exists():
                oof_df = pd.read_parquet(oof_path)
                src_tag = "cached"
            else:
                oof_df = run_pooled_sprint_backtest(
                    p_df,
                    e_df,
                    target_col=p_tcol,
                    orig_target_name=orig_tcol,
                    model_factory=factory,
                    config=pooled_cfg,
                    apply_temperature_scaling=True,
                    apply_dnf_adjustment=apply_dnf,
                )
                oof_df.to_parquet(oof_path, index=False)
                src_tag = f"{time.perf_counter()-t0:.1f}s"
            pooled_oofs[task_name][mlabel] = oof_df
            raw_m, _ = evaluate_predictions(oof_df, "raw_prob", orig_tcol)
            cal_m, _ = evaluate_predictions(oof_df, "cal_prob", orig_tcol)
            fin_m, _ = evaluate_predictions(oof_df, "final_prob", orig_tcol)
            rec = {
                "task": task_name,
                "target": orig_tcol,
                "model": mlabel,
                "raw_log_loss": float(raw_m.log_loss),
                "cal_log_loss": float(cal_m.log_loss),
                **fin_m.to_dict(),
            }
            pooled_summary_rows.append(rec)
            print(
                f"  {task_name:18s} | {mlabel:20s} | LL={rec['log_loss']:.4f} "
                f"(raw={rec['raw_log_loss']:.4f}) | Top1={rec['top1_acc']*100:.1f}% "
                f"| Top3={rec['top3_acc']*100:.1f}% ({src_tag})"
            )

    # -------------------------------------------------------------------------
    # 3. Strictly Causal OOF Log-Opinion Pool Ensemble Stacking (All 6 Tasks)
    # -------------------------------------------------------------------------
    print("\n[Phase 4.3] Running Strictly Causal OOF Log-Opinion Pool Ensembles...")
    all_summary_rows: list[dict] = list(s3_metrics["summary"]) + list(set_ranker_results.values()) + pooled_summary_rows
    promotion_decisions: list[dict] = []
    ensemble_weights_summary: dict[str, dict] = {}
    ensemble_weight_histories: dict[str, list[dict]] = {}
    final_ensembles: dict[str, object] = {}
    stress_test_sprint4: dict[str, dict[str, list[dict]]] = {"CP-R_main_win": {}, "CP-Q_main_pole": {}}

    ensemble_task_specs = [
        (
            "CP-0_main_pole",
            "target_main_pole",
            {
                "Heuristic": pd.read_parquet(PROC_DIR / "oof_CP-0_main_pole_heuristic.parquet"),
                "Plackett-Luce": pd.read_parquet(PROC_DIR / "oof_CP-0_main_pole_plackett_luce.parquet"),
                "Listwise-LGBM": pd.read_parquet(PROC_DIR / "oof_CP-0_main_pole_listwise_lgbm.parquet"),
                "Neural-SetRanker": set_ranker_oofs["CP-0_main_pole"],
            },
            EnsembleConfig(weight_shrinkage_l2=0.10, temp_shrinkage_l2=0.05, min_oof_rounds=12),
        ),
        (
            "CP-Q_main_pole",
            "target_main_pole",
            {
                "Heuristic": pd.read_parquet(PROC_DIR / "oof_CP-Q_main_pole_heuristic.parquet"),
                "Plackett-Luce": pd.read_parquet(PROC_DIR / "oof_CP-Q_main_pole_plackett_luce.parquet"),
                "Listwise-LGBM": pd.read_parquet(PROC_DIR / "oof_CP-Q_main_pole_listwise_lgbm.parquet"),
                "Neural-SetRanker": set_ranker_oofs["CP-Q_main_pole"],
            },
            EnsembleConfig(weight_shrinkage_l2=0.10, temp_shrinkage_l2=0.05, min_oof_rounds=12),
        ),
        (
            "CP-0_main_win",
            "target_main_win",
            {
                "Heuristic": pd.read_parquet(PROC_DIR / "oof_CP-0_main_win_heuristic.parquet"),
                "Plackett-Luce": pd.read_parquet(PROC_DIR / "oof_CP-0_main_win_plackett_luce.parquet"),
                "Listwise-LGBM": pd.read_parquet(PROC_DIR / "oof_CP-0_main_win_listwise_lgbm.parquet"),
                "Neural-SetRanker": set_ranker_oofs["CP-0_main_win"],
            },
            EnsembleConfig(weight_shrinkage_l2=0.10, temp_shrinkage_l2=0.05, min_oof_rounds=12),
        ),
        (
            "CP-R_main_win",
            "target_main_win",
            {
                "Heuristic": pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_heuristic.parquet"),
                "Plackett-Luce": pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_plackett_luce.parquet"),
                "Listwise-LGBM": pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_listwise_lgbm.parquet"),
                "Neural-SetRanker": set_ranker_oofs["CP-R_main_win"],
            },
            EnsembleConfig(weight_shrinkage_l2=0.08, temp_shrinkage_l2=0.04, min_oof_rounds=12),
        ),
        (
            "CP-S1_sprint_pole",
            "target_sprint_pole",
            {
                "Heuristic": pd.read_parquet(PROC_DIR / "oof_CP-S1_sprint_pole_heuristic.parquet"),
                "Pooled-PlackettLuce": pooled_oofs["CP-S1_sprint_pole"]["Pooled-PlackettLuce"],
                "Pooled-ListwiseLGBM": pooled_oofs["CP-S1_sprint_pole"]["Pooled-ListwiseLGBM"],
                "Pooled-SetRanker": pooled_oofs["CP-S1_sprint_pole"]["Pooled-SetRanker"],
            },
            EnsembleConfig(weight_shrinkage_l2=0.15, temp_shrinkage_l2=0.08, min_oof_rounds=6),
        ),
        (
            "CP-S2_sprint_win",
            "target_sprint_win",
            {
                "Heuristic": pd.read_parquet(PROC_DIR / "oof_CP-S2_sprint_win_heuristic.parquet"),
                "Pooled-PlackettLuce": pooled_oofs["CP-S2_sprint_win"]["Pooled-PlackettLuce"],
                "Pooled-ListwiseLGBM": pooled_oofs["CP-S2_sprint_win"]["Pooled-ListwiseLGBM"],
                "Pooled-SetRanker": pooled_oofs["CP-S2_sprint_win"]["Pooled-SetRanker"],
            },
            EnsembleConfig(weight_shrinkage_l2=0.15, temp_shrinkage_l2=0.08, min_oof_rounds=6),
        ),
    ]

    for task_name, tcol, oof_map, ens_cfg in ensemble_task_specs:
        oof_ens, w_hist, final_ens = run_causal_ensemble_backtest(
            oof_map, target_col=tcol, config=ens_cfg
        )
        oof_ens.to_parquet(
            PROC_DIR / f"oof_{task_name}_causal_ensemble.parquet", index=False
        )
        final_ensembles[task_name] = final_ens
        ensemble_weights_summary[task_name] = {
            "weights": {k: round(v, 4) for k, v in final_ens.weights_dict().items()},
            "temperature": round(float(final_ens.temperature_), 4),
        }
        ensemble_weight_histories[task_name] = w_hist.to_dict(orient="records")

        raw_em, _ = evaluate_predictions(oof_ens, "raw_prob", tcol)
        fin_em, _ = evaluate_predictions(oof_ens, "final_prob", tcol)
        ens_rec = {
            "task": task_name,
            "target": tcol,
            "model": "Causal-Ensemble",
            "raw_log_loss": float(raw_em.log_loss),
            "cal_log_loss": float(fin_em.log_loss),
            **fin_em.to_dict(),
        }
        all_summary_rows.append(ens_rec)

        # Build promotion decision comparing Causal-Ensemble vs all candidate single models in its pool
        task_m_dict = {}
        for row in all_summary_rows:
            if row["task"] == task_name and row["model"] in set(oof_map.keys()) | {"Causal-Ensemble"}:
                task_m_dict[row["model"]] = row
        promo = build_promotion_decision(task_name, task_m_dict, ensemble_key="Causal-Ensemble")
        promotion_decisions.append(promo)

        print(
            f"  {task_name:18s} | Ens LL={ens_rec['log_loss']:.4f} | Best Single={promo['best_single_model']} "
            f"({promo['best_single_ll']:.4f}) | Gain={promo['ensemble_gain_ll']:+.4f} -> {promo['decision']}"
        )

        # Record Regime Stress Tests for CP-R & CP-Q (Neural-SetRanker & Causal-Ensemble)
        if task_name in stress_test_sprint4:
            for m_lbl, m_oof in [
                ("Heuristic", oof_map["Heuristic"]),
                ("Plackett-Luce", oof_map["Plackett-Luce"]),
                ("Listwise-LGBM", oof_map["Listwise-LGBM"]),
                ("Neural-SetRanker", oof_map["Neural-SetRanker"]),
                ("Causal-Ensemble", oof_ens),
            ]:
                st = summarize_regime_stress_tests(m_oof, "final_prob", tcol)
                stress_test_sprint4[task_name][m_lbl] = st.to_dict(orient="records")

    # -------------------------------------------------------------------------
    # 4. Formal Scientific Ablation Study (CP-R Main Win & CP-Q Main Pole)
    # -------------------------------------------------------------------------
    print("\n[Phase 4.4] Running Formal Feature & Architecture Ablation Study...")
    t_ab = time.perf_counter()
    ablation_cache_path = PROC_DIR / "ablation_sprint4.parquet"
    if ablation_cache_path.exists():
        ablation_df = pd.read_parquet(ablation_cache_path)
        print(f"  Loaded cached ablation study from {ablation_cache_path.name}")
    else:
        flat_cpr = make_flat_reset_feature_frame(cp_r, RAW_DIR, EXT_DIR)
        flat_cpq = make_flat_reset_feature_frame(cp_q, RAW_DIR, EXT_DIR)

        ablation_cpr = run_feature_ablation_suite(
            cp_r,
            target_col="target_main_win",
            task_label="CP-R_main_win",
            raw_dir=RAW_DIR,
            ext_dir=EXT_DIR,
            eval_seasons=eval_seasons_main,
            flat_reset_df=flat_cpr,
            ref_oof_df=pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_listwise_lgbm.parquet"),
        )
        ablation_cpq = run_feature_ablation_suite(
            cp_q,
            target_col="target_main_pole",
            task_label="CP-Q_main_pole",
            raw_dir=RAW_DIR,
            ext_dir=EXT_DIR,
            eval_seasons=eval_seasons_main,
            flat_reset_df=flat_cpq,
            ref_oof_df=pd.read_parquet(PROC_DIR / "oof_CP-Q_main_pole_listwise_lgbm.parquet"),
        )
        ablation_df = pd.concat([ablation_cpr, ablation_cpq], ignore_index=True)
        ablation_df.to_parquet(ablation_cache_path, index=False)
    print(f"  Ablation suite ready in {time.perf_counter()-t_ab:.1f}s:")
    for _, r in ablation_df.iterrows():
        print(
            f"    {r['task']:14s} | {r['ablation_variant']:36s} | LL={r['overall_ll']:.4f} "
            f"(Δ={r['delta_ll_vs_full']:+.4f}) | 2026 R1-5={r['stress_2026_r1_5_ll']:.4f}"
        )

    # -------------------------------------------------------------------------
    # 5. Fit & Export Full-History Sprint 4 Production Bundle (2018-2026)
    # -------------------------------------------------------------------------
    print("\n[Phase 4.5] Fitting Full-History (2018–2026) Sprint 4 Production Bundle...")
    with (MODELS_DIR / "sprint3_models.pkl").open("rb") as fh:
        s3_artifacts = pickle.load(fh)

    prod_bundle: dict[str, dict] = {}
    promo_by_task = {p["task"]: p for p in promotion_decisions}

    # Main tasks: include Heuristic + S3 models + full-history Neural-SetRanker + fitted Ensemble
    for task_name, df, tcol, apply_dnf in main_tasks:
        heu_full = HeuristicListwiseBaseline(target_col=tcol).fit(df.loc[df[tcol].notna()], tcol)
        oof_pl = pd.read_parquet(PROC_DIR / f"oof_{task_name}_plackett_luce.parquet")
        ts_pl, dnf_pl = _fit_full_calibrators(oof_pl, tcol, apply_dnf=apply_dnf)
        sr_full = NeuralSetRankerModel(sr_cfg_main).fit(df, tcol)
        ts_sr, dnf_sr = _fit_full_calibrators(
            set_ranker_oofs[task_name], tcol, apply_dnf=apply_dnf
        )
        prod_bundle[task_name] = {
            "target_col": tcol,
            "heuristic": heu_full,
            "plackett_luce": s3_artifacts[task_name]["plackett_luce"],
            "plackett_luce_temp": ts_pl,
            "plackett_luce_dnf": dnf_pl,
            "listwise_lgbm": s3_artifacts[task_name]["listwise_lgbm"],
            "temperature_scaler": s3_artifacts[task_name]["temperature_scaler"],
            "dnf_adjuster": s3_artifacts[task_name].get("dnf_adjuster"),
            "set_ranker": sr_full,
            "set_ranker_temp": ts_sr,
            "set_ranker_dnf": dnf_sr,
            "ensemble": final_ensembles[task_name],
            "promotion": promo_by_task[task_name],
        }

    # Sprint tasks: include Heuristic + full-history Pooled models + fitted Ensemble
    sprint_raw_df_map = {"CP-S1_sprint_pole": cp_s1, "CP-S2_sprint_win": cp_s2}
    for task_name, p_df, e_df, p_tcol, orig_tcol, apply_dnf in pooled_tasks:
        s_raw = sprint_raw_df_map[task_name]
        heu_s = HeuristicListwiseBaseline(target_col=orig_tcol).fit(
            s_raw.loc[s_raw[orig_tcol].notna()], orig_tcol
        )
        tr_full = p_df.copy()
        tr_full["round"] = tr_full["_pool_round"].astype(np.int64)
        tr_full = tr_full.drop(columns=["_orig_round", "_is_target_eval", "_pool_round"])

        p_pl = PlackettLuceModel(PlackettLuceConfig(l2_penalty=1.5)).fit(
            tr_full.drop(columns=["sample_weight"], errors="ignore"), p_tcol
        )
        p_lgb = ListwiseLightGBMModel(ListwiseGBDTConfig()).fit(
            tr_full, p_tcol, sample_weight_col="sample_weight"
        )
        p_sr = NeuralSetRankerModel(sr_cfg_main).fit(
            tr_full, p_tcol, sample_weight_col="sample_weight"
        )

        ts_pl, dnf_pl = _fit_full_calibrators(
            pooled_oofs[task_name]["Pooled-PlackettLuce"], orig_tcol, apply_dnf=apply_dnf
        )
        ts_lgb, dnf_lgb = _fit_full_calibrators(
            pooled_oofs[task_name]["Pooled-ListwiseLGBM"], orig_tcol, apply_dnf=apply_dnf
        )
        ts_sr, dnf_sr = _fit_full_calibrators(
            pooled_oofs[task_name]["Pooled-SetRanker"], orig_tcol, apply_dnf=apply_dnf
        )

        prod_bundle[task_name] = {
            "target_col": orig_tcol,
            "heuristic": heu_s,
            "pooled_plackett_luce": p_pl,
            "pooled_plackett_luce_temp": ts_pl,
            "pooled_plackett_luce_dnf": dnf_pl,
            "pooled_listwise_lgbm": p_lgb,
            "pooled_listwise_lgbm_temp": ts_lgb,
            "pooled_listwise_lgbm_dnf": dnf_lgb,
            "pooled_set_ranker": p_sr,
            "pooled_set_ranker_temp": ts_sr,
            "pooled_set_ranker_dnf": dnf_sr,
            "ensemble": final_ensembles[task_name],
            "promotion": promo_by_task[task_name],
        }

    bundle_path = MODELS_DIR / "sprint4_production_bundle.pkl"
    with bundle_path.open("wb") as fh:
        pickle.dump(prod_bundle, fh)

    # Save structured Sprint 4 metrics JSON
    sprint4_metrics = {
        "backend": "torch" if HAS_TORCH else "numpy",
        "summary": all_summary_rows,
        "promotion_decisions": promotion_decisions,
        "ensemble_weights_final": ensemble_weights_summary,
        "ensemble_weight_histories": ensemble_weight_histories,
        "stress_tests": stress_test_sprint4,
        "ablation_study": ablation_df.to_dict(orient="records"),
    }
    metrics_path = REPORTS_DIR / "sprint4_metrics.json"
    metrics_path.write_text(json.dumps(sprint4_metrics, indent=2), encoding="utf-8")

    print("=" * 78)
    print(f"Sprint 4 completed in {time.perf_counter()-t_start:.1f}s!")
    print(f"  Metrics saved : {metrics_path}")
    print(f"  Bundle saved  : {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 78)
    return sprint4_metrics


if __name__ == "__main__":
    run_sprint4()
