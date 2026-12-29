"""End-to-end Sprint 3 benchmark runner: expanding-window backtest, calibration, SHAP, & artifact export.

Evaluates Heuristic, Plackett-Luce Logistic, and Listwise LightGBM (+ Temperature Scaling
& DNF/SC post-processing) across all 4 targets and checkpoints on the full 2018–2026
Gold Feature Store, exports diagnostic plots to ``reports/figures/``, metrics to
``reports/sprint3_metrics.json``, and fitted production artifacts to ``models/``.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
from f1_predictor.models.calibration import (
    DNFProbabilityAdjuster,
    TemperatureScaler,
    compute_ece_and_reliability,
)
from f1_predictor.models.listwise_gbdt import (
    ListwiseGBDTConfig,
    ListwiseLightGBMModel,
)

PROC_DIR = Path("data/processed")
FIG_DIR = Path("reports/figures")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def run_benchmark() -> None:
    cp0 = pd.read_parquet(PROC_DIR / "features_cp0_preweekend.parquet")
    cp_s1 = pd.read_parquet(PROC_DIR / "features_cp_sprint_pole.parquet")
    cp_s2 = pd.read_parquet(PROC_DIR / "features_cp_sprint_win.parquet")
    cp_q = pd.read_parquet(PROC_DIR / "features_cp_main_pole.parquet")
    cp_r = pd.read_parquet(PROC_DIR / "features_cp_main_win.parquet")

    tasks = [
        ("CP-0_main_pole", cp0, "target_main_pole", (2022, 2023, 2024, 2025, 2026), 15, False),
        ("CP-Q_main_pole", cp_q, "target_main_pole", (2022, 2023, 2024, 2025, 2026), 15, False),
        ("CP-0_main_win", cp0, "target_main_win", (2022, 2023, 2024, 2025, 2026), 15, True),
        ("CP-R_main_win", cp_r, "target_main_win", (2022, 2023, 2024, 2025, 2026), 15, True),
        ("CP-S1_sprint_pole", cp_s1, "target_sprint_pole", (2024, 2025, 2026), 6, False),
        ("CP-S2_sprint_win", cp_s2, "target_sprint_win", (2024, 2025, 2026), 6, True),
    ]

    gbdt_cfg = ListwiseGBDTConfig(
        learning_rate=0.035,
        num_leaves=7,
        max_depth=3,
        min_child_samples=30,
        reg_alpha=1.2,
        reg_lambda=6.0,
        n_estimators=260,
        early_stopping_rounds=35,
        random_state=42,
    )
    pl_cfg = PlackettLuceConfig(l2_penalty=2.5, max_iter=250)

    all_summary_rows: list[dict] = []
    pred_store: dict[tuple[str, str], pd.DataFrame] = {}

    for task_name, df, target_col, eval_seasons, min_tr, is_race_target in tasks:
        print(f"\n=== BACKTESTING {task_name} (eval={eval_seasons}) ===")
        model_specs = [
            ("Heuristic", lambda tc=target_col: HeuristicListwiseBaseline(tc), False, False),
            ("Plackett-Luce", lambda: PlackettLuceModel(pl_cfg), True, is_race_target),
            ("Listwise-LGBM", lambda: ListwiseLightGBMModel(gbdt_cfg), True, is_race_target),
        ]

        for model_name, factory, use_temp, use_dnf in model_specs:
            preds = run_expanding_window_backtest(
                df,
                target_col,
                factory,
                eval_seasons=eval_seasons,
                min_train_rounds=min_tr,
                apply_temperature_scaling=use_temp,
                apply_dnf_adjustment=use_dnf,
            )
            pred_store[(task_name, model_name)] = preds

            # Evaluate raw, temperature-calibrated, and final (DNF-adjusted) stages
            m_raw, _ = evaluate_predictions(preds, "raw_prob", target_col)
            m_cal, _ = evaluate_predictions(preds, "cal_prob", target_col)
            m_fin, _ = evaluate_predictions(preds, "final_prob", target_col)

            print(
                f"  {model_name:15s} | N={m_fin.n_sessions:3d} | "
                f"Raw LL={m_raw.log_loss:.4f} -> Cal LL={m_cal.log_loss:.4f} -> Final LL={m_fin.log_loss:.4f} | "
                f"Brier={m_fin.brier_score:.4f} | ECE={m_fin.ece:.4f} | "
                f"Top1={m_fin.top1_acc*100:5.1f}% | Top3={m_fin.top3_acc*100:5.1f}% | MRR={m_fin.mrr:.3f}"
            )

            all_summary_rows.append(
                {
                    "task": task_name,
                    "target": target_col,
                    "model": model_name,
                    "raw_log_loss": m_raw.log_loss,
                    "cal_log_loss": m_cal.log_loss,
                    **m_fin.to_dict(),
                }
            )

    summary_df = pd.DataFrame(all_summary_rows)

    # --- Information Gain (CP-0 -> CP-Q / CP-R) ---
    print("\n=== VALUE OF INFORMATION (DELTA LOG-LOSS ACROSS CHECKPOINTS) ===")
    info_gain = {}
    for model_name in ("Heuristic", "Plackett-Luce", "Listwise-LGBM"):
        ll_cp0_pole = float(summary_df.loc[(summary_df["task"] == "CP-0_main_pole") & (summary_df["model"] == model_name), "log_loss"].iloc[0])
        ll_cpq_pole = float(summary_df.loc[(summary_df["task"] == "CP-Q_main_pole") & (summary_df["model"] == model_name), "log_loss"].iloc[0])
        ll_cp0_win = float(summary_df.loc[(summary_df["task"] == "CP-0_main_win") & (summary_df["model"] == model_name), "log_loss"].iloc[0])
        ll_cpr_win = float(summary_df.loc[(summary_df["task"] == "CP-R_main_win") & (summary_df["model"] == model_name), "log_loss"].iloc[0])
        info_gain[model_name] = {
            "pole_cp0_to_cpq_gain": ll_cp0_pole - ll_cpq_pole,
            "win_cp0_to_cpr_gain": ll_cp0_win - ll_cpr_win,
        }
        print(
            f"  {model_name:15s} | Pole (CP-0 -> CP-Q): {ll_cp0_pole:.4f} -> {ll_cpq_pole:.4f} (Gain={ll_cp0_pole - ll_cpq_pole:+.4f}) | "
            f"Race Win (CP-0 -> CP-R): {ll_cp0_win:.4f} -> {ll_cpr_win:.4f} (Gain={ll_cp0_win - ll_cpr_win:+.4f})"
        )

    # --- Regime-Shift Stress Test Tables (2022 & 2026) ---
    stress_main_win = {}
    stress_main_pole = {}
    print("\n=== REGIME-SHIFT STRESS TEST: CP-R MAIN RACE WIN (Listwise-LGBM vs Plackett-Luce) ===")
    for model_name in ("Heuristic", "Plackett-Luce", "Listwise-LGBM"):
        st_win = summarize_regime_stress_tests(
            pred_store[("CP-R_main_win", model_name)], "final_prob", "target_main_win"
        )
        st_pole = summarize_regime_stress_tests(
            pred_store[("CP-Q_main_pole", model_name)], "final_prob", "target_main_pole"
        )
        stress_main_win[model_name] = st_win.to_dict(orient="records")
        stress_main_pole[model_name] = st_pole.to_dict(orient="records")
        if model_name in ("Plackett-Luce", "Listwise-LGBM"):
            print(f"\n  [{model_name} — CP-R Main Win]")
            print(st_win.round(4).to_string(index=False))

    # --- Fit Production Sprint 3 Models (100% 2018-2026) + OOF Calibration & TreeSHAP ---
    print("\n=== FITTING PRODUCTION SPRINT 3 ARTIFACTS (2018-2026) & TREESHAP ===")
    prod_artifacts: dict[str, dict] = {}
    prod_specs = [
        ("CP-0_main_pole", cp0, "target_main_pole", False),
        ("CP-Q_main_pole", cp_q, "target_main_pole", False),
        ("CP-0_main_win", cp0, "target_main_win", True),
        ("CP-R_main_win", cp_r, "target_main_win", True),
        ("CP-S1_sprint_pole", cp_s1, "target_sprint_pole", False),
        ("CP-S2_sprint_win", cp_s2, "target_sprint_win", True),
    ]

    lgbm_cpr_model: ListwiseLightGBMModel | None = None
    for task_name, df, target_col, is_race_target in prod_specs:
        pl_model = PlackettLuceModel(pl_cfg).fit(df, target_col)
        lgb_model = ListwiseLightGBMModel(gbdt_cfg).fit(df, target_col)

        # Fit OOF calibrators strictly on expanding-window OOF predictions!
        oof_lgb = pred_store[(task_name, "Listwise-LGBM")]
        oof_y = oof_lgb[target_col].astype(np.int64).to_numpy()
        oof_gids = make_group_ids(oof_lgb)
        oof_logits = oof_lgb["raw_logit"].to_numpy(dtype=np.float64)

        temp_scaler = TemperatureScaler().fit(oof_logits, oof_y, oof_gids)
        oof_cal_p = temp_scaler.transform_proba(oof_logits, oof_gids)
        dnf_adj = DNFProbabilityAdjuster()
        if is_race_target:
            dnf_adj.fit(oof_lgb, oof_cal_p, oof_y)

        prod_artifacts[task_name] = {
            "target_col": target_col,
            "plackett_luce": pl_model,
            "listwise_lgbm": lgb_model,
            "temperature_scaler": temp_scaler,
            "dnf_adjuster": dnf_adj,
        }
        if task_name == "CP-R_main_win":
            lgbm_cpr_model = lgb_model

        print(
            f"  {task_name:18s} | LGBM best_iter={lgb_model.best_iteration_:3d} | "
            f"OOF T={temp_scaler.temperature_:.3f} | DNF alpha={dnf_adj.params_.dnf_alpha:.3f}, "
            f"SC eps={dnf_adj.params_.sc_chaos_eps:.3f}"
        )

    with (MODELS_DIR / "sprint3_models.pkl").open("wb") as fh:
        pickle.dump(prod_artifacts, fh)

    # Save OOF backtest predictions for Sprint 4 ensembling & ablation!
    for (task_name, model_name), pdf in pred_store.items():
        safe_m = model_name.lower().replace("-", "_")
        pdf.to_parquet(PROC_DIR / f"oof_{task_name}_{safe_m}.parquet", index=False)

    # --- Plot 1: Model Comparison & Checkpoint Information Gain ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)

    tasks_plot = ["CP-0_main_pole", "CP-Q_main_pole", "CP-0_main_win", "CP-R_main_win", "CP-S1_sprint_pole", "CP-S2_sprint_win"]
    labels_plot = ["CP-0\nPole", "CP-Q\nPole", "CP-0\nRace", "CP-R\nRace", "CP-S1\nSp.Pole", "CP-S2\nSp.Win"]
    x = np.arange(len(tasks_plot))
    width = 0.26
    colors = {"Heuristic": "#95a5a6", "Plackett-Luce": "#2980b9", "Listwise-LGBM": "#e74c3c"}

    for idx_m, m_name in enumerate(["Heuristic", "Plackett-Luce", "Listwise-LGBM"]):
        vals = [
            float(summary_df.loc[(summary_df["task"] == t) & (summary_df["model"] == m_name), "log_loss"].iloc[0])
            for t in tasks_plot
        ]
        axes[0].bar(x + (idx_m - 1) * width, vals, width=width, label=m_name, color=colors[m_name], alpha=0.92)

    axes[0].axhline(np.log(20), color="#444444", linestyle=":", linewidth=1.1, label="Uniform 1/20 (2.996)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_plot, fontsize=8.5)
    axes[0].set_ylabel("Session Multi-Class Log-Loss (Lower = Better)")
    axes[0].set_title("Expanding-Window Backtest (2022–2026): Model Benchmark", fontsize=11, fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Information Gain across checkpoints (CP-0 -> CP-Q / CP-R)
    ig_x = np.arange(2)
    for idx_m, m_name in enumerate(["Heuristic", "Plackett-Luce", "Listwise-LGBM"]):
        g_vals = [
            info_gain[m_name]["pole_cp0_to_cpq_gain"],
            info_gain[m_name]["win_cp0_to_cpr_gain"],
        ]
        bars = axes[1].bar(ig_x + (idx_m - 1) * width, g_vals, width=width, label=m_name, color=colors[m_name], alpha=0.92)
        for b, v in zip(bars, g_vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:+.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(ig_x)
    axes[1].set_xticklabels(["Main Pole\n(CP-0 → CP-Q)", "Main Race Win\n(CP-0 → CP-R)"], fontsize=9.5)
    axes[1].set_ylabel("Information Gain ΔLog-Loss (Higher = Better)")
    axes[1].set_title("Value of Weekend Telemetry & Qualifying Data", fontsize=11, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "sprint3_model_comparison_and_info_gain.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: Regime-Shift Stress Test (2022 & 2026 Adaptation Curves) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150, sharey=True)
    for ax, yr, title in [
        (axes[0], 2022, "Stress Test 1: 2022 Major Reset (Ground Effect)"),
        (axes[1], 2026, "Stress Test 2: 2026 Major Reset (Active Aero, 22 Cars)"),
    ]:
        for m_name, ls in [("Heuristic", ":"), ("Plackett-Luce", "--"), ("Listwise-LGBM", "-")]:
            pdf = pred_store[("CP-R_main_win", m_name)]
            sub = pdf.loc[pdf["season"] == yr]
            _, pr = evaluate_predictions(sub, "final_prob", "target_main_win")
            pr = pr.sort_values("round")
            roll = pr["log_loss"].rolling(window=5, min_periods=1).mean()
            ax.plot(pr["round"], roll, label=f"{m_name} (mean={pr['log_loss'].mean():.3f})", color=colors[m_name], linestyle=ls, linewidth=2.2)
        ax.axvspan(1, 5.5, color="#f39c12", alpha=0.12, label="Early Adaptation (R1–R5)")
        ax.set_xlabel("Round of Season")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("5-Race Rolling Log-Loss (CP-R Main Win)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sprint3_regime_stress_test_2022_2026.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Calibration Reliability Diagram (CP-R Main Win, Raw vs Calibrated) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)
    for ax, task_key, target_c, title in [
        (axes[0], "CP-Q_main_pole", "target_main_pole", "CP-Q Main Pole Calibration (2022–2026)"),
        (axes[1], "CP-R_main_win", "target_main_win", "CP-R Main Race Win Calibration (2022–2026)"),
    ]:
        pdf = pred_store[(task_key, "Listwise-LGBM")]
        y_arr = pdf[target_c].astype(np.int64).to_numpy()
        ece_raw, bins_raw = compute_ece_and_reliability(pdf["raw_prob"].to_numpy(), y_arr, n_bins=10)
        ece_fin, bins_fin = compute_ece_and_reliability(pdf["final_prob"].to_numpy(), y_arr, n_bins=10)

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Perfect Calibration")
        if not bins_raw.empty:
            ax.plot(bins_raw["mean_predicted_prob"], bins_raw["empirical_win_rate"], "o--", color="#7f8c8d", alpha=0.8, label=f"Raw LGBM (ECE={ece_raw:.4f})")
        if not bins_fin.empty:
            ax.plot(bins_fin["mean_predicted_prob"], bins_fin["empirical_win_rate"], "s-", color="#e74c3c", linewidth=2.2, label=f"Calibrated + Post-Proc (ECE={ece_fin:.4f})")
        ax.set_xlim(0, 0.85)
        ax.set_ylim(0, 0.90)
        ax.set_xlabel("Mean Predicted Win Probability")
        ax.set_ylabel("Empirical Win Frequency")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "sprint3_calibration_reliability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Plot 4: Exact Native TreeSHAP (Global Importance + Local 2026 Race Winner) ---
    assert lgbm_cpr_model is not None
    cp_r_2026 = cp_r.loc[cp_r["season"] == 2026].copy().reset_index(drop=True)
    shap_2026 = lgbm_cpr_model.compute_shap_values(cp_r_2026)
    global_imp = (
        shap_2026.drop(columns=["shap_bias"], errors="ignore")
        .abs()
        .mean(axis=0)
        .sort_values(ascending=False)
        .head(12)
    )

    # Pick 2026 Round 1 Australian GP winner (Russell) for local explanation
    r1_win_rows = cp_r_2026.index[(cp_r_2026["round"] == 1) & (cp_r_2026["target_main_win"] == 1)]
    local_idx = int(r1_win_rows[0]) if len(r1_win_rows) > 0 else 0
    local_row = cp_r_2026.iloc[local_idx]
    local_shap = (
        shap_2026.iloc[local_idx]
        .drop(labels=["shap_bias"], errors="ignore")
        .sort_values(key=np.abs, ascending=False)
        .head(10)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=150)
    y_g = np.arange(len(global_imp))
    axes[0].barh(y_g, global_imp.values, color="#2c3e50", alpha=0.9)
    axes[0].set_yticks(y_g)
    axes[0].set_yticklabels(global_imp.index, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean |TreeSHAP| (Logit Impact)")
    axes[0].set_title("Global TreeSHAP Importance — CP-R Main Win (2026)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="x", alpha=0.25)

    y_l = np.arange(len(local_shap))
    bar_c = ["#27ae60" if v >= 0 else "#c0392b" for v in local_shap.values]
    axes[1].barh(y_l, local_shap.values, color=bar_c, alpha=0.9)
    axes[1].axvline(0.0, color="#333333", linewidth=0.9)
    axes[1].set_yticks(y_l)
    axes[1].set_yticklabels(local_shap.index, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Local TreeSHAP Attribution (Logit Contribution)")
    axes[1].set_title(
        f"Local TreeSHAP: 2026 R{int(local_row['round']):02d} {local_row['event_name']} Winner ({local_row['driver']} — {local_row['team_name']})",
        fontsize=10.0,
        fontweight="bold",
    )
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "sprint3_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save structured JSON metrics for exact report generation
    metrics_payload = {
        "summary": all_summary_rows,
        "information_gain": info_gain,
        "stress_test_main_win": stress_main_win,
        "stress_test_main_pole": stress_main_pole,
        "top_global_shap_cpr_2026": {k: float(v) for k, v in global_imp.items()},
    }
    (REPORTS_DIR / "sprint3_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    print("\nSaved Sprint 3 artifacts, metrics JSON, and 4 figures successfully!")


if __name__ == "__main__":
    run_benchmark()
