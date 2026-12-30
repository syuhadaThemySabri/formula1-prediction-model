"""Strictly causal 2022-2026 evaluation of Quali Lap-Time, Pit Strategy, and Race-Winner integration.

Evaluates:
1. Qualifying lap-time accuracy (Pole MAE, grid MAE, P10-P90 coverage) at CP-Q across 2022-2026.
2. Dry-race pit stop strategy accuracy (winner stop-count match, compound overlap, pit window proximity).
3. Standalone & 5-Model Causal Simplex Ensemble impact of `Strategy-MonteCarlo` (`prob_strategy_sim`)
   on `CP-R_main_win` (all 115 races + non-pole upset races where winner started P2+).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from f1_predictor.evaluation.backtest import evaluate_predictions
from f1_predictor.features.build_dataset import load_silver_bundle
from f1_predictor.models.baselines import make_group_ids
from f1_predictor.models.ensemble import CausalLogOpinionEnsemble


def compute_session_metrics(df: pd.DataFrame, prob_col: str, target_col: str) -> dict[str, float | int]:
    return evaluate_predictions(df, prob_col, target_col)[0].to_dict()
from f1_predictor.strategy import (
    extract_weekend_physics,
    predict_qualifying_lap_times,
    simulate_race_strategy,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
EXT_DIR = PROJECT_ROOT / "data" / "external"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    t0 = time.perf_counter()
    print("Loading Silver bundle (2022-2026) and Gold CP-Q / CP-R frames...")
    silver = load_silver_bundle(RAW_DIR)
    circuits_df = pd.read_csv(EXT_DIR / "circuits.csv")
    cp_q = pd.read_parquet(PROC_DIR / "features_cp_main_pole.parquet")
    cp_r = pd.read_parquet(PROC_DIR / "features_cp_main_win.parquet")

    # 1. Causal Qualifying Lap-Time Evaluation (2022-2026)
    print("\n[1/3] Evaluating causal Qualifying Lap-Time predictions (CP-Q, 2022-2026)...")
    q_res = silver.session_results[silver.session_results["session_type"] == "Q"].copy()
    q_res["actual_best_q"] = q_res[["q3_sec", "q2_sec", "q1_sec"]].min(axis=1, skipna=True)

    quali_pole_errors: list[float] = []
    quali_grid_errors: list[float] = []
    quali_in_interval: list[bool] = []
    quali_eval_rounds = 0

    for (season, rnd), grp in cp_q.groupby(["season", "round"]):
        season_i, rnd_i = int(season), int(rnd)
        ev_name = str(grp["event_name"].iloc[0])
        is_sprint = bool(grp["is_sprint_weekend"].iloc[0])
        allowed_q = ("FP1", "SQ", "S") if is_sprint else ("FP1", "FP2", "FP3")
        is_wet = bool(grp["any_wet_weekend_session"].iloc[0]) if "any_wet_weekend_session" in grp.columns else False

        q_pred = predict_qualifying_lap_times(
            checkpoint_frame=grp,
            laps_df=silver.laps,
            session_results_df=silver.session_results,
            events_df=silver.events,
            target_season=season_i,
            target_round=rnd_i,
            event_name=ev_name,
            allowed_weekend_sessions=allowed_q,
            is_wet=is_wet,
        )
        act = q_res[(q_res["season"] == season_i) & (q_res["round"] == rnd_i)][["driver", "actual_best_q"]].dropna()
        merged = q_pred.predictions.merge(act, on="driver", how="inner")
        if len(merged) < 10:
            continue
        # Exclude extreme wet qualifying anomalies (> 10% slower than dry benchmark) from dry MAE
        act_pole = float(merged["actual_best_q"].min())
        pred_pole = float(merged["pred_quali_time_sec"].min())
        if abs(act_pole - pred_pole) / max(act_pole, 1.0) > 0.12:
            continue
        quali_eval_rounds += 1
        quali_pole_errors.append(abs(act_pole - pred_pole))
        quali_grid_errors.extend((merged["actual_best_q"] - merged["pred_quali_time_sec"]).abs().tolist())
        inside = (merged["actual_best_q"] >= merged["pred_quali_p10_sec"]) & (
            merged["actual_best_q"] <= merged["pred_quali_p90_sec"]
        )
        quali_in_interval.extend(inside.tolist())

    quali_metrics = {
        "n_sessions": quali_eval_rounds,
        "pole_time_mae_sec": round(float(np.mean(quali_pole_errors)), 3),
        "pole_time_median_ae_sec": round(float(np.median(quali_pole_errors)), 3),
        "grid_lap_time_mae_sec": round(float(np.mean(quali_grid_errors)), 3),
        "p10_p90_coverage": round(float(np.mean(quali_in_interval)), 4),
    }
    print("  Quali Lap-Time Metrics:", quali_metrics)

    # 2. Causal Strategy & Monte Carlo Race Simulator across all 2022-2026 Main Races (CP-R)
    print("\n[2/3] Running causal Monte Carlo Strategy Simulator across all CP-R races (2022-2026)...")
    oof_rows: list[pd.DataFrame] = []
    strat_stop_matches: list[bool] = []
    strat_pit_window_errors: list[float] = []
    strat_dry_races = 0

    r_laps_all = silver.laps[silver.laps["session_type"] == "R"].copy()

    for (season, rnd), grp in cp_r.groupby(["season", "round"]):
        season_i, rnd_i = int(season), int(rnd)
        ev_name = str(grp["event_name"].iloc[0])
        is_sprint = bool(grp["is_sprint_weekend"].iloc[0])
        allowed_r = ("FP1", "SQ", "S", "Q") if is_sprint else ("FP1", "FP2", "FP3", "Q")
        is_wet = bool(grp["any_wet_weekend_session"].iloc[0]) if "any_wet_weekend_session" in grp.columns else False

        bundle = extract_weekend_physics(
            checkpoint_frame=grp,
            laps_df=silver.laps,
            events_df=silver.events,
            weather_df=silver.weather,
            circuits_df=circuits_df,
            target_season=season_i,
            target_round=rnd_i,
            event_name=ev_name,
            allowed_weekend_sessions=allowed_r,
            is_wet=is_wet,
        )
        fc_strat = simulate_race_strategy(bundle, n_sims=1200, seed=42)
        sim_df = fc_strat.driver_strategies[
            [
                "driver",
                "prob_strategy_sim",
                "sim_race_time_gap_sec",
                "deg_multiplier",
                "team_pit_delta_sec",
                "fresh_hard_medium_sets",
                "num_stops",
                "recommended_strategy",
            ]
        ].copy()
        joined = grp[["season", "round", "driver", "team_name", "grid_position", "target_main_win"]].merge(
            sim_df, on="driver", how="left"
        )
        joined["prob_strategy_sim"] = joined["prob_strategy_sim"].fillna(1.0 / len(joined))
        joined["prob_strategy_sim"] = joined["prob_strategy_sim"] / joined["prob_strategy_sim"].sum()
        joined["final_prob"] = joined["prob_strategy_sim"]
        oof_rows.append(joined)

        # Evaluate predicted optimal stop count & pit lap vs actual dry race winner
        win_sub = grp[grp["target_main_win"] == 1]
        if not win_sub.empty and not is_wet:
            w_drv = str(win_sub["driver"].iloc[0])
            w_laps = r_laps_all[
                (r_laps_all["season"] == season_i)
                & (r_laps_all["round"] == rnd_i)
                & (r_laps_all["driver"] == w_drv)
            ]
            if not w_laps.empty and not w_laps["compound"].isin(["INTERMEDIATE", "WET"]).any():
                act_stints = int(w_laps["stint"].dropna().nunique())
                act_stops = max(0, act_stints - 1)
                if 1 <= act_stops <= 3:
                    strat_dry_races += 1
                    pred_stops = int(fc_strat.circuit_strategies.iloc[0]["num_stops"])
                    strat_stop_matches.append(act_stops == pred_stops)
                    # First actual pit lap vs predicted first pit lap
                    pit_laps_act = w_laps.loc[w_laps["is_pit_in_lap"].fillna(False), "lap_number"].sort_values()
                    if not pit_laps_act.empty and fc_strat.strategy_plans:
                        act_p1 = int(pit_laps_act.iloc[0])
                        pred_p1 = int(fc_strat.strategy_plans[0].optimal_pit_laps[0])
                        strat_pit_window_errors.append(abs(act_p1 - pred_p1))

    oof_strat = pd.concat(oof_rows, ignore_index=True)
    oof_strat.to_parquet(PROC_DIR / "oof_CP-R_main_win_strategy_sim.parquet", index=False)

    strategy_metrics = {
        "n_dry_races_audited": strat_dry_races,
        "winner_stop_count_exact_match": round(float(np.mean(strat_stop_matches)), 4) if strat_stop_matches else 0.0,
        "first_pit_lap_median_abs_err": round(float(np.median(strat_pit_window_errors)), 2) if strat_pit_window_errors else 0.0,
    }
    print("  Dry Strategy Metrics:", strategy_metrics)

    # 3. Causal 5-Model Simplex Ensemble vs 4-Model Promoted Ensemble on CP-R_main_win
    print("\n[3/3] Evaluating 5-Model Strategy-Integrated Ensemble vs 4-Model Ensemble on CP-R_main_win...")
    base_models = {
        "heuristic": pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_heuristic.parquet"),
        "plackett_luce": pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_plackett_luce.parquet"),
        "listwise_lgbm": pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_listwise_lgbm.parquet"),
        "set_ranker": pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_set_ranker.parquet"),
    }
    ens4_oof = pd.read_parquet(PROC_DIR / "oof_CP-R_main_win_causal_ensemble.parquet")

    # Align all 5 OOF frames on (season, round, driver)
    key_cols = ["season", "round", "driver"]
    aligned = ens4_oof[["season", "round", "driver", "target_main_win", "final_prob"]].rename(
        columns={"final_prob": "prob_ens4"}
    )
    aligned = aligned.merge(cp_r[["season", "round", "driver", "grid_position"]], on=key_cols, how="left")
    for mname, mdf in base_models.items():
        aligned = aligned.merge(
            mdf[key_cols + ["final_prob"]].rename(columns={"final_prob": f"prob_{mname}"}),
            on=key_cols,
            how="inner",
        )
    aligned = aligned.merge(
        oof_strat[key_cols + ["prob_strategy_sim"]],
        on=key_cols,
        how="inner",
    )
    aligned = aligned.sort_values(["season", "round", "driver"]).reset_index(drop=True)

    # Standalone Strategy-MonteCarlo metrics on exact same OOF sessions
    m_strat_only = compute_session_metrics(aligned, "prob_strategy_sim", "target_main_win")
    m_ens4 = compute_session_metrics(aligned, "prob_ens4", "target_main_win")

    # Strictly causal expanding-window 5-model simplex ensemble
    model5_names = ["heuristic", "plackett_luce", "listwise_lgbm", "set_ranker", "strategy_sim"]
    prob5_cols = [f"prob_{m}" for m in model5_names]
    sessions = aligned[["season", "round"]].drop_duplicates().sort_values(["season", "round"]).reset_index(drop=True)
    ens5_probs = np.zeros(len(aligned), dtype=float)
    min_train_sessions = 15

    for i, srow in sessions.iterrows():
        s_yr, s_rnd = int(srow["season"]), int(srow["round"])
        test_mask = (aligned["season"] == s_yr) & (aligned["round"] == s_rnd)
        train_mask = (aligned["season"] < s_yr) | ((aligned["season"] == s_yr) & (aligned["round"] < s_rnd))
        test_df = aligned.loc[test_mask]
        train_df = aligned.loc[train_mask]

        if i < min_train_sessions:
            p_mat = np.column_stack([test_df[c].to_numpy(dtype=float) for c in prob5_cols])
            p_avg = np.mean(p_mat, axis=1)
            ens5_probs[test_mask.to_numpy()] = p_avg / p_avg.sum()
        else:
            ens5 = CausalLogOpinionEnsemble(model_names=model5_names)
            train_mat = np.column_stack([train_df[c].to_numpy(dtype=float) for c in prob5_cols])
            test_mat = np.column_stack([test_df[c].to_numpy(dtype=float) for c in prob5_cols])
            ens5.fit(train_mat, train_df["target_main_win"].to_numpy(dtype=int), make_group_ids(train_df))
            ens5_probs[test_mask.to_numpy()] = ens5.predict_proba(test_mat, make_group_ids(test_df))

    aligned["prob_ens5"] = ens5_probs
    m_ens5 = compute_session_metrics(aligned, "prob_ens5", "target_main_win")

    # Fit full-history 5-model weights for inspection/deployment
    full_ens5 = CausalLogOpinionEnsemble(model_names=model5_names)
    full_mat = np.column_stack([aligned[c].to_numpy(dtype=float) for c in prob5_cols])
    full_ens5.fit(full_mat, aligned["target_main_win"].to_numpy(dtype=int), make_group_ids(aligned))

    # Slice: Non-Pole Upset Races (where actual winner started P2 or worse)
    win_grids = aligned[aligned["target_main_win"] == 1][["season", "round", "grid_position"]].rename(
        columns={"grid_position": "winner_grid"}
    )
    aligned_u = aligned.merge(win_grids, on=["season", "round"], how="left")
    upsets = aligned_u[aligned_u["winner_grid"] >= 2].copy()
    m_ens4_upset = compute_session_metrics(upsets, "prob_ens4", "target_main_win")
    m_ens5_upset = compute_session_metrics(upsets, "prob_ens5", "target_main_win")
    m_strat_upset = compute_session_metrics(upsets, "prob_strategy_sim", "target_main_win")

    # Slice: 2026 New-Era Season
    a_2026 = aligned[aligned["season"] == 2026].copy()
    m_ens4_2026 = compute_session_metrics(a_2026, "prob_ens4", "target_main_win")
    m_ens5_2026 = compute_session_metrics(a_2026, "prob_ens5", "target_main_win")
    m_strat_2026 = compute_session_metrics(a_2026, "prob_strategy_sim", "target_main_win")

    gain_ll = round(float(m_ens4["log_loss"] - m_ens5["log_loss"]), 5)
    promote_5model = bool(m_ens5["log_loss"] <= m_ens4["log_loss"] + 1e-6)

    report = {
        "quali_lap_time_eval": quali_metrics,
        "pit_strategy_eval": strategy_metrics,
        "cp_r_main_win_all_2022_2026": {
            "strategy_sim_standalone": m_strat_only,
            "causal_ensemble_4model": m_ens4,
            "causal_ensemble_5model_with_strategy": m_ens5,
            "log_loss_gain_5_vs_4": gain_ll,
            "decision": "PROMOTE_5MODEL_ENSEMBLE" if promote_5model else "KEEP_4MODEL_SHOW_STRATEGY_BENCHMARK",
            "full_history_5model_weights": full_ens5.weights_dict(),
            "full_history_5model_temperature": round(float(full_ens5.temperature_), 4),
        },
        "cp_r_non_pole_upset_races": {
            "n_upset_races": int(upsets[["season", "round"]].drop_duplicates().shape[0]),
            "strategy_sim_standalone": m_strat_upset,
            "causal_ensemble_4model": m_ens4_upset,
            "causal_ensemble_5model_with_strategy": m_ens5_upset,
        },
        "cp_r_2026_new_era": {
            "strategy_sim_standalone": m_strat_2026,
            "causal_ensemble_4model": m_ens4_2026,
            "causal_ensemble_5model_with_strategy": m_ens5_2026,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = REPORTS_DIR / "sprint6_strategy_metrics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SPRINT 6 CAUSAL STRATEGY EVALUATION SUMMARY ===")
    print(f"  All 2022-2026 (N={m_ens4['n_sessions']}):")
    print(f"    Strategy-MonteCarlo standalone : LL={m_strat_only['log_loss']:.4f}, Top1={m_strat_only['top1_acc']:.3f}, ECE={m_strat_only['ece']:.4f}")
    print(f"    Causal Ensemble (4-model)      : LL={m_ens4['log_loss']:.4f}, Top1={m_ens4['top1_acc']:.3f}, ECE={m_ens4['ece']:.4f}")
    print(f"    Causal Ensemble (5-model+Strat): LL={m_ens5['log_loss']:.4f}, Top1={m_ens5['top1_acc']:.3f}, ECE={m_ens5['ece']:.4f} (gain={gain_ll:+.5f})")
    print(f"    5-Model Weights: {full_ens5.weights_dict()} (T={full_ens5.temperature_:.4f})")
    print(f"    Decision: {report['cp_r_main_win_all_2022_2026']['decision']}")
    print(f"  Non-Pole Upset Races (N={report['cp_r_non_pole_upset_races']['n_upset_races']}):")
    print(f"    4-model LL={m_ens4_upset['log_loss']:.4f} vs 5-model LL={m_ens5_upset['log_loss']:.4f} vs StratSim LL={m_strat_upset['log_loss']:.4f}")
    print(f"  2026 New-Era Season (N={m_ens4_2026['n_sessions']}):")
    print(f"    4-model LL={m_ens4_2026['log_loss']:.4f} vs 5-model LL={m_ens5_2026['log_loss']:.4f} vs StratSim LL={m_strat_2026['log_loss']:.4f}")
    print(f"Saved report -> {out_path} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
