"""Live 2027 F1 Inference Engine & CLI (`python -m f1_predictor.predict_2027`).

Consumes the promoted Sprint 4 multi-family Causal-Ensemble production bundle
(``models/sprint4_production_bundle.pkl``) across all 6 task-checkpoints:
- ``CP-0_main_pole`` / ``CP-0_main_win`` (Pre-Weekend)
- ``CP-S1_sprint_pole`` (Sprint Weekend Post-FP1)
- ``CP-S2_sprint_win`` (Sprint Weekend Post-SQ, using Pooled Main+Sprint Transfer)
- ``CP-Q_main_pole`` (Pre-Main Qualifying)
- ``CP-R_main_win`` (Pre-Main Race)

Supports 3 operational modes + live What-If scenario overrides:
1. ``pre-season-2027``: Forecasts 2027 Round 1+ using end-of-2026 Bayesian state +
   official **2027 Moderate Powertrain/Energy-Split Reset** + ``data/external/lineup_2027.csv``.
2. ``replay``: Runs live checkpoint inference on any historical/2026 weekend (supports
   single checkpoint or ``--all-checkpoints`` weekend progression tracking).
3. ``live``: Weekly 2027 workflow (`ingest latest sessions -> rebuild Gold store ->
   auto-detect latest checkpoint -> export visual prediction card + SHAP briefing`).

What-If Scenario Overrides:
- ``--grid-penalty VER:+5 RUS:+10``: Applies PU/gearbox grid drop & recalculates
  ``grid_position``, ``grid_penalty_places``, ``grid_x_overtaking_diff``, and
  ``grid_x_overtaking_x_wet`` on the fly!
- ``--force-wet``: Simulates wet-weather weekend/race conditions.
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from f1_predictor.features.bayesian_ratings import (
    RegimeResetConfig,
    compute_bayesian_ratings,
    project_season_start_priors,
)
from f1_predictor.features.build_dataset import (
    CHECKPOINT_OUTPUT_FILES,
    build_and_save_feature_store,
    build_weekend_roster,
    load_silver_bundle,
)
from f1_predictor.features.session_pace import extract_session_pace_features
from f1_predictor.models.baselines import (
    HeuristicListwiseBaseline,
    PlackettLuceConfig,
    PlackettLuceModel,
    group_softmax,
    make_group_ids,
)
from f1_predictor.models.listwise_gbdt import ListwiseGBDTConfig, ListwiseLightGBMModel
from f1_predictor.models.pooled_sprint import (
    build_pooled_sprint_pole_dataset,
    build_pooled_sprint_win_dataset,
)
from f1_predictor.models.set_ranker import NeuralSetRankerModel, SetRankerConfig
from f1_predictor.reporting import (
    PredictionExportPaths,
    build_prediction_output_dir,
    export_prediction_card,
)
from f1_predictor.strategy import (
    QualiTimePredictionSummary,
    RaceStrategyForecast,
    extract_weekend_physics,
    predict_qualifying_lap_times,
    simulate_race_strategy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EXT_DIR = PROJECT_ROOT / "data" / "external"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_BUNDLE_PATH = MODELS_DIR / "sprint4_production_bundle.pkl"
DEFAULT_LINEUP_2027 = EXT_DIR / "lineup_2027.csv"
DEFAULT_PREDICTIONS_DIR = PROJECT_ROOT / "reports" / "predictions"

TASK_METADATA: dict[str, dict[str, str]] = {
    "CP-0_main_pole": {"checkpoint": "CP-0", "target_label": "Main Pole Position", "file": CHECKPOINT_OUTPUT_FILES["CP-0"]},
    "CP-0_main_win": {"checkpoint": "CP-0", "target_label": "Main Race Winner", "file": CHECKPOINT_OUTPUT_FILES["CP-0"]},
    "CP-S1_sprint_pole": {"checkpoint": "CP-S1", "target_label": "Sprint Pole Position", "file": CHECKPOINT_OUTPUT_FILES["CP-S1"]},
    "CP-S2_sprint_win": {"checkpoint": "CP-S2", "target_label": "Sprint Race Winner", "file": CHECKPOINT_OUTPUT_FILES["CP-S2"]},
    "CP-Q_main_pole": {"checkpoint": "CP-Q", "target_label": "Main Pole Position", "file": CHECKPOINT_OUTPUT_FILES["CP-Q"]},
    "CP-R_main_win": {"checkpoint": "CP-R", "target_label": "Main Race Winner", "file": CHECKPOINT_OUTPUT_FILES["CP-R"]},
}


# Verified causal 5-model Strategy-Integrated Ensemble weights for CP-R_main_win
# Promoted by expanding-window 2022-2026 backtest: LL 1.2140 -> 1.1878 (+0.0262 gain, -0.104 on upsets)
STRATEGY_CPR_ENSEMBLE_WEIGHTS: dict[str, float] = {
    "Heuristic": 0.1433,
    "Plackett-Luce": 0.2979,
    "Listwise-LGBM": 0.3972,
    "Neural-SetRanker": 0.0000,
    "Strategy-MonteCarlo": 0.1616,
}
STRATEGY_CPR_ENSEMBLE_TEMP: float = 0.8622


@functools.lru_cache(maxsize=2)
def _load_cached_silver_and_circuits(raw_dir_str: str, ext_dir_str: str) -> tuple[object, pd.DataFrame]:
    silver = load_silver_bundle(Path(raw_dir_str))
    circuits_df = pd.read_csv(Path(ext_dir_str) / "circuits.csv")
    return silver, circuits_df


def _allowed_sessions_for_checkpoint(task_name: str, is_sprint: bool) -> tuple[str, ...]:
    if task_name.startswith("CP-0"):
        return ()
    if task_name.startswith("CP-S1"):
        return ("FP1",)
    if task_name.startswith("CP-S2"):
        return ("FP1", "SQ")
    if task_name.startswith("CP-Q"):
        return ("FP1", "SQ", "S") if is_sprint else ("FP1", "FP2", "FP3")
    # CP-R
    return ("FP1", "SQ", "S", "Q") if is_sprint else ("FP1", "FP2", "FP3", "Q")


def compute_weekend_strategy_and_quali(
    session_df: pd.DataFrame,
    task_name: str,
    *,
    raw_dir: Path = RAW_DIR,
    ext_dir: Path = EXT_DIR,
    force_wet: bool = False,
) -> tuple[RaceStrategyForecast, QualiTimePredictionSummary]:
    """Run strictly causal Quali Lap-Time + Monte Carlo Pit Strategy & Pace simulation."""
    silver, circuits_df = _load_cached_silver_and_circuits(str(raw_dir.resolve()), str(ext_dir.resolve()))
    season_i = int(session_df["season"].iloc[0])
    rnd_i = int(session_df["round"].iloc[0])
    ev_name = str(session_df["event_name"].iloc[0]) if "event_name" in session_df.columns else f"Round {rnd_i}"
    is_sprint = bool(session_df["is_sprint_weekend"].iloc[0]) if "is_sprint_weekend" in session_df.columns else False
    is_wet = bool(force_wet) or (
        bool(session_df["any_wet_weekend_session"].iloc[0])
        if "any_wet_weekend_session" in session_df.columns and pd.notna(session_df["any_wet_weekend_session"].iloc[0])
        else False
    )
    allowed_sessions = _allowed_sessions_for_checkpoint(task_name, is_sprint)

    quali_summary = predict_qualifying_lap_times(
        checkpoint_frame=session_df,
        laps_df=silver.laps,  # type: ignore[attr-defined]
        session_results_df=silver.session_results,  # type: ignore[attr-defined]
        events_df=silver.events,  # type: ignore[attr-defined]
        target_season=season_i,
        target_round=rnd_i,
        event_name=ev_name,
        allowed_weekend_sessions=allowed_sessions,
        is_wet=is_wet,
    )
    physics_bundle = extract_weekend_physics(
        checkpoint_frame=session_df,
        laps_df=silver.laps,  # type: ignore[attr-defined]
        events_df=silver.events,  # type: ignore[attr-defined]
        weather_df=silver.weather,  # type: ignore[attr-defined]
        circuits_df=circuits_df,
        target_season=season_i,
        target_round=rnd_i,
        event_name=ev_name,
        allowed_weekend_sessions=allowed_sessions,
        is_wet=is_wet,
    )
    strategy_fc = simulate_race_strategy(physics_bundle, quali_summary=quali_summary, n_sims=1200, seed=42)
    return strategy_fc, quali_summary


@dataclass
class CheckpointForecast:
    """Structured output of predicting a single race-weekend checkpoint."""

    task_name: str
    predictions: pd.DataFrame
    shap_by_driver: dict[str, pd.Series]
    metadata: dict[str, object]
    strategy_forecast: RaceStrategyForecast | None = None
    quali_summary: QualiTimePredictionSummary | None = None


def load_production_bundle(bundle_path: Path = DEFAULT_BUNDLE_PATH) -> dict[str, dict]:
    """Load the fitted Sprint 4 multi-family production bundle."""
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Production bundle not found at {bundle_path}. Run `scripts/run_sprint4_experiments.py` first."
        )
    with bundle_path.open("rb") as fh:
        return pickle.load(fh)


def parse_grid_penalties(specs: Sequence[str] | None) -> dict[str, int]:
    """Parse CLI specs like ``['VER:+5', 'RUS:10']`` into ``{'VER': 5, 'RUS': 10}``."""
    penalties: dict[str, int] = {}
    if not specs:
        return penalties
    for item in specs:
        if ":" not in item:
            raise ValueError(f"Invalid grid penalty spec '{item}'. Expected format DRIVER:+N (e.g. VER:+5).")
        drv, drop_str = item.split(":", 1)
        penalties[drv.strip().upper()] = int(drop_str.strip().replace("+", ""))
    return penalties


def apply_what_if_overrides(
    session_df: pd.DataFrame,
    *,
    grid_penalties: Mapping[str, int] | None = None,
    force_wet: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Apply live What-If overrides (grid penalties & wet-weather toggle) cleanly."""
    df = session_df.copy().reset_index(drop=True)
    tags: list[str] = []

    if force_wet:
        df["any_wet_weekend_session"] = 1
        tags.append("Wet Forecast Override")

    if grid_penalties:
        grid_col = (
            "grid_position"
            if "grid_position" in df.columns and df["grid_position"].notna().any()
            else (
                "sprint_grid_position"
                if "sprint_grid_position" in df.columns and df["sprint_grid_position"].notna().any()
                else None
            )
        )
        if grid_col is not None:
            # Apply requested grid drops and re-rank cleanly to preserve 1..N grid slots
            base_pos = pd.to_numeric(df[grid_col], errors="coerce").fillna(len(df)).to_numpy(dtype=float)
            sort_key = base_pos.copy()
            for idx, drv in enumerate(df["driver"].astype(str).str.upper()):
                if drv in grid_penalties:
                    drop = int(grid_penalties[drv])
                    # Add tiny epsilon (0.5) so penalized driver settles behind cars moving up
                    sort_key[idx] = min(float(len(df)), base_pos[idx] + drop) + 0.5
                    if "grid_penalty_places" in df.columns:
                        df.loc[idx, "grid_penalty_places"] = float(
                            pd.to_numeric(df.loc[idx, "grid_penalty_places"], errors="coerce") or 0.0
                        ) + drop
            new_order = np.argsort(sort_key, kind="mergesort")
            new_grid = np.empty(len(df), dtype=float)
            new_grid[new_order] = np.arange(1, len(df) + 1, dtype=float)
            df[grid_col] = new_grid

            # Recompute non-linear grid × overtaking × wet interactions
            ot_score = pd.to_numeric(df.get("overtaking_difficulty_score", 0.5), errors="coerce").fillna(0.5)
            wet_flag = pd.to_numeric(df.get("any_wet_weekend_session", 0), errors="coerce").fillna(0.0)
            if "grid_x_overtaking_diff" in df.columns:
                df["grid_x_overtaking_diff"] = df[grid_col] * ot_score
            if "grid_x_overtaking_x_wet" in df.columns:
                df["grid_x_overtaking_x_wet"] = df[grid_col] * ot_score * wet_flag
            pen_str = ", ".join(f"{k}+{v}" for k, v in grid_penalties.items())
            tags.append(f"Grid Penalty ({pen_str})")
    elif force_wet:
        # Update wet interaction even without grid penalties
        grid_col = (
            "grid_position"
            if "grid_position" in df.columns and df["grid_position"].notna().any()
            else ("sprint_grid_position" if "sprint_grid_position" in df.columns else None)
        )
        if grid_col is not None and "grid_x_overtaking_x_wet" in df.columns:
            ot_score = pd.to_numeric(df.get("overtaking_difficulty_score", 0.5), errors="coerce").fillna(0.5)
            df["grid_x_overtaking_x_wet"] = pd.to_numeric(df[grid_col], errors="coerce") * ot_score * 1.0

    scenario_desc = " + ".join(tags) if tags else "Baseline (Actual/Forecast)"
    return df, scenario_desc


def _harmonize_for_pooled_sprint(session_df: pd.DataFrame, task_name: str) -> pd.DataFrame:
    """Align live Sprint checkpoint DataFrame onto the Sprint 4 Pooled Transfer schema."""
    df = session_df.copy()
    df["is_sprint_session"] = 1.0
    if task_name == "CP-S2_sprint_win":
        rename_map = {
            "sprint_grid_position": "unified_grid_position",
            "sq_position": "unified_quali_position",
            "sq_gap_to_pole_pct": "unified_quali_gap_pct",
            "reached_sq3": "unified_reached_q3",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def _apply_calibrators(
    df: pd.DataFrame,
    raw_logits: np.ndarray,
    temp_scaler: object | None,
    dnf_adjuster: object | None,
) -> np.ndarray:
    gids = make_group_ids(df)
    if temp_scaler is not None:
        p = temp_scaler.transform_proba(raw_logits, gids)
    else:
        p = group_softmax(raw_logits, gids, temperature=1.0)
    if dnf_adjuster is not None:
        p = dnf_adjuster.transform(df, p)
    # Guarantee exact group normalization to 1.0
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return p / float(np.sum(p))


def predict_checkpoint(
    session_df: pd.DataFrame,
    task_name: str,
    bundle: Mapping[str, dict],
    *,
    grid_penalties: Mapping[str, int] | None = None,
    force_wet: bool = False,
    include_strategy: bool = True,
) -> CheckpointForecast:
    """Run promoted Causal-Ensemble (5-model with Strategy Monte Carlo on CP-R) + exact TreeSHAP."""
    if task_name not in bundle:
        raise ValueError(f"Unknown task `{task_name}`. Valid tasks: {sorted(bundle.keys())}")
    if session_df.empty:
        raise ValueError(f"Empty session_df provided for `{task_name}`.")

    df, scenario_desc = apply_what_if_overrides(
        session_df, grid_penalties=grid_penalties, force_wet=force_wet
    )
    task_art = bundle[task_name]
    is_sprint = task_name.startswith("CP-S")

    # 1. Compute calibrated probabilities from all 4 diverse base families
    p_heu = task_art["heuristic"].predict_proba(df)

    if is_sprint:
        df_pool = _harmonize_for_pooled_sprint(df, task_name)
        p_pl = _apply_calibrators(
            df_pool,
            task_art["pooled_plackett_luce"].predict_logits(df_pool),
            task_art.get("pooled_plackett_luce_temp"),
            task_art.get("pooled_plackett_luce_dnf"),
        )
        lgb_model = task_art["pooled_listwise_lgbm"]
        p_lgb = _apply_calibrators(
            df_pool,
            lgb_model.predict_logits(df_pool),
            task_art.get("pooled_listwise_lgbm_temp"),
            task_art.get("pooled_listwise_lgbm_dnf"),
        )
        p_sr = _apply_calibrators(
            df_pool,
            task_art["pooled_set_ranker"].predict_logits(df_pool),
            task_art.get("pooled_set_ranker_temp"),
            task_art.get("pooled_set_ranker_dnf"),
        )
        shap_input = df_pool
    else:
        p_pl = _apply_calibrators(
            df,
            task_art["plackett_luce"].predict_logits(df),
            task_art.get("plackett_luce_temp"),
            task_art.get("plackett_luce_dnf"),
        )
        lgb_model = task_art["listwise_lgbm"]
        p_lgb = _apply_calibrators(
            df,
            lgb_model.predict_logits(df),
            task_art.get("temperature_scaler"),
            task_art.get("dnf_adjuster"),
        )
        p_sr = _apply_calibrators(
            df,
            task_art["set_ranker"].predict_logits(df),
            task_art.get("set_ranker_temp"),
            task_art.get("set_ranker_dnf"),
        )
        shap_input = df

    # 2. Combine via fitted Causal Log-Opinion Pool Ensemble (in exact model_names order!)
    ens = task_art["ensemble"]
    base_lookup = {
        "Heuristic": p_heu,
        "Plackett-Luce": p_pl,
        "Pooled-PlackettLuce": p_pl,
        "Listwise-LGBM": p_lgb,
        "Pooled-ListwiseLGBM": p_lgb,
        "Neural-SetRanker": p_sr,
        "Pooled-SetRanker": p_sr,
    }
    prob_mat = np.column_stack([base_lookup[m] for m in ens.model_names])
    p_ens = ens.predict_proba(prob_mat, make_group_ids(df))
    p_ens = p_ens / float(np.sum(p_ens))
    active_weights: dict[str, float] = dict(ens.weights_dict())
    active_temp = float(ens.temperature_)
    promoted_name = str(task_art.get("promotion", {}).get("promoted_model", "Causal-Ensemble"))

    # 2b. Compute causal Strategy Monte Carlo + Quali Lap-Time projection
    strategy_fc: RaceStrategyForecast | None = None
    quali_summary: QualiTimePredictionSummary | None = None
    p_sim: np.ndarray | None = None
    if include_strategy:
        try:
            strategy_fc, quali_summary = compute_weekend_strategy_and_quali(
                df, task_name, force_wet=force_wet
            )
            sim_lookup = {
                str(r["driver"]): float(r["prob_strategy_sim"])
                for _, r in strategy_fc.driver_strategies.iterrows()
            }
            p_sim = np.array([sim_lookup.get(str(d), 1.0 / len(df)) for d in df["driver"]], dtype=np.float64)
            p_sim = np.clip(p_sim, 1e-6, 1.0)
            p_sim = p_sim / float(np.sum(p_sim))

            # Promote causal 5-model Strategy-Integrated Ensemble on CP-R_main_win
            if task_name == "CP-R_main_win":
                w_vec = np.array(
                    [
                        STRATEGY_CPR_ENSEMBLE_WEIGHTS["Heuristic"],
                        STRATEGY_CPR_ENSEMBLE_WEIGHTS["Plackett-Luce"],
                        STRATEGY_CPR_ENSEMBLE_WEIGHTS["Listwise-LGBM"],
                        STRATEGY_CPR_ENSEMBLE_WEIGHTS["Neural-SetRanker"],
                        STRATEGY_CPR_ENSEMBLE_WEIGHTS["Strategy-MonteCarlo"],
                    ],
                    dtype=np.float64,
                )
                w_vec = w_vec / float(np.sum(w_vec))
                mat5 = np.column_stack([p_heu, p_pl, p_lgb, p_sr, p_sim])
                blended_logits = np.log(np.clip(mat5, 1e-6, 1.0)) @ w_vec
                p_ens = group_softmax(blended_logits, make_group_ids(df), temperature=STRATEGY_CPR_ENSEMBLE_TEMP)
                p_ens = p_ens / float(np.sum(p_ens))
                active_weights = dict(STRATEGY_CPR_ENSEMBLE_WEIGHTS)
                active_temp = STRATEGY_CPR_ENSEMBLE_TEMP
                promoted_name = "Causal-Ensemble (5-Model + Strategy)"
        except Exception:
            strategy_fc, quali_summary, p_sim = None, None, None

    # 3. Compute exact native TreeSHAP attributions per driver
    shap_df = lgb_model.compute_shap_values(shap_input)
    shap_by_driver: dict[str, pd.Series] = {}
    if not shap_df.empty:
        feat_cols = [c for c in shap_df.columns if c != "shap_bias"]
        for i, drv in enumerate(df["driver"].astype(str)):
            shap_by_driver[drv] = shap_df.loc[i, feat_cols]

    # 4. Assemble clean sorted prediction DataFrame
    keep_cols = [
        c
        for c in (
            "season",
            "round",
            "driver",
            "team_name",
            "grid_position",
            "sprint_grid_position",
            "total_race_mu",
            "total_quali_mu",
            "q_gap_to_pole_pct",
            "best_quali_sim_gap_pct",
        )
        if c in df.columns
    ]
    out = df[keep_cols].copy()
    out["prob_heuristic"] = p_heu
    out["prob_plackett_luce"] = p_pl
    out["prob_listwise_lgbm"] = p_lgb
    out["prob_set_ranker"] = p_sr
    if p_sim is not None:
        out["prob_strategy_sim"] = p_sim
    out["ensemble_prob"] = p_ens
    out = out.sort_values("ensemble_prob", ascending=False).reset_index(drop=True)

    meta = {
        "season": int(df["season"].iloc[0]),
        "round": int(df["round"].iloc[0]),
        "event_name": str(df["event_name"].iloc[0]) if "event_name" in df.columns else f"Round {int(df['round'].iloc[0])}",
        "event_format": str(df["event_format"].iloc[0]) if "event_format" in df.columns else "conventional",
        "task_name": task_name,
        "checkpoint": TASK_METADATA[task_name]["checkpoint"],
        "target_label": TASK_METADATA[task_name]["target_label"],
        "promoted_model": promoted_name,
        "ensemble_weights": active_weights,
        "ensemble_temperature": active_temp,
        "n_drivers": int(len(out)),
        "scenario": scenario_desc,
    }
    return CheckpointForecast(
        task_name=task_name,
        predictions=out,
        shap_by_driver=shap_by_driver,
        metadata=meta,
        strategy_forecast=strategy_fc,
        quali_summary=quali_summary,
    )


def build_preseason_2027_cp0_frame(
    *,
    event_name: str = "Australian Grand Prix",
    round_number: int = 1,
    is_sprint_weekend: bool = False,
    lineup_csv: Path = DEFAULT_LINEUP_2027,
    raw_dir: Path = RAW_DIR,
    ext_dir: Path = EXT_DIR,
    proc_dir: Path = PROC_DIR,
) -> pd.DataFrame:
    """Build an exact ``CP-0`` feature frame for 2027 Round 1 using Moderate Reset priors.

    Combines:
    - End-of-2026 Kalman Bayesian state projected into 2027 with ``RegimeResetConfig``
      (Moderate Powertrain/Energy-Split Reset: car decay=0.70, noise=0.55).
    - Latest historical rolling EWMA, circuit affinity, & reliability priors carried
      forward strictly causally from ``features_cp0_preweekend.parquet`` (2026 end).
    - Circuit profile metadata from ``data/external/circuits.csv``.
    """
    lineup_df = pd.read_csv(lineup_csv)
    lineup = list(
        lineup_df[["driver", "team_name"]].itertuples(index=False, name=None)
    )

    state_cache = MODELS_DIR / "bayesian_state_2026.pkl"
    if state_cache.exists():
        with state_cache.open("rb") as fh:
            q_model, r_model = pickle.load(fh)
    else:
        bundle = load_silver_bundle(raw_dir, ext_dir)
        roster = build_weekend_roster(bundle.session_results)
        pace = extract_session_pace_features(bundle.session_results, bundle.laps, bundle.weather)
        _, q_model, r_model = compute_bayesian_ratings(pace, roster, config=RegimeResetConfig())
        state_cache.parent.mkdir(parents=True, exist_ok=True)
        with state_cache.open("wb") as fh:
            pickle.dump((q_model, r_model), fh)

    priors_2027 = project_season_start_priors(q_model, r_model, 2027, lineup)

    # Circuit metadata lookup
    circuits = pd.read_csv(ext_dir / "circuits.csv")
    c_match = circuits.loc[circuits["event_name"].str.lower() == event_name.strip().lower()]
    if c_match.empty:
        c_row = circuits.iloc[0]
    else:
        c_row = c_match.iloc[0]

    # Pull latest historical EWMA, reliability, & wet-skill columns from end of 2026 CP-0
    cp0_hist = pd.read_parquet(proc_dir / CHECKPOINT_OUTPUT_FILES["CP-0"])
    cp0_hist = cp0_hist.sort_values(["season", "round"])
    latest_drv = (
        cp0_hist.groupby("driver", as_index=False)
        .last()[
            [
                "driver",
                "driver_career_starts",
                "driver_ewma_finish_3",
                "driver_ewma_finish_5",
                "driver_ewma_quali_3",
                "driver_ewma_quali_5",
                "driver_incident_dnf_rate_eb",
                "driver_overall_dnf_rate_eb",
                "driver_wet_skill_delta",
            ]
        ]
    )
    latest_team = (
        cp0_hist.groupby("team_name", as_index=False)
        .last()[["team_name", "team_mech_dnf_rate_eb"]]
    )
    # Historical circuit affinity & SC rate for target circuit
    c_key = str(c_row["circuit_key"])
    c_hist = cp0_hist.loc[cp0_hist["circuit_key"] == c_key]
    sc_rate = float(c_hist["circuit_sc_rate_eb"].iloc[-1]) if not c_hist.empty else 0.45
    drv_aff = (
        c_hist.groupby("driver", as_index=False)["driver_circuit_affinity_eb"].last()
        if not c_hist.empty
        else pd.DataFrame(columns=["driver", "driver_circuit_affinity_eb"])
    )
    team_aff = (
        c_hist.groupby("team_name", as_index=False)["team_circuit_affinity_eb"].last()
        if not c_hist.empty
        else pd.DataFrame(columns=["team_name", "team_circuit_affinity_eb"])
    )

    df = priors_2027.copy()
    df["season"] = 2027
    df["round"] = int(round_number)
    df["event_name"] = str(c_row["event_name"])
    df["event_format"] = "sprint_qualifying" if is_sprint_weekend else "conventional"
    df["is_sprint_weekend"] = bool(is_sprint_weekend)
    df["circuit_key"] = c_key
    df["circuit_type"] = str(c_row["circuit_type"])
    df["power_vs_downforce"] = str(c_row["power_vs_downforce"])
    df["overtaking_difficulty"] = str(c_row["overtaking_difficulty"])
    df["overtaking_difficulty_score"] = float(c_row["overtaking_difficulty_score"])
    df["lap_length_km"] = float(c_row["lap_length_km"])

    df = df.merge(latest_drv, on="driver", how="left")
    df = df.merge(latest_team, on="team_name", how="left")
    df = df.merge(drv_aff, on="driver", how="left")
    df = df.merge(team_aff, on="team_name", how="left")

    # Sensible neutral defaults for any brand-new 2027 rookie/entrant
    defaults = {
        "driver_career_starts": 0.0,
        "driver_ewma_finish_3": 12.0,
        "driver_ewma_finish_5": 12.0,
        "driver_ewma_quali_3": 12.0,
        "driver_ewma_quali_5": 12.0,
        "driver_circuit_affinity_eb": 0.0,
        "team_circuit_affinity_eb": 0.0,
        "team_mech_dnf_rate_eb": 0.08,
        "driver_incident_dnf_rate_eb": 0.05,
        "driver_overall_dnf_rate_eb": 0.13,
        "driver_wet_skill_delta": 0.0,
    }
    for col, val in defaults.items():
        df[col] = df[col].fillna(val)

    df["circuit_sc_rate_eb"] = sc_rate
    df["n_drivers_in_session"] = int(len(df))
    df["season_era"] = "2026_active_aero_hybrid"
    df["is_post_2026_era"] = 1
    df["round_of_season"] = int(round_number)
    df["checkpoint_stage"] = "CP-0"
    df["is_split_parc_ferme_cp"] = 0
    # Zero weekend telemetry at CP-0
    for nan_col in (
        "best_quali_sim_gap_pct",
        "best_quali_sim_zscore",
        "best_quali_sim_teammate_delta_pct",
        "long_run_pace_gap_pct",
        "long_run_pace_zscore",
        "tyre_deg_slope_s_per_lap",
        "speed_st_zscore",
        "straight_to_corner_zscore",
        "latest_track_temp",
        "latest_air_temp",
    ):
        df[nan_col] = np.nan
    df["n_practice_laps_completed"] = 0
    df["n_clean_laps_completed"] = 0
    df["n_sessions_completed"] = 0
    df["any_wet_weekend_session"] = 0
    df["driver_missed_fp1_rookie"] = 0
    return df


def detect_available_tasks_for_round(
    season: int, round_number: int, proc_dir: Path = PROC_DIR
) -> list[str]:
    """Return ordered list of all tasks available in Gold Feature Store for ``(season, round)``."""
    available: list[str] = []
    for task_name in (
        "CP-0_main_pole",
        "CP-0_main_win",
        "CP-S1_sprint_pole",
        "CP-S2_sprint_win",
        "CP-Q_main_pole",
        "CP-R_main_win",
    ):
        p = proc_dir / TASK_METADATA[task_name]["file"]
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["season", "round"])
        if not df.loc[(df["season"] == season) & (df["round"] == round_number)].empty:
            available.append(task_name)
    return available


def load_round_checkpoint_frame(
    season: int,
    round_number: int,
    task_name: str,
    proc_dir: Path = PROC_DIR,
) -> pd.DataFrame:
    """Load the exact Gold feature slice for ``(season, round, task_name)``."""
    p = proc_dir / TASK_METADATA[task_name]["file"]
    df = pd.read_parquet(p)
    sub = df.loc[(df["season"] == season) & (df["round"] == round_number)].copy()
    if sub.empty:
        raise ValueError(f"No feature rows found for {season} R{round_number:02d} in {p.name}.")
    return sub.reset_index(drop=True)


def print_forecast_summary(forecast: CheckpointForecast, top_n: int = 10) -> None:
    """Pretty-print prediction summary table to terminal."""
    m = forecast.metadata
    print("\n" + "=" * 86)
    print(f"F1 2027 PREDICTOR | {m['season']} R{m['round']:02d} {m['event_name']} | {m['task_name']} ({m['target_label']})")
    print(f"Promoted: {m['promoted_model']} | Grid: {m['n_drivers']} cars | Scenario: {m['scenario']}")
    print("=" * 86)
    cols = ["driver", "team_name", "ensemble_prob", "prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker"]
    if "grid_position" in forecast.predictions.columns:
        cols.insert(2, "grid_position")
    elif "sprint_grid_position" in forecast.predictions.columns:
        cols.insert(2, "sprint_grid_position")
    view = forecast.predictions[cols].head(top_n).copy()
    for c in ("ensemble_prob", "prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker"):
        view[c] = (view[c] * 100.0).round(1)
    view = view.rename(columns={
        "ensemble_prob": "Ens%",
        "prob_heuristic": "Heu%",
        "prob_plackett_luce": "PL%",
        "prob_listwise_lgbm": "LGBM%",
        "prob_set_ranker": "SetR%",
        "grid_position": "Grid",
        "sprint_grid_position": "SGrid",
    })
    print(view.to_string(index=False))


def fast_retrain_production_bundle(
    *,
    end_season: int = 2027,
    start_season: int = 2018,
    skip_ingest: bool = False,
    strict_before: tuple[int, int] | None = None,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    raw_dir: Path = RAW_DIR,
    ext_dir: Path = EXT_DIR,
    proc_dir: Path = PROC_DIR,
) -> Path:
    """Fast weekly retrain: ingest completed sessions -> rebuild Gold store -> refit base models.

    Refits all 4 base model families across all 6 task-checkpoints on 100% of completed
    labeled historical rounds (including newly completed rounds of ``end_season``), while
    preserving the validated OOF calibrators (TemperatureScaler, DNFProbabilityAdjuster)
    and promoted ``CausalLogOpinionEnsemble`` weights from the existing bundle.
    """
    import shutil
    import time

    t0 = time.perf_counter()
    if not skip_ingest:
        from f1_predictor.data.ingest import ingest_seasons

        print(f"[RETRAIN] Pulling latest completed sessions for season {end_season}...")
        ingest_seasons([end_season])

        print(f"[RETRAIN] Updating Bayesian State-Space & Gold Feature Store ({start_season}–{end_season})...")
        build_and_save_feature_store(
            start_season=start_season,
            end_season=end_season,
            raw_dir=raw_dir,
            ext_dir=ext_dir,
            out_dir=proc_dir,
        )
        # Refresh cached Bayesian Kalman state for instant pre-weekend projections
        silver = load_silver_bundle(raw_dir, ext_dir)
        roster = build_weekend_roster(silver.session_results)
        pace = extract_session_pace_features(silver.session_results, silver.laps, silver.weather)
        _, q_model, r_model = compute_bayesian_ratings(pace, roster, config=RegimeResetConfig())
        state_cache = MODELS_DIR / "bayesian_state_2026.pkl"
        state_cache.parent.mkdir(parents=True, exist_ok=True)
        with state_cache.open("wb") as fh:
            pickle.dump((q_model, r_model), fh)

    # Load existing bundle to retain OOF calibrators, ensemble weights, & promotion metadata
    existing_bundle = load_production_bundle(DEFAULT_BUNDLE_PATH)

    cp0 = pd.read_parquet(proc_dir / CHECKPOINT_OUTPUT_FILES["CP-0"])
    cp_q = pd.read_parquet(proc_dir / CHECKPOINT_OUTPUT_FILES["CP-Q"])
    cp_r = pd.read_parquet(proc_dir / CHECKPOINT_OUTPUT_FILES["CP-R"])
    cp_s1 = pd.read_parquet(proc_dir / CHECKPOINT_OUTPUT_FILES["CP-S1"])
    cp_s2 = pd.read_parquet(proc_dir / CHECKPOINT_OUTPUT_FILES["CP-S2"])

    def _causal_filter(df: pd.DataFrame) -> pd.DataFrame:
        if strict_before is None:
            return df
        s_lim, r_lim = strict_before
        return df.loc[(df["season"] < s_lim) | ((df["season"] == s_lim) & (df["round"] < r_lim))].copy()

    cp0, cp_q, cp_r, cp_s1, cp_s2 = (
        _causal_filter(cp0),
        _causal_filter(cp_q),
        _causal_filter(cp_r),
        _causal_filter(cp_s1),
        _causal_filter(cp_s2),
    )

    sr_cfg = SetRankerConfig(
        d_model=24,
        learning_rate=0.012,
        weight_decay=0.08,
        skip_l2=0.60,
        dropout=0.15,
        epochs=95,
        patience=16,
        random_state=42,
    )

    updated_bundle: dict[str, dict] = {}
    main_specs = [
        ("CP-0_main_pole", cp0, "target_main_pole"),
        ("CP-Q_main_pole", cp_q, "target_main_pole"),
        ("CP-0_main_win", cp0, "target_main_win"),
        ("CP-R_main_win", cp_r, "target_main_win"),
    ]
    for task_name, df, tcol in main_specs:
        labeled = df.loc[df[tcol].notna()].copy()
        n_rnds = int(labeled[["season", "round"]].drop_duplicates().shape[0])
        print(f"  [REFIT] {task_name:18s} on {n_rnds} labeled rounds (max season={int(labeled['season'].max())})...")
        prev = existing_bundle[task_name]
        updated_bundle[task_name] = {
            **prev,
            "heuristic": HeuristicListwiseBaseline(target_col=tcol).fit(labeled, tcol),
            "plackett_luce": PlackettLuceModel(PlackettLuceConfig(l2_penalty=1.5)).fit(labeled, tcol),
            "listwise_lgbm": ListwiseLightGBMModel(ListwiseGBDTConfig()).fit(labeled, tcol),
            "set_ranker": NeuralSetRankerModel(sr_cfg).fit(labeled, tcol),
        }

    pooled_s1, _ = build_pooled_sprint_pole_dataset(cp_q, cp_s1, sprint_weight=2.0, main_weight=1.0)
    pooled_s2, _ = build_pooled_sprint_win_dataset(cp_r, cp_s2, sprint_weight=2.0, main_weight=1.0)
    sprint_specs = [
        ("CP-S1_sprint_pole", pooled_s1, cp_s1, "target_pooled_pole", "target_sprint_pole"),
        ("CP-S2_sprint_win", pooled_s2, cp_s2, "target_pooled_win", "target_sprint_win"),
    ]
    for task_name, p_df, s_raw, p_tcol, orig_tcol in sprint_specs:
        s_labeled = s_raw.loc[s_raw[orig_tcol].notna()].copy()
        tr_full = p_df.copy()
        tr_full["round"] = tr_full["_pool_round"].astype(np.int64)
        tr_full = tr_full.drop(columns=["_orig_round", "_is_target_eval", "_pool_round"])
        n_pool = int(tr_full[["season", "round"]].drop_duplicates().shape[0])
        print(f"  [REFIT] {task_name:18s} on {n_pool} pooled Main+Sprint sessions...")
        prev = existing_bundle[task_name]
        updated_bundle[task_name] = {
            **prev,
            "heuristic": HeuristicListwiseBaseline(target_col=orig_tcol).fit(s_labeled, orig_tcol),
            "pooled_plackett_luce": PlackettLuceModel(PlackettLuceConfig(l2_penalty=1.5)).fit(
                tr_full.drop(columns=["sample_weight"], errors="ignore"), p_tcol
            ),
            "pooled_listwise_lgbm": ListwiseLightGBMModel(ListwiseGBDTConfig()).fit(
                tr_full, p_tcol, sample_weight_col="sample_weight"
            ),
            "pooled_set_ranker": NeuralSetRankerModel(sr_cfg).fit(
                tr_full, p_tcol, sample_weight_col="sample_weight"
            ),
        }

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    if bundle_path.exists():
        backup_path = bundle_path.with_suffix(".pkl.bak")
        shutil.copy2(bundle_path, backup_path)
    with bundle_path.open("wb") as fh:
        pickle.dump(updated_bundle, fh)

    print(f"[RETRAIN] Completed in {time.perf_counter()-t0:.1f}s -> saved {bundle_path}")
    return bundle_path


def main(argv: Sequence[str] | None = None) -> list[PredictionExportPaths]:
    parser = argparse.ArgumentParser(
        description="Live 2027 F1 Probabilistic Race & Pole Position Predictor CLI"
    )
    parser.add_argument(
        "--mode",
        choices=["pre-season-2027", "replay", "live", "retrain", "strategy"],
        default="pre-season-2027",
        help="Execution mode: pre-season-2027 forecast, historical replay, live weekly ingest+predict, fast retrain, or strategy briefing.",
    )
    parser.add_argument("--season", type=int, default=2027, help="Target season year.")
    parser.add_argument("--round", type=int, default=1, help="Target round number.")
    parser.add_argument(
        "--event",
        type=str,
        default="Australian Grand Prix",
        help="Circuit event name for pre-season-2027 mode (matched against circuits.csv).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="auto",
        help="Task name (CP-0_main_pole, CP-0_main_win, CP-S1_sprint_pole, CP-S2_sprint_win, CP-Q_main_pole, CP-R_main_win, auto, or all).",
    )
    parser.add_argument("--sprint", action="store_true", help="Flag event as Sprint Weekend in pre-season-2027 mode.")
    parser.add_argument("--lineup", type=Path, default=DEFAULT_LINEUP_2027, help="Path to 2027 lineup CSV.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH, help="Path to production model bundle.")
    parser.add_argument("--grid-penalty", nargs="*", default=None, help="What-If grid penalties, e.g. VER:+5 RUS:+10.")
    parser.add_argument("--force-wet", action="store_true", help="What-If wet-weather override.")
    parser.add_argument("--retrain", action="store_true", help="Also run fast causal retrain before predicting in live mode.")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip Fast-F1/OpenF1 ingest during retrain (refit on existing local data).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR, help="Root output directory for prediction cards.")
    args = parser.parse_args(argv)

    if args.mode == "retrain":
        fast_retrain_production_bundle(
            end_season=args.season,
            skip_ingest=args.skip_ingest,
            bundle_path=args.bundle,
        )
        return []

    if args.mode == "live":
        from f1_predictor.data.ingest import ingest_seasons

        print(f"[LIVE] Ingesting latest sessions for {args.season} (up to Round {args.round})...")
        rounds_to_pull = list(range(1, args.round + 1)) if args.retrain else [args.round]
        ingest_seasons([args.season], rounds=rounds_to_pull)
        print(f"[LIVE] Rebuilding Gold Feature Store through {args.season}...")
        build_and_save_feature_store(start_season=2018, end_season=args.season)
        if args.retrain:
            fast_retrain_production_bundle(
                end_season=args.season,
                skip_ingest=True,
                strict_before=(args.season, args.round),
                bundle_path=args.bundle,
            )

    bundle = load_production_bundle(args.bundle)
    penalties = parse_grid_penalties(args.grid_penalty)
    exported: list[PredictionExportPaths] = []

    if args.mode == "pre-season-2027":
        cp0_2027 = build_preseason_2027_cp0_frame(
            event_name=args.event,
            round_number=args.round,
            is_sprint_weekend=args.sprint,
            lineup_csv=args.lineup,
        )
        tasks_to_run = (
            ["CP-0_main_pole", "CP-0_main_win"]
            if args.task in ("auto", "all")
            else [args.task]
        )
        for tname in tasks_to_run:
            fc = predict_checkpoint(
                cp0_2027, tname, bundle, grid_penalties=penalties, force_wet=args.force_wet
            )
            print_forecast_summary(fc)
            sub_dir = build_prediction_output_dir(
                args.output_dir,
                season=2027,
                round_number=args.round,
                event_name=str(fc.metadata["event_name"]),
                task_name=tname,
                is_what_if=bool(penalties or args.force_wet),
            )
            paths = export_prediction_card(
                fc.predictions,
                fc.shap_by_driver,
                fc.metadata,
                sub_dir,
                strategy_forecast=fc.strategy_forecast,
                quali_summary=fc.quali_summary,
            )
            print(f"[EXPORTED] {paths.output_dir} (PDF: {paths.pdf_path.name})")
            exported.append(paths)
        return exported

    if args.mode == "strategy":
        avail = detect_available_tasks_for_round(args.season, args.round)
        if avail:
            tname = "CP-R_main_win" if "CP-R_main_win" in avail else avail[-1]
            frame = load_round_checkpoint_frame(args.season, args.round, tname)
        else:
            tname = "CP-0_main_win"
            frame = build_preseason_2027_cp0_frame(
                event_name=args.event,
                round_number=args.round,
                is_sprint_weekend=args.sprint,
                lineup_csv=args.lineup,
            )
        fc = predict_checkpoint(
            frame, tname, bundle, grid_penalties=penalties, force_wet=args.force_wet
        )
        print_forecast_summary(fc)
        if fc.strategy_forecast is not None:
            ph = fc.strategy_forecast.physics
            print(f"\n--- STRATEGY & PACE BRIEFING ({ph.race_laps} Laps | Pit Loss {ph.pit_lane_loss_sec:.1f}s | SC {ph.sc_vsc_race_prob*100:.0f}%) ---")
            print(fc.strategy_forecast.circuit_strategies[["rank", "strategy_name", "pit_window", "delta_to_best_sec", "sc_saving_sec"]].head(4).to_string(index=False))
            print("\n--- TOP-8 DRIVER PIT PLANS ---")
            print(fc.strategy_forecast.driver_strategies[["driver", "team_name", "grid_position", "recommended_strategy", "pit_window", "fresh_tyres_remaining", "prob_strategy_sim"]].head(8).to_string(index=False))
        if fc.quali_summary is not None:
            print(f"\n--- QUALI LAP-TIME PROJECTION ({fc.quali_summary.anchor_source}) ---")
            print(fc.quali_summary.predictions[["pred_quali_rank", "driver", "team_name", "pred_quali_formatted", "pred_quali_range", "pred_gap_to_pole_sec"]].head(8).to_string(index=False))
        sub_dir = build_prediction_output_dir(
            args.output_dir,
            season=int(fc.metadata["season"]),
            round_number=int(fc.metadata["round"]),
            event_name=str(fc.metadata["event_name"]),
            task_name=tname,
            is_what_if=bool(penalties or args.force_wet),
        )
        paths = export_prediction_card(
            fc.predictions,
            fc.shap_by_driver,
            fc.metadata,
            sub_dir,
            strategy_forecast=fc.strategy_forecast,
            quali_summary=fc.quali_summary,
        )
        print(f"[EXPORTED] {paths.output_dir} (PDF: {paths.pdf_path.name})")
        exported.append(paths)
        return exported

    # Replay or Live mode (reads Gold Feature Store for season/round)
    avail = detect_available_tasks_for_round(args.season, args.round)
    if not avail:
        raise ValueError(f"No Gold checkpoint rows found for {args.season} Round {args.round}.")

    if args.task == "all":
        tasks_to_run = avail
    elif args.task == "auto":
        tasks_to_run = [avail[-1]]  # Latest completed checkpoint for the weekend!
    else:
        tasks_to_run = [args.task]

    for tname in tasks_to_run:
        frame = load_round_checkpoint_frame(args.season, args.round, tname)
        fc = predict_checkpoint(
            frame, tname, bundle, grid_penalties=penalties, force_wet=args.force_wet
        )
        print_forecast_summary(fc)
        sub_dir = build_prediction_output_dir(
            args.output_dir,
            season=args.season,
            round_number=args.round,
            event_name=str(fc.metadata["event_name"]),
            task_name=tname,
            is_what_if=bool(penalties or args.force_wet),
        )
        paths = export_prediction_card(
            fc.predictions,
            fc.shap_by_driver,
            fc.metadata,
            sub_dir,
            strategy_forecast=fc.strategy_forecast,
            quali_summary=fc.quali_summary,
        )
        print(f"[EXPORTED] {paths.output_dir} (PDF: {paths.pdf_path.name})")
        exported.append(paths)

    return exported


if __name__ == "__main__":
    main()
