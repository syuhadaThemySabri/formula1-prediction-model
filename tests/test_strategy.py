"""Unit tests for Sprint 6 Strategy, Tyre Pace, Quali Lap-Time, & Editorial HTML-to-PDF Dossier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

from f1_predictor.predict_2027 import (
    RAW_DIR,
    EXT_DIR,
    build_preseason_2027_cp0_frame,
    compute_weekend_strategy_and_quali,
    load_production_bundle,
    load_round_checkpoint_frame,
    predict_checkpoint,
)
from f1_predictor.reporting import export_prediction_card
from f1_predictor.strategy import (
    format_lap_time,
    predict_lap_time_curve,
)


def test_format_lap_time_and_lap_curve_physics() -> None:
    assert format_lap_time(90.642) == "1:30.642"
    assert format_lap_time(76.005) == "1:16.005"
    assert format_lap_time(None) == "-"

    cp_r = load_round_checkpoint_frame(2026, 2, "CP-R_main_win")
    strat_fc, quali_sum = compute_weekend_strategy_and_quali(cp_r, "CP-R_main_win")

    # Circuit physics & legal dry strategies (at least 2 distinct dry compounds)
    assert strat_fc.physics.race_laps >= 40
    assert 15.0 <= strat_fc.physics.pit_lane_loss_sec <= 30.0
    assert len(strat_fc.strategy_plans) >= 4
    for plan in strat_fc.strategy_plans:
        assert len(set(plan.compounds_seq)) >= 2, f"Illegal dry strategy: {plan.compounds_seq}"
        assert plan.stints[0].start_lap == 1
        assert plan.stints[-1].end_lap == strat_fc.physics.race_laps

    # Monte Carlo probabilities strictly normalized to 1.0
    sim_sum = float(strat_fc.driver_strategies["prob_strategy_sim"].sum())
    assert abs(sim_sum - 1.0) < 1e-4

    # Lap-by-lap pace curve covers full race distance
    assert not strat_fc.lap_pace_traces.empty
    first_drv = strat_fc.driver_strategies.iloc[0]["driver"]
    drv_trace = strat_fc.lap_pace_traces[strat_fc.lap_pace_traces["driver"] == first_drv]
    assert len(drv_trace) == strat_fc.physics.race_laps

    # Qualifying lap time predictions have sane bounds & calibrated ordering (P10 < pred < P90)
    qdf = quali_sum.predictions
    assert len(qdf) == len(cp_r)
    assert (qdf["pred_quali_p10_sec"] < qdf["pred_quali_time_sec"]).all()
    assert (qdf["pred_quali_time_sec"] < qdf["pred_quali_p90_sec"]).all()
    assert 60.0 <= float(qdf["pred_quali_time_sec"].min()) <= 130.0


def test_5model_strategy_ensemble_and_session_specific_english_pdfs(tmp_path: Path) -> None:
    bundle = load_production_bundle()

    # 1. Main Race Dossier -> 5 pages (includes Pit Strategy + Detailed Lap-by-Lap Pace & Gap Telemetry)
    cp_r = load_round_checkpoint_frame(2026, 2, "CP-R_main_win")
    fc_r = predict_checkpoint(cp_r, "CP-R_main_win", bundle)
    assert fc_r.strategy_forecast is not None
    assert "prob_strategy_sim" in fc_r.predictions.columns
    assert "Strategy-MonteCarlo" in fc_r.metadata["ensemble_weights"]
    assert abs(float(fc_r.predictions["ensemble_prob"].sum()) - 1.0) < 1e-6

    paths_r = export_prediction_card(
        fc_r.predictions,
        fc_r.shap_by_driver,
        fc_r.metadata,
        tmp_path / "2026" / "R02_Chinese_Grand_Prix" / "CP-R_Main_Race_Winner",
        strategy_forecast=fc_r.strategy_forecast,
        quali_summary=fc_r.quali_summary,
    )
    reader_r = PdfReader(str(paths_r.pdf_path))
    assert len(reader_r.pages) == 5
    txt_r = "\n".join((pg.extract_text() or "") for pg in reader_r.pages)
    assert "\u2014" not in txt_r
    assert "lap-by-lap" in txt_r.lower()
    assert "pit window" in txt_r.lower()
    assert "parameter glossary" in txt_r.lower()
    assert "q3 cut-off" not in txt_r.lower(), "Main Race dossier should not contain Qualifying cut-off redundancy"

    md_r = paths_r.markdown_path.read_text(encoding="utf-8")
    assert "\u2014" not in md_r
    assert "Pit Stop Strategy" in md_r

    # 2. Qualifying Dossier -> 4 pages (Q1/Q2/Q3 Cut-Off Map & Intra-Team Duels, zero Pit-Stop redundancy)
    cp_q = load_round_checkpoint_frame(2026, 2, "CP-Q_main_pole")
    fc_q = predict_checkpoint(cp_q, "CP-Q_main_pole", bundle)
    paths_q = export_prediction_card(
        fc_q.predictions,
        fc_q.shap_by_driver,
        fc_q.metadata,
        tmp_path / "2026" / "R02_Chinese_Grand_Prix" / "CP-Q_Main_Pole",
        strategy_forecast=fc_q.strategy_forecast,
        quali_summary=fc_q.quali_summary,
    )
    reader_q = PdfReader(str(paths_q.pdf_path))
    assert len(reader_q.pages) == 4
    txt_q = "\n".join((pg.extract_text() or "") for pg in reader_q.pages)
    assert "\u2014" not in txt_q
    assert "q3 cut-off" in txt_q.lower()
    assert "intra-team" in txt_q.lower()
    assert "fia-legal dry stint timelines" not in txt_q.lower(), "Qualifying dossier should not contain race pit-stop Gantt"

    # 3. Sprint Race Dossier -> 4 pages (100 km Single-Stint Soft vs Medium Crossover, zero 56-lap pit stop)
    cp_s2 = load_round_checkpoint_frame(2026, 2, "CP-S2_sprint_win")
    fc_s2 = predict_checkpoint(cp_s2, "CP-S2_sprint_win", bundle)
    paths_s2 = export_prediction_card(
        fc_s2.predictions,
        fc_s2.shap_by_driver,
        fc_s2.metadata,
        tmp_path / "2026" / "R02_Chinese_Grand_Prix" / "CP-S2_Sprint_Winner",
        strategy_forecast=fc_s2.strategy_forecast,
        quali_summary=fc_s2.quali_summary,
    )
    reader_s2 = PdfReader(str(paths_s2.pdf_path))
    assert len(reader_s2.pages) == 4
    txt_s2 = "\n".join((pg.extract_text() or "") for pg in reader_s2.pages)
    assert "\u2014" not in txt_s2
    assert "single-stint" in txt_s2.lower()
    assert "mandatory pit stops" in txt_s2.lower()


def test_preseason_2027_strategy_works_without_2027_laps() -> None:
    cp0_2027 = build_preseason_2027_cp0_frame(event_name="Australian Grand Prix", round_number=1)
    strat_fc, quali_sum = compute_weekend_strategy_and_quali(cp0_2027, "CP-0_main_win")
    assert strat_fc.physics.race_laps == 58
    assert len(strat_fc.driver_strategies) == 22
    assert len(quali_sum.predictions) == 22
    assert abs(float(strat_fc.driver_strategies["prob_strategy_sim"].sum()) - 1.0) < 1e-4
