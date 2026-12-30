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


def test_5model_strategy_ensemble_and_4page_editorial_pdf_zero_em_dash(tmp_path: Path) -> None:
    bundle = load_production_bundle()
    cp_r = load_round_checkpoint_frame(2026, 2, "CP-R_main_win")
    fc = predict_checkpoint(cp_r, "CP-R_main_win", bundle)

    assert fc.strategy_forecast is not None
    assert fc.quali_summary is not None
    assert "prob_strategy_sim" in fc.predictions.columns
    assert "Strategy-MonteCarlo" in fc.metadata["ensemble_weights"]
    assert abs(float(fc.predictions["ensemble_prob"].sum()) - 1.0) < 1e-6

    out_dir = tmp_path / "2026" / "R02_Chinese_Grand_Prix" / "CP-R_Main_Race_Winner"
    paths = export_prediction_card(
        fc.predictions,
        fc.shap_by_driver,
        fc.metadata,
        out_dir,
        strategy_forecast=fc.strategy_forecast,
        quali_summary=fc.quali_summary,
    )
    assert paths.pdf_path.exists()
    reader = PdfReader(str(paths.pdf_path))
    assert len(reader.pages) == 4
    full_pdf_text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
    assert "\u2014" not in full_pdf_text, "Em dash found in editorial PDF!"
    assert "strategi" in full_pdf_text.lower() or "pit window" in full_pdf_text.lower()
    assert "kamus parameter" in full_pdf_text.lower()

    md_text = paths.markdown_path.read_text(encoding="utf-8")
    assert "\u2014" not in md_text, "Em dash found in Markdown briefing!"
    assert "Strategi Pit Stop" in md_text


def test_preseason_2027_strategy_works_without_2027_laps() -> None:
    cp0_2027 = build_preseason_2027_cp0_frame(event_name="Australian Grand Prix", round_number=1)
    strat_fc, quali_sum = compute_weekend_strategy_and_quali(cp0_2027, "CP-0_main_win")
    assert strat_fc.physics.race_laps == 58
    assert len(strat_fc.driver_strategies) == 22
    assert len(quali_sum.predictions) == 22
    assert abs(float(strat_fc.driver_strategies["prob_strategy_sim"].sum()) - 1.0) < 1e-4
