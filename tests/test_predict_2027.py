"""End-to-end tests for Sprint 5 Live 2027 Inference Engine, What-If Overrides & Prediction Cards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pypdf import PdfReader

from f1_predictor.cli import main as short_cli_main, resolve_circuit_name, resolve_task_alias
from f1_predictor.feature_labels import build_glossary_footnote, format_feature_label
from f1_predictor.predict_2027 import (
    DEFAULT_BUNDLE_PATH,
    apply_what_if_overrides,
    build_preseason_2027_cp0_frame,
    detect_available_tasks_for_round,
    load_production_bundle,
    load_round_checkpoint_frame,
    main as cli_main,
    parse_grid_penalties,
    predict_checkpoint,
)
from f1_predictor.reporting import export_prediction_card


def _require_bundle() -> dict:
    if not DEFAULT_BUNDLE_PATH.exists():
        pytest.skip("Sprint 4 production bundle not found.")
    return load_production_bundle(DEFAULT_BUNDLE_PATH)


def test_parse_grid_penalties_and_what_if_grid_drop_effect() -> None:
    """Verify grid penalty parser and that dropping the pole-sitter reduces win prob."""
    parsed = parse_grid_penalties(["VER:+5", "rus:10"])
    assert parsed == {"VER": 5, "RUS": 10}

    with pytest.raises(ValueError):
        parse_grid_penalties(["INVALID_SPEC"])

    bundle = _require_bundle()
    r1_26 = load_round_checkpoint_frame(2026, 1, "CP-R_main_win")
    pole_driver = str(r1_26.loc[r1_26["grid_position"] == 1, "driver"].iloc[0])

    fc_base = predict_checkpoint(r1_26, "CP-R_main_win", bundle)
    fc_pen = predict_checkpoint(
        r1_26, "CP-R_main_win", bundle, grid_penalties={pole_driver: 10}, force_wet=True
    )

    p_base = float(fc_base.predictions.loc[fc_base.predictions["driver"] == pole_driver, "ensemble_prob"].iloc[0])
    p_pen = float(fc_pen.predictions.loc[fc_pen.predictions["driver"] == pole_driver, "ensemble_prob"].iloc[0])
    assert np.isclose(fc_base.predictions["ensemble_prob"].sum(), 1.0, atol=1e-9)
    assert np.isclose(fc_pen.predictions["ensemble_prob"].sum(), 1.0, atol=1e-9)
    assert p_pen < p_base, f"Expected +10 grid penalty on {pole_driver} to lower win prob ({p_base:.3f} -> {p_pen:.3f})"
    assert "Grid Penalty" in str(fc_pen.metadata["scenario"])
    assert "Wet Forecast" in str(fc_pen.metadata["scenario"])


def test_replay_all_6_checkpoints_on_2026_sprint_weekend() -> None:
    """Verify live inference across ALL 6 task-checkpoints on 2026 R02 Chinese GP (Sprint, 22 cars)."""
    bundle = _require_bundle()
    avail = detect_available_tasks_for_round(2026, 2)
    assert avail == [
        "CP-0_main_pole",
        "CP-0_main_win",
        "CP-S1_sprint_pole",
        "CP-S2_sprint_win",
        "CP-Q_main_pole",
        "CP-R_main_win",
    ]
    for task_name in avail:
        frame = load_round_checkpoint_frame(2026, 2, task_name)
        fc = predict_checkpoint(frame, task_name, bundle)
        assert len(fc.predictions) == 22
        assert np.isclose(fc.predictions["ensemble_prob"].sum(), 1.0, atol=1e-9)
        assert fc.predictions["ensemble_prob"].isna().sum() == 0
        assert len(fc.shap_by_driver) == 22
        assert str(fc.metadata["promoted_model"]).startswith("Causal-Ensemble")


def test_preseason_2027_round1_dry_run_and_export(tmp_path: Path) -> None:
    """Verify 2027 Round 1 Moderate-Reset forecast (22 cars / 11 teams) & full card export."""
    bundle = _require_bundle()
    cp0_27 = build_preseason_2027_cp0_frame(event_name="Australian Grand Prix", round_number=1)
    assert len(cp0_27) == 22
    assert int(cp0_27["team_name"].nunique()) == 11
    assert int(cp0_27["n_sessions_completed"].max()) == 0

    fc_win = predict_checkpoint(cp0_27, "CP-0_main_win", bundle)
    assert np.isclose(fc_win.predictions["ensemble_prob"].sum(), 1.0, atol=1e-9)
    assert fc_win.metadata["season"] == 2027

    paths = export_prediction_card(
        fc_win.predictions, fc_win.shap_by_driver, fc_win.metadata, tmp_path / "card_2027_r01"
    )
    assert paths.csv_path.exists() and paths.csv_path.stat().st_size > 500
    assert paths.json_path.exists()
    md_text = paths.markdown_path.read_text(encoding="utf-8")
    assert paths.markdown_path.exists() and "2027 Round 1" in md_text
    assert "\u2014" not in md_text, "Em dash forbidden by antislop R-02"
    assert paths.figure_path.exists() and paths.figure_path.stat().st_size > 20_000
    assert paths.pdf_path.exists() and paths.pdf_path.stat().st_size > 15_000

    reader = PdfReader(str(paths.pdf_path))
    assert len(reader.pages) in (3, 4)
    full_pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "\u2014" not in full_pdf_text, "Em dash forbidden inside PDF by antislop R-02"
    assert "Australian Grand Prix" in full_pdf_text
    assert ("kamus parameter" in full_pdf_text.lower()) or ("keterangan parameter dan singkatan" in full_pdf_text.lower())

    payload = json.loads(paths.json_path.read_text(encoding="utf-8"))
    assert len(payload["predictions"]) == 22
    assert len(payload["top3_shap"]) == 3


def test_cli_replay_entrypoint_end_to_end(tmp_path: Path) -> None:
    """Verify `predict_2027.main()` CLI invocation writes valid artifacts."""
    exported = cli_main([
        "--mode", "replay",
        "--season", "2026",
        "--round", "1",
        "--task", "CP-R_main_win",
        "--output-dir", str(tmp_path),
    ])
    assert len(exported) == 1
    assert exported[0].figure_path.exists()
    assert exported[0].csv_path.exists()


def test_short_cli_fuzzy_circuits_aliases_and_execution(tmp_path: Path) -> None:
    """Verify ergonomic `f1` short CLI fuzzy circuit matching, aliases, and dispatch."""
    assert resolve_circuit_name("australia") == "Australian Grand Prix"
    assert resolve_circuit_name("melbourne") == "Australian Grand Prix"
    assert resolve_circuit_name("monaco") == "Monaco Grand Prix"
    assert resolve_circuit_name("monza") == "Italian Grand Prix"
    assert resolve_circuit_name("bahrain") == "Bahrain Grand Prix"
    with pytest.raises(ValueError):
        resolve_circuit_name("nonexistent_track_xyz")

    assert resolve_task_alias("win") == "CP-R_main_win"
    assert resolve_task_alias("pole") == "CP-Q_main_pole"
    assert resolve_task_alias("sp") == "CP-S1_sprint_pole"
    assert resolve_task_alias("sw") == "CP-S2_sprint_win"

    rc = short_cli_main(["replay", "2026", "1", "win", "-p", "RUS:+5", "-o", str(tmp_path)])
    assert rc == 0
    expected_dir = tmp_path / "2026" / "R01_Australian_Grand_Prix" / "CP-R_Main_Race_Winner_WhatIf"
    assert (expected_dir / "prediction_card.png").exists()
    assert (expected_dir / "report.pdf").exists()

    # Verify formal parameter names and abbreviation glossary helper
    assert format_feature_label("total_race_mu__rel_to_best") == "Race Pace Rating vs Leader"
    assert format_feature_label("grid_x_overtaking_diff") == "Grid x Circuit Overtaking Difficulty"
    note = build_glossary_footnote(["driver_ewma_quali_5", "best_quali_sim_gap_pct", "car_race_sigma"])
    assert "EWMA" in note and "Quali-Sim" in note and "sigma" in note


def test_fast_retrain_offline_and_short_cli(tmp_path: Path) -> None:
    """Verify `f1 retrain --skip-ingest` refits all 6 tasks cleanly into a custom bundle."""
    _require_bundle()
    out_bundle = tmp_path / "retrained_bundle.pkl"
    rc = short_cli_main(["retrain", "2026", "--skip-ingest", "-b", str(out_bundle)])
    assert rc == 0
    assert out_bundle.exists() and out_bundle.stat().st_size > 100_000

    reloaded = load_production_bundle(out_bundle)
    assert set(reloaded.keys()) == {
        "CP-0_main_pole",
        "CP-0_main_win",
        "CP-Q_main_pole",
        "CP-R_main_win",
        "CP-S1_sprint_pole",
        "CP-S2_sprint_win",
    }
    frame = load_round_checkpoint_frame(2026, 2, "CP-R_main_win")
    fc = predict_checkpoint(frame, "CP-R_main_win", reloaded)
    assert np.isclose(fc.predictions["ensemble_prob"].sum(), 1.0, atol=1e-9)
