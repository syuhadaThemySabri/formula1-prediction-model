"""Unit tests for Dynamic Bayesian State-Space ratings and session pace engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.features.bayesian_ratings import (
    JointKalmanPaceModel,
    RegimeResetConfig,
    canonicalize_constructor,
    project_season_start_priors,
)
from f1_predictor.features.session_pace import (
    compute_fuel_corrected_laps,
    detect_rookie_fp_replacements,
    filter_clean_laps,
)


def test_canonicalize_constructor_preserves_lineage() -> None:
    assert canonicalize_constructor("Alfa Romeo") == "audi_sauber"
    assert canonicalize_constructor("Kick Sauber") == "audi_sauber"
    assert canonicalize_constructor("Audi") == "audi_sauber"
    assert canonicalize_constructor("AlphaTauri") == "racing_bulls"
    assert canonicalize_constructor("RB") == "racing_bulls"
    assert canonicalize_constructor("Racing Bulls") == "racing_bulls"
    assert canonicalize_constructor("Renault") == "alpine"
    assert canonicalize_constructor("Alpine") == "alpine"
    assert canonicalize_constructor("Cadillac") == "cadillac"


def test_bayesian_two_tier_regime_reset_magnitudes() -> None:
    """Major reset (2026) inflates car_sigma & shrinks car_mu more than Moderate (2027) > Normal (2025)."""
    cfg = RegimeResetConfig(
        major_reset_seasons=frozenset({2022, 2026}),
        moderate_reset_seasons=frozenset({2027}),
    )

    def _trained_base_model(start_year: int) -> JointKalmanPaceModel:
        m = JointKalmanPaceModel(cfg)
        m.evolve_for_round(start_year)
        for _ in range(10):
            m.evolve_for_round(start_year)
            m.update_observations(
                [
                    ("VER", "red_bull", +0.90),
                    ("PER", "red_bull", +0.40),
                    ("LEC", "ferrari", +0.30),
                    ("SAI", "ferrari", +0.10),
                    ("ALB", "williams", -0.80),
                    ("SAR", "williams", -1.10),
                ]
            )
        return m

    # Compare 3 season transitions from identical converged posteriors
    m_norm = _trained_base_model(2024)
    before = m_norm.predict_pair("VER", "red_bull")
    m_norm.evolve_for_round(2025)  # Normal off-season
    after_norm = m_norm.predict_pair("VER", "red_bull")

    m_mod = _trained_base_model(2026)
    m_mod.evolve_for_round(2027)  # 2027 Moderate powertrain/energy reset
    after_mod = m_mod.predict_pair("VER", "red_bull")

    m_maj = _trained_base_model(2025)
    m_maj.evolve_for_round(2026)  # 2026 Major chassis+PU reset
    after_maj = m_maj.predict_pair("VER", "red_bull")

    # Car uncertainty ordering: Major > Moderate > Normal > Before
    assert after_maj["car_sigma"] > after_mod["car_sigma"] > after_norm["car_sigma"] > before["car_sigma"]
    # Car mean shrinkage ordering: Major shrinks closest to 0, then Moderate, then Normal
    assert abs(after_maj["car_mu"]) < abs(after_mod["car_mu"]) < abs(after_norm["car_mu"]) < abs(before["car_mu"])
    # Driver skill must remain strongly persistent even across a Major reset
    assert after_maj["driver_mu"] > 0.85 * before["driver_mu"]


def test_bayesian_disentangles_driver_vs_car_and_persists_across_team_move() -> None:
    """Consistent teammate gap separates driver skill from car speed and transfers to new team."""
    m = JointKalmanPaceModel()
    m.evolve_for_round(2025)
    for _ in range(12):
        m.evolve_for_round(2025)
        m.update_observations(
            [
                ("DRV_FAST", "fast_car", +1.00),
                ("DRV_SLOW", "fast_car", +0.40),
                ("DRV_MID1", "mid_car", +0.05),
                ("DRV_MID2", "mid_car", -0.05),
                ("DRV_BACK1", "slow_car", -0.70),
                ("DRV_BACK2", "slow_car", -0.70),
            ]
        )

    fast_p = m.predict_pair("DRV_FAST", "fast_car")
    slow_p = m.predict_pair("DRV_SLOW", "fast_car")
    back_p = m.predict_pair("DRV_BACK1", "slow_car")

    assert fast_p["driver_mu"] > slow_p["driver_mu"] + 0.25
    assert fast_p["car_mu"] > back_p["car_mu"] + 0.80

    # Transfer DRV_FAST to slow_car in 2026 -> must rate higher than DRV_BACK1 in same slow_car
    proj = project_season_start_priors(
        m, m, target_season=2027, lineup=[("DRV_FAST", "slow_car"), ("DRV_BACK1", "slow_car")]
    )
    mu_fast_moved = float(proj.loc[proj["driver"] == "DRV_FAST", "total_race_mu"].iloc[0])
    mu_back = float(proj.loc[proj["driver"] == "DRV_BACK1", "total_race_mu"].iloc[0])
    assert mu_fast_moved > mu_back


def test_huber_robust_update_dampens_freak_crash_outlier() -> None:
    """A single freak -3.5% damaged-car outlier should be strongly damped by Huber scaling."""
    cfg_robust = RegimeResetConfig(huber_threshold_pct=0.75)
    cfg_naive = RegimeResetConfig(huber_threshold_pct=100.0)  # Effectively disables Huber

    m_rob = JointKalmanPaceModel(cfg_robust)
    m_nai = JointKalmanPaceModel(cfg_naive)
    for model in (m_rob, m_nai):
        model.evolve_for_round(2025)
        for _ in range(8):
            model.evolve_for_round(2025)
            model.update_observations([("A", "team1", +0.8), ("B", "team1", +0.6), ("C", "team2", -0.7), ("D", "team2", -0.7)])

    before_rob = m_rob.predict_pair("A", "team1")["total_mu"]
    # Inject a freak -3.5% outlier for driver A
    outlier_obs = [("A", "team1", -3.5), ("B", "team1", +0.6), ("C", "team2", -0.7), ("D", "team2", -0.7)]
    m_rob.update_observations(outlier_obs)
    m_nai.update_observations(outlier_obs)

    drop_rob = before_rob - m_rob.predict_pair("A", "team1")["total_mu"]
    drop_nai = before_rob - m_nai.predict_pair("A", "team1")["total_mu"]
    assert drop_rob < 0.4 * drop_nai


def test_fuel_correction_and_rookie_fp1_detection() -> None:
    laps = pd.DataFrame(
        {
            "season": [2026, 2026, 2026],
            "round": [1, 1, 1],
            "session_type": ["R", "R", "R"],
            "driver": ["RUS", "RUS", "RUS"],
            "lap_number": [1, 28, 55],
            "lap_time_sec": [82.0, 81.2, 80.5],
            "is_pit_out_lap": [False, False, False],
            "is_pit_in_lap": [False, False, False],
            "deleted": [False, False, False],
            "track_status": ["1", "1", "1"],
            "is_accurate": [True, True, True],
        }
    )
    clean = filter_clean_laps(laps)
    fc = compute_fuel_corrected_laps(clean)
    # Lap 1 has full fuel deducted (~1.62s), final lap 55 has 0s deducted
    assert fc.loc[fc["lap_number"] == 1, "fuel_corrected_lap_sec"].iloc[0] < 80.5
    assert np.isclose(fc.loc[fc["lap_number"] == 55, "fuel_corrected_lap_sec"].iloc[0], 80.5)

    # Rookie FP1 detection (Art. B1.7.3): ANT sits out FP1 for rookie VESTI, RUS drives FP1
    sr = pd.DataFrame(
        [
            {"season": 2027, "round": 5, "session_type": "FP1", "driver": "RUS", "team_name": "Mercedes"},
            {"season": 2027, "round": 5, "session_type": "FP1", "driver": "VES", "team_name": "Mercedes"},
            {"season": 2027, "round": 5, "session_type": "Q", "driver": "RUS", "team_name": "Mercedes"},
            {"season": 2027, "round": 5, "session_type": "Q", "driver": "ANT", "team_name": "Mercedes"},
        ]
    )
    roster = pd.DataFrame(
        [
            {"season": 2027, "round": 5, "driver": "RUS", "team_name": "Mercedes"},
            {"season": 2027, "round": 5, "driver": "ANT", "team_name": "Mercedes"},
        ]
    )
    flags = detect_rookie_fp_replacements(sr, roster).set_index("driver")["driver_missed_fp1_rookie"]
    assert bool(flags["ANT"]) is True
    assert bool(flags["RUS"]) is False


def test_build_and_save_feature_store_roundtrip(tmp_path) -> None:
    from f1_predictor.features.build_dataset import CHECKPOINT_OUTPUT_FILES, build_and_save_feature_store
    from tests.test_no_leakage import _synthetic_bundle

    bundle = _synthetic_bundle()
    raw_dir = tmp_path / "raw"
    ext_dir = tmp_path / "external"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()
    ext_dir.mkdir()

    for season in (2025, 2026):
        bundle.events.loc[bundle.events["season"] == season].to_parquet(raw_dir / f"events_{season}.parquet", index=False)
        bundle.session_results.loc[bundle.session_results["season"] == season].to_parquet(raw_dir / f"session_results_{season}.parquet", index=False)
        bundle.laps.loc[bundle.laps["season"] == season].to_parquet(raw_dir / f"laps_{season}.parquet", index=False)
        bundle.weather.loc[bundle.weather["season"] == season].to_parquet(raw_dir / f"weather_{season}.parquet", index=False)
    bundle.circuits.to_csv(ext_dir / "circuits.csv", index=False)

    counts = build_and_save_feature_store(
        raw_dir=raw_dir,
        external_dir=ext_dir,
        processed_dir=proc_dir,
        config_path="configs/config.yaml",
    )
    assert counts["latent_ratings.parquet"] == 24
    for fname in CHECKPOINT_OUTPUT_FILES.values():
        assert (proc_dir / fname).exists()
        assert counts[fname] > 0
