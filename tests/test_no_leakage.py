"""Strict causal anti-data-leakage tests for the Multi-Checkpoint Feature Store.

Uses counterfactual future-mutation testing: mutating ANY future session or future round
must leave all feature columns of every earlier checkpoint BIT-FOR-BIT identical.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from f1_predictor.features.build_dataset import (
    SilverBundle,
    build_all_checkpoint_datasets,
)


def _synthetic_bundle() -> SilverBundle:
    """Create a realistic 2-season, 3-round SilverBundle (Normal + Sprint + Regime Reset)."""
    events = pd.DataFrame(
        [
            {
                "season": 2025,
                "round": 1,
                "event_name": "Australian Grand Prix",
                "event_format": "conventional",
                "is_sprint_weekend": False,
            },
            {
                "season": 2025,
                "round": 2,
                "event_name": "Chinese Grand Prix",
                "event_format": "sprint_qualifying",
                "is_sprint_weekend": True,
            },
            {
                "season": 2026,
                "round": 1,
                "event_name": "Australian Grand Prix",
                "event_format": "conventional",
                "is_sprint_weekend": False,
            },
        ]
    )

    circuits = pd.DataFrame(
        [
            {
                "circuit_key": "melbourne",
                "event_name": "Australian Grand Prix",
                "circuit_type": "street",
                "power_vs_downforce": "balanced",
                "overtaking_difficulty": "medium",
                "overtaking_difficulty_score": 3,
                "lap_length_km": 5.278,
            },
            {
                "circuit_key": "shanghai",
                "event_name": "Chinese Grand Prix",
                "circuit_type": "permanent",
                "power_vs_downforce": "balanced",
                "overtaking_difficulty": "low",
                "overtaking_difficulty_score": 2,
                "lap_length_km": 5.451,
            },
        ]
    )

    lineup = [
        ("RUS", "63", "Mercedes"),
        ("ANT", "12", "Mercedes"),
        ("LEC", "16", "Ferrari"),
        ("HAM", "44", "Ferrari"),
        ("NOR", "1", "McLaren"),
        ("PIA", "81", "McLaren"),
        ("VER", "3", "Red Bull Racing"),
        ("HAD", "6", "Red Bull Racing"),
    ]

    res_rows = []
    lap_rows = []
    weather_rows = []

    schedule_sessions = {
        (2025, 1): ["FP1", "FP2", "FP3", "Q", "R"],
        (2025, 2): ["FP1", "SQ", "S", "Q", "R"],
        (2026, 1): ["FP1", "FP2", "FP3", "Q", "R"],
    }

    for (season, rnd), sessions in schedule_sessions.items():
        for ses_idx, st in enumerate(sessions):
            is_q = st in {"Q", "SQ"}
            is_r = st in {"R", "S"}
            for i, (drv, num, team) in enumerate(lineup):
                base_time = 80.0 + i * 0.25 + rnd * 0.1 + (0.4 if season == 2026 else 0.0)
                res_rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "session_type": st,
                        "raw_session_name": st,
                        "driver": drv,
                        "driver_number": num,
                        "team_name": team,
                        "position": float(i + 1),
                        "classified_position": str(i + 1) if is_r else None,
                        "grid_position": float(i + 1) if is_r else np.nan,
                        "q1_sec": base_time + 0.4 if is_q else np.nan,
                        "q2_sec": base_time + 0.2 if is_q else np.nan,
                        "q3_sec": base_time if is_q else np.nan,
                        "time_sec": 5000.0 + i * 3.0 if is_r else base_time,
                        "status": "Finished" if is_r else None,
                        "is_dnf": False,
                        "points": float(max(0, 25 - i * 3)) if is_r else np.nan,
                        "laps_completed": 55.0 if st == "R" else (19.0 if st == "S" else 15.0),
                    }
                )
                for lno in range(1, 9):
                    lap_rows.append(
                        {
                            "season": season,
                            "round": rnd,
                            "session_type": st,
                            "driver": drv,
                            "driver_number": num,
                            "team_name": team,
                            "lap_number": lno,
                            "stint": 1.0,
                            "lap_time_sec": base_time + 0.04 * lno,
                            "sector1_time_sec": 26.0,
                            "sector2_time_sec": 27.0,
                            "sector3_time_sec": base_time - 53.0 + 0.04 * lno,
                            "speed_i1": 295.0 - i,
                            "speed_i2": 300.0 - i,
                            "speed_fl": np.nan,
                            "speed_st": 330.0 - i * 0.8,
                            "compound": "MEDIUM" if st == "SQ" else "SOFT",
                            "tyre_life": float(lno),
                            "fresh_tyre": True,
                            "track_status": "1",
                            "position": np.nan,
                            "is_personal_best": lno == 1,
                            "pit_out_time_sec": np.nan,
                            "pit_in_time_sec": np.nan,
                            "is_pit_out_lap": False,
                            "is_pit_in_lap": False,
                            "lap_start_time_sec": float(lno * 85),
                            "deleted": False,
                            "deleted_reason": None,
                            "fastf1_generated": False,
                            "is_accurate": True,
                        }
                    )
            weather_rows.append(
                {
                    "season": season,
                    "round": rnd,
                    "session_type": st,
                    "time_sec": 60.0 * (ses_idx + 1),
                    "air_temp": 22.0 + ses_idx,
                    "humidity": 50.0,
                    "pressure": 1012.0,
                    "rainfall": False,
                    "track_temp": 34.0 + ses_idx,
                    "wind_direction": 180.0,
                    "wind_speed": 2.5,
                }
            )

    return SilverBundle(
        events=events,
        session_results=pd.DataFrame(res_rows),
        laps=pd.DataFrame(lap_rows),
        weather=pd.DataFrame(weather_rows),
        circuits=circuits,
    )


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("target_")]


def _slice_round(df: pd.DataFrame, season: int, rnd: int) -> pd.DataFrame:
    sub = df.loc[(df["season"] == season) & (df["round"] == rnd), _feature_cols(df)]
    return sub.sort_values(["season", "round", "driver"]).reset_index(drop=True)


def test_cp0_has_zero_weekend_leakage() -> None:
    """Mutating ALL weekend sessions of 2025 R2 must NOT alter CP-0 features of 2025 R2."""
    orig = _synthetic_bundle()
    _, orig_cps = build_all_checkpoint_datasets(orig)

    mut = _synthetic_bundle()
    # Wildly corrupt every session's laps, times, weather, and finish positions in 2025 R2
    r2_lap_mask = (mut.laps["season"] == 2025) & (mut.laps["round"] == 2)
    mut.laps.loc[r2_lap_mask, "lap_time_sec"] = 99.9
    mut.laps.loc[r2_lap_mask, "speed_st"] = 250.0
    r2_w_mask = (mut.weather["season"] == 2025) & (mut.weather["round"] == 2)
    mut.weather.loc[r2_w_mask, "rainfall"] = True
    mut.weather.loc[r2_w_mask, "track_temp"] = 5.0
    r2_res_mask = (mut.session_results["season"] == 2025) & (mut.session_results["round"] == 2)
    mut.session_results.loc[r2_res_mask, "position"] = 9.0 - mut.session_results.loc[r2_res_mask, "position"]
    mut.session_results.loc[r2_res_mask, "q3_sec"] = 75.0

    _, mut_cps = build_all_checkpoint_datasets(mut)

    pd.testing.assert_frame_equal(
        _slice_round(orig_cps["CP-0"], 2025, 2),
        _slice_round(mut_cps["CP-0"], 2025, 2),
    )

    # Structural check: CP-0 must have zero sessions & no grid/quali columns
    cp0 = orig_cps["CP-0"]
    assert (cp0["n_sessions_completed"] == 0).all()
    assert (cp0["n_practice_laps_completed"] == 0.0).all()
    for forbidden in ("grid_position", "sprint_grid_position", "quali_position", "q_gap_to_pole_pct"):
        assert forbidden not in cp0.columns


def test_sprint_checkpoints_have_zero_future_session_leakage() -> None:
    """Verify CP-S1 (post-FP1), CP-S2 (post-SQ), and CP-Q (post-Sprint) never leak later sessions."""
    orig = _synthetic_bundle()
    _, orig_cps = build_all_checkpoint_datasets(orig)

    # 1. Mutate SQ, S, Q, R of 2025 R2 -> CP-S1 must stay identical
    mut_s1 = _synthetic_bundle()
    for df_attr in ("laps", "weather", "session_results"):
        df = getattr(mut_s1, df_attr)
        m = (df["season"] == 2025) & (df["round"] == 2) & (df["session_type"].isin(["SQ", "S", "Q", "R"]))
        if df_attr == "laps":
            df.loc[m, "lap_time_sec"] = 95.0
        elif df_attr == "weather":
            df.loc[m, "rainfall"] = True
        else:
            df.loc[m, "position"] = 9.0 - df.loc[m, "position"]
    _, mut_s1_cps = build_all_checkpoint_datasets(mut_s1)
    pd.testing.assert_frame_equal(
        _slice_round(orig_cps["CP-S1"], 2025, 2),
        _slice_round(mut_s1_cps["CP-S1"], 2025, 2),
    )

    # 2. Mutate S (laps/finish/weather, keeping post-SQ sprint grid fixed), Q, R -> CP-S2 identical
    mut_s2 = _synthetic_bundle()
    m_laps = (mut_s2.laps["season"] == 2025) & (mut_s2.laps["round"] == 2) & (mut_s2.laps["session_type"].isin(["S", "Q", "R"]))
    mut_s2.laps.loc[m_laps, "lap_time_sec"] = 97.5
    m_w = (mut_s2.weather["season"] == 2025) & (mut_s2.weather["round"] == 2) & (mut_s2.weather["session_type"].isin(["S", "Q", "R"]))
    mut_s2.weather.loc[m_w, "rainfall"] = True
    m_res = (mut_s2.session_results["season"] == 2025) & (mut_s2.session_results["round"] == 2) & (mut_s2.session_results["session_type"].isin(["S", "Q", "R"]))
    mut_s2.session_results.loc[m_res, "position"] = 9.0 - mut_s2.session_results.loc[m_res, "position"]
    _, mut_s2_cps = build_all_checkpoint_datasets(mut_s2)
    pd.testing.assert_frame_equal(
        _slice_round(orig_cps["CP-S2"], 2025, 2),
        _slice_round(mut_s2_cps["CP-S2"], 2025, 2),
    )

    # 3. Mutate Q and R of 2025 R2 -> Sprint CP-Q must stay identical
    mut_q = _synthetic_bundle()
    for df_attr in ("laps", "weather", "session_results"):
        df = getattr(mut_q, df_attr)
        m = (df["season"] == 2025) & (df["round"] == 2) & (df["session_type"].isin(["Q", "R"]))
        if df_attr == "laps":
            df.loc[m, "lap_time_sec"] = 96.0
        elif df_attr == "weather":
            df.loc[m, "rainfall"] = True
        else:
            df.loc[m, "position"] = 9.0 - df.loc[m, "position"]
            df.loc[m, "q3_sec"] = 74.0
    _, mut_q_cps = build_all_checkpoint_datasets(mut_q)
    pd.testing.assert_frame_equal(
        _slice_round(orig_cps["CP-Q"], 2025, 2),
        _slice_round(mut_q_cps["CP-Q"], 2025, 2),
    )


def test_normal_cpq_and_cpr_have_zero_future_leakage() -> None:
    """Mutating Race (R) outcomes & future rounds must never alter CP-Q or CP-R features."""
    orig = _synthetic_bundle()
    orig_ratings, orig_cps = build_all_checkpoint_datasets(orig)

    mut = _synthetic_bundle()
    # Corrupt R of 2025 R1 (keep grid_position fixed since grid is set before Race!) + all of 2026 R1
    m_r1_laps = (mut.laps["season"] == 2025) & (mut.laps["round"] == 1) & (mut.laps["session_type"] == "R")
    mut.laps.loc[m_r1_laps, "lap_time_sec"] = 105.0
    m_r1_w = (mut.weather["season"] == 2025) & (mut.weather["round"] == 1) & (mut.weather["session_type"] == "R")
    mut.weather.loc[m_r1_w, "rainfall"] = True
    m_r1_res = (mut.session_results["season"] == 2025) & (mut.session_results["round"] == 1) & (mut.session_results["session_type"] == "R")
    mut.session_results.loc[m_r1_res, "position"] = 9.0 - mut.session_results.loc[m_r1_res, "position"]
    mut.session_results.loc[m_r1_res, "is_dnf"] = True
    mut.session_results.loc[m_r1_res, "status"] = "Engine"

    # Also wildly corrupt future season 2026 R1
    mut.laps.loc[mut.laps["season"] == 2026, "lap_time_sec"] = 70.0
    mut.session_results.loc[mut.session_results["season"] == 2026, "position"] = 1.0

    mut_ratings, mut_cps = build_all_checkpoint_datasets(mut)

    # CP-Q and CP-R for 2025 R1 must be bit-for-bit identical!
    pd.testing.assert_frame_equal(
        _slice_round(orig_cps["CP-Q"], 2025, 1),
        _slice_round(mut_cps["CP-Q"], 2025, 1),
    )
    pd.testing.assert_frame_equal(
        _slice_round(orig_cps["CP-R"], 2025, 1),
        _slice_round(mut_cps["CP-R"], 2025, 1),
    )

    # Pre-round Bayesian ratings for 2025 R1 must also be identical!
    pd.testing.assert_frame_equal(
        orig_ratings.loc[(orig_ratings["season"] == 2025) & (orig_ratings["round"] == 1)].reset_index(drop=True),
        mut_ratings.loc[(mut_ratings["season"] == 2025) & (mut_ratings["round"] == 1)].reset_index(drop=True),
    )

    # Verify key uniqueness & single winner per session across all checkpoints
    for cp, df in orig_cps.items():
        assert not df.duplicated(subset=["season", "round", "driver"]).any(), f"Duplicate PK in {cp}"
        for tcol in [c for c in df.columns if c.startswith("target_")]:
            sums = df.dropna(subset=[tcol]).groupby(["season", "round"])[tcol].sum()
            assert (sums == 1).all(), f"Expected exactly 1 winner per round for {cp}.{tcol}"


@pytest.mark.skipif(
    not (pd.io.common.stringify_path("data/processed/latent_ratings.parquet") and __import__("pathlib").Path("data/processed/latent_ratings.parquet").exists()),
    reason="Gold feature store Parquet files not yet generated in data/processed/",
)
def test_real_gold_feature_store_integrity_and_no_leakage_columns() -> None:
    from pathlib import Path
    from f1_predictor.features.build_dataset import CHECKPOINT_OUTPUT_FILES

    proc = Path("data/processed")
    ratings = pd.read_parquet(proc / "latent_ratings.parquet")
    assert not ratings.empty
    assert not ratings.duplicated(subset=["season", "round", "driver"]).any()
    assert ratings[["total_quali_mu", "total_race_mu", "car_race_sigma", "driver_race_sigma"]].notna().all().all()

    cp0 = pd.read_parquet(proc / CHECKPOINT_OUTPUT_FILES["CP-0"])
    assert not cp0.duplicated(subset=["season", "round", "driver"]).any()
    assert (cp0["n_sessions_completed"] == 0).all()
    for forbidden in ("grid_position", "sprint_grid_position", "quali_position", "q_gap_to_pole_pct"):
        assert forbidden not in cp0.columns

    cp_q = pd.read_parquet(proc / CHECKPOINT_OUTPUT_FILES["CP-Q"])
    assert not cp_q.duplicated(subset=["season", "round", "driver"]).any()
    assert "grid_position" not in cp_q.columns
    assert "quali_position" not in cp_q.columns

    cp_r = pd.read_parquet(proc / CHECKPOINT_OUTPUT_FILES["CP-R"])
    assert not cp_r.duplicated(subset=["season", "round", "driver"]).any()
    assert cp_r["grid_position"].notna().mean() > 0.90
    r_win_sums = cp_r.groupby(["season", "round"])["target_main_win"].sum()
    assert (r_win_sums == 1).all()

    for sprint_cp in ("CP-S1", "CP-S2"):
        p = proc / CHECKPOINT_OUTPUT_FILES[sprint_cp]
        if p.exists():
            sdf = pd.read_parquet(p)
            assert not sdf.duplicated(subset=["season", "round", "driver"]).any()
            assert bool(sdf["is_sprint_weekend"].all())
