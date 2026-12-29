"""Unit and integration tests for Fast-F1 schema validation and incremental ingestion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from f1_predictor.data.ingest import (
    build_events_frame,
    extract_laps_frame,
    extract_planned_sessions,
    extract_session_results_frame,
    extract_weather_frame,
    get_ingested_session_keys,
    ingest_season,
    parquet_path_for,
    upsert_table,
    write_parquet_atomic,
)
from f1_predictor.data.schema import (
    TABLE_SCHEMAS,
    SchemaValidationError,
    coerce_and_validate,
    is_dnf_status,
    normalize_session_type,
)

RAW_DATA_DIR = Path("data/raw")


# ---------------------------------------------------------------------------
# 1. Session naming & Normal vs Sprint Weekend format handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_name", "season", "event_format", "expected"),
    [
        ("Practice 1", 2026, "conventional", "FP1"),
        ("Practice 2", 2026, "conventional", "FP2"),
        ("Practice 3", 2026, "conventional", "FP3"),
        ("Qualifying", 2026, "conventional", "Q"),
        ("Race", 2026, "conventional", "R"),
        ("Sprint Qualifying", 2026, "sprint_qualifying", "SQ"),
        ("Sprint", 2026, "sprint_qualifying", "S"),
        ("SP", 2027, "sprint_qualifying", "S"),
        ("Sprint Shootout", 2023, "sprint_shootout", "SQ"),
        ("SS", 2023, "sprint_shootout", "SQ"),
        # 2021-2022 legacy Sprint format called the Sprint Race "Sprint Qualifying"
        ("Sprint Qualifying", 2021, "sprint", "S"),
        ("Sprint Qualifying", 2022, "sprint", "S"),
    ],
)
def test_normalize_session_type_handles_all_eras(
    raw_name: str, season: int, event_format: str, expected: str
) -> None:
    assert normalize_session_type(raw_name, season=season, event_format=event_format) == expected


def test_normalize_session_type_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unrecognized"):
        normalize_session_type("Warmup", season=2026)


def test_extract_planned_sessions_normal_vs_sprint_formats() -> None:
    normal_event = pd.Series(
        {
            "RoundNumber": 1,
            "EventFormat": "conventional",
            "Session1": "Practice 1",
            "Session2": "Practice 2",
            "Session3": "Practice 3",
            "Session4": "Qualifying",
            "Session5": "Race",
            "Session1DateUtc": pd.Timestamp("2026-03-06 01:30:00"),
            "Session2DateUtc": pd.Timestamp("2026-03-06 05:00:00"),
            "Session3DateUtc": pd.Timestamp("2026-03-07 01:30:00"),
            "Session4DateUtc": pd.Timestamp("2026-03-07 05:00:00"),
            "Session5DateUtc": pd.Timestamp("2026-03-08 04:00:00"),
        }
    )
    sprint_2026 = pd.Series(
        {
            "RoundNumber": 2,
            "EventFormat": "sprint_qualifying",
            "Session1": "Practice 1",
            "Session2": "Sprint Qualifying",
            "Session3": "Sprint",
            "Session4": "Qualifying",
            "Session5": "Race",
            "Session1DateUtc": pd.Timestamp("2026-03-13 03:30:00"),
            "Session2DateUtc": pd.Timestamp("2026-03-13 07:30:00"),
            "Session3DateUtc": pd.Timestamp("2026-03-14 03:00:00"),
            "Session4DateUtc": pd.Timestamp("2026-03-14 07:00:00"),
            "Session5DateUtc": pd.Timestamp("2026-03-15 07:00:00"),
        }
    )
    sprint_2023 = pd.Series(
        {
            "RoundNumber": 4,
            "EventFormat": "sprint_shootout",
            "Session1": "Practice 1",
            "Session2": "Qualifying",
            "Session3": "Sprint Shootout",
            "Session4": "Sprint",
            "Session5": "Race",
            "Session1DateUtc": pd.Timestamp("2023-04-28 09:30:00"),
            "Session2DateUtc": pd.Timestamp("2023-04-28 13:00:00"),
            "Session3DateUtc": pd.Timestamp("2023-04-29 08:30:00"),
            "Session4DateUtc": pd.Timestamp("2023-04-29 13:30:00"),
            "Session5DateUtc": pd.Timestamp("2023-04-30 11:00:00"),
        }
    )

    assert [c for _, c, _ in extract_planned_sessions(normal_event, 2026)] == [
        "FP1",
        "FP2",
        "FP3",
        "Q",
        "R",
    ]
    assert [c for _, c, _ in extract_planned_sessions(sprint_2026, 2026)] == [
        "FP1",
        "SQ",
        "S",
        "Q",
        "R",
    ]
    assert [c for _, c, _ in extract_planned_sessions(sprint_2023, 2023)] == [
        "FP1",
        "Q",
        "SQ",
        "S",
        "R",
    ]


@pytest.mark.parametrize(
    ("status", "classified", "expected"),
    [
        ("Finished", "1", False),
        ("+1 Lap", "14", False),
        ("+2 Laps", "17", False),
        ("Lapped", "15", False),
        ("Retired", "R", True),
        ("Collision", "R", True),
        ("Engine", "R", True),
        ("Disqualified", "D", True),
        ("", None, False),
        (None, None, False),
    ],
)
def test_is_dnf_status(status: str | None, classified: str | None, expected: bool) -> None:
    assert is_dnf_status(status, classified) is expected


# ---------------------------------------------------------------------------
# 2. Schema validation, primary key deduplication & variable 22-car grid
# ---------------------------------------------------------------------------


def _sample_results_df(n_drivers: int = 22, session_type: str = "R") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2026] * n_drivers,
            "round": [1] * n_drivers,
            "session_type": [session_type] * n_drivers,
            "raw_session_name": ["Race"] * n_drivers,
            "driver": [f"D{i:02d}" for i in range(1, n_drivers + 1)],
            "driver_number": [str(i) for i in range(1, n_drivers + 1)],
            "driver_id": [f"driver_{i}" for i in range(1, n_drivers + 1)],
            "full_name": [f"Driver {i}" for i in range(1, n_drivers + 1)],
            "team_name": [f"Team {(i - 1) // 2 + 1}" for i in range(1, n_drivers + 1)],
            "team_id": [f"team_{(i - 1) // 2 + 1}" for i in range(1, n_drivers + 1)],
            "team_color": ["FF0000"] * n_drivers,
            "position": [float(i) for i in range(1, n_drivers + 1)],
            "classified_position": [str(i) for i in range(1, n_drivers + 1)],
            "grid_position": [float(i) for i in range(1, n_drivers + 1)],
            "q1_sec": [float("nan")] * n_drivers,
            "q2_sec": [float("nan")] * n_drivers,
            "q3_sec": [float("nan")] * n_drivers,
            "time_sec": [5000.0 + i for i in range(n_drivers)],
            "status": ["Finished"] * n_drivers,
            "is_dnf": [False] * n_drivers,
            "points": [25.0 if i == 1 else 0.0 for i in range(1, n_drivers + 1)],
            "laps_completed": [55.0] * n_drivers,
            "session_date_utc": [pd.Timestamp("2026-03-08 04:00:00", tz="UTC")] * n_drivers,
        }
    )


def test_schema_accepts_22_car_grid_and_writes_strict_parquet(tmp_path: Path) -> None:
    df = _sample_results_df(n_drivers=22)
    out_path = tmp_path / "session_results_2026.parquet"
    write_parquet_atomic(df, out_path, "session_results")

    pq_schema = pq.read_schema(out_path)
    expected_schema = TABLE_SCHEMAS["session_results"].arrow_schema
    assert pq_schema.names == expected_schema.names
    for field in expected_schema:
        assert pq_schema.field(field.name).type == field.type

    loaded = pd.read_parquet(out_path)
    assert len(loaded) == 22
    assert not loaded.duplicated(subset=["season", "round", "session_type", "driver"]).any()


def test_schema_rejects_duplicate_primary_key() -> None:
    df = _sample_results_df(n_drivers=4)
    df_with_dupe = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaValidationError, match="duplicate primary key"):
        coerce_and_validate(df_with_dupe, "session_results", check_primary_key=True)


def test_schema_rejects_missing_column_and_invalid_session_type() -> None:
    df = _sample_results_df(n_drivers=2)
    with pytest.raises(SchemaValidationError, match="missing required columns"):
        coerce_and_validate(df.drop(columns=["grid_position"]), "session_results")

    df_bad_session = df.copy()
    df_bad_session["session_type"] = "INVALID"
    with pytest.raises(SchemaValidationError, match="invalid session_type"):
        coerce_and_validate(df_bad_session, "session_results")


def test_upsert_table_is_idempotent_without_pk_duplication() -> None:
    initial = _sample_results_df(n_drivers=22)
    updated = initial.iloc[[0]].copy()
    updated["points"] = 18.0

    merged = upsert_table(initial, updated, "session_results")
    assert len(merged) == 22
    assert not merged.duplicated(subset=["season", "round", "session_type", "driver"]).any()
    assert float(merged.loc[merged["driver"] == "D01", "points"].iloc[0]) == 18.0


# ---------------------------------------------------------------------------
# 3. Mocked end-to-end incremental ingestion (Normal + Sprint + Skip existing/future)
# ---------------------------------------------------------------------------


def _make_mock_session(session_type: str, drivers: list[str]) -> SimpleNamespace:
    is_quali = session_type in {"Q", "SQ"}
    is_race = session_type in {"R", "S"}

    results = pd.DataFrame(
        {
            "DriverNumber": [str(i + 1) for i in range(len(drivers))],
            "Abbreviation": drivers,
            "DriverId": [d.lower() for d in drivers],
            "FullName": [f"Driver {d}" for d in drivers],
            "TeamName": ["Team A" if i % 2 == 0 else "Team B" for i in range(len(drivers))],
            "TeamId": ["team_a" if i % 2 == 0 else "team_b" for i in range(len(drivers))],
            "TeamColor": ["112233"] * len(drivers),
            "Position": [float(i + 1) if (is_quali or is_race) else float("nan") for i in range(len(drivers))],
            "ClassifiedPosition": [str(i + 1) if is_race else "" for i in range(len(drivers))],
            "GridPosition": [float(i + 1) if is_race else float("nan") for i in range(len(drivers))],
            "Q1": [pd.Timedelta(seconds=80 + i * 0.2) if is_quali else pd.NaT for i in range(len(drivers))],
            "Q2": [pd.Timedelta(seconds=79.5 + i * 0.2) if is_quali else pd.NaT for i in range(len(drivers))],
            "Q3": [pd.Timedelta(seconds=79.0 + i * 0.2) if is_quali else pd.NaT for i in range(len(drivers))],
            "Time": [pd.Timedelta(seconds=5400 + i * 2) if is_race else pd.NaT for i in range(len(drivers))],
            "Status": ["Finished" if is_race else "" for _ in drivers],
            "Points": [25.0 if (is_race and i == 0) else 0.0 for i in range(len(drivers))],
            "Laps": [55.0 if is_race else float("nan") for _ in drivers],
        }
    )

    lap_rows = []
    for idx, drv in enumerate(drivers):
        for lap_no in (1, 2):
            lap_rows.append(
                {
                    "Driver": drv,
                    "DriverNumber": str(idx + 1),
                    "Team": "Team A" if idx % 2 == 0 else "Team B",
                    "LapNumber": float(lap_no),
                    "Stint": 1.0,
                    "LapTime": pd.Timedelta(seconds=80.0 + idx * 0.3 + lap_no * 0.1),
                    "Sector1Time": pd.Timedelta(seconds=26.0),
                    "Sector2Time": pd.Timedelta(seconds=27.0),
                    "Sector3Time": pd.Timedelta(seconds=27.0 + idx * 0.3),
                    "SpeedI1": 310.0,
                    "SpeedI2": 295.0,
                    "SpeedFL": 320.0,
                    "SpeedST": 332.0,
                    "Compound": "SOFT",
                    "TyreLife": float(lap_no),
                    "FreshTyre": True,
                    "TrackStatus": "1",
                    "Position": float(idx + 1),
                    "IsPersonalBest": lap_no == 1,
                    "PitOutTime": pd.NaT,
                    "PitInTime": pd.NaT,
                    "LapStartTime": pd.Timedelta(seconds=lap_no * 85.0),
                    "Deleted": False,
                    "DeletedReason": "",
                    "FastF1Generated": False,
                    "IsAccurate": True,
                }
            )
    laps = pd.DataFrame(lap_rows)

    weather = pd.DataFrame(
        {
            "Time": [pd.Timedelta(seconds=60), pd.Timedelta(seconds=120)],
            "AirTemp": [22.5, 22.6],
            "Humidity": [55.0, 54.5],
            "Pressure": [1012.0, 1012.1],
            "Rainfall": [False, False],
            "TrackTemp": [34.0, 34.5],
            "WindDirection": [180.0, 185.0],
            "WindSpeed": [3.2, 3.0],
        }
    )

    return SimpleNamespace(
        results=results,
        laps=laps,
        weather_data=weather,
        date=pd.Timestamp("2026-03-08 04:00:00"),
        load=lambda **kwargs: None,
    )


def test_incremental_ingestion_skips_existing_and_future_sessions(tmp_path: Path) -> None:
    past = pd.Timestamp("2026-03-08 04:00:00")
    future = pd.Timestamp("2030-06-01 12:00:00")

    schedule = pd.DataFrame(
        [
            {
                "RoundNumber": 1,
                "EventName": "Australian Grand Prix",
                "OfficialEventName": "FORMULA 1 AUSTRALIAN GRAND PRIX 2026",
                "Country": "Australia",
                "Location": "Melbourne",
                "EventFormat": "conventional",
                "EventDate": past,
                "Session1": "Practice 1",
                "Session1DateUtc": past,
                "Session2": "Practice 2",
                "Session2DateUtc": past,
                "Session3": "Practice 3",
                "Session3DateUtc": past,
                "Session4": "Qualifying",
                "Session4DateUtc": past,
                "Session5": "Race",
                "Session5DateUtc": past,
                "F1ApiSupport": True,
            },
            {
                "RoundNumber": 2,
                "EventName": "Chinese Grand Prix",
                "OfficialEventName": "FORMULA 1 CHINESE GRAND PRIX 2026",
                "Country": "China",
                "Location": "Shanghai",
                "EventFormat": "sprint_qualifying",
                "EventDate": past,
                "Session1": "Practice 1",
                "Session1DateUtc": past,
                "Session2": "Sprint Qualifying",
                "Session2DateUtc": past,
                "Session3": "Sprint",
                "Session3DateUtc": past,
                "Session4": "Qualifying",
                "Session4DateUtc": past,
                "Session5": "Race",
                "Session5DateUtc": future,  # Future session should be skipped cleanly
                "F1ApiSupport": True,
            },
        ]
    )

    drivers = ["VER", "NOR", "LEC", "PIA"]

    def fake_get_session(season: int, round_num: int, raw_name: str):
        canonical = normalize_session_type(raw_name, season=season)
        return _make_mock_session(canonical, drivers)

    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"

    with (
        patch("f1_predictor.data.ingest.fastf1.get_event_schedule", return_value=schedule),
        patch("f1_predictor.data.ingest.fastf1.get_session", side_effect=fake_get_session),
        patch("f1_predictor.data.ingest.enable_fastf1_cache", return_value=cache_dir),
    ):
        first = ingest_season(2026, raw_dir=raw_dir, cache_dir=cache_dir, rounds=[1, 2])
        assert len(first.sessions_ingested) == 9  # 5 normal + 4 completed sprint
        assert first.sessions_skipped_future == [(2026, 2, "R")]
        assert not first.sessions_failed

        # Second run without --force must skip all 9 already-stored sessions
        second = ingest_season(2026, raw_dir=raw_dir, cache_dir=cache_dir, rounds=[1, 2])
        assert len(second.sessions_ingested) == 0
        assert len(second.sessions_skipped_existing) == 9
        assert second.sessions_skipped_future == [(2026, 2, "R")]

    # Validate Parquet outputs & FP enrichment
    res_df = pd.read_parquet(parquet_path_for(raw_dir, "session_results", 2026))
    laps_df = pd.read_parquet(parquet_path_for(raw_dir, "laps", 2026))
    assert not res_df.duplicated(subset=["season", "round", "session_type", "driver"]).any()
    assert set(res_df.loc[res_df["round"] == 1, "session_type"]) == {"FP1", "FP2", "FP3", "Q", "R"}
    assert set(res_df.loc[res_df["round"] == 2, "session_type"]) == {"FP1", "SQ", "S", "Q"}
    # FP1 position should have been enriched from lap times
    fp1_pos = res_df.loc[(res_df["round"] == 1) & (res_df["session_type"] == "FP1"), "position"]
    assert fp1_pos.notna().all()
    assert len(get_ingested_session_keys(res_df, laps_df)) == 9


# ---------------------------------------------------------------------------
# 4. Integration checks against real 2026 Parquet sample files in data/raw/
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (RAW_DATA_DIR / "session_results_2026.parquet").exists(),
    reason="2026 sample Parquet files not present in data/raw/",
)
def test_real_2026_sample_parquet_schemas_and_integrity() -> None:
    for table_name, spec in TABLE_SCHEMAS.items():
        path = parquet_path_for(RAW_DATA_DIR, table_name, 2026)
        assert path.exists(), f"Missing expected Parquet file: {path}"

        pq_schema = pq.read_schema(path)
        assert pq_schema.names == spec.arrow_schema.names
        for field in spec.arrow_schema:
            assert pq_schema.field(field.name).type == field.type, (
                f"{table_name}.{field.name}: expected {field.type}, got {pq_schema.field(field.name).type}"
            )

        df = pd.read_parquet(path)
        assert not df.empty, f"Table {table_name} for 2026 is unexpectedly empty"
        coerce_and_validate(df, table_name, check_primary_key=True)

    events = pd.read_parquet(parquet_path_for(RAW_DATA_DIR, "events", 2026))
    results = pd.read_parquet(parquet_path_for(RAW_DATA_DIR, "session_results", 2026))
    laps = pd.read_parquet(parquet_path_for(RAW_DATA_DIR, "laps", 2026))

    # Strict primary key check explicitly required by Sprint 1 DoD
    assert not results.duplicated(subset=["season", "round", "session_type", "driver"]).any()

    # Verify both Normal Weekend (Round 1) and Sprint Weekend (Round 2) are present
    r1_sessions = set(results.loc[results["round"] == 1, "session_type"])
    r2_sessions = set(results.loc[results["round"] == 2, "session_type"])
    assert r1_sessions == {"FP1", "FP2", "FP3", "Q", "R"}
    assert r2_sessions == {"FP1", "SQ", "S", "Q", "R"}

    # Verify events table flags R1 as Normal and R2 as Sprint
    assert bool(events.loc[events["round"] == 1, "is_sprint_weekend"].iloc[0]) is False
    assert bool(events.loc[events["round"] == 2, "is_sprint_weekend"].iloc[0]) is True

    # Verify 2026 grid size (22 cars / 11 teams)
    r1_race_drivers = results.loc[(results["round"] == 1) & (results["session_type"] == "R")]
    assert len(r1_race_drivers) >= 20
    assert not laps.empty


def test_openf1_fallback_merges_ergast_results_and_stints(tmp_path: Path) -> None:
    from f1_predictor.data.openf1_fallback import OpenF1Client, fetch_openf1_session_tables

    client = OpenF1Client(tmp_path / "cache")

    mock_payloads = {
        "sessions": [
            {
                "session_key": 9001,
                "session_name": "Qualifying",
                "location": "Melbourne",
                "country_name": "Australia",
                "date_start": "2026-03-07T05:00:00+00:00",
            },
            {
                "session_key": 9002,
                "session_name": "Race",
                "location": "Melbourne",
                "country_name": "Australia",
                "date_start": "2026-03-08T04:00:00+00:00",
            },
        ],
        "drivers": [
            {"driver_number": 63, "name_acronym": "RUS", "full_name": "George RUSSELL", "team_name": "Mercedes", "team_colour": "27F4D2"},
            {"driver_number": 12, "name_acronym": "ANT", "full_name": "Kimi ANTONELLI", "team_name": "Mercedes", "team_colour": "27F4D2"},
        ],
        "session_result": [
            {"driver_number": 63, "position": 1, "number_of_laps": 58, "points": 25.0, "dnf": False, "dns": False, "dsq": False, "duration": 4986.8, "gap_to_leader": 0},
            {"driver_number": 12, "position": 2, "number_of_laps": 58, "points": 18.0, "dnf": False, "dns": False, "dsq": False, "duration": 4990.1, "gap_to_leader": 3.3},
        ],
        "starting_grid": [
            {"driver_number": 63, "position": 1},
            {"driver_number": 12, "position": 2},
        ],
        "laps": [
            {"driver_number": 63, "lap_number": 1, "date_start": "2026-03-08T04:03:00+00:00", "lap_duration": 82.5, "duration_sector_1": 27.0, "duration_sector_2": 18.5, "duration_sector_3": 37.0, "i1_speed": 290, "i2_speed": 300, "st_speed": 325, "is_pit_out_lap": False},
            {"driver_number": 12, "lap_number": 1, "date_start": "2026-03-08T04:03:01+00:00", "lap_duration": 83.1, "duration_sector_1": 27.2, "duration_sector_2": 18.7, "duration_sector_3": 37.2, "i1_speed": 288, "i2_speed": 299, "st_speed": 323, "is_pit_out_lap": False},
        ],
        "stints": [
            {"driver_number": 63, "stint_number": 1, "lap_start": 1, "lap_end": 20, "compound": "MEDIUM", "tyre_age_at_start": 0},
            {"driver_number": 12, "stint_number": 1, "lap_start": 1, "lap_end": 20, "compound": "SOFT", "tyre_age_at_start": 2},
        ],
        "weather": [
            {"date": "2026-03-08T04:00:00+00:00", "air_temperature": 23.0, "track_temperature": 36.0, "humidity": 55.0, "pressure": 1013.0, "rainfall": 0, "wind_direction": 120, "wind_speed": 2.0},
        ],
        "pit": [],
        "race_control": [],
    }

    with patch.object(client, "get", side_effect=lambda ep, params=None: mock_payloads.get(ep, [])):
        res_df, laps_df, weather_df = fetch_openf1_session_tables(
            client,
            season=2026,
            round_number=1,
            session_type="R",
            raw_session_name="Race",
            session_date_utc=pd.Timestamp("2026-03-08 04:00:00", tz="UTC"),
            location="Melbourne",
            country="Australia",
        )

    assert len(res_df) == 2
    assert set(res_df["driver"]) == {"RUS", "ANT"}
    assert float(res_df.loc[res_df["driver"] == "RUS", "grid_position"].iloc[0]) == 1.0
    assert len(laps_df) == 2
    assert laps_df.loc[laps_df["driver"] == "RUS", "compound"].iloc[0] == "MEDIUM"
    assert float(laps_df.loc[laps_df["driver"] == "ANT", "tyre_life"].iloc[0]) == 3.0
    assert bool(laps_df.loc[laps_df["driver"] == "ANT", "fresh_tyre"].iloc[0]) is False
    assert len(weather_df) == 1
