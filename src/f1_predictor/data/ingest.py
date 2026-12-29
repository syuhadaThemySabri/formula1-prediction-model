"""Incremental Fast-F1 data ingestion pipeline for F1 Race & Pole Position Predictor.

Extracts Grand Prix weekend data from Fast-F1 (with local cache enabled) into four
schema-validated Parquet tables per season in ``data/raw/``:
- ``events_{season}.parquet``
- ``session_results_{season}.parquet``
- ``laps_{season}.parquet``
- ``weather_{season}.parquet``

Supports both Normal Weekends (FP1, FP2, FP3, Q, R) and Sprint Weekends across all
historical and modern FIA formats (2021-2022 Sprint, 2023 Sprint Shootout ``SS``,
2024-2027 Sprint Qualifying ``SQ``), incremental resume (skips already-ingested valid
sessions), atomic Parquet writes, retry with backoff, and a CLI entrypoint.

Example CLI usage:
    python -m f1_predictor.data.ingest --seasons 2026 --rounds 1 2
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import fastf1
from fastf1.exceptions import DataNotLoadedError
import pandas as pd
import pyarrow.parquet as pq
import yaml

from f1_predictor.data.openf1_fallback import (
    MIN_OPENF1_SEASON,
    OpenF1Client,
    fetch_openf1_session_tables,
)
from f1_predictor.data.schema import (
    TABLE_SCHEMAS,
    coerce_and_validate,
    dataframe_to_arrow_table,
    empty_dataframe,
    is_dnf_status,
    is_sprint_event_format,
    normalize_session_type,
    timedelta_series_to_seconds,
    to_utc_timestamp_series,
)

logger = logging.getLogger(__name__)

# Session types where Fast-F1 timing/DNF status represents a race-distance event.
_RACE_LIKE_SESSIONS = frozenset({"R", "S"})
_QUALI_LIKE_SESSIONS = frozenset({"Q", "SQ"})


@dataclass
class IngestionSummary:
    """Structured report returned after running the ingestion pipeline."""

    seasons_processed: list[int] = field(default_factory=list)
    sessions_ingested: list[tuple[int, int, str]] = field(default_factory=list)
    sessions_skipped_existing: list[tuple[int, int, str]] = field(default_factory=list)
    sessions_skipped_future: list[tuple[int, int, str]] = field(default_factory=list)
    sessions_failed: list[tuple[int, int, str, str]] = field(default_factory=list)


def load_project_config(config_path: Path | str = "configs/config.yaml") -> dict:
    """Load YAML project configuration, returning sensible defaults if absent."""
    path = Path(config_path)
    if not path.exists():
        return {
            "paths": {
                "fastf1_cache": "data/cache",
                "raw_data": "data/raw",
            }
        }
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def enable_fastf1_cache(cache_dir: Path | str) -> Path:
    """Ensure cache directory exists and activate Fast-F1 local cache cleanly."""
    resolved = Path(cache_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    # Fast-F1 >= 3.10 prefers Cache.configure(); fallback to enable_cache() for older versions.
    if hasattr(fastf1.Cache, "configure"):
        fastf1.Cache.configure(cache_dir=str(resolved))
    else:
        fastf1.Cache.enable_cache(str(resolved))
    logger.info("Fast-F1 cache enabled at %s", resolved.resolve())
    return resolved


def parquet_path_for(raw_dir: Path, table_name: str, season: int) -> Path:
    """Return the canonical Parquet file path for a ``(table_name, season)`` pair."""
    return raw_dir / f"{table_name}_{season}.parquet"


def read_existing_table(raw_dir: Path, table_name: str, season: int) -> pd.DataFrame:
    """Read an existing season Parquet table, or return a schema-valid empty DataFrame."""
    path = parquet_path_for(raw_dir, table_name, season)
    if not path.exists():
        return empty_dataframe(table_name)
    df = pd.read_parquet(path)
    if df.empty:
        return empty_dataframe(table_name)
    return coerce_and_validate(df, table_name, check_primary_key=True)


def write_parquet_atomic(df: pd.DataFrame, path: Path, table_name: str) -> None:
    """Validate and atomically write a DataFrame to Parquet using its strict Arrow schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrow_table = dataframe_to_arrow_table(df, table_name)
    tmp_path = path.with_suffix(".parquet.tmp")
    pq.write_table(arrow_table, tmp_path, compression="snappy")
    os.replace(tmp_path, path)


def upsert_table(
    existing: pd.DataFrame,
    new_rows: pd.DataFrame,
    table_name: str,
) -> pd.DataFrame:
    """Merge ``new_rows`` into ``existing`` by deduplicating on the table's primary key.

    New rows replace existing rows with identical primary keys (``keep="last"``),
    ensuring idempotent re-ingestion and zero primary key duplication.
    """
    spec = TABLE_SCHEMAS[table_name]
    if new_rows.empty:
        return coerce_and_validate(existing, table_name, check_primary_key=True)
    new_valid = coerce_and_validate(new_rows, table_name, check_primary_key=True)
    if existing.empty:
        merged = new_valid
    else:
        existing_valid = coerce_and_validate(existing, table_name, check_primary_key=True)
        merged = pd.concat([existing_valid, new_valid], ignore_index=True)
        merged = merged.drop_duplicates(subset=list(spec.primary_key), keep="last")
    sort_cols = list(spec.primary_key)
    merged = merged.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return coerce_and_validate(merged, table_name, check_primary_key=True)


def get_ingested_session_keys(
    results_df: pd.DataFrame,
    laps_df: pd.DataFrame,
    *,
    results_only: bool = False,
) -> set[tuple[int, int, str]]:
    """Return ``(season, round, session_type)`` keys that are already validly stored.

    When ``results_only=False`` (default), requires at least one row in BOTH
    ``session_results`` and ``laps``. When ``results_only=True`` (e.g. 2018–2020
    warm-start ingestion), checks ``session_results`` only.
    """
    if results_df.empty:
        return set()
    res_keys = set(
        zip(
            results_df["season"].astype(int),
            results_df["round"].astype(int),
            results_df["session_type"].astype(str),
        )
    )
    if results_only:
        return res_keys
    if laps_df.empty:
        return set()
    lap_keys = set(
        zip(
            laps_df["season"].astype(int),
            laps_df["round"].astype(int),
            laps_df["session_type"].astype(str),
        )
    )
    return res_keys & lap_keys


def extract_planned_sessions(
    event_row: pd.Series,
    season: int,
) -> list[tuple[str, str, pd.Timestamp | None]]:
    """Extract ordered ``(raw_session_name, canonical_session_type, date_utc)`` for an event.

    Inspects ``Session1``..``Session5`` on a Fast-F1 Event row so Normal Weekends
    (``FP1, FP2, FP3, Q, R``), modern Sprint Weekends (``FP1, SQ, S, Q, R``),
    2023 Sprint Shootout (``FP1, Q, SQ, S, R``), and 2021–2022 Sprint Weekends
    (``FP1, Q, FP2, S, R``) are all discovered accurately without hardcoding order.
    """
    event_format = str(event_row.get("EventFormat", "") or "").strip().lower()
    planned: list[tuple[str, str, pd.Timestamp | None]] = []

    for idx in range(1, 6):
        raw_name = event_row.get(f"Session{idx}")
        if raw_name is None or (isinstance(raw_name, float) and pd.isna(raw_name)):
            continue
        raw_str = str(raw_name).strip()
        if not raw_str or raw_str.lower() in {"none", "nan"}:
            continue
        try:
            canonical = normalize_session_type(
                raw_str, season=season, event_format=event_format
            )
        except ValueError:
            logger.warning(
                "Skipping unrecognized session %r for %d Round %s",
                raw_str,
                season,
                event_row.get("RoundNumber"),
            )
            continue

        raw_dt = event_row.get(f"Session{idx}DateUtc")
        dt_utc: pd.Timestamp | None = None
        if raw_dt is not None and not pd.isna(raw_dt):
            ts = pd.Timestamp(raw_dt)
            dt_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

        planned.append((raw_str, canonical, dt_utc))

    return planned


def build_events_frame(schedule: pd.DataFrame, season: int) -> pd.DataFrame:
    """Transform a Fast-F1 EventSchedule into the canonical ``events`` DataFrame."""
    if schedule.empty:
        return empty_dataframe("events")

    rows: list[dict] = []
    for _, ev in schedule.iterrows():
        round_num = int(ev["RoundNumber"])
        if round_num <= 0:
            continue
        event_format = str(ev.get("EventFormat", "conventional") or "conventional").strip().lower()
        row: dict = {
            "season": season,
            "round": round_num,
            "event_name": str(ev.get("EventName", "")),
            "official_event_name": str(ev.get("OfficialEventName", "")),
            "country": str(ev.get("Country", "")),
            "location": str(ev.get("Location", "")),
            "event_format": event_format,
            "is_sprint_weekend": is_sprint_event_format(event_format),
            "event_date_utc": ev.get("EventDate"),
            "f1_api_support": bool(ev.get("F1ApiSupport", False)),
        }
        for idx in range(1, 6):
            s_name = ev.get(f"Session{idx}")
            row[f"session{idx}_name"] = (
                None if (s_name is None or pd.isna(s_name) or str(s_name).strip() == "")
                else str(s_name).strip()
            )
            row[f"session{idx}_date_utc"] = ev.get(f"Session{idx}DateUtc")
        rows.append(row)

    if not rows:
        return empty_dataframe("events")

    df = pd.DataFrame(rows)
    df["event_date_utc"] = to_utc_timestamp_series(df["event_date_utc"])
    for idx in range(1, 6):
        df[f"session{idx}_date_utc"] = to_utc_timestamp_series(df[f"session{idx}_date_utc"])
    return coerce_and_validate(df, "events", check_primary_key=True)


def _resolve_driver_code(row: pd.Series) -> str:
    """Resolve a non-empty canonical driver identifier (3-letter code with fallback)."""
    for col in ("Abbreviation", "Driver", "DriverNumber", "DriverId"):
        val = row.get(col)
        if val is not None and not pd.isna(val):
            text = str(val).strip()
            if text and text.lower() != "nan":
                return text
    return "UNK"


def _safe_session_attr(session: fastf1.core.Session, attr: str) -> pd.DataFrame | None:
    """Safely access a Fast-F1 session property, returning None if DataNotLoadedError."""
    try:
        val = getattr(session, attr)
        return val if isinstance(val, pd.DataFrame) else None
    except DataNotLoadedError:
        return None


def extract_session_results_frame(
    session: fastf1.core.Session,
    *,
    season: int,
    round_number: int,
    session_type: str,
    raw_session_name: str,
    session_date_utc: pd.Timestamp | None,
) -> pd.DataFrame:
    """Extract and normalize ``session_results`` from a loaded Fast-F1 Session.

    For Free Practice sessions where Fast-F1 ``session.results`` may lack ``Position``
    or fastest lap times, enriches ``position`` and ``time_sec`` from valid laps when
    missing so every session has consistent, audit-ready driver records.
    """
    raw_res = _safe_session_attr(session, "results")
    laps = _safe_session_attr(session, "laps")

    if raw_res is None or raw_res.empty:
        # Fallback: construct driver table from laps if Fast-F1 results table is empty
        if laps is None or laps.empty:
            return empty_dataframe("session_results")
        drivers = (
            laps.groupby("Driver", dropna=True, as_index=False)
            .agg(
                DriverNumber=("DriverNumber", "first"),
                TeamName=("Team", "first"),
                Laps=("LapNumber", "count"),
            )
        )
        raw_res = drivers.rename(columns={"Driver": "Abbreviation"})

    res = raw_res.reset_index(drop=True).copy()

    def _col(name: str, default=None) -> pd.Series:
        if name in res.columns:
            return res[name]
        return pd.Series([default] * len(res), index=res.index)

    driver_codes = res.apply(_resolve_driver_code, axis=1)
    status_series = _col("Status", None)
    classified_series = _col("ClassifiedPosition", None)

    is_race_like = session_type in _RACE_LIKE_SESSIONS
    dnf_flags = [
        is_dnf_status(st, cp) if is_race_like else False
        for st, cp in zip(status_series, classified_series)
    ]

    position_vals = pd.to_numeric(_col("Position"), errors="coerce")
    time_sec_vals = timedelta_series_to_seconds(_col("Time"))
    laps_completed_vals = pd.to_numeric(_col("Laps"), errors="coerce")

    # Enrich FP sessions when Fast-F1 leaves Position / Laps / best Time as NaN.
    if (
        session_type not in _RACE_LIKE_SESSIONS
        and session_type not in _QUALI_LIKE_SESSIONS
        and laps is not None
        and not laps.empty
        and position_vals.isna().all()
    ):
        lap_secs = timedelta_series_to_seconds(laps["LapTime"])
        lap_summary = (
            pd.DataFrame(
                {
                    "driver": laps["Driver"].astype(str),
                    "lap_time_sec": lap_secs,
                }
            )
            .groupby("driver", as_index=False)
            .agg(
                best_lap_sec=("lap_time_sec", "min"),
                lap_count=("driver", "size"),
            )
        )
        lap_summary["fp_rank"] = lap_summary["best_lap_sec"].rank(method="min", ascending=True)
        rank_map = dict(zip(lap_summary["driver"], lap_summary["fp_rank"]))
        best_map = dict(zip(lap_summary["driver"], lap_summary["best_lap_sec"]))
        count_map = dict(zip(lap_summary["driver"], lap_summary["lap_count"]))

        position_vals = driver_codes.map(rank_map).astype("float64")
        time_sec_vals = time_sec_vals.fillna(driver_codes.map(best_map))
        laps_completed_vals = laps_completed_vals.fillna(driver_codes.map(count_map))

    # Also backfill laps_completed in Q/SQ when Fast-F1 reports NaN
    if laps_completed_vals.isna().any() and laps is not None and not laps.empty:
        counts = laps.groupby("Driver").size().to_dict()
        laps_completed_vals = laps_completed_vals.fillna(driver_codes.map(counts))

    # Session date fallback from session.date if schedule timestamp was absent
    if session_date_utc is None and getattr(session, "date", None) is not None:
        ts = pd.Timestamp(session.date)
        session_date_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

    out = pd.DataFrame(
        {
            "season": season,
            "round": round_number,
            "session_type": session_type,
            "raw_session_name": raw_session_name,
            "driver": driver_codes,
            "driver_number": _col("DriverNumber", "").astype("string"),
            "driver_id": _col("DriverId", None).astype("string"),
            "full_name": _col("FullName", None).astype("string"),
            "team_name": _col("TeamName", None).astype("string"),
            "team_id": _col("TeamId", None).astype("string"),
            "team_color": _col("TeamColor", None).astype("string"),
            "position": position_vals,
            "classified_position": classified_series.astype("string"),
            "grid_position": pd.to_numeric(_col("GridPosition"), errors="coerce"),
            "q1_sec": timedelta_series_to_seconds(_col("Q1")),
            "q2_sec": timedelta_series_to_seconds(_col("Q2")),
            "q3_sec": timedelta_series_to_seconds(_col("Q3")),
            "time_sec": time_sec_vals,
            "status": status_series.astype("string"),
            "is_dnf": dnf_flags,
            "points": pd.to_numeric(_col("Points"), errors="coerce"),
            "laps_completed": laps_completed_vals,
            "session_date_utc": pd.Series(
                [session_date_utc] * len(res), dtype="datetime64[us, UTC]"
            ),
        }
    )

    # Guard against rare duplicate driver entries in raw feed (keep first ranked record).
    if out.duplicated(subset=["season", "round", "session_type", "driver"]).any():
        logger.warning(
            "Deduplicating driver rows in %d R%02d %s", season, round_number, session_type
        )
        out = out.sort_values("position", na_position="last").drop_duplicates(
            subset=["season", "round", "session_type", "driver"], keep="first"
        )

    return coerce_and_validate(out, "session_results", check_primary_key=True)


def extract_laps_frame(
    session: fastf1.core.Session,
    *,
    season: int,
    round_number: int,
    session_type: str,
) -> pd.DataFrame:
    """Extract and normalize ``laps`` from a loaded Fast-F1 Session."""
    raw_laps = _safe_session_attr(session, "laps")
    if raw_laps is None or raw_laps.empty:
        return empty_dataframe("laps")

    laps = pd.DataFrame(raw_laps).reset_index(drop=True)

    def _col(name: str, default=None) -> pd.Series:
        if name in laps.columns:
            return laps[name]
        return pd.Series([default] * len(laps), index=laps.index)

    driver_codes = laps.apply(_resolve_driver_code, axis=1)
    lap_numbers = pd.to_numeric(_col("LapNumber"), errors="coerce")

    # Drop malformed rows missing a valid lap number (cannot form primary key).
    valid_mask = lap_numbers.notna()
    if not bool(valid_mask.all()):
        dropped = int((~valid_mask).sum())
        logger.warning(
            "Dropping %d lap row(s) with NaN LapNumber in %d R%02d %s",
            dropped,
            season,
            round_number,
            session_type,
        )
        laps = laps.loc[valid_mask].reset_index(drop=True)
        driver_codes = driver_codes.loc[valid_mask].reset_index(drop=True)
        lap_numbers = lap_numbers.loc[valid_mask].reset_index(drop=True)

    if laps.empty:
        return empty_dataframe("laps")

    pit_out_sec = timedelta_series_to_seconds(_col("PitOutTime"))
    pit_in_sec = timedelta_series_to_seconds(_col("PitInTime"))

    out = pd.DataFrame(
        {
            "season": season,
            "round": round_number,
            "session_type": session_type,
            "driver": driver_codes,
            "driver_number": _col("DriverNumber", "").astype("string"),
            "team_name": _col("Team", None).astype("string"),
            "lap_number": lap_numbers.astype("int32"),
            "stint": pd.to_numeric(_col("Stint"), errors="coerce"),
            "lap_time_sec": timedelta_series_to_seconds(_col("LapTime")),
            "sector1_time_sec": timedelta_series_to_seconds(_col("Sector1Time")),
            "sector2_time_sec": timedelta_series_to_seconds(_col("Sector2Time")),
            "sector3_time_sec": timedelta_series_to_seconds(_col("Sector3Time")),
            "speed_i1": pd.to_numeric(_col("SpeedI1"), errors="coerce"),
            "speed_i2": pd.to_numeric(_col("SpeedI2"), errors="coerce"),
            "speed_fl": pd.to_numeric(_col("SpeedFL"), errors="coerce"),
            "speed_st": pd.to_numeric(_col("SpeedST"), errors="coerce"),
            "compound": _col("Compound", None).astype("string"),
            "tyre_life": pd.to_numeric(_col("TyreLife"), errors="coerce"),
            "fresh_tyre": _col("FreshTyre", pd.NA),
            "track_status": _col("TrackStatus", None).astype("string"),
            "position": pd.to_numeric(_col("Position"), errors="coerce"),
            "is_personal_best": _col("IsPersonalBest", pd.NA),
            "pit_out_time_sec": pit_out_sec,
            "pit_in_time_sec": pit_in_sec,
            "is_pit_out_lap": pit_out_sec.notna(),
            "is_pit_in_lap": pit_in_sec.notna(),
            "lap_start_time_sec": timedelta_series_to_seconds(_col("LapStartTime")),
            "deleted": _col("Deleted", pd.NA),
            "deleted_reason": _col("DeletedReason", None).astype("string"),
            "fastf1_generated": _col("FastF1Generated", pd.NA),
            "is_accurate": _col("IsAccurate", pd.NA),
        }
    )

    pk = ["season", "round", "session_type", "driver", "lap_number"]
    if out.duplicated(subset=pk).any():
        n_dupes = int(out.duplicated(subset=pk).sum())
        logger.warning(
            "Deduplicating %d duplicate lap row(s) in %d R%02d %s",
            n_dupes,
            season,
            round_number,
            session_type,
        )
        out = out.drop_duplicates(subset=pk, keep="last")

    return coerce_and_validate(out, "laps", check_primary_key=True)


def extract_weather_frame(
    session: fastf1.core.Session,
    *,
    season: int,
    round_number: int,
    session_type: str,
) -> pd.DataFrame:
    """Extract and normalize ``weather`` samples from a loaded Fast-F1 Session."""
    raw_weather = _safe_session_attr(session, "weather_data")
    if raw_weather is None or raw_weather.empty:
        return empty_dataframe("weather")

    w = pd.DataFrame(raw_weather).reset_index(drop=True)

    def _col(name: str, default=None) -> pd.Series:
        if name in w.columns:
            return w[name]
        return pd.Series([default] * len(w), index=w.index)

    time_sec = timedelta_series_to_seconds(_col("Time"))
    valid_mask = time_sec.notna()
    w = w.loc[valid_mask].reset_index(drop=True)
    time_sec = time_sec.loc[valid_mask].reset_index(drop=True)

    if w.empty:
        return empty_dataframe("weather")

    out = pd.DataFrame(
        {
            "season": season,
            "round": round_number,
            "session_type": session_type,
            "time_sec": time_sec,
            "air_temp": pd.to_numeric(_col("AirTemp"), errors="coerce"),
            "humidity": pd.to_numeric(_col("Humidity"), errors="coerce"),
            "pressure": pd.to_numeric(_col("Pressure"), errors="coerce"),
            "rainfall": _col("Rainfall", False),
            "track_temp": pd.to_numeric(_col("TrackTemp"), errors="coerce"),
            "wind_direction": pd.to_numeric(_col("WindDirection"), errors="coerce"),
            "wind_speed": pd.to_numeric(_col("WindSpeed"), errors="coerce"),
        }
    )

    pk = ["season", "round", "session_type", "time_sec"]
    out = out.drop_duplicates(subset=pk, keep="last")
    return coerce_and_validate(out, "weather", check_primary_key=True)


def _load_session_with_retry(
    season: int,
    round_number: int,
    raw_session_name: str,
    *,
    load_laps: bool = True,
    load_weather: bool = True,
    load_telemetry: bool = False,
    max_retries: int = 3,
    backoff_seconds: float = 5.0,
) -> fastf1.core.Session:
    """Load a Fast-F1 session with exponential backoff on transient/rate-limit errors."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            session = fastf1.get_session(season, round_number, raw_session_name)
            session.load(
                laps=load_laps,
                telemetry=load_telemetry,
                weather=load_weather,
                messages=False,
            )
            return session
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_retries:
                break
            sleep_sec = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Attempt %d/%d failed for %d R%02d %s (%s). Retrying in %.1fs...",
                attempt,
                max_retries,
                season,
                round_number,
                raw_session_name,
                exc,
                sleep_sec,
            )
            time.sleep(sleep_sec)

    assert last_exc is not None
    raise last_exc


def ingest_season(
    season: int,
    *,
    raw_dir: Path,
    cache_dir: Path,
    rounds: Sequence[int] | None = None,
    sessions_filter: Sequence[str] | None = None,
    force: bool = False,
    load_telemetry: bool = False,
    max_retries: int = 3,
    request_delay_sec: float = 0.0,
    source: str = "auto",
    results_only: bool = False,
) -> IngestionSummary:
    """Incrementally ingest a single Championship season into Silver Parquet tables.

    Args:
        season: Championship year (e.g. ``2026``).
        raw_dir: Output directory for ``{table}_{season}.parquet``.
        cache_dir: Local Fast-F1 cache directory.
        rounds: Optional whitelist of round numbers to ingest (None = all rounds).
        sessions_filter: Optional whitelist of canonical session types (e.g. ``["Q", "R"]``).
        force: If True, re-ingest sessions even if already validly present in Parquet.
        load_telemetry: Whether to also download car/position telemetry into Fast-F1 cache.
        max_retries: Maximum retry attempts per session on transient failures.
        request_delay_sec: Optional polite delay between Fast-F1 session loads.
        source: Data backend strategy: ``"auto"`` (Fast-F1 primary, falling back to OpenF1
            historical API for >=2023 if Fast-F1 live timing is unauthenticated/unavailable),
            ``"fastf1"`` (Fast-F1 only), or ``"openf1"`` (OpenF1 + Fast-F1 schedule).
        results_only: If True, load only Fast-F1/Ergast ``session_results`` (no laps/weather),
            ideal for fast 2018–2020 warm-start ingestion without F1 TV credentials.

    Returns:
        An ``IngestionSummary`` detailing ingested, skipped, and failed sessions.
    """
    enable_fastf1_cache(cache_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary = IngestionSummary(seasons_processed=[season])
    openf1_client = (
        OpenF1Client(cache_dir)
        if (not results_only and source in {"auto", "openf1"})
        else None
    )

    logger.info("Fetching %d event schedule from Fast-F1...", season)
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    events_new = build_events_frame(schedule, season)

    # Persist/merge schedule metadata immediately
    events_existing = read_existing_table(raw_dir, "events", season)
    events_merged = upsert_table(events_existing, events_new, "events")
    write_parquet_atomic(events_merged, parquet_path_for(raw_dir, "events", season), "events")

    results_df = read_existing_table(raw_dir, "session_results", season)
    laps_df = read_existing_table(raw_dir, "laps", season)
    weather_df = read_existing_table(raw_dir, "weather", season)

    existing_keys = (
        set()
        if force
        else get_ingested_session_keys(results_df, laps_df, results_only=results_only)
    )
    normalized_filter = (
        {normalize_session_type(s, season=season) for s in sessions_filter}
        if sessions_filter
        else None
    )
    rounds_set = set(rounds) if rounds else None
    now_utc = pd.Timestamp.now(tz="UTC")
    # Once Fast-F1 live timing fails (e.g. HTTP 401 without F1 TV) on a >=2023 season,
    # skip redundant live-timing probes on subsequent sessions and enrich via OpenF1 directly.
    fastf1_livetiming_unavailable = False

    for _, ev in schedule.iterrows():
        round_num = int(ev["RoundNumber"])
        if round_num <= 0:
            continue
        if rounds_set is not None and round_num not in rounds_set:
            continue

        event_name = str(ev.get("EventName", f"Round {round_num}"))
        event_format = str(ev.get("EventFormat", "conventional"))
        planned_sessions = extract_planned_sessions(ev, season)

        logger.info(
            "Processing %d Round %02d — %s (format=%s, sessions=%s)",
            season,
            round_num,
            event_name,
            event_format,
            [c for _, c, _ in planned_sessions],
        )

        round_dirty = False
        for raw_session_name, canonical_type, session_dt_utc in planned_sessions:
            if normalized_filter is not None and canonical_type not in normalized_filter:
                continue

            key = (season, round_num, canonical_type)
            if not force and key in existing_keys:
                logger.info("  [SKIP-EXISTS] %d R%02d %s", season, round_num, canonical_type)
                summary.sessions_skipped_existing.append(key)
                continue

            if session_dt_utc is not None and session_dt_utc > now_utc:
                logger.info(
                    "  [SKIP-FUTURE] %d R%02d %s (scheduled %s)",
                    season,
                    round_num,
                    canonical_type,
                    session_dt_utc.isoformat(),
                )
                summary.sessions_skipped_future.append(key)
                continue

            logger.info(
                "  [INGEST] %d R%02d %s (%s)...",
                season,
                round_num,
                canonical_type,
                raw_session_name,
            )
            try:
                res_part = empty_dataframe("session_results")
                laps_part = empty_dataframe("laps")
                weather_part = empty_dataframe("weather")
                backend_used = "fastf1"

                use_fastf1 = source in {"auto", "fastf1"} and not (
                    fastf1_livetiming_unavailable
                    and season >= MIN_OPENF1_SEASON
                    and canonical_type not in {"Q", "S", "R"}
                )
                if use_fastf1:
                    want_laps = (not results_only) and not (
                        fastf1_livetiming_unavailable and season >= MIN_OPENF1_SEASON
                    )
                    want_weather = want_laps
                    session = _load_session_with_retry(
                        season,
                        round_num,
                        raw_session_name,
                        load_laps=want_laps,
                        load_weather=want_weather,
                        load_telemetry=load_telemetry and want_laps,
                        max_retries=max_retries,
                    )
                    res_part = extract_session_results_frame(
                        session,
                        season=season,
                        round_number=round_num,
                        session_type=canonical_type,
                        raw_session_name=raw_session_name,
                        session_date_utc=session_dt_utc,
                    )
                    if want_laps:
                        laps_part = extract_laps_frame(
                            session,
                            season=season,
                            round_number=round_num,
                            session_type=canonical_type,
                        )
                        weather_part = extract_weather_frame(
                            session,
                            season=season,
                            round_number=round_num,
                            session_type=canonical_type,
                        )
                        if laps_part.empty and season >= MIN_OPENF1_SEASON and source == "auto":
                            fastf1_livetiming_unavailable = True

                needs_openf1 = (not results_only) and (
                    source == "openf1"
                    or (
                        source == "auto"
                        and season >= MIN_OPENF1_SEASON
                        and (laps_part.empty or res_part.empty)
                    )
                )
                if needs_openf1 and openf1_client is not None:
                    if source == "auto" and not fastf1_livetiming_unavailable:
                        logger.info(
                            "  [FALLBACK->OpenF1] Fast-F1 live timing unavailable for %d R%02d %s "
                            "(configure F1_USERNAME/F1_PASSWORD for F1TV live timing); "
                            "enriching via OpenF1 historical API.",
                            season,
                            round_num,
                            canonical_type,
                        )
                    res_part, laps_part, weather_part = fetch_openf1_session_tables(
                        openf1_client,
                        season=season,
                        round_number=round_num,
                        session_type=canonical_type,
                        raw_session_name=raw_session_name,
                        session_date_utc=session_dt_utc,
                        location=str(ev.get("Location") or ""),
                        country=str(ev.get("Country") or ""),
                        fastf1_results_df=res_part if not res_part.empty else None,
                    )
                    backend_used = "fastf1+openf1" if source == "auto" else "openf1"

                if res_part.empty and laps_part.empty:
                    raise RuntimeError(
                        f"No session results or lap timing data available for "
                        f"{season} R{round_num:02d} {canonical_type}"
                    )

                results_df = upsert_table(results_df, res_part, "session_results")
                laps_df = upsert_table(laps_df, laps_part, "laps")
                weather_df = upsert_table(weather_df, weather_part, "weather")
                if results_only and not res_part.empty:
                    existing_keys.add(key)
                elif not res_part.empty and not laps_part.empty:
                    existing_keys.add(key)
                summary.sessions_ingested.append(key)
                round_dirty = True

                logger.info(
                    "  [OK:%s] %d R%02d %s -> results=%d, laps=%d, weather=%d",
                    backend_used,
                    season,
                    round_num,
                    canonical_type,
                    len(res_part),
                    len(laps_part),
                    len(weather_part),
                )
                if request_delay_sec > 0:
                    time.sleep(request_delay_sec)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "  [FAIL] %d R%02d %s (%s): %s",
                    season,
                    round_num,
                    canonical_type,
                    raw_session_name,
                    exc,
                )
                summary.sessions_failed.append((season, round_num, canonical_type, str(exc)))

        # Flush after each round so partial progress is durably persisted.
        if round_dirty:
            write_parquet_atomic(
                results_df, parquet_path_for(raw_dir, "session_results", season), "session_results"
            )
            write_parquet_atomic(laps_df, parquet_path_for(raw_dir, "laps", season), "laps")
            write_parquet_atomic(
                weather_df, parquet_path_for(raw_dir, "weather", season), "weather"
            )

    return summary


def ingest_seasons(
    seasons: Iterable[int],
    *,
    raw_dir: Path | str,
    cache_dir: Path | str,
    rounds: Sequence[int] | None = None,
    sessions_filter: Sequence[str] | None = None,
    force: bool = False,
    load_telemetry: bool = False,
    max_retries: int = 3,
    request_delay_sec: float = 0.0,
    source: str = "auto",
    results_only: bool = False,
) -> IngestionSummary:
    """Run incremental ingestion across multiple Championship seasons."""
    combined = IngestionSummary()
    raw_path = Path(raw_dir)
    cache_path = Path(cache_dir)

    for season in seasons:
        part = ingest_season(
            int(season),
            raw_dir=raw_path,
            cache_dir=cache_path,
            rounds=rounds,
            sessions_filter=sessions_filter,
            force=force,
            load_telemetry=load_telemetry,
            max_retries=max_retries,
            request_delay_sec=request_delay_sec,
            source=source,
            results_only=results_only,
        )
        combined.seasons_processed.extend(part.seasons_processed)
        combined.sessions_ingested.extend(part.sessions_ingested)
        combined.sessions_skipped_existing.extend(part.sessions_skipped_existing)
        combined.sessions_skipped_future.extend(part.sessions_skipped_future)
        combined.sessions_failed.extend(part.sessions_failed)

    return combined


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m f1_predictor.data.ingest",
        description="Incrementally ingest Fast-F1 session data into Parquet tables.",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        required=True,
        help="One or more Championship seasons to ingest (e.g. --seasons 2026).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        nargs="+",
        default=None,
        help="Optional round numbers to ingest (e.g. --rounds 1 2). Defaults to all rounds.",
    )
    parser.add_argument(
        "--sessions",
        type=str,
        nargs="+",
        default=None,
        help="Optional session filter (e.g. --sessions FP1 SQ S Q R).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default=None,
        help="Override output Parquet directory (defaults to config paths.raw_data).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Override Fast-F1 cache directory (defaults to config paths.fastf1_cache).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest sessions even if already present in Parquet.",
    )
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Also load telemetry channels into Fast-F1 local cache (slower).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts per session on transient errors.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between session fetches to avoid rate limits.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        choices=["auto", "fastf1", "openf1"],
        help="Backend source strategy: auto (Fast-F1 primary + OpenF1 fallback), fastf1, or openf1.",
    )
    parser.add_argument(
        "--results-only",
        action="store_true",
        help="Load only session_results (no laps/weather) for fast 2018-2020 warm-start backfill.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Fast-F1 incremental ingestion."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Silence verbose Fast-F1 internal HTTP chatter unless DEBUG is requested.
    if args.log_level != "DEBUG":
        logging.getLogger("fastf1").setLevel(logging.WARNING)

    cfg = load_project_config(args.config)
    paths_cfg = cfg.get("paths", {})
    raw_dir = args.raw_dir or paths_cfg.get("raw_data", "data/raw")
    cache_dir = args.cache_dir or paths_cfg.get("fastf1_cache", "data/cache")

    summary = ingest_seasons(
        args.seasons,
        raw_dir=raw_dir,
        cache_dir=cache_dir,
        rounds=args.rounds,
        sessions_filter=args.sessions,
        force=args.force,
        load_telemetry=args.telemetry,
        max_retries=args.max_retries,
        request_delay_sec=args.delay,
        source=args.source,
        results_only=args.results_only,
    )

    logger.info(
        "Ingestion complete | seasons=%s | ingested=%d | skipped_existing=%d | "
        "skipped_future=%d | failed=%d",
        summary.seasons_processed,
        len(summary.sessions_ingested),
        len(summary.sessions_skipped_existing),
        len(summary.sessions_skipped_future),
        len(summary.sessions_failed),
    )
    return 1 if summary.sessions_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
