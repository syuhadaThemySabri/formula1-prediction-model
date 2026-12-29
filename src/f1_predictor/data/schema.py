"""Standardized data schemas, normalization helpers, and validators for F1 raw tables.

Defines canonical schemas for the four Silver-layer Parquet tables stored in ``data/raw/``:
- ``events``: Grand Prix weekend schedule & format metadata.
- ``session_results``: Per-driver classification, grid, qualifying times, and DNF status.
- ``laps``: Per-lap timing, sectors, speed traps, tyre stint, and track status.
- ``weather``: Time-indexed circuit weather telemetry per session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd
import pyarrow as pa


class SchemaValidationError(ValueError):
    """Raised when a DataFrame violates its canonical table schema or primary key constraints."""


# Canonical session types used across the entire pipeline (normal & sprint weekends).
CANONICAL_SESSION_TYPES: tuple[str, ...] = ("FP1", "FP2", "FP3", "SQ", "S", "Q", "R")

# Mapping from Fast-F1 session names / historical abbreviations to canonical codes.
_SESSION_NAME_MAP: Mapping[str, str] = {
    "practice 1": "FP1",
    "fp1": "FP1",
    "practice 2": "FP2",
    "fp2": "FP2",
    "practice 3": "FP3",
    "fp3": "FP3",
    "sprint qualifying": "SQ",
    "sprint shootout": "SQ",
    "sq": "SQ",
    "ss": "SQ",
    "sprint": "S",
    "sp": "S",
    "s": "S",
    "qualifying": "Q",
    "q": "Q",
    "race": "R",
    "r": "R",
}

SPRINT_EVENT_FORMATS: frozenset[str] = frozenset(
    {"sprint", "sprint_shootout", "sprint_qualifying"}
)


def normalize_session_type(
    raw_name: str,
    *,
    season: int | None = None,
    event_format: str | None = None,
) -> str:
    """Normalize a Fast-F1 or FIA session name/abbreviation into a canonical session code.

    Handles historical naming changes:
    - 2021–2022 ``sprint`` format: the 100 km Sprint Race was sometimes labelled
      ``"Sprint Qualifying"`` in legacy feeds (no separate Sprint Shootout existed).
    - 2023 ``sprint_shootout`` format: ``"Sprint Shootout"`` / ``"SS"`` maps to ``"SQ"``.
    - 2024–2027 ``sprint_qualifying`` format: ``"Sprint Qualifying"`` maps to ``"SQ"``
      and ``"Sprint"`` / ``"SP"`` maps to ``"S"``.

    Args:
        raw_name: Raw session name or abbreviation from Fast-F1/FIA.
        season: Championship year (used to disambiguate 2021–2022 Sprint naming).
        event_format: Optional Fast-F1 ``EventFormat`` string.

    Returns:
        Canonical session code in ``{"FP1", "FP2", "FP3", "SQ", "S", "Q", "R"}``.

    Raises:
        ValueError: If ``raw_name`` cannot be mapped to a known championship session.
    """
    if not raw_name or not isinstance(raw_name, str):
        raise ValueError(f"Invalid session name: {raw_name!r}")

    key = raw_name.strip().lower()

    # In 2021-2022 ('sprint' format), the Sprint race itself was officially called
    # "Sprint Qualifying" and there was no separate Sprint Shootout session.
    if key == "sprint qualifying" and (
        event_format == "sprint" or (season is not None and season in (2021, 2022))
    ):
        return "S"

    if key in _SESSION_NAME_MAP:
        return _SESSION_NAME_MAP[key]

    raise ValueError(f"Unrecognized F1 session name: {raw_name!r}")


def is_sprint_event_format(event_format: str | None) -> bool:
    """Return True if a Fast-F1 EventFormat string denotes a Sprint Weekend."""
    if not event_format:
        return False
    return str(event_format).strip().lower() in SPRINT_EVENT_FORMATS


def is_dnf_status(status: object, classified_position: object = None) -> bool:
    """Infer whether a driver did not finish (DNF/DNS/DSQ/NC) a Race or Sprint session.

    A driver is treated as having finished if ``status`` is ``"Finished"`` or indicates
    finishing lapped (``"+1 Lap"``, ``"+2 Laps"``, ``"Lapped"``). For non-race sessions
    where ``status`` is empty/NaN, returns ``False``.
    """
    if status is None or pd.isna(status):
        return False
    text = str(status).strip()
    if not text:
        return False
    lower = text.lower()
    if lower == "finished" or lower == "lapped" or (lower.startswith("+") and "lap" in lower):
        return False
    if classified_position is not None and not pd.isna(classified_position):
        pos_str = str(classified_position).strip().upper()
        if pos_str in {"R", "D", "E", "W", "F", "N"}:
            return True
    return True


@dataclass(frozen=True)
class TableSchema:
    """Column, Arrow type, and primary-key specification for a raw Parquet table."""

    name: str
    arrow_schema: pa.Schema
    primary_key: tuple[str, ...]
    non_null_columns: tuple[str, ...]

    @property
    def columns(self) -> list[str]:
        """Ordered list of canonical column names."""
        return list(self.arrow_schema.names)


_UTC_TS = pa.timestamp("us", tz="UTC")

EVENTS_SCHEMA = TableSchema(
    name="events",
    arrow_schema=pa.schema(
        [
            ("season", pa.int32()),
            ("round", pa.int32()),
            ("event_name", pa.string()),
            ("official_event_name", pa.string()),
            ("country", pa.string()),
            ("location", pa.string()),
            ("event_format", pa.string()),
            ("is_sprint_weekend", pa.bool_()),
            ("event_date_utc", _UTC_TS),
            ("session1_name", pa.string()),
            ("session1_date_utc", _UTC_TS),
            ("session2_name", pa.string()),
            ("session2_date_utc", _UTC_TS),
            ("session3_name", pa.string()),
            ("session3_date_utc", _UTC_TS),
            ("session4_name", pa.string()),
            ("session4_date_utc", _UTC_TS),
            ("session5_name", pa.string()),
            ("session5_date_utc", _UTC_TS),
            ("f1_api_support", pa.bool_()),
        ]
    ),
    primary_key=("season", "round"),
    non_null_columns=("season", "round", "event_name", "event_format", "is_sprint_weekend"),
)

SESSION_RESULTS_SCHEMA = TableSchema(
    name="session_results",
    arrow_schema=pa.schema(
        [
            ("season", pa.int32()),
            ("round", pa.int32()),
            ("session_type", pa.string()),
            ("raw_session_name", pa.string()),
            ("driver", pa.string()),
            ("driver_number", pa.string()),
            ("driver_id", pa.string()),
            ("full_name", pa.string()),
            ("team_name", pa.string()),
            ("team_id", pa.string()),
            ("team_color", pa.string()),
            ("position", pa.float64()),
            ("classified_position", pa.string()),
            ("grid_position", pa.float64()),
            ("q1_sec", pa.float64()),
            ("q2_sec", pa.float64()),
            ("q3_sec", pa.float64()),
            ("time_sec", pa.float64()),
            ("status", pa.string()),
            ("is_dnf", pa.bool_()),
            ("points", pa.float64()),
            ("laps_completed", pa.float64()),
            ("session_date_utc", _UTC_TS),
        ]
    ),
    primary_key=("season", "round", "session_type", "driver"),
    non_null_columns=("season", "round", "session_type", "driver"),
)

LAPS_SCHEMA = TableSchema(
    name="laps",
    arrow_schema=pa.schema(
        [
            ("season", pa.int32()),
            ("round", pa.int32()),
            ("session_type", pa.string()),
            ("driver", pa.string()),
            ("driver_number", pa.string()),
            ("team_name", pa.string()),
            ("lap_number", pa.int32()),
            ("stint", pa.float64()),
            ("lap_time_sec", pa.float64()),
            ("sector1_time_sec", pa.float64()),
            ("sector2_time_sec", pa.float64()),
            ("sector3_time_sec", pa.float64()),
            ("speed_i1", pa.float64()),
            ("speed_i2", pa.float64()),
            ("speed_fl", pa.float64()),
            ("speed_st", pa.float64()),
            ("compound", pa.string()),
            ("tyre_life", pa.float64()),
            ("fresh_tyre", pa.bool_()),
            ("track_status", pa.string()),
            ("position", pa.float64()),
            ("is_personal_best", pa.bool_()),
            ("pit_out_time_sec", pa.float64()),
            ("pit_in_time_sec", pa.float64()),
            ("is_pit_out_lap", pa.bool_()),
            ("is_pit_in_lap", pa.bool_()),
            ("lap_start_time_sec", pa.float64()),
            ("deleted", pa.bool_()),
            ("deleted_reason", pa.string()),
            ("fastf1_generated", pa.bool_()),
            ("is_accurate", pa.bool_()),
        ]
    ),
    primary_key=("season", "round", "session_type", "driver", "lap_number"),
    non_null_columns=("season", "round", "session_type", "driver", "lap_number"),
)

WEATHER_SCHEMA = TableSchema(
    name="weather",
    arrow_schema=pa.schema(
        [
            ("season", pa.int32()),
            ("round", pa.int32()),
            ("session_type", pa.string()),
            ("time_sec", pa.float64()),
            ("air_temp", pa.float64()),
            ("humidity", pa.float64()),
            ("pressure", pa.float64()),
            ("rainfall", pa.bool_()),
            ("track_temp", pa.float64()),
            ("wind_direction", pa.float64()),
            ("wind_speed", pa.float64()),
        ]
    ),
    primary_key=("season", "round", "session_type", "time_sec"),
    non_null_columns=("season", "round", "session_type", "time_sec"),
)

TABLE_SCHEMAS: dict[str, TableSchema] = {
    "events": EVENTS_SCHEMA,
    "session_results": SESSION_RESULTS_SCHEMA,
    "laps": LAPS_SCHEMA,
    "weather": WEATHER_SCHEMA,
}


def timedelta_series_to_seconds(series: pd.Series) -> pd.Series:
    """Convert a pandas Timedelta/numeric Series to float64 seconds (NaT/null -> NaN)."""
    if series.empty or bool(series.isna().all()):
        return pd.Series(float("nan"), index=series.index, dtype="float64")
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds().astype("float64")
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.Series(float("nan"), index=series.index, dtype="float64")
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    converted = pd.to_timedelta(series, errors="coerce")
    return converted.dt.total_seconds().astype("float64")


def to_utc_timestamp_series(series: pd.Series) -> pd.Series:
    """Normalize a datetime/object Series into UTC microsecond timestamps."""
    if series.empty:
        return pd.Series(dtype="datetime64[us, UTC]", index=series.index)
    ts = pd.to_datetime(series, errors="coerce", utc=True)
    return ts.dt.as_unit("us")


def _coerce_column(series: pd.Series, field: pa.Field) -> pd.Series:
    """Coerce a pandas Series to match a PyArrow field type safely."""
    pa_type = field.type
    if pa.types.is_int32(pa_type):
        return pd.to_numeric(series, errors="coerce").astype("Int32")
    if pa.types.is_float64(pa_type):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    if pa.types.is_boolean(pa_type):
        if pd.api.types.is_bool_dtype(series):
            return series.astype("boolean")
        mapped = series.map(
            lambda v: pd.NA
            if (v is None or (isinstance(v, float) and pd.isna(v)) or pd.isna(v))
            else bool(v)
            if isinstance(v, (bool, int))
            else str(v).strip().lower() in {"true", "1", "yes"}
        )
        return mapped.astype("boolean")
    if pa.types.is_string(pa_type):
        return series.astype("string")
    if pa.types.is_timestamp(pa_type):
        return to_utc_timestamp_series(series)
    return series


def coerce_and_validate(
    df: pd.DataFrame,
    table_name: str,
    *,
    check_primary_key: bool = True,
) -> pd.DataFrame:
    """Align column order, coerce canonical dtypes, and validate constraints for a table.

    Args:
        df: Input DataFrame for ``table_name``.
        table_name: One of ``events``, ``session_results``, ``laps``, ``weather``.
        check_primary_key: Whether to enforce uniqueness of the table's primary key.

    Returns:
        A validated copy of ``df`` with canonical column order and dtypes.

    Raises:
        SchemaValidationError: If required columns are missing, non-null keys contain
            nulls, session types are invalid, or primary keys are duplicated.
    """
    if table_name not in TABLE_SCHEMAS:
        raise SchemaValidationError(f"Unknown table name: {table_name!r}")

    spec = TABLE_SCHEMAS[table_name]
    missing = [col for col in spec.columns if col not in df.columns]
    if missing:
        raise SchemaValidationError(
            f"Table '{table_name}' is missing required columns: {missing}"
        )

    out = df.loc[:, spec.columns].copy()
    for field in spec.arrow_schema:
        out[field.name] = _coerce_column(out[field.name], field)

    for col in spec.non_null_columns:
        null_count = int(out[col].isna().sum())
        if null_count > 0:
            raise SchemaValidationError(
                f"Table '{table_name}' has {null_count} null value(s) in non-null column '{col}'."
            )

    if "session_type" in out.columns and not out.empty:
        invalid_sessions = set(out["session_type"].dropna().unique()) - set(
            CANONICAL_SESSION_TYPES
        )
        if invalid_sessions:
            raise SchemaValidationError(
                f"Table '{table_name}' contains invalid session_type values: {sorted(invalid_sessions)}"
            )

    if check_primary_key and not out.empty:
        dupes = out.duplicated(subset=list(spec.primary_key), keep=False)
        if bool(dupes.any()):
            n_dupes = int(dupes.sum())
            sample = out.loc[dupes, list(spec.primary_key)].head(5).to_dict(orient="records")
            raise SchemaValidationError(
                f"Table '{table_name}' has {n_dupes} rows with duplicate primary key "
                f"{spec.primary_key}. Sample: {sample}"
            )

    return out


def dataframe_to_arrow_table(df: pd.DataFrame, table_name: str) -> pa.Table:
    """Validate a DataFrame and convert it to a strictly typed PyArrow Table."""
    validated = coerce_and_validate(df, table_name, check_primary_key=True)
    spec = TABLE_SCHEMAS[table_name]
    return pa.Table.from_pandas(validated, schema=spec.arrow_schema, preserve_index=False)


def empty_dataframe(table_name: str) -> pd.DataFrame:
    """Return an empty DataFrame conforming to ``table_name``'s canonical schema."""
    spec = TABLE_SCHEMAS[table_name]
    return spec.arrow_schema.empty_table().to_pandas()
