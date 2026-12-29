"""Sanctioned OpenF1 historical API fallback client with local JSON caching.

Starting in 2026 (Fast-F1 >= 3.9/3.10), Formula 1 gates ``livetiming.formula1.com``
behind an F1 TV account token (HTTP 401 without ``F1_USERNAME`` / ``F1_PASSWORD``).
OpenF1 (``https://api.openf1.org/v1``) provides free, unauthenticated access to
completed F1 sessions from 2023 onwards (laps, stints, weather, pit stops, race
control, and session results).

This module caches responses under ``data/cache/openf1/``, respects OpenF1's free-tier
rate limits with polite pacing and 429 backoff, and transforms OpenF1 payloads into
the exact canonical DataFrames defined in :mod:`f1_predictor.data.schema`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from f1_predictor.data.schema import (
    coerce_and_validate,
    empty_dataframe,
    is_dnf_status,
    normalize_session_type,
)

logger = logging.getLogger(__name__)

OPENF1_BASE_URL = "https://api.openf1.org/v1"
MIN_OPENF1_SEASON = 2023


class OpenF1Client:
    """Rate-limited, file-cached HTTP client for the OpenF1 historical API."""

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        min_interval_sec: float = 0.45,
        max_retries: int = 4,
        timeout_sec: float = 30.0,
    ) -> None:
        self.cache_dir = Path(cache_dir) / "openf1"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec
        self._last_request_ts = 0.0
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": "f1-predictor/0.1 (research)"})
        self._sessions_by_year: dict[int, list[dict[str, Any]]] = {}

    def _cache_path(self, endpoint: str, params: dict[str, Any]) -> Path:
        canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha1(f"{endpoint}?{canonical}".encode("utf-8")).hexdigest()[:16]
        safe_ep = endpoint.replace("/", "_")
        return self.cache_dir / f"{safe_ep}_{digest}.json"

    def get(self, endpoint: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Fetch an OpenF1 list endpoint with local disk cache and 429 retry."""
        params = params or {}
        cache_file = self._cache_path(endpoint, params)
        if cache_file.exists():
            with cache_file.open("r", encoding="utf-8") as fh:
                return json.load(fh)

        url = f"{OPENF1_BASE_URL}/{endpoint}"
        for attempt in range(1, self.max_retries + 1):
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_request_ts = time.monotonic()

            try:
                resp = self._http.get(url, params=params, timeout=self.timeout_sec)
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise RuntimeError(f"OpenF1 request failed for {endpoint}: {exc}") from exc
                time.sleep(2.0 * attempt)
                continue

            if resp.status_code == 200:
                payload = resp.json()
                data = payload if isinstance(payload, list) else []
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(cache_file)
                return data
            if resp.status_code == 404:
                # Endpoint genuinely has no records for this query (e.g. pit in FP/Q)
                return []
            if resp.status_code == 429:
                wait = max(2.5 * attempt, float(resp.headers.get("Retry-After", 3)))
                # Adaptively pace subsequent calls to OpenF1's 30 req/min free tier
                self.min_interval_sec = max(self.min_interval_sec, 2.05)
                logger.warning(
                    "OpenF1 429 rate-limited on %s (attempt %d/%d); sleeping %.1fs",
                    endpoint,
                    attempt,
                    self.max_retries,
                    wait,
                )
                time.sleep(wait)
                continue

            if attempt >= self.max_retries:
                raise RuntimeError(
                    f"OpenF1 HTTP {resp.status_code} for {endpoint} ({params}): {resp.text[:200]}"
                )
            time.sleep(2.0 * attempt)

        return []

    def list_year_sessions(self, season: int) -> list[dict[str, Any]]:
        """Return all OpenF1 session records for a given Championship season."""
        if season not in self._sessions_by_year:
            self._sessions_by_year[season] = self.get("sessions", {"year": season})
        return self._sessions_by_year[season]

    def resolve_session(
        self,
        *,
        season: int,
        canonical_session_type: str,
        session_date_utc: pd.Timestamp | None,
        location: str | None = None,
        country: str | None = None,
    ) -> dict[str, Any] | None:
        """Match a Fast-F1 schedule session to its OpenF1 ``session_key`` metadata."""
        if season < MIN_OPENF1_SEASON:
            return None

        candidates = self.list_year_sessions(season)
        matched: list[tuple[float, dict[str, Any]]] = []
        loc_norm = (location or "").strip().lower()
        cty_norm = (country or "").strip().lower()

        for rec in candidates:
            raw_name = str(rec.get("session_name") or "").strip()
            if not raw_name or raw_name.lower().startswith("day "):
                continue
            try:
                rec_canonical = normalize_session_type(raw_name, season=season)
            except ValueError:
                continue
            if rec_canonical != canonical_session_type:
                continue

            rec_dt = pd.to_datetime(rec.get("date_start"), utc=True, errors="coerce")
            if session_date_utc is not None and pd.notna(rec_dt):
                diff_hours = abs((rec_dt - session_date_utc).total_seconds()) / 3600.0
                if diff_hours <= 12.0:
                    matched.append((diff_hours, rec))
                    continue

            # Fallback match by location/country if timestamps were missing
            rec_loc = str(rec.get("location") or "").strip().lower()
            rec_cty = str(rec.get("country_name") or "").strip().lower()
            if (loc_norm and (loc_norm in rec_loc or rec_loc in loc_norm)) or (
                cty_norm and (cty_norm in rec_cty or rec_cty in cty_norm)
            ):
                matched.append((24.0, rec))

        if not matched:
            return None
        matched.sort(key=lambda item: item[0])
        return matched[0][1]


def _build_track_status_intervals(
    race_control: list[dict[str, Any]],
) -> list[tuple[pd.Timestamp, str]]:
    """Convert OpenF1 race_control flag messages into ordered (timestamp, status_code) events."""
    events: list[tuple[pd.Timestamp, str]] = []
    for msg in race_control:
        ts = pd.to_datetime(msg.get("date"), utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        category = str(msg.get("category") or "").upper()
        flag = str(msg.get("flag") or "").upper()
        text = str(msg.get("message") or "").upper()

        code: str | None = None
        if "SAFETY CAR" in category or "SAFETY CAR" in text:
            if "VIRTUAL" in text:
                code = "7" if "ENDING" in text else "6"
            elif "IN THIS LAP" in text or "ENDING" in text:
                code = "1"
            elif "DEPLOYED" in text:
                code = "4"
        elif flag == "RED":
            code = "5"
        elif flag in {"YELLOW", "DOUBLE YELLOW"}:
            code = "2"
        elif flag in {"GREEN", "CLEAR"}:
            code = "1"

        if code is not None:
            events.append((ts, code))

    events.sort(key=lambda x: x[0])
    return events


def _lap_track_status(
    lap_start: pd.Timestamp,
    lap_end: pd.Timestamp,
    rc_events: list[tuple[pd.Timestamp, str]],
) -> str:
    """Compute a Fast-F1-compatible concatenated track_status string for a lap window."""
    if pd.isna(lap_start) or not rc_events:
        return "1"

    active = "1"
    seen: list[str] = []
    for ts, code in rc_events:
        if ts <= lap_start:
            active = code
        elif pd.notna(lap_end) and ts <= lap_end:
            if not seen:
                seen.append(active)
            if code not in seen:
                seen.append(code)
            active = code
        else:
            break

    if not seen:
        seen.append(active)
    return "".join(seen)


def fetch_openf1_session_tables(
    client: OpenF1Client,
    *,
    season: int,
    round_number: int,
    session_type: str,
    raw_session_name: str,
    session_date_utc: pd.Timestamp | None,
    location: str | None,
    country: str | None,
    fastf1_results_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch canonical ``(session_results, laps, weather)`` tables from OpenF1.

    When ``fastf1_results_df`` (e.g. from Fast-F1's Ergast/Jolpica backend) is
    provided, fields such as ``grid_position``, ``status``, ``driver_id``,
    ``team_id``, and ``classified_position`` are seamlessly merged in.
    """
    sess_meta = client.resolve_session(
        season=season,
        canonical_session_type=session_type,
        session_date_utc=session_date_utc,
        location=location,
        country=country,
    )
    if sess_meta is None:
        raise RuntimeError(
            f"OpenF1 session not found for {season} R{round_number:02d} {session_type}"
        )

    session_key = int(sess_meta["session_key"])
    session_start = pd.to_datetime(sess_meta.get("date_start"), utc=True, errors="coerce")
    if session_date_utc is None and pd.notna(session_start):
        session_date_utc = session_start

    drivers_raw = client.get("drivers", {"session_key": session_key})
    results_raw = client.get("session_result", {"session_key": session_key})
    laps_raw = client.get("laps", {"session_key": session_key})
    stints_raw = client.get("stints", {"session_key": session_key})
    weather_raw = client.get("weather", {"session_key": session_key})
    # Pit stop endpoint is only required for Race & Sprint; skipping on FP/Q/SQ saves ~10% API calls
    pit_raw = (
        client.get("pit", {"session_key": session_key})
        if session_type in {"R", "S"}
        else []
    )
    rc_raw = client.get("race_control", {"session_key": session_key})

    # Optional starting grid for Race / Sprint (keyed on Qualifying / SQ session in same meeting)
    grid_by_num: dict[str, float] = {}
    if session_type in {"R", "S"}:
        q_type = "Q" if session_type == "R" else "SQ"
        meeting_key = sess_meta.get("meeting_key")
        q_meta = None
        if meeting_key is not None:
            for rec in client.list_year_sessions(season):
                if rec.get("meeting_key") != meeting_key:
                    continue
                raw_n = str(rec.get("session_name") or "").strip()
                try:
                    if normalize_session_type(raw_n, season=season) == q_type:
                        q_meta = rec
                        break
                except ValueError:
                    continue
        if q_meta is None:
            q_meta = client.resolve_session(
                season=season,
                canonical_session_type=q_type,
                session_date_utc=None,
                location=sess_meta.get("location") or location,
                country=sess_meta.get("country_name") or country,
            )
        if q_meta is not None:
            for g in client.get("starting_grid", {"session_key": int(q_meta["session_key"])}):
                if g.get("driver_number") is not None and g.get("position") is not None:
                    grid_by_num[str(g["driver_number"])] = float(g["position"])

    driver_info: dict[str, dict[str, Any]] = {}
    for d in drivers_raw:
        num = str(d.get("driver_number", "")).strip()
        if num:
            driver_info[num] = d

    # Index Fast-F1 Ergast results by driver_number (and abbreviation) for enrichment
    f1_by_num: dict[str, dict[str, Any]] = {}
    if fastf1_results_df is not None and not fastf1_results_df.empty:
        for rec in fastf1_results_df.to_dict(orient="records"):
            num = str(rec.get("driver_number") or "").strip()
            if num:
                f1_by_num[num] = rec

    # --- 1. Build LAPS table ---
    stint_lookup: dict[tuple[str, int], tuple[float, str | None, float, bool]] = {}
    for st in stints_raw:
        num = str(st.get("driver_number", "")).strip()
        lap_start = st.get("lap_start")
        lap_end = st.get("lap_end")
        if not num or lap_start is None or lap_end is None:
            continue
        stint_no = float(st.get("stint_number") or 1)
        compound = str(st.get("compound")).upper() if st.get("compound") else None
        age_start = float(st.get("tyre_age_at_start") or 0)
        fresh = age_start == 0.0
        for lno in range(int(lap_start), int(lap_end) + 1):
            tyre_life = age_start + float(lno - int(lap_start) + 1)
            stint_lookup[(num, lno)] = (stint_no, compound, tyre_life, fresh)

    pit_in_laps: dict[tuple[str, int], float] = {}
    for p in pit_raw:
        num = str(p.get("driver_number", "")).strip()
        lno = p.get("lap_number")
        if num and lno is not None:
            p_dt = pd.to_datetime(p.get("date"), utc=True, errors="coerce")
            p_sec = (
                (p_dt - session_start).total_seconds()
                if pd.notna(p_dt) and pd.notna(session_start)
                else np.nan
            )
            pit_in_laps[(num, int(lno))] = float(p_sec) if pd.notna(p_sec) else np.nan

    rc_events = _build_track_status_intervals(rc_raw)

    lap_rows: list[dict[str, Any]] = []
    best_lap_by_driver: dict[str, float] = {}
    lap_count_by_driver: dict[str, int] = {}

    for lp in laps_raw:
        num = str(lp.get("driver_number", "")).strip()
        lno_raw = lp.get("lap_number")
        if not num or lno_raw is None:
            continue
        lno = int(lno_raw)
        dmeta = driver_info.get(num, {})
        drv_code = str(dmeta.get("name_acronym") or f1_by_num.get(num, {}).get("driver") or num)
        team_name = dmeta.get("team_name") or f1_by_num.get(num, {}).get("team_name")

        lap_dur = lp.get("lap_duration")
        lap_dur_f = float(lap_dur) if lap_dur is not None else np.nan
        lap_count_by_driver[num] = lap_count_by_driver.get(num, 0) + 1
        if not np.isnan(lap_dur_f):
            prev_best = best_lap_by_driver.get(num)
            if prev_best is None or lap_dur_f < prev_best:
                best_lap_by_driver[num] = lap_dur_f

        l_start_dt = pd.to_datetime(lp.get("date_start"), utc=True, errors="coerce")
        l_start_sec = (
            float((l_start_dt - session_start).total_seconds())
            if pd.notna(l_start_dt) and pd.notna(session_start)
            else np.nan
        )
        l_end_dt = (
            l_start_dt + pd.to_timedelta(lap_dur_f, unit="s")
            if pd.notna(l_start_dt) and not np.isnan(lap_dur_f)
            else pd.NaT
        )

        stint_no, compound, tyre_life, fresh = stint_lookup.get(
            (num, lno), (np.nan, None, np.nan, pd.NA)
        )
        is_pit_out = bool(lp.get("is_pit_out_lap", False))
        is_pit_in = (num, lno) in pit_in_laps
        pit_in_sec = pit_in_laps.get((num, lno), np.nan)
        pit_out_sec = l_start_sec if is_pit_out else np.nan
        t_status = _lap_track_status(l_start_dt, l_end_dt, rc_events)

        s1 = float(lp["duration_sector_1"]) if lp.get("duration_sector_1") is not None else np.nan
        s2 = float(lp["duration_sector_2"]) if lp.get("duration_sector_2") is not None else np.nan
        s3 = float(lp["duration_sector_3"]) if lp.get("duration_sector_3") is not None else np.nan
        is_accurate = (
            not np.isnan(lap_dur_f)
            and not is_pit_out
            and not is_pit_in
            and t_status == "1"
            and not (np.isnan(s1) or np.isnan(s2) or np.isnan(s3))
        )

        lap_rows.append(
            {
                "season": season,
                "round": round_number,
                "session_type": session_type,
                "driver": drv_code,
                "driver_number": num,
                "team_name": team_name,
                "lap_number": lno,
                "stint": stint_no,
                "lap_time_sec": lap_dur_f,
                "sector1_time_sec": s1,
                "sector2_time_sec": s2,
                "sector3_time_sec": s3,
                "speed_i1": float(lp["i1_speed"]) if lp.get("i1_speed") is not None else np.nan,
                "speed_i2": float(lp["i2_speed"]) if lp.get("i2_speed") is not None else np.nan,
                "speed_fl": np.nan,  # OpenF1 exposes i1_speed, i2_speed, st_speed (no separate FL trap)
                "speed_st": float(lp["st_speed"]) if lp.get("st_speed") is not None else np.nan,
                "compound": compound,
                "tyre_life": tyre_life,
                "fresh_tyre": fresh,
                "track_status": t_status,
                "position": np.nan,
                "is_personal_best": False,
                "pit_out_time_sec": pit_out_sec,
                "pit_in_time_sec": pit_in_sec,
                "is_pit_out_lap": is_pit_out,
                "is_pit_in_lap": is_pit_in,
                "lap_start_time_sec": l_start_sec,
                "deleted": False,
                "deleted_reason": None,
                "fastf1_generated": False,
                "is_accurate": is_accurate,
            }
        )

    if lap_rows:
        laps_df = pd.DataFrame(lap_rows)
        # Mark personal best lap per driver cleanly
        for num, best_sec in best_lap_by_driver.items():
            mask = (laps_df["driver_number"] == num) & (laps_df["lap_time_sec"] == best_sec)
            if mask.any():
                first_idx = laps_df.index[mask][0]
                laps_df.loc[first_idx, "is_personal_best"] = True
        laps_df = laps_df.drop_duplicates(
            subset=["season", "round", "session_type", "driver", "lap_number"], keep="last"
        )
        laps_df = coerce_and_validate(laps_df, "laps", check_primary_key=True)
    else:
        laps_df = empty_dataframe("laps")

    # --- 2. Build SESSION_RESULTS table ---
    res_by_num: dict[str, dict[str, Any]] = {}
    for rec in results_raw:
        num = str(rec.get("driver_number", "")).strip()
        if num:
            res_by_num[num] = rec

    def _to_float(val: Any) -> float:
        if val is None:
            return np.nan
        try:
            f = float(val)
            return f if np.isfinite(f) else np.nan
        except (TypeError, ValueError):
            return np.nan

    def _sort_pos(num_key: str) -> float:
        p = _to_float(res_by_num.get(num_key, {}).get("position"))
        if np.isnan(p):
            p = _to_float(f1_by_num.get(num_key, {}).get("position"))
        return 999.0 if np.isnan(p) else p

    all_nums = sorted(
        set(driver_info) | set(res_by_num) | set(f1_by_num),
        key=lambda n: (_sort_pos(n), int(n) if n.isdigit() else 999),
    )

    result_rows: list[dict[str, Any]] = []
    for num in all_nums:
        dmeta = driver_info.get(num, {})
        rmeta = res_by_num.get(num, {})
        fmeta = f1_by_num.get(num, {})

        drv_code = str(
            dmeta.get("name_acronym")
            or fmeta.get("driver")
            or num
        ).strip()

        pos_f = _to_float(rmeta.get("position"))
        if np.isnan(pos_f):
            pos_f = _to_float(fmeta.get("position"))

        duration_val = rmeta.get("duration")
        q1 = q2 = q3 = np.nan
        time_sec = np.nan
        if isinstance(duration_val, list):
            if len(duration_val) >= 1:
                q1 = _to_float(duration_val[0])
            if len(duration_val) >= 2:
                q2 = _to_float(duration_val[1])
            if len(duration_val) >= 3:
                q3 = _to_float(duration_val[2])
        else:
            time_sec = _to_float(duration_val)

        # Backfill Q1/Q2/Q3 or time_sec from Fast-F1 Ergast if OpenF1 lacked it
        if np.isnan(q1) and fmeta.get("q1_sec") is not None and not pd.isna(fmeta.get("q1_sec")):
            q1 = float(fmeta["q1_sec"])
        if np.isnan(q2) and fmeta.get("q2_sec") is not None and not pd.isna(fmeta.get("q2_sec")):
            q2 = float(fmeta["q2_sec"])
        if np.isnan(q3) and fmeta.get("q3_sec") is not None and not pd.isna(fmeta.get("q3_sec")):
            q3 = float(fmeta["q3_sec"])
        if np.isnan(time_sec):
            if fmeta.get("time_sec") is not None and not pd.isna(fmeta.get("time_sec")):
                time_sec = float(fmeta["time_sec"])
            elif session_type in {"FP1", "FP2", "FP3"} and num in best_lap_by_driver:
                time_sec = best_lap_by_driver[num]

        grid_pos = fmeta.get("grid_position")
        if grid_pos is None or pd.isna(grid_pos):
            grid_pos = grid_by_num.get(num, np.nan)
        else:
            grid_pos = float(grid_pos)

        # Status & DNF
        f_status = fmeta.get("status")
        if f_status is not None and not pd.isna(f_status) and str(f_status).strip():
            status = str(f_status).strip()
        elif session_type in {"R", "S"}:
            if rmeta.get("dsq"):
                status = "Disqualified"
            elif rmeta.get("dns"):
                status = "Did not start"
            elif rmeta.get("dnf"):
                status = "Retired"
            else:
                gap = rmeta.get("gap_to_leader")
                status = str(gap) if isinstance(gap, str) and "LAP" in gap.upper() else "Finished"
        else:
            status = None

        classified_pos = fmeta.get("classified_position")
        if classified_pos is None or pd.isna(classified_pos) or not str(classified_pos).strip():
            if session_type in {"R", "S"}:
                if rmeta.get("dsq"):
                    classified_pos = "D"
                elif rmeta.get("dns"):
                    classified_pos = "W"
                elif rmeta.get("dnf"):
                    classified_pos = "R"
                elif not np.isnan(pos_f):
                    classified_pos = str(int(pos_f))
                else:
                    classified_pos = None
            else:
                classified_pos = None
        else:
            classified_pos = str(classified_pos).strip()

        dnf_flag = (
            bool(rmeta.get("dnf") or rmeta.get("dns") or rmeta.get("dsq") or is_dnf_status(status, classified_pos))
            if session_type in {"R", "S"}
            else False
        )

        points = rmeta.get("points")
        if points is None:
            points = fmeta.get("points", np.nan)
        points_f = float(points) if points is not None and not pd.isna(points) else np.nan

        laps_comp = rmeta.get("number_of_laps")
        if laps_comp is None:
            laps_comp = fmeta.get("laps_completed", lap_count_by_driver.get(num, np.nan))
        laps_f = float(laps_comp) if laps_comp is not None and not pd.isna(laps_comp) else np.nan

        result_rows.append(
            {
                "season": season,
                "round": round_number,
                "session_type": session_type,
                "raw_session_name": raw_session_name,
                "driver": drv_code,
                "driver_number": num,
                "driver_id": fmeta.get("driver_id"),
                "full_name": dmeta.get("full_name") or fmeta.get("full_name"),
                "team_name": dmeta.get("team_name") or fmeta.get("team_name"),
                "team_id": fmeta.get("team_id"),
                "team_color": dmeta.get("team_colour") or fmeta.get("team_color"),
                "position": pos_f,
                "classified_position": classified_pos,
                "grid_position": grid_pos,
                "q1_sec": q1,
                "q2_sec": q2,
                "q3_sec": q3,
                "time_sec": time_sec,
                "status": status,
                "is_dnf": dnf_flag,
                "points": points_f,
                "laps_completed": laps_f,
                "session_date_utc": session_date_utc,
            }
        )

    if result_rows:
        results_df = pd.DataFrame(result_rows)
        # Ensure FP position is ranked by best lap if OpenF1 didn't provide position
        if session_type in {"FP1", "FP2", "FP3"} and results_df["position"].isna().any():
            ranked = results_df["time_sec"].rank(method="min", ascending=True)
            results_df["position"] = results_df["position"].fillna(ranked)
        results_df = results_df.sort_values("position", na_position="last").drop_duplicates(
            subset=["season", "round", "session_type", "driver"], keep="first"
        )
        results_df = coerce_and_validate(results_df, "session_results", check_primary_key=True)
    else:
        results_df = empty_dataframe("session_results")

    # --- 3. Build WEATHER table ---
    weather_rows: list[dict[str, Any]] = []
    for w in weather_raw:
        w_dt = pd.to_datetime(w.get("date"), utc=True, errors="coerce")
        if pd.isna(w_dt) or pd.isna(session_start):
            continue
        t_sec = float((w_dt - session_start).total_seconds())
        weather_rows.append(
            {
                "season": season,
                "round": round_number,
                "session_type": session_type,
                "time_sec": t_sec,
                "air_temp": float(w["air_temperature"]) if w.get("air_temperature") is not None else np.nan,
                "humidity": float(w["humidity"]) if w.get("humidity") is not None else np.nan,
                "pressure": float(w["pressure"]) if w.get("pressure") is not None else np.nan,
                "rainfall": bool(w.get("rainfall", 0)),
                "track_temp": float(w["track_temperature"]) if w.get("track_temperature") is not None else np.nan,
                "wind_direction": float(w["wind_direction"]) if w.get("wind_direction") is not None else np.nan,
                "wind_speed": float(w["wind_speed"]) if w.get("wind_speed") is not None else np.nan,
            }
        )

    if weather_rows:
        weather_df = pd.DataFrame(weather_rows).drop_duplicates(
            subset=["season", "round", "session_type", "time_sec"], keep="last"
        )
        weather_df = coerce_and_validate(weather_df, "weather", check_primary_key=True)
    else:
        weather_df = empty_dataframe("weather")

    return results_df, laps_df, weather_df
