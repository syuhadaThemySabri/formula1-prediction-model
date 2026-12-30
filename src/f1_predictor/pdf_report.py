"""Session-specific print-grade English A4 PDF dossier generator (HTML5 + Inline SVG -> Headless Chrome/Edge).

Eliminates cross-session redundancy by rendering three purpose-built editorial layouts:
1. Qualifying Dossier (4 pages: CP-0_main_pole, CP-S1_sprint_pole, CP-Q_main_pole):
   - Page 1: Qualifying Executive Briefing & Top-10 Pole Contenders.
   - Page 2: Complete 22-Car Qualifying Classification & Lap-Time Forecast.
   - Page 3: Q1/Q2/Q3 Cut-Off Lap-Time Map (P10-P90 bands) & Intra-Team Head-to-Head.
   - Page 4: Key Performance Drivers (SHAP #1 vs #2) & Technical Parameter Glossary.
2. Main Race Dossier (5 pages: CP-0_main_win, CP-R_main_win):
   - Page 1: Race Executive Briefing & Top-10 Win Contenders (5-model consensus).
   - Page 2: Complete 22-Car Race Classification (Grid, Win %, Podium %, Exp. Finish, Strategy).
   - Page 3: Pit Stop Strategy Gantt (Pirelli compounds & pit windows), Tyre Allocation & SC Table.
   - Page 4: Detailed Full-Width Lap-by-Lap Race Pace + Synchronized Cumulative Gap-to-Leader Telemetry.
   - Page 5: Key Performance Drivers (SHAP #1 vs #2) & Technical Parameter Glossary.
3. Sprint Race Dossier (4 pages: CP-S2_sprint_win):
   - Page 1: 100 km Sprint Executive Briefing & Top-10 Win Contenders.
   - Page 2: Complete 22-Car Sprint Classification & Pooled Model Weights.
   - Page 3: Single-Stint Sprint Pace (SOFT vs MEDIUM Crossover Curve) & Contender Risk Table.
   - Page 4: Key Performance Drivers (SHAP #1 vs #2) & Technical Parameter Glossary.
"""

from __future__ import annotations

import html
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from f1_predictor.feature_labels import (
    collect_abbreviations,
    format_feature_label,
    get_feature_definition,
)
from f1_predictor.strategy.quali_time import QualiTimePredictionSummary, format_lap_time
from f1_predictor.strategy.simulator import RaceStrategyForecast

# Editorial Motorsport Bulletin Palette (Design Read: ENERGY 2 / RHYTHM 3 / MOTION 1)
PAPER = "#F7F6F2"
SURFACE = "#FFFFFF"
INK = "#12151C"
SLATE = "#4D5566"
MUTED = "#767E8F"
RULE = "#DDD9D0"
ACCENT = "#C8102E"  # Single racing crimson focal accent
NAVY = "#1F2D42"
TEAL = "#0E7490"

# Authentic functional Pirelli compound palette
COMPOUND_STYLE: dict[str, dict[str, str]] = {
    "SOFT": {"fill": "#D91E2A", "stroke": "#9E121B", "text": "#FFFFFF", "code": "S", "name": "Soft"},
    "MEDIUM": {"fill": "#E0A100", "stroke": "#A67600", "text": "#12151C", "code": "M", "name": "Medium"},
    "HARD": {"fill": "#EEF1F5", "stroke": "#475569", "text": "#12151C", "code": "H", "name": "Hard"},
    "INTERMEDIATE": {"fill": "#15803D", "stroke": "#14532D", "text": "#FFFFFF", "code": "I", "name": "Inter"},
    "WET": {"fill": "#1D4ED8", "stroke": "#1E3A8A", "text": "#FFFFFF", "code": "W", "name": "Wet"},
}

DRIVER_NAMES: dict[str, str] = {
    "VER": "Verstappen",
    "ANT": "Antonelli",
    "RUS": "Russell",
    "LEC": "Leclerc",
    "NOR": "Norris",
    "PIA": "Piastri",
    "HAM": "Hamilton",
    "HAD": "Hadjar",
    "GAS": "Gasly",
    "LAW": "Lawson",
    "ALO": "Alonso",
    "SAI": "Sainz",
    "ALB": "Albon",
    "OCO": "Ocon",
    "STR": "Stroll",
    "HUL": "Hulkenberg",
    "BEA": "Bearman",
    "BOR": "Bortoleto",
    "COL": "Colapinto",
    "BOT": "Bottas",
    "PER": "Perez",
    "LIN": "Lindblad",
    "CAM": "Camara",
    "TSU": "Tsunoda",
    "MAG": "Magnussen",
    "RIC": "Ricciardo",
    "ZHO": "Zhou",
    "SAR": "Sargeant",
    "DOO": "Doohan",
}

EVENT_CITY_SHORT: dict[str, str] = {
    "Australian Grand Prix": "Melbourne",
    "Chinese Grand Prix": "Shanghai",
    "Japanese Grand Prix": "Suzuka",
    "Miami Grand Prix": "Miami",
    "Canadian Grand Prix": "Montreal",
    "Monaco Grand Prix": "Monaco",
    "Barcelona Grand Prix": "Barcelona",
    "Austrian Grand Prix": "Spielberg",
    "British Grand Prix": "Silverstone",
    "Belgian Grand Prix": "Spa-Francorchamps",
    "Hungarian Grand Prix": "Budapest",
    "Dutch Grand Prix": "Zandvoort",
    "Italian Grand Prix": "Monza",
    "Spanish Grand Prix": "Madrid",
    "Azerbaijan Grand Prix": "Baku",
    "Bahrain Grand Prix": "Sakhir",
    "Singapore Grand Prix": "Singapore",
    "United States Grand Prix": "Austin",
    "Mexico City Grand Prix": "Mexico City",
    "São Paulo Grand Prix": "Interlagos",
    "Las Vegas Grand Prix": "Las Vegas",
    "Qatar Grand Prix": "Lusail",
    "Abu Dhabi Grand Prix": "Yas Marina",
}


def driver_display_name(code: str) -> str:
    c = str(code).strip().upper()
    return DRIVER_NAMES.get(c, c)


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _grid_badge(row: pd.Series) -> str:
    if "grid_position" in row.index and pd.notna(row["grid_position"]):
        return f"P{int(round(float(row['grid_position'])))}"
    if "sprint_grid_position" in row.index and pd.notna(row["sprint_grid_position"]):
        return f"SP{int(round(float(row['sprint_grid_position'])))}"
    return "-"


def _session_family(metadata: Mapping[str, Any]) -> str:
    """Classify task into ``'qualifying'``, ``'sprint_race'``, or ``'main_race'``."""
    task = str(metadata.get("task_name", "")).lower()
    target = str(metadata.get("target_label", "")).lower()
    if "pole" in task or "pole" in target:
        return "qualifying"
    if "sprint" in task or "sprint" in target:
        return "sprint_race"
    return "main_race"


def _detect_browser_executable() -> str | None:
    """Locate Google Chrome (preferred for fast lock-free headless PDF) or Microsoft Edge."""
    candidates = [
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


# ---------------------------------------------------------------------------
# Natural Motorsport English Prose Generators (Zero AI Slop, Zero Em Dashes)
# ---------------------------------------------------------------------------

def _compose_editorial_lead(
    predictions: pd.DataFrame,
    metadata: Mapping[str, Any],
    strategy_forecast: RaceStrategyForecast | None = None,
    quali_summary: QualiTimePredictionSummary | None = None,
) -> tuple[str, str]:
    """Write two concise, domain-authentic English race-engineering paragraphs."""
    preds = predictions.reset_index(drop=True)
    fam = _session_family(metadata)
    event = str(metadata.get("event_name", "Grand Prix"))
    venue = EVENT_CITY_SHORT.get(event, event)
    cp = str(metadata.get("checkpoint", "CP-R"))
    target = str(metadata.get("target_label", "Main Race Winner"))
    season = int(metadata.get("season", 2027))

    r1, r2, r3 = preds.iloc[0], preds.iloc[1], preds.iloc[2]
    n1, n2, n3 = driver_display_name(r1["driver"]), driver_display_name(r2["driver"]), driver_display_name(r3["driver"])
    t1, t2, t3 = str(r1["team_name"]), str(r2["team_name"]), str(r3["team_name"])
    p1 = float(r1["ensemble_prob"]) * 100.0
    p2 = float(r2["ensemble_prob"]) * 100.0
    p3 = float(r3["ensemble_prob"]) * 100.0
    gap12 = p1 - p2
    top3_sum = p1 + p2 + p3
    g1, g2 = _grid_badge(r1), _grid_badge(r2)

    if fam == "qualifying":
        pole_phrase = ""
        q3_phrase = ""
        if quali_summary is not None and len(quali_summary.predictions) >= 10:
            qdf = quali_summary.predictions
            pole_fmt = str(qdf.iloc[0]["pred_quali_formatted"])
            q3_cut = str(qdf.iloc[9]["pred_quali_formatted"])
            pole_phrase = f" Benchmark pole pace projects around {pole_fmt}, with the Q3 cut-off near {q3_cut}."
            evo = quali_summary.track_evolution_pct
            if abs(evo) > 0.05:
                q3_phrase = f" Historical track evolution from the latest practice session averages {evo:+.2f}%, rewarding teams that peak on their final Q3 run."
        if cp == "CP-0":
            p1_txt = (
                f"Heading into {venue} ({season}), {n1} ({t1}) opens as the pre-weekend pole benchmark at {p1:.1f}%, "
                f"ahead of {n2} ({t2}, {p2:.1f}%) and {n3} ({t3}, {p3:.1f}%).{pole_phrase}"
            )
            p2_txt = (
                f"With no on-track practice data logged yet, the front-row picture carries wide prior uncertainty "
                f"(especially under the 2027 powertrain adjustments). The top three contenders account for {top3_sum:.1f}% "
                f"of total pole probability before FP1 telemetry reshapes the single-lap hierarchy."
            )
        else:
            if gap12 >= 15.0:
                p1_txt = (
                    f"{n1} ({t1}) holds a commanding single-lap advantage at {venue} with a {p1:.1f}% pole probability, "
                    f"clear of {n2} ({t2}, {p2:.1f}%) by {gap12:.1f} percentage points.{pole_phrase}"
                )
            else:
                p1_txt = (
                    f"The {target.lower()} fight at {venue} sits on a knife edge between {n1} ({t1}, {p1:.1f}%) and "
                    f"{n2} ({t2}, {p2:.1f}%), while {n3} ({t3}, {p3:.1f}%) remains firmly in play.{pole_phrase}"
                )
            p2_txt = (
                f"Together, the top three represent {top3_sum:.1f}% of the field probability across {len(preds)} cars."
                f"{q3_phrase} Tyre preparation on the out-lap and clean track position in the final shootout sector "
                f"will decide whether {t1} converts practice speed into P1."
            )
        return p1_txt, p2_txt

    if fam == "sprint_race":
        sprint_laps = max(14, int(math.ceil(100.0 / max(strategy_forecast.physics.lap_length_km, 3.0)))) if strategy_forecast else 19
        rival_str = f"teammate {n2} ({p2:.1f}%)" if t1 == t2 else f"{n2} ({t2}, {p2:.1f}%)"
        p1_txt = (
            f"Over {sprint_laps} laps (100 km, no mandatory pit stops) at {venue}, {n1} ({t1}) starts from {g1} "
            f"as the clear Sprint favorite at {p1:.1f}%. Primary pressure comes from {rival_str} starting {g2}, "
            f"with {n3} ({t3}, {p3:.1f}%) leading the chase behind."
        )
        p2_txt = (
            f"Because a Sprint offers zero undercut window, Turn 1 positioning and single-stint tyre management govern the outcome. "
            f"The top three carry {top3_sum:.1f}% of total win probability, leaving limited room for recovery from midfield grid slots "
            f"unless an early Safety Car compresses the pack."
        )
        return p1_txt, p2_txt

    # Main Race (CP-0 or CP-R)
    rival_str = f"teammate {n2} ({p2:.1f}%)" if t1 == t2 else f"{n2} of {t2} ({p2:.1f}%)"
    grid_str = f" from {g1}" if g1 != "-" else ""
    g2_str = f" starting {g2}" if g2 != "-" else ""
    if cp == "CP-0":
        p1_txt = (
            f"Ahead of the {season} {event} in {venue}, {n1} ({t1}) leads the pre-weekend win projection at {p1:.1f}%, "
            f"followed by {rival_str} and {n3} ({t3}, {p3:.1f}%). Under the 2027 energy-split reset, pre-practice "
            f"priors retain wide error bars until long-run telemetry is observed."
        )
    elif gap12 >= 18.0:
        p1_txt = (
            f"{n1} ({t1}) lines up{grid_str} in {venue} as the decisive race favorite at {p1:.1f}%. "
            f"The closest challenge comes from {rival_str}{g2_str}, while {n3} ({t3}, {p3:.1f}%) anchors the next tier "
            f"if tyre wear or a mid-race Safety Car opens an alternative strategic lane."
        )
    else:
        p1_txt = (
            f"{venue} sets up as an open tactical contest: {n1} ({t1}){grid_str} edges the win projection at {p1:.1f}%, "
            f"closely shadowed by {rival_str}{g2_str} and {n3} ({t3}, {p3:.1f}%). The leading trio holds {top3_sum:.1f}% "
            f"combined probability, placing heavy leverage on Lap 1 execution and pit-wall timing."
        )

    if strategy_forecast is not None and not strategy_forecast.circuit_strategies.empty:
        ph = strategy_forecast.physics
        st0 = strategy_forecast.circuit_strategies.iloc[0]
        one_s = strategy_forecast.circuit_strategies[strategy_forecast.circuit_strategies["num_stops"] == 1]
        two_s = strategy_forecast.circuit_strategies[strategy_forecast.circuit_strategies["num_stops"] == 2]
        if not one_s.empty and not two_s.empty:
            t1s, t2s = float(one_s.iloc[0]["expected_race_time_sec"]), float(two_s.iloc[0]["expected_race_time_sec"])
            cmp_txt = (
                f"A 1-stop saves {t2s - t1s:.1f}s over the quickest 2-stop in green-flag running."
                if t1s <= t2s
                else f"Heavy degradation favors a 2-stop by {t1s - t2s:.1f}s over stretching a 1-stop."
            )
        else:
            cmp_txt = f"Managing thermal degradation over {ph.race_laps} laps is the primary constraint."
        p2_txt = (
            f"From the pit wall ({ph.race_laps} laps, {ph.pit_lane_loss_sec:.1f}s green pit loss, {ph.sc_vsc_race_prob * 100:.0f}% "
            f"historical SC/VSC rate), the baseline reference is {st0['strategy_name']} targeting {st0['pit_window']}. {cmp_txt}"
        )
    else:
        p2_txt = f"Scenario active: {metadata.get('scenario', 'Baseline (Actual/Forecast)')} across {len(preds)} classified cars."
    return p1_txt, p2_txt


def _compose_divergence_note(predictions: pd.DataFrame, include_sim: bool = False) -> str:
    preds = predictions.head(6).reset_index(drop=True)
    cols = [c for c in ("prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker") if c in preds.columns]
    if include_sim and "prob_strategy_sim" in preds.columns:
        cols.append("prob_strategy_sim")
    if not cols:
        return "Grid probabilities are strictly normalized to 100.00%."

    spans: list[tuple[float, str, str, float, float]] = []
    for _, row in preds.iterrows():
        vals = [float(row[c]) * 100.0 for c in cols]
        spans.append((max(vals) - min(vals), driver_display_name(row["driver"]), str(row["team_name"]), min(vals), max(vals)))

    hi_span, hi_drv, hi_team, hi_min, hi_max = max(spans, key=lambda x: x[0])
    lo_span, lo_drv, lo_team, lo_min, lo_max = min(spans, key=lambda x: x[0])

    if hi_span >= 24.0:
        lead = (
            f"Model disagreement peaks on {hi_drv} ({hi_team}), spanning {hi_min:.1f}% to {hi_max:.1f}% "
            f"({hi_span:.1f} pp spread). This reflects tension between weekend track position / practice pace "
            f"and longer-horizon historical race ratings."
        )
    else:
        lead = (
            f"Model families align closely across the leading pack, with the widest band on {hi_drv} ({hi_team}) "
            f"between {hi_min:.1f}% and {hi_max:.1f}%."
        )
    return f"{lead} Tightest consensus sits on {lo_drv} ({lo_team}) within {lo_min:.1f}% to {lo_max:.1f}%."


def _compose_strategy_commentary(strategy_forecast: RaceStrategyForecast) -> str:
    ph = strategy_forecast.physics
    st0 = strategy_forecast.circuit_strategies.iloc[0]
    ds = strategy_forecast.driver_strategies
    m_deg = strategy_forecast.compounds["MEDIUM"].deg_linear_sec_per_lap
    h_deg = strategy_forecast.compounds["HARD"].deg_linear_sec_per_lap
    top8 = ds.head(8)
    best_pit = top8.sort_values("team_pit_delta_sec", ascending=True).iloc[0]
    best_deg = top8.sort_values("deg_multiplier", ascending=True).iloc[0]
    pit_d = float(best_pit["team_pit_delta_sec"])
    pit_team = str(best_pit["team_name"])
    deg_drv = driver_display_name(best_deg["driver"])

    pit_sentence = (
        f" Pit-crew telemetry gives {pit_team} a {pit_d:+.2f}s execution edge over the grid median, widening their undercut margin."
        if pit_d <= -0.08
        else " Front-running pit crews sit within 0.1s of each other, making clean-air track position the decisive undercut lever."
    )
    return (
        f"At {ph.track_temp_c:.1f} C track temperature, baseline degradation runs {m_deg:.3f} s/lap on Medium and "
        f"{h_deg:.3f} s/lap on Hard. {st0['strategy_name']} ({st0['pit_window']}) sets the time benchmark, while "
        f"{deg_drv} carries the strongest tyre-preservation index among front-runners.{pit_sentence}"
    )


def _compose_shap_commentary(
    predictions: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
) -> str:
    preds = predictions.reset_index(drop=True)
    r1, r2 = preds.iloc[0], preds.iloc[1]
    d1, d2 = str(r1["driver"]), str(r2["driver"])
    n1, n2 = driver_display_name(d1), driver_display_name(d2)

    s1 = shap_by_driver.get(d1, pd.Series(dtype=float))
    s2 = shap_by_driver.get(d2, pd.Series(dtype=float))
    pos1 = s1[s1 > 0].sort_values(ascending=False).head(2)
    neg1 = s1[s1 < 0].sort_values(ascending=True).head(1)
    pos2 = s2[s2 > 0].sort_values(ascending=False).head(2)

    p1_str = " and ".join(f"{format_feature_label(k)} ({v:+.2f})" for k, v in pos1.items()) if not pos1.empty else "baseline pace consistency"
    p2_str = " and ".join(f"{format_feature_label(k)} ({v:+.2f})" for k, v in pos2.items()) if not pos2.empty else "weekend pace stability"
    drag_str = ""
    if not neg1.empty:
        kn, vn = next(iter(neg1.items()))
        drag_str = f" The main drag on {n1}'s edge is {format_feature_label(kn)} ({vn:+.2f})."

    return (
        f"{n1}'s margin is anchored primarily by {p1_str}.{drag_str} "
        f"In response, {n2} stays competitive through {p2_str}, meaning any shift in opening-lap position or "
        f"early tyre drop-off can rapidly compress the gap between the top two."
    )


# ---------------------------------------------------------------------------
# Pure Inline Vector SVG Charts (Crisp Editorial Print Graphics)
# ---------------------------------------------------------------------------

def _svg_top10_probabilities(
    predictions: pd.DataFrame,
    strategy_forecast: RaceStrategyForecast | None = None,
    *,
    show_strategy_sim: bool = False,
    show_grid_sub: bool = True,
    top_n: int = 10,
) -> str:
    """Horizontal bar + multi-model consensus SVG chart."""
    top = predictions.head(top_n).copy().reset_index(drop=True)
    sim_map: dict[str, float] = {}
    if show_strategy_sim and strategy_forecast is not None and not strategy_forecast.driver_strategies.empty:
        sim_map = {
            str(r["driver"]): float(r["prob_strategy_sim"]) * 100.0
            for _, r in strategy_forecast.driver_strategies.iterrows()
        }

    w, h = 680, 385
    ml, mr, mt, mb = 168, 56, 16, 46
    pw = w - ml - mr
    ph = h - mt - mb

    model_specs = [
        ("prob_heuristic", "Heuristic", "#475569", "square"),
        ("prob_plackett_luce", "Plackett-Luce", "#2563EB", "triangle"),
        ("prob_listwise_lgbm", "Listwise-LGBM", "#D97706", "circle"),
        ("prob_set_ranker", "Set-Ranker", "#7C3AED", "diamond"),
    ]
    avail_specs = [s for s in model_specs if s[0] in top.columns]

    max_val = float(top["ensemble_prob"].max() * 100.0)
    for col, _, _, _ in avail_specs:
        max_val = max(max_val, float(top[col].max() * 100.0))
    if sim_map:
        for drv in top["driver"]:
            max_val = max(max_val, sim_map.get(str(drv), 0.0))
    x_max = min(100.0, max(20.0, float(np.ceil((max_val * 1.18) / 10.0) * 10.0)))

    def sx(val_pct: float) -> float:
        return ml + (val_pct / x_max) * pw

    n_rows = len(top)
    row_h = ph / max(n_rows, 1)
    bar_h = min(19.0, row_h * 0.62)

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FFFFFF" rx="2"/>',
    ]

    step = 20.0 if x_max >= 70 else (10.0 if x_max >= 30 else 5.0)
    tick = 0.0
    while tick <= x_max + 1e-6:
        tx = sx(tick)
        col_g = "#CBD2DC" if tick == 0 else "#ECE9E2"
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" stroke="{col_g}" stroke-width="0.9"/>')
        parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 14}" text-anchor="middle" font-size="9.0" fill="{MUTED}">{int(tick)}%</text>')
        tick += step

    for i, row in top.iterrows():
        cy = mt + (i + 0.5) * row_h
        ens_pct = float(row["ensemble_prob"]) * 100.0
        drv = str(row["driver"])
        dname = driver_display_name(drv)
        team = str(row["team_name"])
        g_tag = _grid_badge(row) if show_grid_sub else "-"
        left_lbl = f"{i + 1}. {dname} ({drv})"
        sub_lbl = f"{team}" + (f" · {g_tag}" if g_tag != "-" else "")

        parts.append(
            f'<text x="{ml - 8}" y="{cy - 1.2:.1f}" text-anchor="end" font-size="9.6" '
            f'font-weight="{"700" if i == 0 else "600"}" fill="{INK}">{_esc(left_lbl)}</text>'
        )
        parts.append(f'<text x="{ml - 8}" y="{cy + 8.6:.1f}" text-anchor="end" font-size="7.7" fill="{MUTED}">{_esc(sub_lbl)}</text>')

        bar_col = ACCENT if i == 0 else (NAVY if i < 3 else "#96A0B0")
        bw = max(1.0, sx(ens_pct) - ml)
        parts.append(f'<rect x="{ml}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{bar_col}" rx="1.5"/>')

        rightmost = ens_pct
        for col, _, mcol, shape in avail_specs:
            mv = float(row[col]) * 100.0
            rightmost = max(rightmost, mv)
            mx = sx(mv)
            if shape == "square":
                parts.append(f'<rect x="{mx - 3:.1f}" y="{cy - 3:.1f}" width="6" height="6" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.9"/>')
            elif shape == "circle":
                parts.append(f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="3.4" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.9"/>')
            elif shape == "triangle":
                pts = f"{mx:.1f},{cy - 3.8:.1f} {mx - 3.4:.1f},{cy + 3.0:.1f} {mx + 3.4:.1f},{cy + 3.0:.1f}"
                parts.append(f'<polygon points="{pts}" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.8"/>')
            elif shape == "diamond":
                pts = f"{mx:.1f},{cy - 3.8:.1f} {mx + 3.6:.1f},{cy:.1f} {mx:.1f},{cy + 3.8:.1f} {mx - 3.6:.1f},{cy:.1f}"
                parts.append(f'<polygon points="{pts}" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.8"/>')

        if drv in sim_map:
            sv = sim_map[drv]
            rightmost = max(rightmost, sv)
            mx = sx(sv)
            parts.append(f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="3.3" fill="none" stroke="{TEAL}" stroke-width="1.6"/>')

        lx = min(w - 6, sx(rightmost) + 7.5)
        parts.append(
            f'<text x="{lx:.1f}" y="{cy + 3.2:.1f}" font-size="9.5" font-weight="700" '
            f'fill="{ACCENT if i == 0 else INK}">{ens_pct:.1f}%</text>'
        )

    # Legend centered cleanly inside viewport
    ly = h - 10
    legend_items: list[tuple[str, str, str]] = [("bar", ACCENT, "Causal-Ensemble")]
    for _, lbl, mcol, shape in avail_specs:
        legend_items.append((shape, mcol, lbl))
    if sim_map:
        legend_items.append(("ring", TEAL, "Strategy-Sim"))

    lx_cur = 96.0 if sim_map else 135.0
    for shape, col, lbl in legend_items:
        if shape == "bar":
            parts.append(f'<rect x="{lx_cur:.1f}" y="{ly - 6}" width="11" height="6" fill="{col}" rx="1"/>')
        elif shape == "square":
            parts.append(f'<rect x="{lx_cur + 2:.1f}" y="{ly - 6}" width="6" height="6" fill="{col}"/>')
        elif shape == "circle":
            parts.append(f'<circle cx="{lx_cur + 5:.1f}" cy="{ly - 3}" r="3.2" fill="{col}"/>')
        elif shape == "triangle":
            parts.append(f'<polygon points="{lx_cur + 5:.1f},{ly - 7} {lx_cur + 1.5:.1f},{ly} {lx_cur + 8.5:.1f},{ly}" fill="{col}"/>')
        elif shape == "diamond":
            parts.append(f'<polygon points="{lx_cur + 5:.1f},{ly - 7} {lx_cur + 8.5:.1f},{ly - 3.5} {lx_cur + 5:.1f},{ly} {lx_cur + 1.5:.1f},{ly - 3.5}" fill="{col}"/>')
        elif shape == "ring":
            parts.append(f'<circle cx="{lx_cur + 5:.1f}" cy="{ly - 3}" r="3.1" fill="none" stroke="{col}" stroke-width="1.5"/>')
        parts.append(f'<text x="{lx_cur + 14:.1f}" y="{ly}" font-size="8.0" fill="{SLATE}">{_esc(lbl)}</text>')
        lx_cur += 16.0 + len(lbl) * 4.5 + 10.0

    parts.append("</svg>")
    return "".join(parts)


def _svg_quali_cutoff_map(quali_summary: QualiTimePredictionSummary, top_n: int = 18) -> str:
    """Full-width Qualifying Lap-Time Gap & Q1/Q2/Q3 Cut-Off Chart with P10-P90 uncertainty bands."""
    qdf = quali_summary.predictions.head(top_n).copy().reset_index(drop=True)
    pole_sec = float(qdf["pred_quali_time_sec"].min())

    w, h = 680, 322
    ml, mr, mt, mb = 152, 92, 24, 28
    pw = w - ml - mr
    ph = h - mt - mb

    # Relative gaps (seconds from projected pole)
    qdf["lo_gap"] = qdf["pred_quali_p10_sec"] - pole_sec
    qdf["mid_gap"] = qdf["pred_quali_time_sec"] - pole_sec
    qdf["hi_gap"] = qdf["pred_quali_p90_sec"] - pole_sec

    x_min = min(-0.9, float(np.floor(qdf["lo_gap"].min() * 2.0) / 2.0))
    x_max = max(2.2, float(np.ceil(qdf["hi_gap"].max() * 2.0) / 2.0))

    def sx(val: float) -> float:
        return ml + ((val - x_min) / (x_max - x_min)) * pw

    n_rows = len(qdf)
    row_h = ph / max(n_rows, 1)

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FFFFFF" rx="2"/>',
        f'<text x="{ml}" y="14" font-size="8.5" font-weight="700" fill="{INK}">PROJECTED QUALIFYING GAP TO POLE &amp; P10-P90 UNCERTAINTY BANDS (TOP {n_rows})</text>',
        f'<text x="{w - mr + 6}" y="14" font-size="8.2" font-weight="700" fill="{SLATE}">EST. LAP (GAP)</text>',
    ]

    # Shade Q3 (P1-P10), Q2 (P11-P15), Q1 Elimination (P16+)
    if n_rows >= 10:
        y_q3 = mt + 10 * row_h
        parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{10 * row_h:.1f}" fill="#0E7490" fill-opacity="0.045"/>')
        parts.append(f'<line x1="{ml}" y1="{y_q3:.1f}" x2="{ml + pw}" y2="{y_q3:.1f}" stroke="{TEAL}" stroke-width="1.0" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{ml + pw - 4}" y="{y_q3 - 3.5:.1f}" text-anchor="end" font-size="7.3" font-weight="700" fill="{TEAL}">Q3 CUT-OFF (P10)</text>')
    if n_rows >= 15:
        y_q2 = mt + 15 * row_h
        parts.append(f'<rect x="{ml}" y="{y_q2:.1f}" width="{pw}" height="{(n_rows - 15) * row_h:.1f}" fill="{ACCENT}" fill-opacity="0.045"/>')
        parts.append(f'<line x1="{ml}" y1="{y_q2:.1f}" x2="{ml + pw}" y2="{y_q2:.1f}" stroke="{ACCENT}" stroke-width="1.0" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{ml + pw - 4}" y="{y_q2 - 3.5:.1f}" text-anchor="end" font-size="7.3" font-weight="700" fill="{ACCENT}">Q1 ELIMINATION LINE (P15)</text>')

    # Vertical gridlines
    step = 0.5 if (x_max - x_min) <= 4.5 else 1.0
    t_cur = math.ceil(x_min / step) * step
    while t_cur <= x_max + 1e-6:
        tx = sx(t_cur)
        is_zero = abs(t_cur) < 1e-6
        parts.append(
            f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" '
            f'stroke="{"#94A3B8" if is_zero else "#ECE9E2"}" stroke-width="{"1.0" if is_zero else "0.8"}"/>'
        )
        lbl = "Pole" if is_zero else f"{t_cur:+.1f}s"
        parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 13}" text-anchor="middle" font-size="8.0" fill="{MUTED}">{lbl}</text>')
        t_cur += step

    for i, r in qdf.iterrows():
        cy = mt + (i + 0.5) * row_h
        drv = str(r["driver"])
        dname = driver_display_name(drv)
        is_q3 = i < 10
        is_elim = i >= 15
        dot_col = ACCENT if i == 0 else (NAVY if is_q3 else ("#9F1239" if is_elim else "#64748B"))

        parts.append(
            f'<text x="{ml - 7}" y="{cy + 3.0:.1f}" text-anchor="end" font-size="8.1" '
            f'font-weight="{"700" if i == 0 else "600"}" fill="{INK}">{i + 1:2d}. {_esc(dname)} ({_esc(drv)})</text>'
        )

        x_lo, x_mid, x_hi = sx(float(r["lo_gap"])), sx(float(r["mid_gap"])), sx(float(r["hi_gap"]))
        parts.append(f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="{dot_col}" stroke-opacity="0.35" stroke-width="3.2" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{x_mid:.1f}" cy="{cy:.1f}" r="3.4" fill="{dot_col}" stroke="#FFFFFF" stroke-width="0.9"/>')

        gap_s = "Pole" if i == 0 else f"+{float(r['mid_gap']):.2f}s"
        parts.append(
            f'<text x="{w - mr + 6}" y="{cy + 3.0:.1f}" font-size="7.9" font-family="Consolas,monospace" '
            f'font-weight="{"700" if i == 0 else "400"}" fill="{ACCENT if i == 0 else INK}">{_esc(r["pred_quali_formatted"])} ({gap_s})</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _svg_strategy_stint_gantt(strategy_forecast: RaceStrategyForecast) -> str:
    """Full-width Pirelli Stint Timeline & Pit Window Gantt SVG."""
    plans = strategy_forecast.strategy_plans[:4]
    n_laps = max(1, strategy_forecast.physics.race_laps)
    best_t = plans[0].expected_race_time_sec if plans else 0.0

    w, h = 680, 192
    ml, mr, mt, mb = 132, 92, 22, 30
    pw = w - ml - mr
    ph = h - mt - mb

    def lx(lap: float) -> float:
        return ml + (lap / float(n_laps)) * pw

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FFFFFF" rx="2"/>',
        f'<text x="{ml}" y="13" font-size="8.4" font-weight="700" fill="{SLATE}">FIA-LEGAL DRY STINT TIMELINES &amp; OPTIMAL PIT WINDOWS ({n_laps} LAPS)</text>',
        f'<text x="{w - mr + 8}" y="13" font-size="8.4" font-weight="700" fill="{SLATE}">TIME DELTA</text>',
    ]

    lap_step = 10 if n_laps >= 45 else 5
    for lap_t in list(range(0, n_laps + 1, lap_step)) + ([n_laps] if n_laps % lap_step != 0 else []):
        tx = lx(lap_t)
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" stroke="#ECE9E2" stroke-width="0.9"/>')
        parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 13}" text-anchor="middle" font-size="8.4" fill="{MUTED}">L{lap_t}</text>')

    row_h = ph / max(len(plans), 1)
    bar_h = min(21.0, row_h * 0.56)

    for idx, plan in enumerate(plans):
        cy = mt + (idx + 0.5) * row_h
        delta = plan.expected_race_time_sec - best_t
        is_best = idx == 0

        parts.append(
            f'<text x="{ml - 8}" y="{cy - 1.0:.1f}" text-anchor="end" font-size="9.2" '
            f'font-weight="{"700" if is_best else "600"}" fill="{ACCENT if is_best else INK}">{_esc(plan.strategy_name)}</text>'
        )
        parts.append(f'<text x="{ml - 8}" y="{cy + 9.0:.1f}" text-anchor="end" font-size="7.6" fill="{MUTED}">Window: {_esc(plan.pit_window_label)}</text>')

        for st in plan.stints:
            csty = COMPOUND_STYLE.get(st.compound, COMPOUND_STYLE["HARD"])
            x0, x1 = lx(st.start_lap - 1), lx(st.end_lap)
            bw = max(4.0, x1 - x0 - 1.5)
            parts.append(
                f'<rect x="{x0 + 0.75:.1f}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'fill="{csty["fill"]}" stroke="{csty["stroke"]}" stroke-width="0.9" rx="2"/>'
            )
            cx = x0 + bw / 2.0 + 0.75
            if bw >= 38:
                parts.append(f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{csty["text"]}">{csty["code"]} ({st.length}L)</text>')
            elif bw >= 16:
                parts.append(f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-size="8.2" font-weight="700" fill="{csty["text"]}">{csty["code"]}</text>')

        for w_lo, w_hi in plan.pit_windows:
            wx0, wx1 = lx(w_lo), lx(w_hi)
            parts.append(
                f'<rect x="{wx0:.1f}" y="{cy - bar_h / 2 - 2.5:.1f}" width="{max(3.0, wx1 - wx0):.1f}" '
                f'height="{bar_h + 5.0:.1f}" fill="#12151C" fill-opacity="0.14" stroke="#12151C" '
                f'stroke-dasharray="2,2" stroke-width="0.7" rx="1"/>'
            )

        delta_lbl = "Baseline (0.0s)" if is_best else f"+{delta:.1f}s"
        parts.append(
            f'<text x="{w - mr + 8}" y="{cy + 3.2:.1f}" font-size="9.0" font-weight="{"700" if is_best else "600"}" '
            f'fill="{ACCENT if is_best else INK}">{_esc(delta_lbl)}</text>'
        )

    # Bottom Pirelli compound legend
    kx, ky = ml, h - 5
    for cname in ("SOFT", "MEDIUM", "HARD"):
        cs = COMPOUND_STYLE[cname]
        parts.append(f'<circle cx="{kx + 5}" cy="{ky - 3.5}" r="4.6" fill="{cs["fill"]}" stroke="{cs["stroke"]}" stroke-width="0.9"/>')
        parts.append(f'<text x="{kx + 5}" y="{ky - 1.0}" text-anchor="middle" font-size="6.4" font-weight="700" fill="{cs["text"]}">{cs["code"]}</text>')
        parts.append(f'<text x="{kx + 13}" y="{ky - 1.0}" font-size="7.8" fill="{SLATE}">{cs["name"]}</text>')
        kx += 66
    parts.append(f'<rect x="{kx}" y="{ky - 7.5}" width="10" height="7" fill="#12151C" fill-opacity="0.16" stroke="#12151C" stroke-dasharray="2,1" stroke-width="0.7"/>')
    parts.append(f'<text x="{kx + 14}" y="{ky - 1.0}" font-size="7.8" fill="{SLATE}">Optimal Pit Window</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_detailed_lap_pace_and_gap(strategy_forecast: RaceStrategyForecast) -> tuple[str, list[dict[str, str]]]:
    """Build detailed full-width dual telemetry SVG for Main Race Page 4:
    1) Top panel (680x268): Lap-by-lap clean race pace (Top-5 contenders) with pit-window shading,
       compound-transition callouts, and direct end-of-line driver labels.
    2) Bottom panel (680x168): Synchronized cumulative race-time gap to projected leader (+0.0s ..).
    Returns ``(svg_html, stint_summary_rows)``.
    """
    traces = strategy_forecast.lap_pace_traces
    top5 = strategy_forecast.driver_strategies["driver"].head(5).tolist()
    ph = strategy_forecast.physics

    w, h = 680, 456
    ml, mr = 54, 88
    pw = w - ml - mr

    p1_top, p1_h = 26, 232
    p2_top, p2_h = 294, 134

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">',
        f'<rect x="{ml}" y="{p1_top}" width="{pw}" height="{p1_h}" fill="#FFFFFF" rx="2"/>',
        f'<rect x="{ml}" y="{p2_top}" width="{pw}" height="{p2_h}" fill="#FFFFFF" rx="2"/>',
        f'<text x="{ml}" y="14" font-size="8.6" font-weight="700" fill="{INK}">A. LAP-BY-LAP CLEAN RACE PACE PROJECTION (TOP 5 CONTENDERS)</text>',
        f'<text x="{w - mr}" y="14" text-anchor="end" font-size="7.5" fill="{MUTED}">Lower = faster lap time (fuel burn + tyre wear + pit reset)</text>',
        f'<text x="{ml}" y="{p2_top - 8}" font-size="8.6" font-weight="700" fill="{INK}">B. CUMULATIVE RACE TIME GAP TO PROJECTED LEADER (INCLUDES PIT LOSS &amp; LAP 1 START)</text>',
    ]

    if traces.empty:
        parts.append(f'<text x="{ml + pw / 2:.1f}" y="{p1_top + p1_h / 2:.1f}" text-anchor="middle" font-size="10" fill="{MUTED}">Wet-weather race scenario: lap-by-lap pace tracks live rainfall intensity.</text></svg>')
        return "".join(parts), []

    sub = traces[traces["driver"].isin(top5)].copy()
    if sub.empty:
        parts.append("</svg>")
        return "".join(parts), []

    n_laps = int(sub["lap_number"].max())

    def sx(lap: float) -> float:
        return ml + ((lap - 1.0) / max(1.0, float(n_laps - 1))) * pw

    # Shade primary circuit pit windows across BOTH synchronized panels
    if strategy_forecast.strategy_plans:
        for w_lo, w_hi in strategy_forecast.strategy_plans[0].pit_windows:
            wx0, wx1 = sx(w_lo), sx(w_hi)
            parts.append(f'<rect x="{wx0:.1f}" y="{p1_top}" width="{max(4.0, wx1 - wx0):.1f}" height="{p1_h}" fill="#E0A100" fill-opacity="0.11"/>')
            parts.append(f'<rect x="{wx0:.1f}" y="{p2_top}" width="{max(4.0, wx1 - wx0):.1f}" height="{p2_h}" fill="#E0A100" fill-opacity="0.11"/>')
            parts.append(f'<text x="{(wx0 + wx1) / 2:.1f}" y="{p1_top + 11}" text-anchor="middle" font-size="7.1" font-weight="700" fill="#92400E">PIT WINDOW L{w_lo}-{w_hi}</text>')

    # Panel A Y-axis (clean_pace_sec)
    y1_min = float(sub["clean_pace_sec"].min()) - 0.35
    y1_max = float(sub["clean_pace_sec"].max()) + 0.55
    if y1_max <= y1_min:
        y1_max = y1_min + 2.0

    def sy1(sec: float) -> float:
        return p1_top + ((y1_max - sec) / (y1_max - y1_min)) * p1_h

    for tv in np.linspace(y1_min, y1_max, 6):
        ty = sy1(float(tv))
        parts.append(f'<line x1="{ml}" y1="{ty:.1f}" x2="{ml + pw}" y2="{ty:.1f}" stroke="#ECE9E2" stroke-width="0.8"/>')
        parts.append(f'<text x="{ml - 6}" y="{ty + 3.0:.1f}" text-anchor="end" font-size="7.8" font-family="Consolas,monospace" fill="{MUTED}">{format_lap_time(float(tv))[:-1]}</text>')

    # Compute cumulative race time & gap to leader per lap for Panel B
    cum_frames: list[pd.DataFrame] = []
    for drv in top5:
        d_sub = sub[sub["driver"] == drv].sort_values("lap_number").copy()
        if d_sub.empty:
            continue
        d_sub["cum_sec"] = d_sub["pred_lap_time_sec"].cumsum()
        cum_frames.append(d_sub)
    cum_all = pd.concat(cum_frames, ignore_index=True)
    leader_by_lap = cum_all.groupby("lap_number")["cum_sec"].transform("min")
    cum_all["gap_to_leader_sec"] = cum_all["cum_sec"] - leader_by_lap

    y2_max = max(8.0, float(np.ceil((cum_all["gap_to_leader_sec"].max() * 1.12) / 5.0) * 5.0))
    y2_max = min(60.0, y2_max)

    def sy2(gap_s: float) -> float:
        # 0.0s leader at TOP of Panel B, larger gap downward (classic F1 race trace!)
        return p2_top + (min(gap_s, y2_max) / y2_max) * p2_h

    for gv in np.linspace(0.0, y2_max, 5):
        ty = sy2(float(gv))
        parts.append(f'<line x1="{ml}" y1="{ty:.1f}" x2="{ml + pw}" y2="{ty:.1f}" stroke="{"#94A3B8" if gv == 0 else "#ECE9E2"}" stroke-width="0.8"/>')
        lbl_g = "Leader" if gv == 0 else f"+{gv:.0f}s"
        parts.append(f'<text x="{ml - 6}" y="{ty + 3.0:.1f}" text-anchor="end" font-size="7.7" font-family="Consolas,monospace" fill="{MUTED}">{lbl_g}</text>')

    # Shared Lap X-axis gridlines
    lap_step = 10 if n_laps >= 45 else 5
    xticks = [1] + list(range(lap_step, n_laps, lap_step)) + [n_laps]
    for lt in xticks:
        tx = sx(lt)
        parts.append(f'<line x1="{tx:.1f}" y1="{p1_top}" x2="{tx:.1f}" y2="{p1_top + p1_h}" stroke="#F2EFEA" stroke-width="0.7"/>')
        parts.append(f'<line x1="{tx:.1f}" y1="{p2_top}" x2="{tx:.1f}" y2="{p2_top + p2_h}" stroke="#F2EFEA" stroke-width="0.7"/>')
        parts.append(f'<text x="{tx:.1f}" y="{p1_top + p1_h + 12}" text-anchor="middle" font-size="7.7" fill="{MUTED}">L{lt}</text>')
        parts.append(f'<text x="{tx:.1f}" y="{p2_top + p2_h + 12}" text-anchor="middle" font-size="7.7" fill="{MUTED}">L{lt}</text>')

    line_colors = [ACCENT, "#1D4ED8", TEAL, "#B45309", "#6D28D9"]
    line_dashes = ["", "", "5,2.5", "2.5,2", "6,2,2,2"]

    # Plot curves + collect end-label coordinates (avoid label overlap via simple spacing pass)
    end_labels_a: list[tuple[float, str, str]] = []
    end_labels_b: list[tuple[float, str, str]] = []
    stint_summary_rows: list[dict[str, str]] = []

    for idx, drv in enumerate(top5):
        d_sub = cum_all[cum_all["driver"] == drv].sort_values("lap_number")
        if d_sub.empty:
            continue
        col = line_colors[idx % len(line_colors)]
        dash = f' stroke-dasharray="{line_dashes[idx]}"' if line_dashes[idx] else ""
        sw = "2.1" if idx == 0 else "1.45"

        pts_a = " ".join(f"{sx(float(r['lap_number'])):.1f},{sy1(float(r['clean_pace_sec'])):.1f}" for _, r in d_sub.iterrows())
        parts.append(f'<polyline points="{pts_a}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')

        pts_b = " ".join(f"{sx(float(r['lap_number'])):.1f},{sy2(float(r['gap_to_leader_sec'])):.1f}" for _, r in d_sub.iterrows())
        parts.append(f'<polyline points="{pts_b}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}/>')

        # Mark pit-stop laps on Panel A for #1 and any driver with a different strategy
        pit_rows = d_sub[d_sub["pit_loss_sec"] > 0.1]
        for _, pr in pit_rows.iterrows():
            plap = int(pr["lap_number"])
            px = sx(plap)
            py = sy1(float(pr["clean_pace_sec"]))
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="#FFFFFF" stroke="{col}" stroke-width="1.4"/>')
            if idx == 0:
                next_r = d_sub[d_sub["lap_number"] == plap + 1]
                nxt_c = str(next_r.iloc[0]["compound"])[0] if not next_r.empty else "?"
                cur_c = str(pr["compound"])[0]
                parts.append(f'<text x="{px + 3:.1f}" y="{py - 5:.1f}" font-size="7.1" font-weight="700" fill="{col}">Pit L{plap} ({cur_c}->{nxt_c})</text>')

        last_r = d_sub.iloc[-1]
        end_labels_a.append((sy1(float(last_r["clean_pace_sec"])), f"{driver_display_name(drv)} ({format_lap_time(float(last_r['clean_pace_sec']))[:-1]})", col))
        gap_f = float(last_r["gap_to_leader_sec"])
        end_labels_b.append((sy2(gap_f), f"{driver_display_name(drv)} ({'P1' if gap_f < 0.05 else f'+{gap_f:.1f}s'})", col))

        # Build Stint-by-Stint telemetry breakdown row
        s1_df = d_sub[d_sub["stint"] == 1]
        s2_df = d_sub[d_sub["stint"] == 2]
        s3_df = d_sub[d_sub["stint"] == 3]
        s1_lbl = f"{str(s1_df['compound'].iloc[0])[0]}: {format_lap_time(float(s1_df['clean_pace_sec'].mean()))[:-1]} ({len(s1_df)}L)" if not s1_df.empty else "-"
        s2_lbl = f"{str(s2_df['compound'].iloc[0])[0]}: {format_lap_time(float(s2_df['clean_pace_sec'].mean()))[:-1]} ({len(s2_df)}L)" if not s2_df.empty else "-"
        s3_lbl = f"{str(s3_df['compound'].iloc[0])[0]}: {format_lap_time(float(s3_df['clean_pace_sec'].mean()))[:-1]} ({len(s3_df)}L)" if not s3_df.empty else "-"
        fuel_drop = float(d_sub["fuel_penalty_sec"].iloc[0] - d_sub["fuel_penalty_sec"].iloc[-1])
        stint_summary_rows.append(
            {
                "driver": drv,
                "name": driver_display_name(drv),
                "stint1": s1_lbl,
                "stint2": s2_lbl,
                "stint3": s3_lbl,
                "fuel_gain": f"-{fuel_drop:.2f}s/lap",
                "gap_flag": "Leader" if gap_f < 0.05 else f"+{gap_f:.1f}s",
            }
        )

    # Anti-overlap direct right-edge labels for Panel A and Panel B
    def _place_right_labels(items: list[tuple[float, str, str]], y_lo: float, y_hi: float) -> None:
        ordered = sorted(items, key=lambda x: x[0])
        placed_y: list[float] = []
        min_gap = 10.5
        for y_raw, txt, col in ordered:
            y_pos = max(y_lo + 6.0, min(y_hi - 4.0, y_raw))
            if placed_y and y_pos - placed_y[-1] < min_gap:
                y_pos = min(y_hi - 2.0, placed_y[-1] + min_gap)
            placed_y.append(y_pos)
            parts.append(f'<text x="{ml + pw + 5}" y="{y_pos + 2.8:.1f}" font-size="7.4" font-weight="700" fill="{col}">{_esc(txt)}</text>')

    _place_right_labels(end_labels_a, p1_top, p1_top + p1_h)
    _place_right_labels(end_labels_b, p2_top, p2_top + p2_h)

    parts.append("</svg>")
    return "".join(parts), stint_summary_rows


def _svg_sprint_single_stint_crossover(strategy_forecast: RaceStrategyForecast) -> str:
    """Full-width 100 km Sprint Single-Stint SOFT vs MEDIUM Crossover SVG Chart."""
    ph = strategy_forecast.physics
    sprint_laps = max(14, min(24, int(math.ceil(100.0 / max(ph.lap_length_km, 3.0)))))
    c_soft = strategy_forecast.compounds["SOFT"]
    c_med = strategy_forecast.compounds["MEDIUM"]

    laps = np.arange(1, sprint_laps + 1, dtype=float)
    fuel_pen = (sprint_laps - laps) * ph.fuel_burn_sec_per_lap
    soft_pace = (
        ph.base_race_lap_sec
        + c_soft.pace_offset_sec
        + fuel_pen
        + c_soft.deg_linear_sec_per_lap * (laps - 1.0)
        + c_soft.deg_quadratic_sec_per_lap2 * ((laps - 1.0) ** 2)
    )
    med_pace = (
        ph.base_race_lap_sec
        + c_med.pace_offset_sec
        + fuel_pen
        + c_med.deg_linear_sec_per_lap * (laps - 1.0)
        + c_med.deg_quadratic_sec_per_lap2 * ((laps - 1.0) ** 2)
    )
    diff = med_pace - soft_pace
    cross_idx = np.where(diff <= 0.0)[0]
    cross_lap = int(laps[cross_idx[0]]) if len(cross_idx) else None

    w, h = 680, 232
    ml, mr, mt, mb = 56, 94, 24, 34
    pw, ph_px = w - ml - mr, h - mt - mb

    y_min = float(min(soft_pace.min(), med_pace.min())) - 0.25
    y_max = float(max(soft_pace.max(), med_pace.max())) + 0.30

    def sx(lap: float) -> float:
        return ml + ((lap - 1.0) / max(1.0, float(sprint_laps - 1))) * pw

    def sy(sec: float) -> float:
        return mt + ((y_max - sec) / (y_max - y_min)) * ph_px

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph_px}" fill="#FFFFFF" rx="2"/>',
        f'<text x="{ml}" y="14" font-size="8.6" font-weight="700" fill="{INK}">100 KM SPRINT SINGLE-STINT PACE: SOFT VS MEDIUM TYRE CROSSOVER ({sprint_laps} LAPS)</text>',
        f'<text x="{w - mr}" y="14" text-anchor="end" font-size="7.5" fill="{MUTED}">Lower = faster lap time (no pit stops)</text>',
    ]

    for tv in np.linspace(y_min, y_max, 5):
        ty = sy(float(tv))
        parts.append(f'<line x1="{ml}" y1="{ty:.1f}" x2="{ml + pw}" y2="{ty:.1f}" stroke="#ECE9E2" stroke-width="0.8"/>')
        parts.append(f'<text x="{ml - 6}" y="{ty + 3.0:.1f}" text-anchor="end" font-size="7.8" font-family="Consolas,monospace" fill="{MUTED}">{format_lap_time(float(tv))[:-1]}</text>')

    for lt in [1, 5, 10, 15, sprint_laps]:
        if lt <= sprint_laps:
            tx = sx(lt)
            parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph_px}" stroke="#F2EFEA" stroke-width="0.7"/>')
            parts.append(f'<text x="{tx:.1f}" y="{mt + ph_px + 13}" text-anchor="middle" font-size="7.8" fill="{MUTED}">L{lt}</text>')

    if cross_lap is not None:
        cx = sx(cross_lap)
        parts.append(f'<line x1="{cx:.1f}" y1="{mt}" x2="{cx:.1f}" y2="{mt + ph_px}" stroke="{NAVY}" stroke-width="1.1" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{cx + 4:.1f}" y="{mt + 13}" font-size="7.6" font-weight="700" fill="{NAVY}">Crossover Lap {cross_lap}</text>')

    pts_s = " ".join(f"{sx(l):.1f},{sy(v):.1f}" for l, v in zip(laps, soft_pace))
    pts_m = " ".join(f"{sx(l):.1f},{sy(v):.1f}" for l, v in zip(laps, med_pace))
    parts.append(f'<polyline points="{pts_s}" fill="none" stroke="#D91E2A" stroke-width="2.2"/>')
    parts.append(f'<polyline points="{pts_m}" fill="none" stroke="#D99B00" stroke-width="2.2"/>')

    # Direct right labels (anti-overlap vertical nudge when Soft & Medium finish close)
    tot_diff = float(np.sum(med_pace) - np.sum(soft_pace))
    ys_end = sy(float(soft_pace[-1]))
    ym_end = sy(float(med_pace[-1]))
    if abs(ys_end - ym_end) < 11.0:
        if ys_end <= ym_end:
            ys_end, ym_end = ys_end - 4.5, ym_end + 5.5
        else:
            ym_end, ys_end = ym_end - 4.5, ys_end + 5.5
    parts.append(f'<text x="{ml + pw + 6}" y="{ys_end + 3:.1f}" font-size="7.9" font-weight="700" fill="#D91E2A">SOFT ({("fastest" if tot_diff > 0 else f"+{-tot_diff:.1f}s")})</text>')
    parts.append(f'<text x="{ml + pw + 6}" y="{ym_end + 3:.1f}" font-size="7.9" font-weight="700" fill="#B45309">MEDIUM ({"fastest" if tot_diff <= 0 else f"+{tot_diff:.1f}s"})</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_shap_dual_panel(
    predictions: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    top_k: int = 7,
) -> tuple[str, list[str]]:
    """Stacked diverging horizontal bar SVG comparing exact TreeSHAP drivers (#1 vs #2)."""
    preds = predictions.reset_index(drop=True)
    r1, r2 = preds.iloc[0], preds.iloc[1]
    specs = [
        (r1, f"Favorite #1: {driver_display_name(r1['driver'])} ({r1['team_name']}, {float(r1['ensemble_prob']) * 100:.1f}%)"),
        (r2, f"Challenger #2: {driver_display_name(r2['driver'])} ({r2['team_name']}, {float(r2['ensemble_prob']) * 100:.1f}%)"),
    ]
    used_raw: list[str] = []

    w, h = 680, 355
    ml, mr = 218, 44
    pw = w - ml - mr
    panel_h = 142
    panel_tops = [24, 198]

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">'
    ]

    for p_idx, (row, title) in enumerate(specs):
        drv = str(row["driver"])
        ptop = panel_tops[p_idx]
        s_vec = shap_by_driver.get(drv, pd.Series(dtype=float))
        top_s = s_vec.reindex(s_vec.abs().sort_values(ascending=False).index[:top_k])
        used_raw.extend(list(top_s.index))

        parts.append(f'<text x="{ml}" y="{ptop - 8}" font-size="9.5" font-weight="700" fill="{INK}">{_esc(title)}</text>')
        parts.append(f'<rect x="{ml}" y="{ptop}" width="{pw}" height="{panel_h}" fill="#FFFFFF" rx="2"/>')

        if top_s.empty:
            continue
        lo_v = min(0.0, float(top_s.min()))
        hi_v = max(0.0, float(top_s.max()))
        span = max(0.15, hi_v - lo_v)
        x_lo = lo_v - (0.14 * span if lo_v < 0 else 0.0)
        x_hi = hi_v + 0.16 * span

        def sx(v: float) -> float:
            return ml + ((v - x_lo) / (x_hi - x_lo)) * pw

        zero_x = sx(0.0)
        parts.append(f'<line x1="{zero_x:.1f}" y1="{ptop}" x2="{zero_x:.1f}" y2="{ptop + panel_h}" stroke="#475569" stroke-width="1.0"/>')

        row_h = panel_h / max(len(top_s), 1)
        bar_h = min(13.5, row_h * 0.66)

        for i, (raw_f, val) in enumerate(top_s.items()):
            cy = ptop + (i + 0.5) * row_h
            lbl = format_feature_label(str(raw_f))
            v = float(val)
            bcol = TEAL if v >= 0 else ACCENT
            bx0 = min(zero_x, sx(v))
            bw = max(1.5, abs(sx(v) - zero_x))
            parts.append(f'<text x="{ml - 8}" y="{cy + 3.1:.1f}" text-anchor="end" font-size="8.6" fill="{INK}">{_esc(lbl)}</text>')
            parts.append(f'<rect x="{bx0:.1f}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{bcol}" rx="1.2"/>')
            tx = (bx0 + bw + 5.0) if v >= 0 else (bx0 - 5.0)
            anchor = "start" if v >= 0 else "end"
            parts.append(f'<text x="{tx:.1f}" y="{cy + 3.0:.1f}" text-anchor="{anchor}" font-size="8.1" font-weight="600" fill="{SLATE}">{v:+.2f}</text>')

    parts.append(
        f'<text x="{ml}" y="{h - 4}" font-size="8.0" fill="{MUTED}">Impact on log-odds: '
        f'<tspan fill="{TEAL}" font-weight="700">Teal (+) increases probability</tspan> | '
        f'<tspan fill="{ACCENT}" font-weight="700">Crimson (-) reduces probability</tspan></text>'
    )
    parts.append("</svg>")
    return "".join(parts), used_raw


# ---------------------------------------------------------------------------
# HTML Document Assembly (3 Distinct Non-Redundant Session Families)
# ---------------------------------------------------------------------------

def _build_weights_bars_html(metadata: Mapping[str, Any]) -> str:
    ens_weights = metadata.get("ensemble_weights", {})
    if not isinstance(ens_weights, Mapping) or not ens_weights:
        return ""
    pretty_m = {
        "heuristic": "Heuristic",
        "Heuristic": "Heuristic",
        "plackett_luce": "Plackett-Luce",
        "Plackett-Luce": "Plackett-Luce",
        "listwise_lgbm": "Listwise-LGBM",
        "Listwise-LGBM": "Listwise-LGBM",
        "set_ranker": "Neural Set-Ranker",
        "Neural-SetRanker": "Neural Set-Ranker",
        "strategy_sim": "Strategy-MonteCarlo",
        "Strategy-MonteCarlo": "Strategy-MonteCarlo",
        "pooled_plackett_luce": "Plackett-Luce (Pooled)",
        "Pooled-PlackettLuce": "Plackett-Luce (Pooled)",
        "pooled_listwise_lgbm": "Listwise-LGBM (Pooled)",
        "Pooled-ListwiseLGBM": "Listwise-LGBM (Pooled)",
        "pooled_set_ranker": "Set-Ranker (Pooled)",
        "Pooled-SetRanker": "Set-Ranker (Pooled)",
    }
    rows: list[str] = []
    for k, wv in ens_weights.items():
        pct = float(wv) * 100.0
        rows.append(
            f'<div class="w-row"><span class="w-name">{_esc(pretty_m.get(str(k), str(k)))}</span>'
            f'<div class="w-bar-bg"><div class="w-bar-fill" style="width:{min(100.0, pct):.1f}%"></div></div>'
            f'<span class="w-val">{pct:.1f}%</span></div>'
        )
    return "".join(rows)


def _build_html_document(
    *,
    predictions: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, Any],
    strategy_forecast: RaceStrategyForecast | None = None,
    quali_summary: QualiTimePredictionSummary | None = None,
) -> str:
    preds = predictions.reset_index(drop=True)
    fam = _session_family(metadata)
    season = int(metadata.get("season", 2027))
    rnd = int(metadata.get("round", 1))
    event = str(metadata.get("event_name", "Grand Prix"))
    cp = str(metadata.get("checkpoint", "CP-R"))
    target_lbl = str(metadata.get("target_label", "Main Race Winner"))
    scenario = str(metadata.get("scenario", "Baseline (Actual/Forecast)"))
    fmt = str(metadata.get("event_format", "conventional")).replace("_", " ").title()
    n_cars = len(preds)
    ens_temp = float(metadata.get("ensemble_temperature", 1.0))

    has_strat = strategy_forecast is not None and not strategy_forecast.circuit_strategies.empty
    has_quali = quali_summary is not None and not quali_summary.predictions.empty

    if fam == "main_race" and has_strat:
        total_pages = 5
        kicker_top = f"F1 RACE ENGINEERING BRIEFING · SEASON {season} · ROUND {rnd:02d}"
        foot_title = f"F1 Race Engineering & Strategy Briefing · {season} R{rnd:02d} {event} ({cp})"
    elif fam == "qualifying" and has_quali:
        total_pages = 4
        kicker_top = f"F1 QUALIFYING BRIEFING · SEASON {season} · ROUND {rnd:02d}"
        foot_title = f"F1 Qualifying & One-Lap Pace Briefing · {season} R{rnd:02d} {event} ({cp})"
    elif fam == "sprint_race" and has_strat:
        total_pages = 4
        kicker_top = f"F1 SPRINT RACE BRIEFING · 100 KM SINGLE-STINT · SEASON {season} · ROUND {rnd:02d}"
        foot_title = f"F1 Sprint Race Briefing · {season} R{rnd:02d} {event} ({cp})"
    else:
        total_pages = 3
        kicker_top = f"F1 PROBABILISTIC BRIEFING · SEASON {season} · ROUND {rnd:02d}"
        foot_title = f"F1 Probabilistic Briefing · {season} R{rnd:02d} {event} ({cp})"

    r1 = preds.iloc[0]
    p1_pct = float(r1["ensemble_prob"]) * 100.0
    odds1 = 1.0 / max(float(r1["ensemble_prob"]), 1e-4)
    top3_pct = float(preds["ensemble_prob"].head(3).sum() * 100.0)
    g1 = _grid_badge(r1)
    model_cols = [c for c in ("prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker") if c in preds.columns]
    m_vals = [float(r1[c]) * 100.0 for c in model_cols]
    spread_pp = (max(m_vals) - min(m_vals)) if m_vals else 0.0

    # Masthead right metadata tailored to session family
    if fam == "qualifying" and has_quali and quali_summary is not None:
        pole_fmt = str(quali_summary.predictions.iloc[0]["pred_quali_formatted"])
        q3_fmt = str(quali_summary.predictions.iloc[min(9, len(quali_summary.predictions) - 1)]["pred_quali_formatted"])
        circuit_meta = f"{n_cars} Cars · Proj. Pole {pole_fmt} · Q3 Cut-Off {q3_fmt}"
    elif fam == "sprint_race" and has_strat and strategy_forecast is not None:
        ph = strategy_forecast.physics
        s_laps = max(14, min(24, int(math.ceil(100.0 / max(ph.lap_length_km, 3.0)))))
        circuit_meta = f"{ph.lap_length_km:.3f} km · {s_laps} Sprint Laps (~100 km) · Single Stint"
    elif has_strat and strategy_forecast is not None:
        ph = strategy_forecast.physics
        circuit_meta = f"{ph.lap_length_km:.3f} km · {ph.race_laps} Laps · Pit Loss {ph.pit_lane_loss_sec:.1f}s · SC {ph.sc_vsc_race_prob * 100:.0f}%"
    else:
        circuit_meta = f"{n_cars} Cars · {fmt} · {scenario}"

    # Spotlight ledger items tailored strictly to session family
    ledger_items: list[tuple[str, str]] = [
        ("Implied Fair Odds", f"{odds1:.2f}x"),
        ("Top-3 Combined Share", f"{top3_pct:.1f}%"),
        ("Model Spread (#1)", f"{spread_pp:.1f} pp"),
    ]
    if fam == "qualifying" and has_quali and quali_summary is not None:
        q0 = quali_summary.predictions.iloc[0]
        ledger_items.append(("Projected Pole Time", f"{q0['pred_quali_formatted']}"))
        ledger_items.append(("Q3 Cut-Off (P10)", str(quali_summary.predictions.iloc[min(9, len(quali_summary.predictions) - 1)]["pred_quali_formatted"])))
    elif fam == "main_race" and has_strat and strategy_forecast is not None:
        st0 = strategy_forecast.circuit_strategies.iloc[0]
        ds_row = strategy_forecast.driver_strategies[strategy_forecast.driver_strategies["driver"] == str(r1["driver"])]
        pod1 = float(ds_row.iloc[0]["podium_prob_sim"]) * 100.0 if not ds_row.empty else 0.0
        ledger_items.append(("Sim Podium Prob (#1)", f"{pod1:.1f}%"))
        ledger_items.append(("Reference Strategy", f"{st0['strategy_name']} ({st0['pit_window']})"))
    else:
        ledger_items.append(("Weekend Format", fmt))

    ledger_html = "".join(
        f'<div class="ledger-row"><span>{_esc(k)}</span><strong>{_esc(v)}</strong></div>'
        for k, v in ledger_items
    )

    lead_p1, lead_p2 = _compose_editorial_lead(preds, metadata, strategy_forecast, quali_summary)
    div_note = _compose_divergence_note(preds, include_sim=(fam == "main_race"))
    shap_note = _compose_shap_commentary(preds, shap_by_driver)
    weights_html = _build_weights_bars_html(metadata)

    svg_top10 = _svg_top10_probabilities(
        preds,
        strategy_forecast=strategy_forecast,
        show_strategy_sim=(fam == "main_race" and has_strat),
        show_grid_sub=(fam != "qualifying"),
        top_n=10,
    )
    svg_shap, shap_raw_used = _svg_shap_dual_panel(preds, shap_by_driver, top_k=7)

    # -----------------------------------------------------------------------
    # PAGE 2: Session-Specific Full 22-Car Classification Table
    # -----------------------------------------------------------------------
    strat_lookup: dict[str, pd.Series] = {}
    if has_strat and strategy_forecast is not None:
        for _, sr in strategy_forecast.driver_strategies.iterrows():
            strat_lookup[str(sr["driver"])] = sr

    quali_lookup: dict[str, pd.Series] = {}
    if has_quali and quali_summary is not None:
        for _, qr in quali_summary.predictions.iterrows():
            quali_lookup[str(qr["driver"])] = qr

    if fam == "qualifying":
        p2_title = "Full-Grid Pole Probabilities & Qualifying Lap-Time Forecast"
        p2_thead = (
            '<tr><th class="num">Pos</th><th>Driver</th><th>Constructor</th>'
            '<th class="num">Pole %</th><th class="num">Odds</th>'
            + ('<th class="num">Proj. Lap</th><th class="num">P10-P90 Window</th><th class="num">Gap</th>' if has_quali else '')
            + '<th class="num">Heu</th><th class="num">PL</th><th class="num">LGBM</th><th class="num">SetR</th></tr>'
        )
        p2_rows: list[str] = []
        for idx, row in preds.iterrows():
            drv = str(row["driver"])
            ep = float(row["ensemble_prob"]) * 100.0
            odds = 1.0 / max(float(row["ensemble_prob"]), 1e-4)
            odds_s = f"{odds:.2f}x" if odds < 999 else ">999x"
            q_cells = ""
            if has_quali:
                qr = quali_lookup.get(drv)
                if qr is not None:
                    g_val = float(qr["pred_gap_to_pole_sec"])
                    q_cells = (
                        f'<td class="mono">{_esc(qr["pred_quali_formatted"])}</td>'
                        f'<td class="mono">{_esc(qr["pred_quali_range"])}</td>'
                        f'<td class="mono">{"Pole" if g_val < 0.001 else f"+{g_val:.2f}s"}</td>'
                    )
                else:
                    q_cells = '<td class="mono">-</td><td class="mono">-</td><td class="mono">-</td>'
            p2_rows.append(
                f'<tr{ " class=\"row-top\"" if idx == 0 else "" }>'
                f'<td class="num">{idx + 1}</td>'
                f'<td class="drv nowrap"><strong>{_esc(driver_display_name(drv))}</strong> <span class="code">{_esc(drv)}</span></td>'
                f'<td class="nowrap">{_esc(row["team_name"])}</td>'
                f'<td class="num ens">{ep:.2f}%</td><td class="num">{odds_s}</td>{q_cells}'
                f'<td class="num">{float(row.get("prob_heuristic", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_plackett_luce", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_listwise_lgbm", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_set_ranker", 0.0)) * 100:.1f}%</td></tr>'
            )
        p2_footnote = f"Qualifying lap-time anchor: {quali_summary.anchor_source}." if quali_summary is not None else ""

    elif fam == "main_race":
        p2_title = "Full-Grid Win & Podium Probabilities, Expected Finish & Strategy"
        has_g = any(_grid_badge(r) != "-" for _, r in preds.iterrows())
        p2_thead = (
            '<tr><th class="num">Pos</th><th>Driver</th><th>Constructor</th>'
            + ('<th class="num">Grid</th>' if has_g else '')
            + '<th class="num">Win %</th><th class="num">Odds</th>'
            + ('<th class="num">Pod %</th><th class="num">Exp.Pos</th><th>Plan</th>' if has_strat else '')
            + '<th class="num">Heu</th><th class="num">PL</th><th class="num">LGBM</th><th class="num">SetR</th>'
            + ('<th class="num">Sim</th>' if has_strat else '')
            + '</tr>'
        )
        p2_rows = []
        for idx, row in preds.iterrows():
            drv = str(row["driver"])
            ep = float(row["ensemble_prob"]) * 100.0
            odds = 1.0 / max(float(row["ensemble_prob"]), 1e-4)
            odds_s = f"{odds:.2f}x" if odds < 999 else ">999x"
            g_cell = f'<td class="num">{_esc(_grid_badge(row))}</td>' if has_g else ""
            s_cells = ""
            sim_cell = ""
            if has_strat:
                sr = strat_lookup.get(drv)
                if sr is not None:
                    plan_c = (
                        str(sr["recommended_strategy"])
                        .replace("1-Stop: ", "1S:")
                        .replace("2-Stop: ", "2S:")
                        .replace(" -> ", "-")
                        .replace("Wet 1-Stop: ", "Wet:")
                    )
                    s_cells = (
                        f'<td class="num">{float(sr["podium_prob_sim"]) * 100:.1f}%</td>'
                        f'<td class="num">P{float(sr["expected_finish_pos_sim"]):.1f}</td>'
                        f'<td class="mono nowrap">{_esc(plan_c)}</td>'
                    )
                    sim_cell = f'<td class="num">{float(sr["prob_strategy_sim"]) * 100:.1f}%</td>'
                else:
                    s_cells = '<td class="num">-</td><td class="num">-</td><td class="mono">-</td>'
                    sim_cell = '<td class="num">-</td>'
            p2_rows.append(
                f'<tr{ " class=\"row-top\"" if idx == 0 else "" }>'
                f'<td class="num">{idx + 1}</td>'
                f'<td class="drv nowrap"><strong>{_esc(driver_display_name(drv))}</strong> <span class="code">{_esc(drv)}</span></td>'
                f'<td class="nowrap">{_esc(row["team_name"])}</td>{g_cell}'
                f'<td class="num ens">{ep:.2f}%</td><td class="num">{odds_s}</td>{s_cells}'
                f'<td class="num">{float(row.get("prob_heuristic", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_plackett_luce", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_listwise_lgbm", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_set_ranker", 0.0)) * 100:.1f}%</td>{sim_cell}</tr>'
            )
        p2_footnote = "Pod %, Exp.Pos, Plan, and Sim reflect 1,200 Monte Carlo race simulations incorporating tyre wear, traffic, DNF risk, and Safety Cars."

    else:  # sprint_race
        p2_title = "Full-Grid Sprint Win Probabilities & Pooled Model Breakdown"
        p2_thead = (
            '<tr><th class="num">Pos</th><th>Driver</th><th>Constructor</th><th class="num">S-Grid</th>'
            '<th class="num">Sprint Win %</th><th class="num">Fair Odds</th>'
            '<th class="num">Heu</th><th class="num">PL (Pool)</th><th class="num">LGBM (Pool)</th><th class="num">SetR (Pool)</th></tr>'
        )
        p2_rows = []
        for idx, row in preds.iterrows():
            drv = str(row["driver"])
            ep = float(row["ensemble_prob"]) * 100.0
            odds = 1.0 / max(float(row["ensemble_prob"]), 1e-4)
            odds_s = f"{odds:.2f}x" if odds < 999 else ">999x"
            p2_rows.append(
                f'<tr{ " class=\"row-top\"" if idx == 0 else "" }>'
                f'<td class="num">{idx + 1}</td>'
                f'<td class="drv nowrap"><strong>{_esc(driver_display_name(drv))}</strong> <span class="code">{_esc(drv)}</span></td>'
                f'<td class="nowrap">{_esc(row["team_name"])}</td>'
                f'<td class="num">{_esc(_grid_badge(row))}</td>'
                f'<td class="num ens">{ep:.2f}%</td><td class="num">{odds_s}</td>'
                f'<td class="num">{float(row.get("prob_heuristic", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_plackett_luce", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_listwise_lgbm", 0.0)) * 100:.1f}%</td>'
                f'<td class="num">{float(row.get("prob_set_ranker", 0.0)) * 100:.1f}%</td></tr>'
            )
        p2_footnote = "Sprint ML base models use Pooled Main + Sprint Transfer Learning to prevent small-sample overfitting."

    # -----------------------------------------------------------------------
    # MIDDLE SPECIALIZED PAGES (Session-Specific, Zero Redundancy!)
    # -----------------------------------------------------------------------
    middle_pages_html = ""

    if fam == "qualifying" and has_quali and quali_summary is not None:
        # PAGE 3 FOR QUALIFYING: Q1/Q2/Q3 Cut-Off Map & Intra-Team Duels
        qdf = quali_summary.predictions.reset_index(drop=True)
        svg_qmap = _svg_quali_cutoff_map(quali_summary, top_n=min(18, len(qdf)))
        pole_fmt = str(qdf.iloc[0]["pred_quali_formatted"])
        q3_fmt = str(qdf.iloc[min(9, len(qdf) - 1)]["pred_quali_formatted"])
        q2_fmt = str(qdf.iloc[min(14, len(qdf) - 1)]["pred_quali_formatted"])
        q3_gap = float(qdf.iloc[min(9, len(qdf) - 1)]["pred_gap_to_pole_sec"])
        q2_gap = float(qdf.iloc[min(14, len(qdf) - 1)]["pred_gap_to_pole_sec"])
        t_temp = f"{strategy_forecast.physics.track_temp_c:.1f} C" if has_strat and strategy_forecast else "N/A"

        # Intra-team qualifying duels across all constructors
        prob_map = {str(r["driver"]): float(r["ensemble_prob"]) * 100.0 for _, r in preds.iterrows()}
        duel_rows: list[str] = []
        team_entries: list[tuple[float, str, str, str, float, float]] = []
        for team, grp in qdf.groupby("team_name"):
            g = grp.sort_values("pred_quali_time_sec").reset_index(drop=True)
            if len(g) >= 2:
                d_lead, d_sec = str(g.iloc[0]["driver"]), str(g.iloc[1]["driver"])
                dt = float(g.iloc[1]["pred_quali_time_sec"] - g.iloc[0]["pred_quali_time_sec"])
                t_share = prob_map.get(d_lead, 0.0) + prob_map.get(d_sec, 0.0)
                team_entries.append((float(g.iloc[0]["pred_quali_time_sec"]), str(team), d_lead, d_sec, dt, t_share))
        team_entries.sort(key=lambda x: x[0])
        for _, team, d_l, d_s, dt, t_sh in team_entries:
            duel_rows.append(
                f'<tr><td class="nowrap"><strong>{_esc(team)}</strong></td>'
                f'<td class="nowrap">{_esc(driver_display_name(d_l))} ({_esc(d_l)})</td>'
                f'<td class="nowrap">{_esc(driver_display_name(d_s))} ({_esc(d_s)})</td>'
                f'<td class="mono nowrap">-{dt:.3f}s</td>'
                f'<td class="num nowrap">{t_sh:.1f}%</td></tr>'
            )

        bubble_drv = driver_display_name(str(qdf.iloc[min(9, len(qdf) - 1)]["driver"]))
        p11_drv = driver_display_name(str(qdf.iloc[min(10, len(qdf) - 1)]["driver"]))
        tight_team = min(team_entries, key=lambda x: x[4]) if team_entries else None
        tight_note = (
            f"The closest intra-team battle is at {tight_team[1]}, where {driver_display_name(tight_team[2])} edges "
            f"{driver_display_name(tight_team[3])} by just {tight_team[4]:.3f}s."
            if tight_team
            else ""
        )

        middle_pages_html = f"""
        <section class="page">
          <header class="sub-head">
            <div>
              <div class="kicker">PAGE 3 · ONE-LAP PACE MAP &amp; Q1 / Q2 / Q3 CUT-OFFS</div>
              <h2>Qualifying Pace Distribution, Shootout Cut-Offs &amp; Teammate Duels</h2>
            </div>
            <div class="sub-meta">{season} R{rnd:02d} · {_esc(event)}</div>
          </header>

          <div class="spec-strip">
            <div><span class="sp-lbl">Projected Pole</span><strong>{_esc(pole_fmt)}</strong></div>
            <div><span class="sp-lbl">Q3 Cut-Off (P10)</span><strong>{_esc(q3_fmt)} (+{q3_gap:.2f}s)</strong></div>
            <div><span class="sp-lbl">Q2 Cut-Off (P15)</span><strong>{_esc(q2_fmt)} (+{q2_gap:.2f}s)</strong></div>
            <div><span class="sp-lbl">Track Evolution</span><strong>{quali_summary.track_evolution_pct:+.2f}%</strong></div>
            <div><span class="sp-lbl">Track Temp</span><strong>{_esc(t_temp)}</strong></div>
          </div>

          <div class="chart-block" style="margin-top:9px;">
            {svg_qmap}
          </div>

          <div class="split-quali">
            <div>
              <div class="sec-label">INTRA-TEAM QUALIFYING HEAD-TO-HEAD (ALL {len(team_entries)} CONSTRUCTORS)</div>
              <table class="data-table compact">
                <thead>
                  <tr><th>Constructor</th><th>Lead Qualifier</th><th>Teammate</th><th class="num">Margin</th><th class="num">Team Pole %</th></tr>
                </thead>
                <tbody>{''.join(duel_rows)}</tbody>
              </table>
            </div>
            <div>
              <div class="sec-label">QUALIFYING SESSION NOTES</div>
              <p class="body-copy">
                The Q3 cut-off sits tightly around {q3_fmt} (+{q3_gap:.2f}s off pole), putting {bubble_drv} (P10) and {p11_drv} (P11) directly on the knockout bubble. {tight_note}
              </p>
              <p class="body-copy">
                Uncertainty whiskers reflect P10 to P90 calibrated lap-time bounds derived from {quali_summary.anchor_source.lower()}. Clean tow management and out-lap tyre temperature are critical where midfield margins fall below 0.10s.
              </p>
            </div>
          </div>

          <footer class="pg-foot">
            <span>{_esc(foot_title)}</span>
            <span>Page 3 / {total_pages}</span>
          </footer>
        </section>
        """

    elif fam == "main_race" and has_strat and strategy_forecast is not None:
        # PAGE 3 FOR MAIN RACE: Pit Stop Strategy, Pirelli Compounds & Tyre Allocation
        ph = strategy_forecast.physics
        svg_gantt = _svg_strategy_stint_gantt(strategy_forecast)
        strat_note = _compose_strategy_commentary(strategy_forecast)
        s_deg = strategy_forecast.compounds["SOFT"].deg_linear_sec_per_lap
        m_deg = strategy_forecast.compounds["MEDIUM"].deg_linear_sec_per_lap
        h_deg = strategy_forecast.compounds["HARD"].deg_linear_sec_per_lap

        drv_strat_rows: list[str] = []
        for _, sr in strategy_forecast.driver_strategies.head(10).iterrows():
            dc = str(sr["driver"])
            pola_c = (
                str(sr["recommended_strategy"])
                .replace("1-Stop: ", "1S: ")
                .replace("2-Stop: ", "2S: ")
                .replace(" -> ", "-")
                .replace("Wet 1-Stop: ", "Wet: ")
            )
            win_c = str(sr["pit_window"]).replace("Lap ", "L").replace(" & ", ", ")
            tyre_c = str(sr["fresh_tyres_remaining"]).replace(" / ", "·")
            alt_d = float(sr["two_stop_minus_one_stop_sec"])
            alt_txt = f"1S -{abs(alt_d):.1f}s" if alt_d >= 0 else f"2S -{abs(alt_d):.1f}s"
            drv_strat_rows.append(
                "<tr>"
                f'<td class="drv nowrap"><strong>{_esc(driver_display_name(dc))}</strong> <span class="code">{_esc(dc)}</span></td>'
                f'<td class="num">P{int(sr["grid_position"])}</td>'
                f'<td class="nowrap">{_esc(pola_c)}</td>'
                f'<td class="mono nowrap">{_esc(win_c)}</td>'
                f'<td class="mono nowrap">{_esc(tyre_c)}</td>'
                f'<td class="num">{float(sr["deg_multiplier"]):.2f}x</td>'
                f'<td class="mono nowrap">{float(sr["team_pit_delta_sec"]):+.2f}s</td>'
                f'<td class="mono nowrap">{_esc(alt_txt)}</td>'
                f'<td class="num">{float(sr["podium_prob_sim"]) * 100:.1f}%</td>'
                f'<td class="num">{float(sr["prob_strategy_sim"]) * 100:.1f}%</td>'
                "</tr>"
            )

        plan_rows: list[str] = []
        for _, pr in strategy_forecast.circuit_strategies.head(4).iterrows():
            dv = float(pr["delta_to_best_sec"])
            d_txt = "Baseline" if dv == 0.0 else f"+{dv:.1f}s"
            plan_rows.append(
                f'<tr><td class="num">{int(pr["rank"])}</td>'
                f'<td class="nowrap"><strong>{_esc(pr["strategy_name"])}</strong></td>'
                f'<td class="mono nowrap">{_esc(pr["pit_window"])}</td>'
                f'<td class="num nowrap">{_esc(d_txt)}</td>'
                f'<td class="num nowrap">-{float(pr["sc_saving_sec"]):.1f}s</td></tr>'
            )

        # PAGE 4 FOR MAIN RACE: Dedicated Detailed Lap-by-Lap Pace & Cumulative Gap Telemetry
        svg_pace_dual, stint_rows = _svg_detailed_lap_pace_and_gap(strategy_forecast)
        stint_tbl_rows = "".join(
            f'<tr><td class="drv nowrap"><strong>{_esc(r["name"])}</strong> <span class="code">{_esc(r["driver"])}</span></td>'
            f'<td class="mono nowrap">{_esc(r["stint1"])}</td>'
            f'<td class="mono nowrap">{_esc(r["stint2"])}</td>'
            f'<td class="mono nowrap">{_esc(r["stint3"])}</td>'
            f'<td class="mono nowrap">{_esc(r["fuel_gain"])}</td>'
            f'<td class="num nowrap"><strong>{_esc(r["gap_flag"])}</strong></td></tr>'
            for r in stint_rows
        )

        middle_pages_html = f"""
        <section class="page">
          <header class="sub-head">
            <div>
              <div class="kicker">PAGE 3 · PIT STOP STRATEGY &amp; TYRE ALLOCATION</div>
              <h2>Optimal Stint Plans, Pit Windows &amp; Safety Car Sensitivity</h2>
            </div>
            <div class="sub-meta">{season} R{rnd:02d} · {_esc(event)}</div>
          </header>

          <div class="spec-strip">
            <div><span class="sp-lbl">Race Distance</span><strong>{ph.race_laps} Laps ({ph.lap_length_km:.2f} km)</strong></div>
            <div><span class="sp-lbl">Pit Lane Loss</span><strong>{ph.pit_lane_loss_sec:.1f}s</strong> (SC: {ph.sc_pit_lane_loss_sec:.1f}s)</div>
            <div><span class="sp-lbl">SC / VSC Risk</span><strong>{ph.sc_vsc_race_prob * 100:.0f}%</strong></div>
            <div><span class="sp-lbl">Fuel Burn</span><strong>{ph.fuel_burn_sec_per_lap:.3f} s/lap</strong></div>
            <div><span class="sp-lbl">Deg S / M / H</span><strong>{s_deg:.3f} / {m_deg:.3f} / {h_deg:.3f}</strong></div>
          </div>

          <div class="chart-block" style="margin-top:9px;">
            {svg_gantt}
          </div>

          <div style="margin-top:11px;">
            <div class="sec-label">PER-DRIVER PIT STRATEGY, TYRE PRESERVATION &amp; FRESH SETS REMAINING (TOP 10)</div>
            <table class="data-table compact">
              <thead>
                <tr>
                  <th>Driver</th><th class="num">Grid</th><th>Optimal Plan</th><th class="num">Pit Window</th>
                  <th class="num">Fresh H·M·S</th><th class="num">Deg Idx</th><th class="num">Pit Crew</th>
                  <th class="num">1S vs 2S</th><th class="num">Pod %</th><th class="num">Sim Win %</th>
                </tr>
              </thead>
              <tbody>{''.join(drv_strat_rows)}</tbody>
            </table>
          </div>

          <div class="p2-bottom" style="margin-top:12px;">
            <div>
              <div class="sec-label">TOP 4 LEGAL STRATEGIES &amp; SAFETY CAR BENEFIT</div>
              <table class="data-table compact">
                <thead>
                  <tr><th class="num">#</th><th>Compound Sequence</th><th class="num">Pit Window</th><th class="num">Delta</th><th class="num">SC Saving</th></tr>
                </thead>
                <tbody>{''.join(plan_rows)}</tbody>
              </table>
            </div>
            <div>
              <div class="sec-label">PIT-WALL TACTICAL BRIEF</div>
              <p class="body-copy">{_esc(strat_note)}</p>
              <div class="micro-note">Deg Idx &lt; 1.00x indicates superior tyre preservation vs grid median; negative Pit Crew delta indicates faster historical stop execution.</div>
            </div>
          </div>

          <footer class="pg-foot">
            <span>{_esc(foot_title)}</span>
            <span>Page 3 / {total_pages}</span>
          </footer>
        </section>

        <section class="page">
          <header class="sub-head">
            <div>
              <div class="kicker">PAGE 4 · LAP-BY-LAP TELEMETRY &amp; GAP EVOLUTION</div>
              <h2>Detailed Race Pace Curves &amp; Cumulative Gap to Leader</h2>
            </div>
            <div class="sub-meta">{ph.race_laps} Laps · Track {ph.track_temp_c:.1f} C</div>
          </header>

          <div class="chart-block">
            {svg_pace_dual}
          </div>

          <div style="margin-top:12px;padding-top:9px;border-top:1px solid {RULE};">
            <div class="sec-label">STINT-BY-STINT AVERAGE CLEAN PACE &amp; FUEL BURN BREAKDOWN (TOP 5)</div>
            <table class="data-table compact">
              <thead>
                <tr>
                  <th>Driver</th><th class="num">Stint 1 Avg (Comp/Laps)</th><th class="num">Stint 2 Avg (Comp/Laps)</th>
                  <th class="num">Stint 3 Avg</th><th class="num">Fuel Burn Effect</th><th class="num">Flag Gap</th>
                </tr>
              </thead>
              <tbody>{stint_tbl_rows}</tbody>
            </table>
            <div class="micro-note">
              Panel A strips out pit-lane transit and Lap 1 launch time to expose pure fuel-burn improvement and tyre degradation slopes. Panel B restores Lap 1 grid offset and pit-stop losses to trace on-track undercut and overcut dynamics.
            </div>
          </div>

          <footer class="pg-foot">
            <span>{_esc(foot_title)}</span>
            <span>Page 4 / {total_pages}</span>
          </footer>
        </section>
        """

    elif fam == "sprint_race" and has_strat and strategy_forecast is not None:
        # PAGE 3 FOR SPRINT RACE: Single-Stint 100 km Pace & Compound Crossover
        ph = strategy_forecast.physics
        s_laps = max(14, min(24, int(math.ceil(100.0 / max(ph.lap_length_km, 3.0)))))
        svg_sprint = _svg_sprint_single_stint_crossover(strategy_forecast)
        c_s, c_m = strategy_forecast.compounds["SOFT"], strategy_forecast.compounds["MEDIUM"]

        sp_rows: list[str] = []
        for idx, row in preds.head(10).iterrows():
            dc = str(row["driver"])
            sr = strat_lookup.get(dc)
            pace_d = f"+{float(sr['base_pace_delta_sec']):.2f}s/L" if sr is not None else "-"
            deg_i = f"{float(sr['deg_multiplier']):.2f}x" if sr is not None else "-"
            sp_rows.append(
                f'<tr><td class="num">{idx + 1}</td>'
                f'<td class="drv nowrap"><strong>{_esc(driver_display_name(dc))}</strong> <span class="code">{_esc(dc)}</span></td>'
                f'<td class="num">{_esc(_grid_badge(row))}</td>'
                f'<td class="mono">{pace_d}</td>'
                f'<td class="num">{deg_i}</td>'
                f'<td class="num ens">{float(row["ensemble_prob"]) * 100:.1f}%</td></tr>'
            )

        middle_pages_html = f"""
        <section class="page">
          <header class="sub-head">
            <div>
              <div class="kicker">PAGE 3 · 100 KM SPRINT SINGLE-STINT PACE</div>
              <h2>Soft vs Medium Crossover &amp; Sprint Grid Risk Profile</h2>
            </div>
            <div class="sub-meta">{season} R{rnd:02d} · {s_laps} Laps</div>
          </header>

          <div class="spec-strip">
            <div><span class="sp-lbl">Sprint Distance</span><strong>{s_laps} Laps (~100 km)</strong></div>
            <div><span class="sp-lbl">Mandatory Pit Stops</span><strong>None (Single Stint)</strong></div>
            <div><span class="sp-lbl">Overtaking Rating</span><strong>{ph.overtaking_difficulty_score:.0f} / 5</strong></div>
            <div><span class="sp-lbl">Soft Deg Slope</span><strong>{c_s.deg_linear_sec_per_lap:.3f} s/lap</strong></div>
            <div><span class="sp-lbl">Medium Deg Slope</span><strong>{c_m.deg_linear_sec_per_lap:.3f} s/lap</strong></div>
          </div>

          <div class="chart-block" style="margin-top:10px;">
            {svg_sprint}
          </div>

          <div class="split-quali" style="margin-top:12px;">
            <div>
              <div class="sec-label">TOP 10 SPRINT CONTENDERS: GRID &amp; PACE PROFILE</div>
              <table class="data-table compact">
                <thead>
                  <tr><th class="num">#</th><th>Driver</th><th class="num">S-Grid</th><th class="num">Base Pace</th><th class="num">Deg Idx</th><th class="num">Win %</th></tr>
                </thead>
                <tbody>{''.join(sp_rows)}</tbody>
              </table>
            </div>
            <div>
              <div class="sec-label">SPRINT TACTICAL READ</div>
              <p class="body-copy">
                With no pit window to engineer an undercut, tyre choice before the formation lap is the primary strategic lever. Soft rubber gives a {abs(c_s.pace_offset_sec):.2f}s/lap launch and early-stint grip boost, while Medium protects rear thermal life over the closing 6 laps.
              </p>
              <p class="body-copy">
                At overtaking difficulty {ph.overtaking_difficulty_score:.0f}/5, front-row starters hold substantial clean-air leverage unless an early incident triggers a Safety Car restart.
              </p>
            </div>
          </div>

          <footer class="pg-foot">
            <span>{_esc(foot_title)}</span>
            <span>Page 3 / {total_pages}</span>
          </footer>
        </section>
        """

    # -----------------------------------------------------------------------
    # FINAL PAGE: Key Performance Drivers (SHAP) & English Technical Glossary
    # -----------------------------------------------------------------------
    seen_f: set[str] = set()
    gloss_items: list[tuple[str, str]] = []
    for raw_f in shap_raw_used:
        if raw_f in seen_f:
            continue
        seen_f.add(raw_f)
        gloss_items.append((format_feature_label(raw_f), get_feature_definition(raw_f)))
        if len(gloss_items) >= 8:
            break

    gloss_html = "".join(
        f'<div class="g-item"><div class="g-term">{_esc(term)}</div><div class="g-desc">{_esc(desc)}</div></div>'
        for term, desc in gloss_items
    )
    abbr_list = collect_abbreviations(shap_raw_used)
    abbr_html = " · ".join(f"<strong>{_esc(k)}</strong>: {_esc(v)}" for k, v in abbr_list[:6])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{season} R{rnd:02d} {_esc(event)} ({_esc(cp)}: {_esc(target_lbl)})</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: {PAPER};
    color: {INK};
    font-family: 'Segoe UI', Calibri, Arial, sans-serif;
    font-size: 9.1pt;
    line-height: 1.42;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .page {{
    width: 210mm;
    height: 297mm;
    padding: 12mm 14mm 11mm 14mm;
    background: {PAPER};
    position: relative;
    display: flex;
    flex-direction: column;
    page-break-after: always;
    overflow: hidden;
  }}
  .page:last-child {{
    page-break-after: auto;
  }}

  .masthead {{
    background: {INK};
    color: #FFFFFF;
    border-top: 3.5pt solid {ACCENT};
    padding: 14px 18px 13px 18px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    margin-bottom: 14px;
  }}
  .mh-kicker {{
    font-size: 7.6pt;
    letter-spacing: 0.9px;
    color: #B7C0CE;
    text-transform: uppercase;
    margin-bottom: 3px;
  }}
  .masthead h1 {{
    margin: 0;
    font-family: 'Bahnschrift SemiCondensed', 'Bahnschrift', 'Segoe UI Semibold', sans-serif;
    font-size: 21pt;
    font-weight: 700;
    letter-spacing: 0.2px;
    line-height: 1.08;
    color: #FFFFFF;
  }}
  .mh-right {{
    text-align: right;
  }}
  .mh-target {{
    font-family: 'Bahnschrift SemiCondensed', 'Bahnschrift', 'Segoe UI', sans-serif;
    font-size: 11.5pt;
    font-weight: 600;
    color: #F3F4F6;
  }}
  .mh-meta {{
    font-size: 8.0pt;
    color: #A5B0C2;
    margin-top: 3px;
  }}

  .sub-head {{
    border-top: 2.5pt solid {ACCENT};
    border-bottom: 1px solid {RULE};
    padding: 7px 0 8px 0;
    margin-bottom: 11px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  .kicker {{
    font-size: 7.3pt;
    font-weight: 700;
    color: {ACCENT};
    letter-spacing: 0.8px;
    margin-bottom: 2px;
  }}
  .sub-head h2 {{
    margin: 0;
    font-family: 'Bahnschrift SemiCondensed', 'Bahnschrift', 'Segoe UI Semibold', sans-serif;
    font-size: 14.3pt;
    font-weight: 700;
    color: {INK};
    line-height: 1.15;
  }}
  .sub-meta {{
    font-size: 8.3pt;
    color: {SLATE};
    font-weight: 600;
  }}

  .lead-grid {{
    display: grid;
    grid-template-columns: 38% 62%;
    gap: 18px;
    padding-bottom: 12px;
    border-bottom: 1px solid {RULE};
    margin-bottom: 12px;
  }}
  .spotlight {{
    border-right: 1px solid {RULE};
    padding-right: 15px;
  }}
  .spot-label {{
    font-size: 7.4pt;
    font-weight: 700;
    letter-spacing: 0.7px;
    color: {ACCENT};
    text-transform: uppercase;
  }}
  .spot-driver {{
    font-family: 'Bahnschrift SemiCondensed', 'Bahnschrift', 'Segoe UI', sans-serif;
    font-size: 16pt;
    font-weight: 700;
    color: {INK};
    margin-top: 2px;
    line-height: 1.1;
  }}
  .spot-team {{
    font-size: 8.5pt;
    color: {SLATE};
    margin-top: 1px;
  }}
  .spot-big {{
    font-family: 'Bahnschrift', 'Segoe UI', sans-serif;
    font-size: 31pt;
    font-weight: 700;
    color: {ACCENT};
    line-height: 1.02;
    margin: 6px 0 8px 0;
    font-variant-numeric: tabular-nums;
  }}
  .ledger {{
    border-top: 1px solid {RULE};
    padding-top: 5px;
  }}
  .ledger-row {{
    display: flex;
    justify-content: space-between;
    font-size: 8.0pt;
    padding: 2.3px 0;
    border-bottom: 1px dotted #E5E1D8;
  }}
  .ledger-row:last-child {{
    border-bottom: none;
  }}
  .ledger-row span {{
    color: {SLATE};
  }}
  .ledger-row strong {{
    color: {INK};
    font-variant-numeric: tabular-nums;
  }}

  .sec-label {{
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 0.7px;
    color: {SLATE};
    text-transform: uppercase;
    margin-bottom: 5px;
  }}
  .body-copy {{
    margin: 0 0 8px 0;
    font-size: 8.95pt;
    color: #232833;
    text-align: left;
  }}
  .body-copy:last-child {{
    margin-bottom: 0;
  }}
  .chart-block {{
    background: transparent;
  }}

  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    font-variant-numeric: tabular-nums;
    background: {SURFACE};
  }}
  .data-table thead th {{
    background: {INK};
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 5.0px 5.0px;
    font-size: 7.3pt;
    letter-spacing: 0.2px;
  }}
  .data-table tbody td {{
    padding: 4.1px 5.0px;
    border-bottom: 1px solid #EAE6DE;
    color: {INK};
  }}
  .data-table tbody tr:nth-child(even) {{
    background: #FAF9F6;
  }}
  .data-table tbody tr.row-top {{
    background: #FDF2F4;
  }}
  .data-table td.num, .data-table th.num {{
    text-align: right;
  }}
  .data-table td.mono {{
    font-family: Consolas, 'Segoe UI', monospace;
    font-size: 7.4pt;
    text-align: right;
    color: {SLATE};
  }}
  .data-table td.ens {{
    font-weight: 700;
    color: {INK};
  }}
  .data-table tr.row-top td.ens {{
    color: {ACCENT};
  }}
  .data-table .code {{
    color: {MUTED};
    font-size: 7.0pt;
    font-weight: 600;
  }}
  .data-table.compact td, .data-table.compact th {{
    padding: 3.6px 4.5px;
    font-size: 7.3pt;
  }}
  .nowrap {{
    white-space: nowrap;
  }}

  .p2-bottom {{
    display: grid;
    grid-template-columns: 56% 44%;
    gap: 16px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid {RULE};
  }}
  .split-quali {{
    display: grid;
    grid-template-columns: 60% 40%;
    gap: 16px;
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid {RULE};
  }}
  .w-row {{
    display: grid;
    grid-template-columns: 118px 1fr 38px;
    align-items: center;
    gap: 7px;
    margin-bottom: 5px;
    font-size: 7.9pt;
  }}
  .w-name {{
    color: {SLATE};
  }}
  .w-bar-bg {{
    height: 6px;
    background: #E6E2D9;
    border-radius: 1px;
    overflow: hidden;
  }}
  .w-bar-fill {{
    height: 100%;
    background: {NAVY};
  }}
  .w-val {{
    text-align: right;
    font-weight: 700;
    color: {INK};
    font-variant-numeric: tabular-nums;
  }}

  .spec-strip {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 7px 11px;
    background: {SURFACE};
    border: 1px solid {RULE};
    border-left: 3pt solid {NAVY};
    font-size: 7.9pt;
  }}
  .sp-lbl {{
    display: block;
    font-size: 6.8pt;
    text-transform: uppercase;
    color: {MUTED};
    letter-spacing: 0.4px;
  }}
  .micro-note {{
    font-size: 7.3pt;
    color: {MUTED};
    margin-top: 6px;
    line-height: 1.38;
  }}

  .glossary-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px 18px;
    margin-top: 6px;
    padding-top: 8px;
    border-top: 1px solid {RULE};
  }}
  .g-item {{
    padding-bottom: 5px;
    border-bottom: 1px dotted #E2DED5;
  }}
  .g-term {{
    font-size: 8.0pt;
    font-weight: 700;
    color: {INK};
  }}
  .g-desc {{
    font-size: 7.5pt;
    color: {SLATE};
    margin-top: 1px;
  }}
  .abbr-line {{
    margin-top: 8px;
    font-size: 7.3pt;
    color: {SLATE};
    line-height: 1.42;
  }}

  .pg-foot {{
    margin-top: auto;
    padding-top: 7px;
    border-top: 1px solid {RULE};
    display: flex;
    justify-content: space-between;
    font-size: 7.3pt;
    color: {MUTED};
  }}
</style>
</head>
<body>

  <!-- PAGE 1: SESSION EXECUTIVE BRIEFING & TOP-10 FORECAST -->
  <section class="page">
    <div class="masthead">
      <div>
        <div class="mh-kicker">{_esc(kicker_top)}</div>
        <h1>{_esc(event)}</h1>
      </div>
      <div class="mh-right">
        <div class="mh-target">{_esc(target_lbl)} ({_esc(cp)})</div>
        <div class="mh-meta">{_esc(circuit_meta)}</div>
      </div>
    </div>

    <div class="lead-grid">
      <div class="spotlight">
        <div class="spot-label">Leading Contender</div>
        <div class="spot-driver">{_esc(driver_display_name(r1['driver']))} ({_esc(r1['driver'])})</div>
        <div class="spot-team">{_esc(r1['team_name'])}{f' · Start {g1}' if (g1 != '-' and fam != 'qualifying') else ''}</div>
        <div class="spot-big">{p1_pct:.1f}%</div>
        <div class="ledger">
          {ledger_html}
        </div>
      </div>
      <div>
        <div class="sec-label">Session Analysis Brief</div>
        <p class="body-copy">{_esc(lead_p1)}</p>
        <p class="body-copy">{_esc(lead_p2)}</p>
      </div>
    </div>

    <div class="sec-label" style="margin-bottom:4px;">Top 10 Contenders &amp; Cross-Model Probability Distribution</div>
    <div class="chart-block">
      {svg_top10}
    </div>

    <footer class="pg-foot">
      <span>{_esc(foot_title)}</span>
      <span>Page 1 / {total_pages}</span>
    </footer>
  </section>

  <!-- PAGE 2: SESSION-SPECIFIC FULL 22-CAR CLASSIFICATION -->
  <section class="page">
    <header class="sub-head">
      <div>
        <div class="kicker">PAGE 2 · COMPLETE FIELD CLASSIFICATION ({n_cars} CARS)</div>
        <h2>{_esc(p2_title)}</h2>
      </div>
      <div class="sub-meta">Grid total: 100.00%</div>
    </header>

    <table class="data-table">
      <thead>{p2_thead}</thead>
      <tbody>{''.join(p2_rows)}</tbody>
    </table>

    <div class="p2-bottom">
      <div>
        <div class="sec-label">Model Consensus &amp; Divergence</div>
        <p class="body-copy">{_esc(div_note)}</p>
        {f'<div class="micro-note">{_esc(p2_footnote)}</div>' if p2_footnote else ''}
      </div>
      <div>
        <div class="sec-label">Active Causal Ensemble Weights (T = {ens_temp:.3f})</div>
        {weights_html}
      </div>
    </div>

    <footer class="pg-foot">
      <span>{_esc(foot_title)}</span>
      <span>Page 2 / {total_pages}</span>
    </footer>
  </section>

  {middle_pages_html}

  <!-- FINAL PAGE: KEY PERFORMANCE DRIVERS (SHAP) & TECHNICAL GLOSSARY -->
  <section class="page">
    <header class="sub-head">
      <div>
        <div class="kicker">PAGE {total_pages} · KEY PERFORMANCE DRIVERS &amp; PARAMETER GLOSSARY</div>
        <h2>What Separates Favorite #1 from Challenger #2</h2>
      </div>
      <div class="sub-meta">Exact TreeSHAP Attribution</div>
    </header>

    <p class="body-copy" style="margin-bottom:10px;">{_esc(shap_note)}</p>

    <div class="chart-block">
      {svg_shap}
    </div>

    <div class="sec-label" style="margin-top:10px;">Technical Parameter Glossary</div>
    <div class="glossary-grid">
      {gloss_html}
    </div>

    <div class="abbr-line">{abbr_html}</div>

    <footer class="pg-foot">
      <span>Data: Fast-F1 / OpenF1 2022-2026 · Strictly Causal Expanding-Window Validation</span>
      <span>Page {total_pages} / {total_pages}</span>
    </footer>
  </section>

</body>
</html>
"""


def render_editorial_pdf_dossier(
    *,
    predictions: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, Any],
    output_pdf_path: Path,
    strategy_forecast: RaceStrategyForecast | None = None,
    quali_summary: QualiTimePredictionSummary | None = None,
) -> Path:
    """Render the session-specific English HTML5+SVG editorial dossier to A4 vector PDF."""
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_str = _build_html_document(
        predictions=predictions,
        shap_by_driver=shap_by_driver,
        metadata=metadata,
        strategy_forecast=strategy_forecast,
        quali_summary=quali_summary,
    )
    browser = _detect_browser_executable()
    if browser is None:
        raise RuntimeError("No local Chrome/Edge executable found for HTML-to-PDF rendering.")

    with tempfile.TemporaryDirectory(prefix="f1_pdf_", ignore_cleanup_errors=True) as tmpdir:
        tmp_path = Path(tmpdir)
        html_path = tmp_path / "briefing.html"
        profile_dir = tmp_path / "profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_str, encoding="utf-8")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-crash-reporter",
            "--no-first-run",
            f"--user-data-dir={profile_dir.resolve()}",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={output_pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=25,
        )
        if res.returncode != 0 or not output_pdf_path.exists() or output_pdf_path.stat().st_size == 0:
            raise RuntimeError(f"Headless PDF render failed (rc={res.returncode}).")
    return output_pdf_path
