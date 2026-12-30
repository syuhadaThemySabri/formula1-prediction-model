"""Print-grade editorial A4 PDF dossier generator (HTML5 + Inline Vector SVG -> Headless Edge/Chrome).

Produces a clean, publication-grade 4-page motorsport race engineering and strategy
briefing (`report.pdf`) with:
- Page 1: Executive race briefing (asymmetric editorial lead + Top-10 consensus SVG chart).
- Page 2: Complete 20-22 car grid classification, predicted Qualifying lap times, and model weights.
- Page 3: Pit stop strategy stint timeline (Pirelli compound rings & pit windows), lap-by-lap
  race pace projection, and per-driver tyre allocation table.
- Page 4: Key performance drivers (Favorit #1 vs Penantang #2) with formal parameter names and
  a 2-column technical glossary in plain Indonesian.

Falls back cleanly to Matplotlib ``PdfPages`` if neither Edge nor Chrome is available.
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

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

# Authentic functional Pirelli compound palette (functional motorsport data encoding)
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
    "Monaco Grand Prix": "Monako",
    "Barcelona Grand Prix": "Barcelona",
    "Austrian Grand Prix": "Spielberg",
    "British Grand Prix": "Silverstone",
    "Belgian Grand Prix": "Spa",
    "Hungarian Grand Prix": "Hungaroring",
    "Dutch Grand Prix": "Zandvoort",
    "Italian Grand Prix": "Monza",
    "Spanish Grand Prix": "Madrid",
    "Azerbaijan Grand Prix": "Baku",
    "Bahrain Grand Prix": "Sakhir",
    "Singapore Grand Prix": "Singapura",
    "United States Grand Prix": "Austin",
    "Mexico City Grand Prix": "Meksiko",
    "São Paulo Grand Prix": "Interlagos",
    "Las Vegas Grand Prix": "Las Vegas",
    "Qatar Grand Prix": "Lusail",
    "Abu Dhabi Grand Prix": "Yas Marina",
}


def driver_display_name(code: str) -> str:
    """Return human-readable driver surname for prose (e.g. ``ANT -> Antonelli``)."""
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


def _detect_browser_executable() -> str | None:
    """Locate Google Chrome (preferred for reliable headless PDF) or Microsoft Edge."""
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


def _compose_editorial_lead(
    predictions: pd.DataFrame,
    metadata: Mapping[str, Any],
    strategy_forecast: RaceStrategyForecast | None = None,
    quali_summary: QualiTimePredictionSummary | None = None,
) -> tuple[str, str]:
    """Write two concise, race-focused Indonesian editorial paragraphs (zero AI template filler)."""
    preds = predictions.reset_index(drop=True)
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

    # Paragraph 1: Competitive race picture tailored to checkpoint & competitiveness
    if cp == "CP-0":
        if season >= 2027:
            p1_text = (
                f"Menjelang seri {venue} {season}, {n1} ({t1}) masuk sebagai acuan awal untuk {target.lower()} "
                f"dengan peluang {p1:.1f}%. Penyesuaian unit tenaga 2027 memperlebar ruang ketidakpastian sebelum sesi "
                f"latihan bebas pertama dimulai, sehingga {n2} ({t2}, {p2:.1f}%) dan {n3} ({t3}, {p3:.1f}%) tetap "
                f"berada dalam jarak serang yang realistis."
            )
        else:
            p1_text = (
                f"Sebelum mobil turun ke lintasan di {venue}, proyeksi awal {target.lower()} mengarah ke {n1} ({t1}) "
                f"di angka {p1:.1f}%. Dua rival terdekatnya, {n2} ({t2}, {p2:.1f}%) dan {n3} ({t3}, {p3:.1f}%), "
                f"membentuk kelompok tiga besar yang menyumbang {top3_sum:.1f}% total peluang akhir pekan ini."
            )
    elif "Pole" in target:
        pole_est = ""
        if quali_summary is not None and not quali_summary.predictions.empty:
            pole_fmt = quali_summary.predictions.iloc[0]["pred_quali_formatted"]
            pole_est = f" Catatan waktu pole diproyeksikan berada di kisaran {pole_fmt}."
        if gap12 >= 15.0:
            p1_text = (
                f"{n1} ({t1}) memegang kendali dalam perburuan {target.lower()} di {venue} dengan peluang {p1:.1f}%, "
                f"unggul {gap12:.1f} poin dari {n2} ({t2}, {p2:.1f}%).{pole_est} Kecepatan satu lap pada sesi latihan "
                f"membuat {t1} berada di posisi paling siap menuju babak penentuan grid."
            )
        else:
            p1_text = (
                f"Persaingan {target.lower()} di {venue} terbuka ketat antara {n1} ({t1}, {p1:.1f}%) dan {n2} ({t2}, {p2:.1f}%), "
                f"dengan {n3} ({t3}, {p3:.1f}%) mengintai di belakangnya.{pole_est} Selisih tipis ini membuat eksekusi lap "
                f"terakhir dan evolusi cengkeraman aspal menjadi penentu utama baris terdepan."
            )
    else:
        same_team = t1 == t2
        rival_phrase = (
            f"rekan setimnya {n2} ({p2:.1f}%)" if same_team else f"{n2} dari {t2} ({p2:.1f}%)"
        )
        grid_phrase = f" dari start {g1}" if g1 != "-" else ""
        g2_phrase = f" yang mengawali lomba dari {g2}" if g2 != "-" else ""
        if gap12 >= 18.0:
            p1_text = (
                f"{n1} ({t1}) memulai balapan di {venue}{grid_phrase} sebagai unggulan utama dengan peluang {p1:.1f}%. "
                f"Ancaman terdekat datang dari {rival_phrase}{g2_phrase}, sedangkan {n3} ({t3}, {p3:.1f}%) menjadi "
                f"penantang utama berikutnya apabila ritme balapan atau insiden di lintasan mengubah jalannya lomba."
            )
        else:
            p1_text = (
                f"Balapan di {venue} berpotensi berlangsung sengit. {n1} ({t1}){grid_phrase} unggul tipis di {p1:.1f}%, "
                f"ditempel {rival_phrase}{g2_phrase} serta {n3} ({t3}, {p3:.1f}%). Tiga besar ini menguasai {top3_sum:.1f}% "
                f"peluang kemenangan, namun margin yang rapat menyisakan ruang bagi eksekusi start dan strategi ban."
            )

    # Paragraph 2: Concrete race-wall & strategic context
    if strategy_forecast is not None and not strategy_forecast.circuit_strategies.empty:
        top_st = strategy_forecast.circuit_strategies.iloc[0]
        ph = strategy_forecast.physics
        st_name = str(top_st["strategy_name"])
        pit_win = str(top_st["pit_window"])
        sc_pct = ph.sc_vsc_race_prob * 100.0
        # Compare 1-stop vs 2-stop gap if both exist
        one_s = strategy_forecast.circuit_strategies[strategy_forecast.circuit_strategies["num_stops"] == 1]
        two_s = strategy_forecast.circuit_strategies[strategy_forecast.circuit_strategies["num_stops"] == 2]
        if not one_s.empty and not two_s.empty:
            t1s = float(one_s.iloc[0]["expected_race_time_sec"])
            t2s = float(two_s.iloc[0]["expected_race_time_sec"])
            if t1s <= t2s:
                strat_cmp = f"Opsi 1-stop lebih hemat {t2s - t1s:.1f} detik dibanding 2-stop tercepat pada kondisi kering normal."
            else:
                strat_cmp = f"Tingginya degradasi membuat 2-stop lebih cepat {t1s - t2s:.1f} detik daripada memaksakan 1-stop."
        else:
            strat_cmp = f"Total jarak {ph.race_laps} lap menuntut pengelolaan suhu ban sejak stint pertama."

        p2_text = (
            f"Dari sisi taktik pit wall ({ph.race_laps} lap, pit loss sekitar {ph.pit_lane_loss_sec:.1f} detik), "
            f"acuan tercepat adalah {st_name} dengan jendela pit {pit_win}. {strat_cmp} Dengan peluang Safety Car "
            f"atau VSC historis {sc_pct:.0f}%, waktu masuk pit akan sangat sensitif terhadap potensi undercut."
        )
    else:
        spread_cols = [c for c in ("prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker") if c in preds.columns]
        vals = [float(r1[c]) * 100.0 for c in spread_cols]
        lo, hi = min(vals), max(vals)
        p2_text = (
            f"Keempat model independen menempatkan kisaran peluang {n1} antara {lo:.1f}% hingga {hi:.1f}% "
            f"(selisih {hi - lo:.1f} poin). Skenario yang dijalankan pada lembar ini adalah "
            f"{metadata.get('scenario', 'Baseline (Actual/Forecast)')} dengan total {len(preds)} mobil pada grid."
        )

    return p1_text, p2_text


def _compose_divergence_note(predictions: pd.DataFrame) -> str:
    """Explain real inter-model agreement/disagreement in plain motorsport language."""
    preds = predictions.head(6).reset_index(drop=True)
    model_cols = [c for c in ("prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker") if c in preds.columns]
    if not model_cols:
        return "Seluruh probabilitas telah dinormalisasi agar jumlah satu grid tepat 100.00%."

    spans: list[tuple[float, str, str, float, float]] = []
    for _, row in preds.iterrows():
        vals = [float(row[c]) * 100.0 for c in model_cols]
        spans.append((max(vals) - min(vals), driver_display_name(row["driver"]), str(row["team_name"]), min(vals), max(vals)))

    hi_span, hi_drv, hi_team, hi_min, hi_max = max(spans, key=lambda x: x[0])
    lo_span, lo_drv, lo_team, lo_min, lo_max = min(spans, key=lambda x: x[0])

    if hi_span >= 25.0:
        tone = (
            f"Perbedaan pembacaan terbesar terjadi pada {hi_drv} ({hi_team}), dengan rentang estimasi "
            f"{hi_min:.1f}% sampai {hi_max:.1f}%. Lebarnya rentang ini menandakan bobot faktor posisi start "
            f"dan sinyal latihan bebas saling tarik-menarik dibanding tren balapan historis."
        )
    else:
        tone = (
            f"Pandangan empat famili model relatif selaras. Variasi terbesar ada pada {hi_drv} ({hi_team}) "
            f"di kisaran {hi_min:.1f}% hingga {hi_max:.1f}%."
        )
    return (
        f"{tone} Kesepakatan paling rapat tercatat pada {lo_drv} ({lo_team}) dengan sebaran hanya "
        f"{lo_min:.1f}% sampai {lo_max:.1f}%."
    )


def _compose_strategy_commentary(strategy_forecast: RaceStrategyForecast) -> str:
    """Write crisp race-wall strategy briefing for Page 3."""
    ph = strategy_forecast.physics
    cs = strategy_forecast.circuit_strategies
    ds = strategy_forecast.driver_strategies
    top_plan = cs.iloc[0]
    m_deg = strategy_forecast.compounds["MEDIUM"].deg_linear_sec_per_lap
    h_deg = strategy_forecast.compounds["HARD"].deg_linear_sec_per_lap

    # Highlight fastest pit crew among top-8 contenders
    top8 = ds.head(8)
    best_pit_row = top8.sort_values("team_pit_delta_sec", ascending=True).iloc[0]
    best_deg_row = top8.sort_values("deg_multiplier", ascending=True).iloc[0]
    pit_delta = float(best_pit_row["team_pit_delta_sec"])
    pit_team = str(best_pit_row["team_name"])
    deg_drv = driver_display_name(best_deg_row["driver"])

    pit_note = (
        f" Dari data pit stop historis, kru {pit_team} mencatat eksekusi paling efisien ({pit_delta:+.2f} detik vs median grid), "
        f"memberi margin penting bila terjadi adu undercut."
        if pit_delta <= -0.08
        else " Kecepatan kru pit di papan atas berimbang, sehingga waktu masuk pit lebih ditentukan oleh celah lalu lintas di lintasan."
    )
    return (
        f"Pada suhu aspal {ph.track_temp_c:.1f} C, ban Medium terdegradasi sekitar {m_deg:.3f} detik/lap dan "
        f"Hard sekitar {h_deg:.3f} detik/lap. Pola {top_plan['strategy_name']} ({top_plan['pit_window']}) "
        f"menjadi acuan tercepat, dengan {deg_drv} memiliki profil keawetan ban paling kuat di kelompok depan.{pit_note}"
    )


def _compose_shap_commentary(
    predictions: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
) -> str:
    """Explain the concrete racing factors separating #1 and #2 in natural Indonesian."""
    preds = predictions.reset_index(drop=True)
    r1, r2 = preds.iloc[0], preds.iloc[1]
    d1, d2 = str(r1["driver"]), str(r2["driver"])
    n1, n2 = driver_display_name(d1), driver_display_name(d2)

    s1 = shap_by_driver.get(d1, pd.Series(dtype=float))
    s2 = shap_by_driver.get(d2, pd.Series(dtype=float))
    pos1 = s1[s1 > 0].sort_values(ascending=False).head(2)
    neg1 = s1[s1 < 0].sort_values(ascending=True).head(1)
    pos2 = s2[s2 > 0].sort_values(ascending=False).head(2)

    p1_str = " dan ".join(f"{format_feature_label(k)} ({v:+.2f})" for k, v in pos1.items()) if not pos1.empty else "kecepatan dasar konsisten"
    p2_str = " serta ".join(f"{format_feature_label(k)} ({v:+.2f})" for k, v in pos2.items()) if not pos2.empty else "konsistensi ritme akhir pekan"
    drag_str = ""
    if not neg1.empty:
        k_neg, v_neg = next(iter(neg1.items()))
        drag_str = f" Titik rentan utama {n1} ada pada {format_feature_label(k_neg)} ({v_neg:+.2f})."

    return (
        f"Keunggulan {n1} paling banyak dibangun oleh {p1_str}.{drag_str} "
        f"Di sisi lawan, {n2} tetap menekan lewat {p2_str}, sehingga perubahan kecil pada start atau "
        f"degradasi stint awal dapat segera memangkas jarak peluang keduanya."
    )


# ---------------------------------------------------------------------------
# Pure Inline Vector SVG Chart Builders (Zero Matplotlib Font/Box Artifacts)
# ---------------------------------------------------------------------------

def _svg_top10_probabilities(
    predictions: pd.DataFrame,
    strategy_forecast: RaceStrategyForecast | None = None,
    top_n: int = 10,
) -> str:
    """Build a razor-sharp inline vector SVG bar + multi-model consensus chart."""
    top = predictions.head(top_n).copy().reset_index(drop=True)
    sim_map: dict[str, float] = {}
    if strategy_forecast is not None and not strategy_forecast.driver_strategies.empty:
        sim_map = {
            str(r["driver"]): float(r["prob_strategy_sim"]) * 100.0
            for _, r in strategy_forecast.driver_strategies.iterrows()
        }

    w, h = 680, 385
    ml, mr, mt, mb = 166, 56, 16, 46
    pw = w - ml - mr
    ph = h - mt - mb

    model_specs = [
        ("prob_heuristic", "Heuristic", "#475569", "square"),
        ("prob_plackett_luce", "Plackett-Luce", "#2563EB", "triangle"),
        ("prob_listwise_lgbm", "Listwise-LGBM", "#D97706", "circle"),
        ("prob_set_ranker", "Set-Ranker", "#7C3AED", "diamond"),
    ]
    avail_specs = [s for s in model_specs if s[0] in top.columns]

    # Determine clean x-axis ceiling across bars + markers
    max_val = float(top["ensemble_prob"].max() * 100.0)
    for col, _, _, _ in avail_specs:
        max_val = max(max_val, float(top[col].max() * 100.0))
    if sim_map:
        for drv in top["driver"]:
            max_val = max(max_val, sim_map.get(str(drv), 0.0))
    x_max = max(20.0, float(np.ceil((max_val * 1.18) / 10.0) * 10.0))
    x_max = min(100.0, x_max)

    def sx(val_pct: float) -> float:
        return ml + (val_pct / x_max) * pw

    n_rows = len(top)
    row_h = ph / max(n_rows, 1)
    bar_h = min(18.0, row_h * 0.62)

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">'
    ]
    # Subtle plot background
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FFFFFF" rx="2"/>')

    # Vertical hairline gridlines
    step = 20.0 if x_max >= 70 else (10.0 if x_max >= 30 else 5.0)
    tick = 0.0
    while tick <= x_max + 1e-6:
        tx = sx(tick)
        col_g = "#CBD2DC" if tick == 0 else "#ECE9E2"
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" stroke="{col_g}" stroke-width="0.9"/>')
        parts.append(
            f'<text x="{tx:.1f}" y="{mt + ph + 14}" text-anchor="middle" font-size="9.2" fill="{MUTED}">{int(tick)}%</text>'
        )
        tick += step

    # Rows: bars, markers, labels
    for i, row in top.iterrows():
        cy = mt + (i + 0.5) * row_h
        ens_pct = float(row["ensemble_prob"]) * 100.0
        drv = str(row["driver"])
        dname = driver_display_name(drv)
        team = str(row["team_name"])
        g_tag = _grid_badge(row)
        left_lbl = f"{i + 1}. {dname} ({drv})"
        sub_lbl = f"{team}" + (f" · {g_tag}" if g_tag != "-" else "")

        # Left label
        parts.append(
            f'<text x="{ml - 8}" y="{cy - 1.2:.1f}" text-anchor="end" font-size="9.6" '
            f'font-weight="{"700" if i == 0 else "600"}" fill="{INK}">{_esc(left_lbl)}</text>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{cy + 8.6:.1f}" text-anchor="end" font-size="7.7" fill="{MUTED}">{_esc(sub_lbl)}</text>'
        )

        # Ensemble bar
        bar_col = ACCENT if i == 0 else (NAVY if i < 3 else "#96A0B0")
        bw = max(1.0, sx(ens_pct) - ml)
        parts.append(
            f'<rect x="{ml}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
            f'fill="{bar_col}" rx="1.5"/>'
        )

        # Overlay model markers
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
            parts.append(
                f'<circle cx="{mx:.1f}" cy="{cy:.1f}" r="3.3" fill="none" stroke="{TEAL}" stroke-width="1.6"/>'
            )

        # Value label placed cleanly past rightmost marker
        lx = min(w - 6, sx(rightmost) + 7.5)
        parts.append(
            f'<text x="{lx:.1f}" y="{cy + 3.2:.1f}" font-size="9.5" font-weight="700" '
            f'fill="{ACCENT if i == 0 else INK}">{ens_pct:.1f}%</text>'
        )

    # Compact horizontal legend along bottom (fits well inside 680px viewport)
    ly = h - 10
    lx_cur = 96.0
    legend_items: list[tuple[str, str, str]] = [("bar", ACCENT, "Causal-Ensemble")]
    for _, lbl, mcol, shape in avail_specs:
        legend_items.append((shape, mcol, lbl))
    if sim_map:
        legend_items.append(("ring", TEAL, "Strategy-Sim"))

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


def _svg_strategy_stint_gantt(strategy_forecast: RaceStrategyForecast) -> str:
    """Build inline vector SVG stint timeline Gantt chart with Pirelli compound badges & pit windows."""
    plans = strategy_forecast.strategy_plans[:4]
    n_laps = max(1, strategy_forecast.physics.race_laps)
    best_t = plans[0].expected_race_time_sec if plans else 0.0

    w, h = 680, 178
    ml, mr, mt, mb = 128, 86, 22, 28
    pw = w - ml - mr
    ph = h - mt - mb

    def lx(lap: float) -> float:
        return ml + (lap / float(n_laps)) * pw

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">'
    ]
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FFFFFF" rx="2"/>')

    # Lap axis gridlines
    lap_step = 10 if n_laps >= 45 else 5
    for lap_t in list(range(0, n_laps + 1, lap_step)) + ([n_laps] if n_laps % lap_step != 0 else []):
        tx = lx(lap_t)
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" stroke="#ECE9E2" stroke-width="0.9"/>')
        parts.append(
            f'<text x="{tx:.1f}" y="{mt + ph + 13}" text-anchor="middle" font-size="8.6" fill="{MUTED}">L{lap_t}</text>'
        )

    parts.append(f'<text x="{ml}" y="13" font-size="8.5" font-weight="600" fill="{SLATE}">LINI MASA STINT &amp; JENDELA PIT STOP (TOTAL {n_laps} LAP)</text>')
    parts.append(f'<text x="{w - mr + 8}" y="13" font-size="8.5" font-weight="600" fill="{SLATE}">SELISIH WAKTU</text>')

    row_h = ph / max(len(plans), 1)
    bar_h = min(20.0, row_h * 0.56)

    for idx, plan in enumerate(plans):
        cy = mt + (idx + 0.5) * row_h
        delta = plan.expected_race_time_sec - best_t
        is_best = idx == 0

        # Left label
        parts.append(
            f'<text x="{ml - 8}" y="{cy - 1.0:.1f}" text-anchor="end" font-size="9.3" '
            f'font-weight="{"700" if is_best else "600"}" fill="{ACCENT if is_best else INK}">{_esc(plan.strategy_name)}</text>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{cy + 9.0:.1f}" text-anchor="end" font-size="7.7" fill="{MUTED}">Pit: {_esc(plan.pit_window_label)}</text>'
        )

        # Draw each stint bar
        for st in plan.stints:
            csty = COMPOUND_STYLE.get(st.compound, COMPOUND_STYLE["HARD"])
            x0 = lx(st.start_lap - 1)
            x1 = lx(st.end_lap)
            bw = max(4.0, x1 - x0 - 1.5)
            parts.append(
                f'<rect x="{x0 + 0.75:.1f}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
                f'fill="{csty["fill"]}" stroke="{csty["stroke"]}" stroke-width="0.9" rx="2"/>'
            )
            # Compound letter + lap count inside stint if wide enough
            cx = x0 + bw / 2.0 + 0.75
            if bw >= 36:
                parts.append(
                    f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" '
                    f'fill="{csty["text"]}">{csty["code"]} ({st.length}L)</text>'
                )
            elif bw >= 16:
                parts.append(
                    f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" '
                    f'fill="{csty["text"]}">{csty["code"]}</text>'
                )

        # Pit window translucent highlight markers
        for w_lo, w_hi in plan.pit_windows:
            wx0, wx1 = lx(w_lo), lx(w_hi)
            parts.append(
                f'<rect x="{wx0:.1f}" y="{cy - bar_h / 2 - 2.5:.1f}" width="{max(3.0, wx1 - wx0):.1f}" '
                f'height="{bar_h + 5.0:.1f}" fill="#12151C" fill-opacity="0.14" stroke="#12151C" '
                f'stroke-dasharray="2,2" stroke-width="0.7" rx="1"/>'
            )

        # Right delta label
        delta_lbl = "Acuan (0.0 dtk)" if is_best else f"+{delta:.1f} dtk"
        parts.append(
            f'<text x="{w - mr + 8}" y="{cy + 3.2:.1f}" font-size="9.0" font-weight="{"700" if is_best else "600"}" '
            f'fill="{ACCENT if is_best else INK}">{_esc(delta_lbl)}</text>'
        )

    # Bottom compound key
    kx = ml
    ky = h - 4
    for cname in ("SOFT", "MEDIUM", "HARD"):
        cs = COMPOUND_STYLE[cname]
        parts.append(f'<circle cx="{kx + 5}" cy="{ky - 3.5}" r="4.5" fill="{cs["fill"]}" stroke="{cs["stroke"]}" stroke-width="0.9"/>')
        parts.append(f'<text x="{kx + 5}" y="{ky - 1.0}" text-anchor="middle" font-size="6.4" font-weight="700" fill="{cs["text"]}">{cs["code"]}</text>')
        parts.append(f'<text x="{kx + 13}" y="{ky - 1.0}" font-size="7.8" fill="{SLATE}">{cs["name"]}</text>')
        kx += 64
    parts.append(f'<rect x="{kx}" y="{ky - 7.5}" width="10" height="7" fill="#12151C" fill-opacity="0.16" stroke="#12151C" stroke-dasharray="2,1" stroke-width="0.7"/>')
    parts.append(f'<text x="{kx + 14}" y="{ky - 1.0}" font-size="7.8" fill="{SLATE}">Area Jendela Pit</text>')

    parts.append("</svg>")
    return "".join(parts)


def _svg_lap_pace_curves(strategy_forecast: RaceStrategyForecast) -> str:
    """Build inline vector SVG lap-by-lap predicted clean pace curves for top-4 contenders."""
    traces = strategy_forecast.lap_pace_traces
    w, h = 365, 225
    ml, mr, mt, mb = 44, 14, 24, 34
    pw = w - ml - mr
    ph = h - mt - mb

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="display:block;font-family:\'Segoe UI\',Calibri,Arial,sans-serif;">'
    ]
    parts.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FFFFFF" rx="2"/>')
    parts.append(f'<text x="{ml}" y="13" font-size="8.5" font-weight="700" fill="{INK}">PROYEKSI RACE PACE PER LAP (4 KANDIDAT TERATAS)</text>')
    parts.append(f'<text x="{w - mr}" y="13" text-anchor="end" font-size="7.3" fill="{MUTED}">Lebih rendah = lebih cepat</text>')

    if traces.empty:
        parts.append(f'<text x="{ml + pw / 2:.1f}" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="9.5" fill="{MUTED}">Skenario lintasan basah (pace dinamis mengikuti curah hujan).</text>')
        parts.append("</svg>")
        return "".join(parts)

    top4 = strategy_forecast.driver_strategies["driver"].head(4).tolist()
    sub = traces[traces["driver"].isin(top4)].copy()
    if sub.empty:
        parts.append("</svg>")
        return "".join(parts)

    n_laps = int(sub["lap_number"].max())
    y_min = float(sub["clean_pace_sec"].min()) - 0.35
    y_max = float(sub["clean_pace_sec"].max()) + 0.45
    if y_max <= y_min:
        y_max = y_min + 2.0

    def sx(lap: float) -> float:
        return ml + ((lap - 1.0) / max(1.0, float(n_laps - 1))) * pw

    def sy(sec: float) -> float:
        # Higher on chart = faster? Standard F1 pace chart: lower lap time at bottom (faster)
        return mt + ((y_max - sec) / (y_max - y_min)) * ph

    # Horizontal y-grid (4 ticks)
    for t_val in np.linspace(y_min, y_max, 5):
        ty = sy(float(t_val))
        parts.append(f'<line x1="{ml}" y1="{ty:.1f}" x2="{ml + pw}" y2="{ty:.1f}" stroke="#ECE9E2" stroke-width="0.8"/>')
        parts.append(f'<text x="{ml - 5}" y="{ty + 3.0:.1f}" text-anchor="end" font-size="7.8" fill="{MUTED}">{format_lap_time(float(t_val))[:-1]}</text>')

    # X-axis ticks
    for lap_t in [1, n_laps // 4, n_laps // 2, (3 * n_laps) // 4, n_laps]:
        tx = sx(lap_t)
        parts.append(f'<line x1="{tx:.1f}" y1="{mt}" x2="{tx:.1f}" y2="{mt + ph}" stroke="#F1EFEA" stroke-width="0.7"/>')
        parts.append(f'<text x="{tx:.1f}" y="{mt + ph + 12}" text-anchor="middle" font-size="7.8" fill="{MUTED}">L{lap_t}</text>')

    line_colors = [ACCENT, "#1D4ED8", TEAL, "#B45309"]
    line_dashes = ["", "", "4,2", "2,2"]
    for idx, drv in enumerate(top4):
        d_sub = sub[sub["driver"] == drv].sort_values("lap_number")
        if d_sub.empty:
            continue
        col = line_colors[idx % len(line_colors)]
        dash = f' stroke-dasharray="{line_dashes[idx]}"' if line_dashes[idx] else ""
        pts = " ".join(f"{sx(float(r['lap_number'])):.1f},{sy(float(r['clean_pace_sec'])):.1f}" for _, r in d_sub.iterrows())
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{"1.9" if idx == 0 else "1.4"}"{dash}/>')

    # Compact legend
    lx_cur = ml
    ly = h - 6
    for idx, drv in enumerate(top4):
        col = line_colors[idx % len(line_colors)]
        dash = f' stroke-dasharray="{line_dashes[idx]}"' if line_dashes[idx] else ""
        parts.append(f'<line x1="{lx_cur}" y1="{ly - 3}" x2="{lx_cur + 12}" y2="{ly - 3}" stroke="{col}" stroke-width="2.0"{dash}/>')
        lbl = driver_display_name(drv)
        parts.append(f'<text x="{lx_cur + 15}" y="{ly}" font-size="7.9" fill="{INK}">{_esc(lbl)}</text>')
        lx_cur += 20 + len(lbl) * 4.8 + 10

    parts.append("</svg>")
    return "".join(parts)


def _svg_shap_dual_panel(
    predictions: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    top_k: int = 7,
) -> tuple[str, list[str]]:
    """Build crisp inline vector SVG comparing exact TreeSHAP drivers for #1 vs #2."""
    preds = predictions.reset_index(drop=True)
    r1, r2 = preds.iloc[0], preds.iloc[1]
    specs = [
        (r1, f"Favorit #1: {driver_display_name(r1['driver'])} ({r1['team_name']}, {float(r1['ensemble_prob']) * 100:.1f}%)"),
        (r2, f"Penantang #2: {driver_display_name(r2['driver'])} ({r2['team_name']}, {float(r2['ensemble_prob']) * 100:.1f}%)"),
    ]
    used_raw: list[str] = []

    w, h = 680, 355
    ml, mr = 218, 42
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
            parts.append(
                f'<text x="{ml - 8}" y="{cy + 3.1:.1f}" text-anchor="end" font-size="8.6" fill="{INK}">{_esc(lbl)}</text>'
            )
            parts.append(
                f'<rect x="{bx0:.1f}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{bcol}" rx="1.2"/>'
            )
            if v >= 0:
                tx = bx0 + bw + 5.0
                anchor = "start"
            else:
                tx = bx0 - 5.0
                anchor = "end"
            parts.append(
                f'<text x="{tx:.1f}" y="{cy + 3.0:.1f}" text-anchor="{anchor}" font-size="8.1" font-weight="600" fill="{SLATE}">{v:+.2f}</text>'
            )

    parts.append(
        f'<text x="{ml}" y="{h - 4}" font-size="8.1" fill="{MUTED}">Arah dampak pada peluang: '
        f'<tspan fill="{TEAL}" font-weight="700">Biru-Hijau (+) memperkuat</tspan> | '
        f'<tspan fill="{ACCENT}" font-weight="700">Merah (-) menahan</tspan> (skala kontribusi log-odds)</text>'
    )
    parts.append("</svg>")
    return "".join(parts), used_raw


def _build_html_document(
    *,
    predictions: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, Any],
    strategy_forecast: RaceStrategyForecast | None = None,
    quali_summary: QualiTimePredictionSummary | None = None,
) -> str:
    """Assemble the complete print-ready HTML5 + CSS editorial dossier."""
    preds = predictions.reset_index(drop=True)
    season = int(metadata.get("season", 2027))
    rnd = int(metadata.get("round", 1))
    event = str(metadata.get("event_name", "Grand Prix"))
    cp = str(metadata.get("checkpoint", "CP-R"))
    target_lbl = str(metadata.get("target_label", "Main Race Winner"))
    scenario = str(metadata.get("scenario", "Baseline (Actual/Forecast)"))
    fmt = str(metadata.get("event_format", "conventional")).replace("_", " ").title()
    n_cars = len(preds)
    has_strategy = strategy_forecast is not None and not strategy_forecast.circuit_strategies.empty
    total_pages = 4 if has_strategy else 3

    r1 = preds.iloc[0]
    p1_pct = float(r1["ensemble_prob"]) * 100.0
    odds1 = 1.0 / max(float(r1["ensemble_prob"]), 1e-4)
    top3_pct = float(preds["ensemble_prob"].head(3).sum() * 100.0)
    g1 = _grid_badge(r1)
    model_cols = [c for c in ("prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker") if c in preds.columns]
    m_vals = [float(r1[c]) * 100.0 for c in model_cols]
    spread_pp = (max(m_vals) - min(m_vals)) if m_vals else 0.0

    # Circuit metadata line for masthead
    if strategy_forecast is not None:
        ph = strategy_forecast.physics
        circuit_meta = f"{ph.lap_length_km:.3f} km · {ph.race_laps} Lap · Pit Loss ~{ph.pit_lane_loss_sec:.1f} dtk · SC {ph.sc_vsc_race_prob * 100:.0f}%"
    else:
        circuit_meta = f"{n_cars} Mobil · Format {fmt} · Skenario {scenario}"

    # Editorial prose
    lead_p1, lead_p2 = _compose_editorial_lead(preds, metadata, strategy_forecast, quali_summary)
    div_note = _compose_divergence_note(preds)
    shap_note = _compose_shap_commentary(preds, shap_by_driver)

    # Inline SVGs
    svg_top10 = _svg_top10_probabilities(preds, strategy_forecast=strategy_forecast, top_n=10)
    svg_shap, shap_raw_used = _svg_shap_dual_panel(preds, shap_by_driver, top_k=7)

    # Optional Quali time lookup for Page 2 table
    q_map: dict[str, tuple[str, str]] = {}
    if quali_summary is not None and not quali_summary.predictions.empty:
        for _, qr in quali_summary.predictions.iterrows():
            q_map[str(qr["driver"])] = (str(qr["pred_quali_formatted"]), f"+{float(qr['pred_gap_to_pole_sec']):.2f}s")

    sim_map: dict[str, float] = {}
    if strategy_forecast is not None and not strategy_forecast.driver_strategies.empty:
        for _, sr in strategy_forecast.driver_strategies.iterrows():
            sim_map[str(sr["driver"])] = float(sr["prob_strategy_sim"]) * 100.0

    # Build Page 2 full-grid rows
    has_grid_col = any(_grid_badge(r) != "-" for _, r in preds.iterrows())
    grid_rows_html: list[str] = []
    for idx, row in preds.iterrows():
        drv = str(row["driver"])
        dname = driver_display_name(drv)
        ep = float(row["ensemble_prob"]) * 100.0
        odds = 1.0 / max(float(row["ensemble_prob"]), 1e-4)
        odds_s = f"{odds:.2f}x" if odds < 999 else ">999x"
        row_cls = ' class="row-top"' if idx == 0 else ""
        g_cell = f'<td class="num">{_esc(_grid_badge(row))}</td>' if has_grid_col else ""
        q_cell = ""
        if q_map:
            qt, qg = q_map.get(drv, ("-", "-"))
            q_cell = f'<td class="mono">{_esc(qt)}</td>'
        sim_cell = f'<td class="num">{sim_map.get(drv, 0.0):.1f}%</td>' if sim_map else ""
        grid_rows_html.append(
            f"<tr{row_cls}>"
            f'<td class="num">{idx + 1}</td>'
            f'<td class="drv"><strong>{_esc(dname)}</strong> <span class="code">{_esc(drv)}</span></td>'
            f'<td>{_esc(row["team_name"])}</td>'
            f"{g_cell}"
            f'<td class="num ens">{ep:.2f}%</td>'
            f'<td class="num">{odds_s}</td>'
            f"{q_cell}"
            f'<td class="num">{float(row.get("prob_heuristic", 0.0)) * 100:.1f}%</td>'
            f'<td class="num">{float(row.get("prob_plackett_luce", 0.0)) * 100:.1f}%</td>'
            f'<td class="num">{float(row.get("prob_listwise_lgbm", 0.0)) * 100:.1f}%</td>'
            f'<td class="num">{float(row.get("prob_set_ranker", 0.0)) * 100:.1f}%</td>'
            f"{sim_cell}"
            f"</tr>"
        )

    # Active weights bars for Page 2
    ens_weights = metadata.get("ensemble_weights", {})
    ens_temp = float(metadata.get("ensemble_temperature", 1.0))
    w_rows: list[str] = []
    if isinstance(ens_weights, Mapping) and ens_weights:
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
        for k, wv in ens_weights.items():
            pct_w = float(wv) * 100.0
            w_rows.append(
                f'<div class="w-row"><span class="w-name">{_esc(pretty_m.get(str(k), str(k)))}</span>'
                f'<div class="w-bar-bg"><div class="w-bar-fill" style="width:{min(100.0, pct_w):.1f}%"></div></div>'
                f'<span class="w-val">{pct_w:.1f}%</span></div>'
            )

    # Page 3 (Strategy & Pace) HTML block
    page3_html = ""
    if has_strategy and strategy_forecast is not None:
        ph = strategy_forecast.physics
        svg_gantt = _svg_strategy_stint_gantt(strategy_forecast)
        svg_pace = _svg_lap_pace_curves(strategy_forecast)
        strat_note = _compose_strategy_commentary(strategy_forecast)

        top8_strat = strategy_forecast.driver_strategies.head(8)
        s_rows: list[str] = []
        for _, sr in top8_strat.iterrows():
            drv_c = str(sr["driver"])
            pola_compact = (
                str(sr["recommended_strategy"])
                .replace("1-Stop: ", "1S: ")
                .replace("2-Stop: ", "2S: ")
                .replace(" -> ", "-")
                .replace("Wet 1-Stop: ", "Wet: ")
            )
            win_compact = str(sr["pit_window"]).replace("Lap ", "L").replace(" & ", ", ")
            tyre_compact = str(sr["fresh_tyres_remaining"]).replace(" / ", "·")
            s_rows.append(
                "<tr>"
                f'<td class="drv nowrap"><strong>{_esc(driver_display_name(drv_c))}</strong> <span class="code">{_esc(drv_c)}</span></td>'
                f'<td class="nowrap">{_esc(pola_compact)}</td>'
                f'<td class="mono nowrap">{_esc(win_compact)}</td>'
                f'<td class="mono nowrap">{_esc(tyre_compact)}</td>'
                f'<td class="num nowrap">{float(sr["prob_strategy_sim"]) * 100:.1f}%</td>'
                "</tr>"
            )

        plan_rows: list[str] = []
        for _, pr in strategy_forecast.circuit_strategies.head(4).iterrows():
            d_val = float(pr["delta_to_best_sec"])
            d_txt = "Acuan" if d_val == 0.0 else f"+{d_val:.1f} dtk"
            plan_rows.append(
                "<tr>"
                f'<td class="num">{int(pr["rank"])}</td>'
                f'<td class="nowrap"><strong>{_esc(pr["strategy_name"])}</strong></td>'
                f'<td class="mono nowrap">{_esc(pr["pit_window"])}</td>'
                f'<td class="num nowrap">{_esc(d_txt)}</td>'
                f'<td class="num nowrap">-{float(pr["sc_saving_sec"]):.1f} dtk</td>'
                "</tr>"
            )

        s_deg = strategy_forecast.compounds["SOFT"].deg_linear_sec_per_lap
        m_deg = strategy_forecast.compounds["MEDIUM"].deg_linear_sec_per_lap
        h_deg = strategy_forecast.compounds["HARD"].deg_linear_sec_per_lap

        page3_html = f"""
        <section class="page">
          <header class="sub-head">
            <div>
              <div class="kicker">HALAMAN 3 · STRATEGI PIT STOP &amp; RACE PACE</div>
              <h2>Strategi Ban, Jendela Pit, dan Proyeksi Pace per Lap</h2>
            </div>
            <div class="sub-meta">{season} R{rnd:02d} · {_esc(event)}</div>
          </header>

          <div class="spec-strip">
            <div><span class="sp-lbl">Jarak Lomba</span><strong>{ph.race_laps} Lap ({ph.lap_length_km:.2f} km)</strong></div>
            <div><span class="sp-lbl">Estimasi Pit Loss</span><strong>{ph.pit_lane_loss_sec:.1f} dtk</strong> (SC: {ph.sc_pit_lane_loss_sec:.1f} dtk)</div>
            <div><span class="sp-lbl">Potensi SC / VSC</span><strong>{ph.sc_vsc_race_prob * 100:.0f}%</strong></div>
            <div><span class="sp-lbl">Suhu Aspal</span><strong>{ph.track_temp_c:.1f} C</strong></div>
            <div><span class="sp-lbl">Degradasi S / M / H</span><strong>{s_deg:.3f} / {m_deg:.3f} / {h_deg:.3f} dtk/lap</strong></div>
          </div>

          <div class="chart-block" style="margin-top:8px;">
            {svg_gantt}
          </div>

          <div class="split-strategy">
            <div class="split-left">
              {svg_pace}
              <p class="body-copy" style="margin-top:8px;">{_esc(strat_note)}</p>
            </div>
            <div class="split-right">
              <div class="sec-label">REKOMENDASI STRATEGI 8 KANDIDAT TERATAS</div>
              <table class="data-table compact">
                <thead>
                  <tr>
                    <th>Pembalap</th>
                    <th>Pola</th>
                    <th class="num">Pit Window</th>
                    <th class="num">Sisa Ban</th>
                    <th class="num">Sim%</th>
                  </tr>
                </thead>
                <tbody>
                  {''.join(s_rows)}
                </tbody>
              </table>
              <div class="micro-note">
                Sisa ban (H·M·S) dihitung kausal dari sesi pra-balapan. Kolom Sim% adalah probabilitas menang simulasi Monte Carlo (1.200 iterasi).
              </div>
            </div>
          </div>

          <div style="margin-top:12px;padding-top:10px;border-top:1px solid {RULE};">
            <div class="sec-label">PERBANDINGAN 4 OPSI STRATEGI LEGAL TERCEPAT (EFEK SAFETY CAR)</div>
            <table class="data-table compact">
              <thead>
                <tr>
                  <th class="num">#</th>
                  <th>Urutan Kompon</th>
                  <th class="num">Jendela Pit Optimal</th>
                  <th class="num">Selisih Total Waktu</th>
                  <th class="num">Potensi Hemat Bila SC</th>
                </tr>
              </thead>
              <tbody>
                {''.join(plan_rows)}
              </tbody>
            </table>
          </div>

          <footer class="pg-foot">
            <span>F1 Race Engineering &amp; Strategy Briefing · {season} R{rnd:02d} {_esc(event)}</span>
            <span>Halaman 3 / {total_pages}</span>
          </footer>
        </section>
        """

    # Page 4 Glossary rows (unique formal labels from SHAP)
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

    # Spotlight secondary line (Quali estimate or Top Strategy)
    if quali_summary is not None and not quali_summary.predictions.empty and "Pole" in target_lbl:
        q0 = quali_summary.predictions.iloc[0]
        extra_ledger_lbl = "Proyeksi Pole Time"
        extra_ledger_val = f"{q0['pred_quali_formatted']} ({q0['pred_quali_range']})"
    elif has_strategy and strategy_forecast is not None:
        st0 = strategy_forecast.circuit_strategies.iloc[0]
        extra_ledger_lbl = "Strategi Acuan"
        extra_ledger_val = f"{st0['strategy_name']} ({st0['pit_window']})"
    else:
        extra_ledger_lbl = "Format Akhir Pekan"
        extra_ledger_val = fmt

    return f"""<!DOCTYPE html>
<html lang="id">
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
    font-size: 9.2pt;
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

  /* Masthead (Page 1) */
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
    font-size: 7.8pt;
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
    font-size: 8.1pt;
    color: #A5B0C2;
    margin-top: 3px;
  }}

  /* Sub-page header (Pages 2-4) */
  .sub-head {{
    border-top: 2.5pt solid {ACCENT};
    border-bottom: 1px solid {RULE};
    padding: 7px 0 8px 0;
    margin-bottom: 12px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  .kicker {{
    font-size: 7.4pt;
    font-weight: 700;
    color: {ACCENT};
    letter-spacing: 0.8px;
    margin-bottom: 2px;
  }}
  .sub-head h2 {{
    margin: 0;
    font-family: 'Bahnschrift SemiCondensed', 'Bahnschrift', 'Segoe UI Semibold', sans-serif;
    font-size: 14.5pt;
    font-weight: 700;
    color: {INK};
    line-height: 1.15;
  }}
  .sub-meta {{
    font-size: 8.4pt;
    color: {SLATE};
    font-weight: 600;
  }}

  /* Page 1 Asymmetric Editorial Opener */
  .lead-grid {{
    display: grid;
    grid-template-columns: 37% 63%;
    gap: 18px;
    padding-bottom: 13px;
    border-bottom: 1px solid {RULE};
    margin-bottom: 12px;
  }}
  .spotlight {{
    border-right: 1px solid {RULE};
    padding-right: 15px;
  }}
  .spot-label {{
    font-size: 7.5pt;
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
    font-size: 8.6pt;
    color: {SLATE};
    margin-top: 1px;
  }}
  .spot-big {{
    font-family: 'Bahnschrift', 'Segoe UI', sans-serif;
    font-size: 32pt;
    font-weight: 700;
    color: {ACCENT};
    line-height: 1.02;
    margin: 7px 0 8px 0;
    font-variant-numeric: tabular-nums;
  }}
  .ledger {{
    border-top: 1px solid {RULE};
    padding-top: 6px;
  }}
  .ledger-row {{
    display: flex;
    justify-content: space-between;
    font-size: 8.2pt;
    padding: 2.5px 0;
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
    font-size: 7.7pt;
    font-weight: 700;
    letter-spacing: 0.7px;
    color: {SLATE};
    text-transform: uppercase;
    margin-bottom: 5px;
  }}
  .body-copy {{
    margin: 0 0 8px 0;
    font-size: 9.1pt;
    color: #232833;
    text-align: left;
  }}
  .body-copy:last-child {{
    margin-bottom: 0;
  }}

  .chart-block {{
    background: transparent;
  }}

  /* Swiss Hairline Data Table */
  .data-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.1pt;
    font-variant-numeric: tabular-nums;
    background: {SURFACE};
  }}
  .data-table thead th {{
    background: {INK};
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 5.5px 6px;
    font-size: 7.6pt;
    letter-spacing: 0.2px;
  }}
  .data-table tbody td {{
    padding: 4.3px 6px;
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
    font-size: 7.7pt;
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
    font-size: 7.3pt;
    font-weight: 600;
  }}
  .data-table.compact td, .data-table.compact th {{
    padding: 4.0px 4.5px;
    font-size: 7.4pt;
  }}
  .nowrap {{
    white-space: nowrap;
  }}

  /* Page 2 Bottom Split */
  .p2-bottom {{
    display: grid;
    grid-template-columns: 58% 42%;
    gap: 18px;
    margin-top: 13px;
    padding-top: 11px;
    border-top: 1px solid {RULE};
  }}
  .w-row {{
    display: grid;
    grid-template-columns: 110px 1fr 38px;
    align-items: center;
    gap: 7px;
    margin-bottom: 5px;
    font-size: 8.0pt;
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

  /* Page 3 Circuit Specs & Split */
  .spec-strip {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 7px 11px;
    background: {SURFACE};
    border: 1px solid {RULE};
    border-left: 3pt solid {NAVY};
    font-size: 8.0pt;
  }}
  .sp-lbl {{
    display: block;
    font-size: 6.9pt;
    text-transform: uppercase;
    color: {MUTED};
    letter-spacing: 0.4px;
  }}
  .split-strategy {{
    display: grid;
    grid-template-columns: 53% 47%;
    gap: 14px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid {RULE};
  }}
  .micro-note {{
    font-size: 7.4pt;
    color: {MUTED};
    margin-top: 7px;
    line-height: 1.38;
  }}

  /* Page 4 Two-Column Glossary */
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
    font-size: 8.1pt;
    font-weight: 700;
    color: {INK};
  }}
  .g-desc {{
    font-size: 7.6pt;
    color: {SLATE};
    margin-top: 1px;
  }}
  .abbr-line {{
    margin-top: 8px;
    font-size: 7.4pt;
    color: {SLATE};
    line-height: 1.42;
  }}

  /* Pinned Running Footer */
  .pg-foot {{
    margin-top: auto;
    padding-top: 7px;
    border-top: 1px solid {RULE};
    display: flex;
    justify-content: space-between;
    font-size: 7.4pt;
    color: {MUTED};
  }}
</style>
</head>
<body>

  <!-- PAGE 1: EXECUTIVE BRIEFING & TOP-10 FORECAST -->
  <section class="page">
    <div class="masthead">
      <div>
        <div class="mh-kicker">F1 PROBABILISTIC BRIEFING · MUSIM {season} · RONDE {rnd:02d}</div>
        <h1>{_esc(event)}</h1>
      </div>
      <div class="mh-right">
        <div class="mh-target">{_esc(target_lbl)} ({_esc(cp)})</div>
        <div class="mh-meta">{_esc(circuit_meta)}</div>
      </div>
    </div>

    <div class="lead-grid">
      <div class="spotlight">
        <div class="spot-label">Favorit Utama</div>
        <div class="spot-driver">{_esc(driver_display_name(r1['driver']))} ({_esc(r1['driver'])})</div>
        <div class="spot-team">{_esc(r1['team_name'])}{f' · Start {g1}' if g1 != '-' else ''}</div>
        <div class="spot-big">{p1_pct:.1f}%</div>
        <div class="ledger">
          <div class="ledger-row"><span>Fair Odds Implied</span><strong>{odds1:.2f}x</strong></div>
          <div class="ledger-row"><span>Total Peluang Top-3</span><strong>{top3_pct:.1f}%</strong></div>
          <div class="ledger-row"><span>Rentang 4 Model (#1)</span><strong>{spread_pp:.1f} pp</strong></div>
          <div class="ledger-row"><span>{_esc(extra_ledger_lbl)}</span><strong>{_esc(extra_ledger_val)}</strong></div>
        </div>
      </div>
      <div>
        <div class="sec-label">Ringkasan Analisis Balapan</div>
        <p class="body-copy">{_esc(lead_p1)}</p>
        <p class="body-copy">{_esc(lead_p2)}</p>
      </div>
    </div>

    <div class="sec-label" style="margin-bottom:4px;">Distribusi Peluang 10 Kandidat Teratas &amp; Sebaran Model</div>
    <div class="chart-block">
      {svg_top10}
    </div>

    <footer class="pg-foot">
      <span>F1 Race Engineering &amp; Strategy Briefing · {season} R{rnd:02d} {_esc(event)} ({_esc(cp)})</span>
      <span>Halaman 1 / {total_pages}</span>
    </footer>
  </section>

  <!-- PAGE 2: FULL GRID CLASSIFICATION & QUALI TIME PROJECTION -->
  <section class="page">
    <header class="sub-head">
      <div>
        <div class="kicker">HALAMAN 2 · KLASEMEN LENGKAP GRID ({n_cars} MOBIL)</div>
        <h2>Probabilitas Seluruh Pembalap{ ' &amp; Proyeksi Waktu Kualifikasi' if q_map else '' }</h2>
      </div>
      <div class="sub-meta">Jumlah grid: 100.00%</div>
    </header>

    <table class="data-table">
      <thead>
        <tr>
          <th class="num">Pos</th>
          <th>Pembalap</th>
          <th>Konstruktor</th>
          {'<th class="num">Grid</th>' if has_grid_col else ''}
          <th class="num">Ensemble</th>
          <th class="num">Odds</th>
          {'<th class="num">Est. Quali</th>' if q_map else ''}
          <th class="num">Heu</th>
          <th class="num">PL</th>
          <th class="num">LGBM</th>
          <th class="num">SetR</th>
          {'<th class="num">Sim</th>' if sim_map else ''}
        </tr>
      </thead>
      <tbody>
        {''.join(grid_rows_html)}
      </tbody>
    </table>

    <div class="p2-bottom">
      <div>
        <div class="sec-label">Kesepakatan &amp; Divergensi Antar Model</div>
        <p class="body-copy">{_esc(div_note)}</p>
        {f'<div class="micro-note">Acuan estimasi waktu kualifikasi: {_esc(quali_summary.anchor_source)}.</div>' if quali_summary is not None else ''}
      </div>
      <div>
        <div class="sec-label">Bobot Ensemble Kausal Aktif (T = {ens_temp:.3f})</div>
        {''.join(w_rows)}
      </div>
    </div>

    <footer class="pg-foot">
      <span>F1 Race Engineering &amp; Strategy Briefing · {season} R{rnd:02d} {_esc(event)}</span>
      <span>Halaman 2 / {total_pages}</span>
    </footer>
  </section>

  {page3_html}

  <!-- FINAL PAGE: KEY PERFORMANCE DRIVERS (SHAP) & GLOSSARY -->
  <section class="page">
    <header class="sub-head">
      <div>
        <div class="kicker">HALAMAN {total_pages} · FAKTOR PENENTU &amp; KAMUS PARAMETER</div>
        <h2>Pembeda Utama Favorit #1 vs Penantang #2</h2>
      </div>
      <div class="sub-meta">Kontribusi Exact TreeSHAP</div>
    </header>

    <p class="body-copy" style="margin-bottom:10px;">{_esc(shap_note)}</p>

    <div class="chart-block">
      {svg_shap}
    </div>

    <div class="sec-label" style="margin-top:10px;">Kamus Parameter Teknis</div>
    <div class="glossary-grid">
      {gloss_html}
    </div>

    <div class="abbr-line">{abbr_html}</div>

    <footer class="pg-foot">
      <span>Sumber: Fast-F1 / OpenF1 2022-2026 · Validasi Kausal Tanpa Kebocoran Data Masa Depan</span>
      <span>Halaman {total_pages} / {total_pages}</span>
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
    """Render the print-grade HTML5+SVG editorial dossier to A4 vector PDF via Edge/Chrome."""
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
        raise RuntimeError("No local Edge/Chrome browser executable found for HTML-to-PDF rendering.")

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
