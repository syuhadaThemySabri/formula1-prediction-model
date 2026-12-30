"""Automated Visual Race-Weekend Prediction Cards, Hierarchical Storage & Editorial PDF Reports.

Design Read (antislop Mode 1 - DURING):
    Editorial motorsport technical bulletin for an F1 race analyst.
    Palette: warm paper (#FAFAF8), deep carbon ink (#14181F), slate secondary (#4A5568),
    deliberate racing crimson accent (#C8102E), and semantic teal (#0E7490) for positive SHAP.
    Dials: ENERGY 2 / RHYTHM 2 / MOTION 1 (static vector A4 print PDF + 160 DPI PNG cards).
    Copy hygiene: zero em dashes (R-02), zero buzzwords (R-16), zero decorative emojis (R-04),
    100% real computed data (R-17, R-36, C-5), formal human-readable parameter names + glossary.
"""

from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from f1_predictor.feature_labels import (
    build_glossary_footnote,
    collect_abbreviations,
    format_feature_label,
    get_feature_definition,
)

# Editorial motorsport palette (R-01, R-25, R-29: 2 core neutrals + 1 crimson accent + semantic teal)
PAPER_BG = "#FAFAF8"
INK_PRIMARY = "#14181F"
INK_SECONDARY = "#4A5568"
RULE_MUTED = "#D6D9DF"
ACCENT_CRIMSON = "#C8102E"
NAVY_PODIUM = "#1E3A5F"
SLATE_FIELD = "#64748B"
TEAL_POSITIVE = "#0E7490"
ROW_TINT_FAV = "#FDF2F4"
ROW_TINT_ALT = "#F3F4F6"

SESSION_FOLDER_LABELS: dict[str, str] = {
    "CP-0_main_pole": "CP-0_Main_Pole",
    "CP-0_main_win": "CP-0_Main_Race_Winner",
    "CP-S1_sprint_pole": "CP-S1_Sprint_Pole",
    "CP-S2_sprint_win": "CP-S2_Sprint_Winner",
    "CP-Q_main_pole": "CP-Q_Main_Pole",
    "CP-R_main_win": "CP-R_Main_Race_Winner",
}


@dataclass(frozen=True)
class PredictionExportPaths:
    """Paths written by ``export_prediction_card`` inside Season/Round/Session hierarchy."""

    output_dir: Path
    csv_path: Path
    json_path: Path
    markdown_path: Path
    figure_path: Path
    pdf_path: Path


def _slugify(text: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", str(text).strip())
    return clean.strip("_") or "Grand_Prix"


def build_prediction_output_dir(
    root_dir: Path,
    season: int,
    round_number: int,
    event_name: str,
    task_name: str,
    *,
    is_what_if: bool = False,
) -> Path:
    """Build clean hierarchical path: ``<root>/<season>/R<round>_<Event>/<Session>/``."""
    round_folder = f"R{int(round_number):02d}_{_slugify(event_name)}"
    session_folder = SESSION_FOLDER_LABELS.get(task_name, _slugify(task_name))
    if is_what_if:
        session_folder = f"{session_folder}_WhatIf"
    return root_dir / str(int(season)) / round_folder / session_folder


def _grid_tag_for_row(row: pd.Series) -> str:
    if "grid_position" in row and pd.notna(row["grid_position"]):
        return f" [P{int(row['grid_position'])}]"
    if "sprint_grid_position" in row and pd.notna(row["sprint_grid_position"]):
        return f" [SP{int(row['sprint_grid_position'])}]"
    return ""


def _grid_str_for_row(row: pd.Series) -> str:
    if "grid_position" in row and pd.notna(row["grid_position"]):
        return f"P{int(row['grid_position'])}"
    if "sprint_grid_position" in row and pd.notna(row["sprint_grid_position"]):
        return f"SP{int(row['sprint_grid_position'])}"
    return "-"


def render_prediction_card_figure(
    pred_df: pd.DataFrame,
    shap_top_favorite: pd.Series,
    *,
    title: str,
    subtitle: str,
    output_path: Path,
    top_n: int = 10,
    dpi: int = 160,
) -> Path:
    """Render a 2-panel race prediction card with formal parameter names and glossary footnote."""
    top = pred_df.head(top_n).copy().reset_index(drop=True)
    y_pos = np.arange(len(top))

    fig, axes = plt.subplots(
        1, 2, figsize=(16.2, 6.4), gridspec_kw={"width_ratios": [1.22, 1.08]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: Promoted Ensemble Probability Bars + Base Model Consensus Markers
    ax = axes[0]
    ax.set_facecolor("white")
    probs_pct = top["ensemble_prob"].to_numpy(dtype=float) * 100.0
    bar_colors = [ACCENT_CRIMSON if i == 0 else (NAVY_PODIUM if i < 3 else SLATE_FIELD) for i in range(len(top))]
    bars = ax.barh(
        y_pos,
        probs_pct,
        color=bar_colors,
        alpha=0.90,
        height=0.62,
        edgecolor=INK_PRIMARY,
        linewidth=0.45,
        label="Causal-Ensemble (Promoted)",
    )

    base_styles = [
        ("prob_heuristic", "Heuristic", "#475569", "s"),
        ("prob_plackett_luce", "Plackett-Luce", "#1D4ED8", "^"),
        ("prob_listwise_lgbm", "Listwise-LGBM", "#B45309", "o"),
        ("prob_set_ranker", "Neural Set-Ranker", "#6D28D9", "D"),
    ]
    row_max_x = probs_pct.copy()
    for col, lbl, col_hex, mk in base_styles:
        if col in top.columns and top[col].notna().any():
            vals = top[col].to_numpy(dtype=float) * 100.0
            row_max_x = np.maximum(row_max_x, np.where(np.isfinite(vals), vals, 0.0))
            ax.scatter(
                vals,
                y_pos,
                color=col_hex,
                marker=mk,
                s=34,
                zorder=5,
                alpha=0.88,
                edgecolors="white",
                linewidth=0.5,
                label=lbl,
            )

    labels = [f"{r['driver']} ({r['team_name']}){_grid_tag_for_row(r)}" for _, r in top.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8, color=INK_PRIMARY)
    ax.invert_yaxis()
    max_x = max(float(row_max_x.max()) * 1.24, 28.0)
    ax.set_xlim(0, min(max_x, 106.0))
    for bar, p_val, rx in zip(bars, probs_pct, row_max_x):
        ax.text(
            rx + max_x * 0.022,
            bar.get_y() + bar.get_height() / 2,
            f"{p_val:.1f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=INK_PRIMARY,
        )
    ax.set_xlabel("Calibrated Probability (%)", color=INK_PRIMARY, fontsize=9.2)
    ax.set_title("A. Top 10 Contenders: Causal-Ensemble & Model Consensus", fontweight="bold", fontsize=10.2, color=INK_PRIMARY)
    ax.grid(axis="x", alpha=0.28, color=RULE_MUTED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=RULE_MUTED)

    # Panel B: Local Exact TreeSHAP Explanation with Formal Parameter Names
    ax2 = axes[1]
    ax2.set_facecolor("white")
    fav_row = top.iloc[0]
    shown_raw_feats: list[str] = []
    if not shap_top_favorite.empty:
        s_top = shap_top_favorite.reindex(
            shap_top_favorite.abs().sort_values(ascending=False).index[:10]
        ).iloc[::-1]
        shown_raw_feats = list(s_top.index)
        formal_labels = [format_feature_label(f) for f in shown_raw_feats]
        s_colors = [TEAL_POSITIVE if v >= 0 else ACCENT_CRIMSON for v in s_top.values]
        ax2.barh(formal_labels, s_top.values, color=s_colors, edgecolor=INK_PRIMARY, linewidth=0.4, height=0.64)
        ax2.axvline(0.0, color=INK_PRIMARY, linewidth=0.85)
        ax2.set_xlabel("Exact TreeSHAP Log-Odds Contribution (+ boosts, - reduces)", color=INK_PRIMARY, fontsize=9.0)
        ax2.set_title(
            f"B. Key Drivers for Favorite #1: {fav_row['driver']} ({fav_row['team_name']}, {fav_row['ensemble_prob']*100:.1f}%)",
            fontweight="bold",
            fontsize=10.0,
            color=INK_PRIMARY,
        )
        ax2.tick_params(axis="y", labelsize=8.3, colors=INK_PRIMARY)
        ax2.grid(axis="x", alpha=0.28, color=RULE_MUTED)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
    else:
        ax2.text(0.5, 0.5, "SHAP attribution unavailable for this checkpoint.", ha="center", va="center", color=INK_SECONDARY)
        ax2.set_axis_off()

    fig.suptitle(title, fontsize=13.0, fontweight="bold", color=INK_PRIMARY, y=0.985)
    fig.text(0.5, 0.935, subtitle, ha="center", fontsize=9.2, color=INK_SECONDARY)

    footnote = build_glossary_footnote(shown_raw_feats, max_items=6)
    if footnote:
        wrapped = textwrap.fill(footnote, width=142)
        fig.text(0.015, 0.012, wrapped, ha="left", va="bottom", fontsize=7.6, color=INK_SECONDARY)
        fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.91])
    else:
        fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.91])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def _compose_executive_analysis(
    pred_df: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, object],
) -> tuple[str, str, str]:
    """Compose factual, antislop Indonesian prose (zero em dashes, zero buzzwords, real numbers)."""
    p1 = pred_df.iloc[0]
    p2 = pred_df.iloc[1] if len(pred_df) > 1 else p1
    p3 = pred_df.iloc[2] if len(pred_df) > 2 else p2

    p1_pct = float(p1["ensemble_prob"]) * 100.0
    p2_pct = float(p2["ensemble_prob"]) * 100.0
    p3_pct = float(p3["ensemble_prob"]) * 100.0
    top3_sum = float(pred_df["ensemble_prob"].head(3).sum()) * 100.0
    lead_margin = p1_pct - p2_pct

    g1 = _grid_str_for_row(p1)
    g2 = _grid_str_for_row(p2)
    g1_note = f" dari start {g1}" if g1 != "-" else ""
    g2_note = f" dari start {g2}" if g2 != "-" else ""

    if lead_margin >= 15.0:
        concentration = (
            f"Selisih {lead_margin:.1f} poin persentase terhadap pesaing terdekat menunjukkan posisi "
            f"{p1['driver']} jauh lebih dominan pada snapshot {metadata.get('checkpoint')}."
        )
    elif lead_margin >= 5.0:
        concentration = (
            f"Keunggulan {lead_margin:.1f} poin persentase atas {p2['driver']} menempatkan {p1['driver']} "
            f"sebagai kandidat terdepan, namun peluang balapan tetap terbuka bagi barisan depan."
        )
    else:
        concentration = (
            f"Jarak antara {p1['driver']} dan {p2['driver']} hanya {lead_margin:.1f} poin persentase, "
            f"menandakan persaingan sangat ketat dan sensitif terhadap strategi pit atau Safety Car."
        )

    summary_p1 = (
        f"Pada {metadata.get('season')} Round {metadata.get('round')} ({metadata.get('event_name')}, "
        f"checkpoint {metadata.get('checkpoint')} untuk target {metadata.get('target_label')}), "
        f"model Causal-Ensemble menempatkan {p1['driver']} ({p1['team_name']}{g1_note}) di posisi pertama "
        f"dengan probabilitas {p1_pct:.1f}% (implied fair odds {100.0/max(p1_pct, 0.01):.2f}x). "
        f"Dua penantang terdekat adalah {p2['driver']} ({p2['team_name']}{g2_note}) di {p2_pct:.1f}% "
        f"dan {p3['driver']} ({p3['team_name']}) di {p3_pct:.1f}%, dengan total pangsa peluang Top-3 sebesar {top3_sum:.1f}%. "
        f"{concentration}"
    )

    # Model consensus vs disagreement analysis (computed strictly from actual 4 base models)
    base_cols = [c for c in ("prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker") if c in pred_df.columns]
    top6 = pred_df.head(6).copy()
    spreads = (top6[base_cols].max(axis=1) - top6[base_cols].min(axis=1)) * 100.0
    max_sp_idx = int(spreads.idxmax())
    min_sp_idx = int(spreads.idxmin())
    div_row = top6.loc[max_sp_idx]
    con_row = top6.loc[min_sp_idx]
    div_lo = float(div_row[base_cols].min()) * 100.0
    div_hi = float(div_row[base_cols].max()) * 100.0
    con_lo = float(con_row[base_cols].min()) * 100.0
    con_hi = float(con_row[base_cols].max()) * 100.0

    consensus_p2 = (
        f"Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada "
        f"{div_row['driver']} ({div_row['team_name']}), dengan rentang estimasi {div_lo:.1f}% hingga {div_hi:.1f}% "
        f"(selisih {float(spreads.loc[max_sp_idx]):.1f} poin persentase). "
        f"Sebaliknya, kesepakatan paling rapat tercatat pada {con_row['driver']} ({con_row['team_name']}) "
        f"dengan rentang {con_lo:.1f}% hingga {con_hi:.1f}%. "
        f"Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%."
    )

    # Head-to-head SHAP commentary for #1 vs #2
    s1 = shap_by_driver.get(str(p1["driver"]), pd.Series(dtype=float))
    s2 = shap_by_driver.get(str(p2["driver"]), pd.Series(dtype=float))
    if not s1.empty and not s2.empty:
        top1_pos = s1[s1 > 0].sort_values(ascending=False).head(2)
        top2_pos = s2[s2 > 0].sort_values(ascending=False).head(2)
        p1_reasons = " dan ".join(f"{format_feature_label(k)} (+{v:.2f})" for k, v in top1_pos.items()) or "kombinasi prior stabil"
        p2_reasons = " dan ".join(f"{format_feature_label(k)} (+{v:.2f})" for k, v in top2_pos.items()) or "kombinasi prior stabil"
        shap_p3 = (
            f"Berdasarkan dekomposisi exact TreeSHAP, keunggulan {p1['driver']} terutama ditopang oleh {p1_reasons}. "
            f"Di sisi lain, {p2['driver']} menjaga daya saingnya melalui {p2_reasons}. "
            f"Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi."
        )
    else:
        shap_p3 = "Atribusi SHAP lokal belum tersedia pada checkpoint ini."

    return summary_p1, consensus_p2, shap_p3


def generate_prediction_pdf_report(
    pred_df: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, object],
    output_path: Path,
    *,
    strategy_forecast: object | None = None,
    quali_summary: object | None = None,
) -> Path:
    """Generate a print-grade editorial A4 PDF dossier (HTML5+SVG -> Edge/Chrome, Matplotlib fallback)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from f1_predictor.pdf_report import render_editorial_pdf_dossier

        return render_editorial_pdf_dossier(
            predictions=pred_df,
            shap_by_driver=shap_by_driver,
            metadata=metadata,
            output_pdf_path=output_path,
            strategy_forecast=strategy_forecast,  # type: ignore[arg-type]
            quali_summary=quali_summary,  # type: ignore[arg-type]
        )
    except Exception:
        pass

    summary_p1, consensus_p2, shap_p3 = _compose_executive_analysis(pred_df, shap_by_driver, metadata)

    season = int(metadata.get("season", 2027))
    rnd = int(metadata.get("round", 1))
    event_name = str(metadata.get("event_name", f"Round {rnd}"))
    cp = str(metadata.get("checkpoint", "CP-0"))
    target_label = str(metadata.get("target_label", "Main Race Winner"))
    scenario = str(metadata.get("scenario", "Baseline (Actual/Forecast)"))
    n_cars = int(metadata.get("n_drivers", len(pred_df)))
    promoted = str(metadata.get("promoted_model", "Causal-Ensemble"))
    ev_fmt = str(metadata.get("event_format", "conventional"))

    p1 = pred_df.iloc[0]
    p2 = pred_df.iloc[1] if len(pred_df) > 1 else p1
    base_cols = [c for c in ("prob_heuristic", "prob_plackett_luce", "prob_listwise_lgbm", "prob_set_ranker") if c in pred_df.columns]
    p1_spread = float((p1[base_cols].max() - p1[base_cols].min()) * 100.0) if base_cols else 0.0
    top3_share = float(pred_df["ensemble_prob"].head(3).sum() * 100.0)
    fair_odds_1 = 1.0 / max(float(p1["ensemble_prob"]), 1e-4)

    def _add_page_chrome(fig: plt.Figure, page_num: int, total_pages: int) -> None:
        # Thin racing crimson top rule (single deliberate identity motif across all 3 pages)
        fig.patches.append(
            Rectangle((0.055, 0.962), 0.89, 0.0045, transform=fig.transFigure, facecolor=ACCENT_CRIMSON, edgecolor="none")
        )
        # Clean editorial footer
        fig.patches.append(
            Rectangle((0.055, 0.042), 0.89, 0.0012, transform=fig.transFigure, facecolor=RULE_MUTED, edgecolor="none")
        )
        fig.text(
            0.055,
            0.024,
            f"F1 2027 Probabilistic Predictor | {season} R{rnd:02d} {event_name} ({cp}: {target_label})",
            fontsize=7.5,
            color=INK_SECONDARY,
        )
        fig.text(
            0.945,
            0.024,
            f"Halaman {page_num} dari {total_pages}",
            fontsize=7.5,
            color=INK_SECONDARY,
            ha="right",
        )

    with PdfPages(output_path) as pdf:
        # =====================================================================
        # PAGE 1: Executive Briefing, Real KPI Strip & Top-10 Forecast Chart
        # =====================================================================
        fig1 = plt.figure(figsize=(8.27, 11.69))  # A4 Portrait
        fig1.patch.set_facecolor(PAPER_BG)
        _add_page_chrome(fig1, 1, 3)

        # Masthead (no eyebrow pill badge, no emoji, no em dash)
        fig1.text(
            0.055, 0.932,
            f"{season} Round {rnd:02d}: {event_name}",
            fontsize=18.5, fontweight="bold", color=INK_PRIMARY,
        )
        fig1.text(
            0.055, 0.903,
            f"Laporan Analisis dan Prediksi Sesi: {target_label} (Checkpoint {cp})",
            fontsize=11.0, fontweight="bold", color=ACCENT_CRIMSON,
        )
        fig1.text(
            0.055, 0.880,
            f"Model Promosi: {promoted}   |   Format: {ev_fmt}   |   Grid: {n_cars} mobil   |   Skenario: {scenario}",
            fontsize=8.3, color=INK_SECONDARY,
        )

        # 4 Real KPI Callout Cells (clean thin hairline dividers, zero heavy drop shadows)
        kpis = [
            ("Favorit #1", f"{p1['driver']} ({p1['ensemble_prob']*100:.1f}%)", str(p1["team_name"]), True),
            ("Implied Fair Odds (#1)", f"{fair_odds_1:.2f}x", f"Jumlah grid: {pred_df['ensemble_prob'].sum()*100:.2f}%", False),
            ("Total Peluang Top-3", f"{top3_share:.1f}%", f"{p1['driver']}, {p2['driver']}, {pred_df.iloc[2]['driver'] if len(pred_df)>2 else '-'}", False),
            ("Rentang 4 Model (#1)", f"{p1_spread:.1f} pp", "Selisih max vs min", False),
        ]
        x_starts = [0.055, 0.285, 0.515, 0.745]
        box_w = 0.205
        for (k_lbl, k_val, k_sub, is_focal), x0 in zip(kpis, x_starts):
            bg = ROW_TINT_FAV if is_focal else "white"
            edge = ACCENT_CRIMSON if is_focal else RULE_MUTED
            fig1.patches.append(
                Rectangle((x0, 0.785), box_w, 0.075, transform=fig1.transFigure, facecolor=bg, edgecolor=edge, linewidth=0.9)
            )
            fig1.text(x0 + 0.012, 0.842, k_lbl, fontsize=7.6, color=INK_SECONDARY, fontweight="bold")
            fig1.text(x0 + 0.012, 0.813, k_val, fontsize=13.0, fontweight="bold", color=ACCENT_CRIMSON if is_focal else INK_PRIMARY)
            fig1.text(x0 + 0.012, 0.793, k_sub[:30], fontsize=7.2, color=INK_SECONDARY)

        # Executive Analysis Paragraph
        fig1.text(0.055, 0.752, "1. Ringkasan Analisis Prediksi", fontsize=11.5, fontweight="bold", color=INK_PRIMARY)
        wrapped_p1 = textwrap.fill(summary_p1, width=96)
        fig1.text(0.055, 0.736, wrapped_p1, fontsize=8.9, color=INK_PRIMARY, va="top", linespacing=1.45)

        # Top-10 Contenders Forecast Visual Chart
        fig1.text(0.055, 0.592, "2. Distribusi Probabilitas 10 Kandidat Teratas dan Konsensus 4 Famili Model", fontsize=11.0, fontweight="bold", color=INK_PRIMARY)
        ax1 = fig1.add_axes([0.285, 0.115, 0.655, 0.455])
        ax1.set_facecolor("white")
        top10 = pred_df.head(10).copy().reset_index(drop=True)
        y10 = np.arange(len(top10))
        probs10 = top10["ensemble_prob"].to_numpy(dtype=float) * 100.0
        b_cols = [ACCENT_CRIMSON if i == 0 else (NAVY_PODIUM if i < 3 else SLATE_FIELD) for i in range(len(top10))]
        bars1 = ax1.barh(y10, probs10, color=b_cols, alpha=0.90, height=0.60, edgecolor=INK_PRIMARY, linewidth=0.45, label="Causal-Ensemble")

        row_max_x1 = probs10.copy()
        for col, lbl, col_hex, mk in [
            ("prob_heuristic", "Heuristic", "#475569", "s"),
            ("prob_plackett_luce", "Plackett-Luce", "#1D4ED8", "^"),
            ("prob_listwise_lgbm", "Listwise-LGBM", "#B45309", "o"),
            ("prob_set_ranker", "Neural Set-Ranker", "#6D28D9", "D"),
        ]:
            if col in top10.columns and top10[col].notna().any():
                vals1 = top10[col].to_numpy(dtype=float) * 100.0
                row_max_x1 = np.maximum(row_max_x1, np.where(np.isfinite(vals1), vals1, 0.0))
                ax1.scatter(
                    vals1,
                    y10,
                    color=col_hex,
                    marker=mk,
                    s=30,
                    zorder=5,
                    alpha=0.88,
                    edgecolors="white",
                    linewidth=0.45,
                    label=lbl,
                )

        y_lbls = [f"{i+1}. {r['driver']} ({r['team_name']}){_grid_tag_for_row(r)}" for i, (_, r) in enumerate(top10.iterrows())]
        ax1.set_yticks(y10)
        ax1.set_yticklabels(y_lbls, fontsize=8.3, color=INK_PRIMARY)
        ax1.invert_yaxis()
        max_x1 = max(float(row_max_x1.max()) * 1.24, 28.0)
        ax1.set_xlim(0, min(max_x1, 106.0))
        for bar, pv, rx in zip(bars1, probs10, row_max_x1):
            ax1.text(rx + max_x1 * 0.022, bar.get_y() + bar.get_height() / 2, f"{pv:.1f}%", va="center", fontsize=8.2, fontweight="bold", color=INK_PRIMARY)
        ax1.set_xlabel("Probabilitas Terkalibrasi (%)", fontsize=8.8, color=INK_PRIMARY)
        ax1.grid(axis="x", alpha=0.30, color=RULE_MUTED)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=RULE_MUTED)

        pdf.savefig(fig1, dpi=200)
        plt.close(fig1)

        # =====================================================================
        # PAGE 2: Complete Full-Grid Table (20-22 Cars) & Consensus Analysis
        # =====================================================================
        fig2 = plt.figure(figsize=(8.27, 11.69))
        fig2.patch.set_facecolor(PAPER_BG)
        _add_page_chrome(fig2, 2, 3)

        fig2.text(0.055, 0.935, "3. Tabel Prediksi Lengkap Seluruh Grid", fontsize=13.5, fontweight="bold", color=INK_PRIMARY)
        fig2.text(
            0.055, 0.913,
            f"Seluruh {n_cars} pembalap diurutkan berdasarkan probabilitas Causal-Ensemble (jumlah total tepat 100.00%).",
            fontsize=8.5, color=INK_SECONDARY,
        )

        # Full-grid table rendered cleanly on a dedicated axes
        ax_tbl = fig2.add_axes([0.055, 0.305, 0.89, 0.59])
        ax_tbl.set_axis_off()

        col_labels = ["Rank", "Pembalap", "Konstruktor", "Grid", "Ensemble", "Fair Odds", "Heuristic", "Plackett-L", "LGBM", "SetRanker"]
        table_rows = []
        for idx, (_, r) in enumerate(pred_df.iterrows(), start=1):
            p_e = float(r["ensemble_prob"])
            odds = f"{1.0 / max(p_e, 1e-4):.2f}x" if p_e >= 0.001 else ">999x"
            table_rows.append([
                str(idx),
                str(r["driver"]),
                str(r["team_name"])[:16],
                _grid_str_for_row(r),
                f"{p_e*100:.2f}%",
                odds,
                f"{float(r['prob_heuristic'])*100:.1f}%" if pd.notna(r.get("prob_heuristic")) else "-",
                f"{float(r['prob_plackett_luce'])*100:.1f}%" if pd.notna(r.get("prob_plackett_luce")) else "-",
                f"{float(r['prob_listwise_lgbm'])*100:.1f}%" if pd.notna(r.get("prob_listwise_lgbm")) else "-",
                f"{float(r['prob_set_ranker'])*100:.1f}%" if pd.notna(r.get("prob_set_ranker")) else "-",
            ])

        col_widths = [0.055, 0.095, 0.205, 0.065, 0.105, 0.095, 0.095, 0.10, 0.085, 0.10]
        tbl = ax_tbl.table(
            cellText=table_rows,
            colLabels=col_labels,
            colWidths=col_widths,
            loc="upper center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.6)
        tbl.scale(1.0, 1.24)

        for (row_i, col_j), cell in tbl.get_celld().items():
            cell.set_edgecolor(RULE_MUTED)
            cell.set_linewidth(0.45)
            if row_i == 0:
                cell.set_facecolor(INK_PRIMARY)
                cell.set_text_props(color="white", fontweight="bold")
            else:
                if row_i == 1:
                    cell.set_facecolor(ROW_TINT_FAV)
                    if col_j in (1, 4):
                        cell.set_text_props(color=ACCENT_CRIMSON, fontweight="bold")
                elif row_i % 2 == 0:
                    cell.set_facecolor("white")
                else:
                    cell.set_facecolor(ROW_TINT_ALT)
                if col_j == 2:
                    cell.set_text_props(ha="left")

        # Model Consensus & Ensemble Weight Summary
        fig2.text(0.055, 0.272, "4. Analisis Konsensus dan Bobot Ensemble Kausal", fontsize=11.5, fontweight="bold", color=INK_PRIMARY)
        fig2.text(0.055, 0.254, textwrap.fill(consensus_p2, width=96), fontsize=8.8, color=INK_PRIMARY, va="top", linespacing=1.45)

        w_dict = metadata.get("ensemble_weights", {})
        ens_temp = float(metadata.get("ensemble_temperature", 1.0))
        if isinstance(w_dict, dict) and w_dict:
            w_parts = [f"{k}: {v*100:.1f}%" for k, v in w_dict.items()]
            w_line = (
                f"Bobot simplex Causal-Ensemble (Log-Opinion Pool, Temperature T = {ens_temp:.3f}): "
                + " | ".join(w_parts)
                + "."
            )
            fig2.patches.append(
                Rectangle((0.055, 0.085), 0.89, 0.055, transform=fig2.transFigure, facecolor="white", edgecolor=RULE_MUTED, linewidth=0.8)
            )
            fig2.text(0.070, 0.123, "Konfigurasi Bobot Model Aktif", fontsize=8.2, fontweight="bold", color=INK_PRIMARY)
            fig2.text(0.070, 0.100, textwrap.fill(w_line, width=102), fontsize=7.9, color=INK_SECONDARY)

        pdf.savefig(fig2, dpi=200)
        plt.close(fig2)

        # =====================================================================
        # PAGE 3: Side-by-Side Exact TreeSHAP (#1 vs #2) & Parameter Glossary
        # =====================================================================
        fig3 = plt.figure(figsize=(8.27, 11.69))
        fig3.patch.set_facecolor(PAPER_BG)
        _add_page_chrome(fig3, 3, 3)

        fig3.text(0.055, 0.935, "5. Analisis Faktor Penentu (Exact TreeSHAP: Favorit #1 vs Penantang #2)", fontsize=12.8, fontweight="bold", color=INK_PRIMARY)
        fig3.text(0.055, 0.916, textwrap.fill(shap_p3, width=96), fontsize=8.6, color=INK_PRIMARY, va="top", linespacing=1.42)

        # Stacked SHAP charts with generous vertical breathing room (zero label collision)
        all_shown_raw: list[str] = []
        shap_specs = [
            (p1, "Favorit #1", [0.365, 0.625, 0.58, 0.180], False),
            (p2, "Penantang #2", [0.365, 0.390, 0.58, 0.180], True),
        ]
        for row_d, role_lbl, rect, show_xlabel in shap_specs:
            drv = str(row_d["driver"])
            s_vec = shap_by_driver.get(drv, pd.Series(dtype=float))
            ax_s = fig3.add_axes(rect)
            ax_s.set_facecolor("white")
            if not s_vec.empty:
                s_top = s_vec.reindex(s_vec.abs().sort_values(ascending=False).index[:7]).iloc[::-1]
                for f_raw in s_top.index:
                    if f_raw not in all_shown_raw:
                        all_shown_raw.append(str(f_raw))
                f_labels = [format_feature_label(str(f)) for f in s_top.index]
                s_cols = [TEAL_POSITIVE if v >= 0 else ACCENT_CRIMSON for v in s_top.values]
                ax_s.barh(f_labels, s_top.values, color=s_cols, height=0.60, edgecolor=INK_PRIMARY, linewidth=0.35)
                ax_s.axvline(0.0, color=INK_PRIMARY, linewidth=0.8)
                ax_s.set_title(
                    f"{role_lbl}: {drv} ({row_d['team_name']}, {row_d['ensemble_prob']*100:.1f}%{_grid_tag_for_row(row_d)})",
                    fontsize=9.1, fontweight="bold", color=INK_PRIMARY, loc="left", pad=5,
                )
                if show_xlabel:
                    ax_s.set_xlabel("Kontribusi Log-Odds Exact TreeSHAP (+ menaikkan, - menurunkan)", fontsize=7.8, color=INK_SECONDARY)
                ax_s.tick_params(axis="y", labelsize=7.9, colors=INK_PRIMARY)
                ax_s.tick_params(axis="x", labelsize=7.5, colors=INK_SECONDARY)
                ax_s.grid(axis="x", alpha=0.28, color=RULE_MUTED)
                ax_s.spines["top"].set_visible(False)
                ax_s.spines["right"].set_visible(False)
            else:
                ax_s.text(0.5, 0.5, "SHAP tidak tersedia.", ha="center", va="center", color=INK_SECONDARY)
                ax_s.set_axis_off()

        # Section 6: Parameter Glossary & Abbreviation Definitions (Keterangan Istilah)
        fig3.text(0.055, 0.326, "6. Keterangan Parameter dan Singkatan", fontsize=11.0, fontweight="bold", color=INK_PRIMARY)

        # Render clean 2-column parameter definition table with generous row height
        glos_feats = all_shown_raw[:7]
        ax_g = fig3.add_axes([0.055, 0.112, 0.89, 0.200])
        ax_g.set_axis_off()
        if glos_feats:
            g_rows = [
                [format_feature_label(f), textwrap.fill(get_feature_definition(f), width=76)]
                for f in glos_feats
            ]
            g_tbl = ax_g.table(
                cellText=g_rows,
                colLabels=["Nama Formal Parameter", "Penjelasan"],
                colWidths=[0.33, 0.67],
                loc="upper center",
                cellLoc="left",
            )
            g_tbl.auto_set_font_size(False)
            g_tbl.set_fontsize(7.0)
            g_tbl.scale(1.0, 1.68)
            for (ri, cj), cell in g_tbl.get_celld().items():
                cell.set_edgecolor(RULE_MUTED)
                cell.set_linewidth(0.4)
                if ri == 0:
                    cell.set_facecolor(INK_PRIMARY)
                    cell.set_text_props(color="white", fontweight="bold")
                else:
                    cell.set_facecolor("white" if ri % 2 == 1 else ROW_TINT_ALT)
                    if cj == 0:
                        cell.set_text_props(fontweight="bold", color=INK_PRIMARY)

        # Abbreviation strip cleanly placed above footer
        abbr_items = collect_abbreviations(all_shown_raw)
        if abbr_items:
            abbr_text = "Keterangan singkatan: " + "; ".join(f"{a} = {d}" for a, d in abbr_items[:5]) + "."
            fig3.text(0.055, 0.095, textwrap.fill(abbr_text, width=108), fontsize=7.0, color=INK_SECONDARY, va="top", linespacing=1.35)

        pdf.savefig(fig3, dpi=200)
        plt.close(fig3)

    return output_path


def build_markdown_briefing(
    pred_df: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, object],
    *,
    strategy_forecast: object | None = None,
    quali_summary: object | None = None,
) -> str:
    """Build a session-specific English motorsport Markdown briefing with formal parameter names."""
    from f1_predictor.pdf_report import (
        _compose_divergence_note,
        _compose_editorial_lead,
        _compose_shap_commentary,
        _compose_strategy_commentary,
        _session_family,
        driver_display_name,
    )

    fam = _session_family(metadata)
    lead_p1, lead_p2 = _compose_editorial_lead(
        pred_df, metadata, strategy_forecast=strategy_forecast, quali_summary=quali_summary  # type: ignore[arg-type]
    )
    consensus_note = _compose_divergence_note(pred_df, include_sim=(fam == "main_race"))
    shap_note = _compose_shap_commentary(pred_df, shap_by_driver)

    lines = [
        f"# F1 Prediction Briefing: {metadata.get('season')} Round {metadata.get('round')} ({metadata.get('event_name')})",
        "",
        f"- **Session / Target:** `{metadata.get('task_name')}` ({metadata.get('checkpoint')}: {metadata.get('target_label')})",
        f"- **Active Model:** `{metadata.get('promoted_model')}` ({metadata.get('n_drivers')} cars on grid)",
        f"- **Weekend Format:** `{metadata.get('event_format', 'conventional')}` | **Scenario:** `{metadata.get('scenario', 'Baseline (Actual/Forecast)')}`",
        f"- **Probability Sum Check:** `{pred_df['ensemble_prob'].sum()*100:.2f}%` | **Top-3 Share:** `{pred_df['ensemble_prob'].head(3).sum()*100:.1f}%`",
        "",
        "## Session Analysis",
        "",
        lead_p1,
        "",
        lead_p2,
        "",
        consensus_note,
        "",
        "## Top 10 Contenders",
        "",
        "| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, (_, r) in enumerate(pred_df.head(10).iterrows(), start=1):
        grid_str = "-" if fam == "qualifying" else _grid_str_for_row(r)
        p_ens = float(r["ensemble_prob"])
        odds = f"{1.0 / max(p_ens, 1e-4):.2f}x"
        h_s = f"{float(r['prob_heuristic'])*100:.1f}%" if pd.notna(r.get("prob_heuristic")) else "-"
        pl_s = f"{float(r['prob_plackett_luce'])*100:.1f}%" if pd.notna(r.get("prob_plackett_luce")) else "-"
        lg_s = f"{float(r['prob_listwise_lgbm'])*100:.1f}%" if pd.notna(r.get("prob_listwise_lgbm")) else "-"
        sr_s = f"{float(r['prob_set_ranker'])*100:.1f}%" if pd.notna(r.get("prob_set_ranker")) else "-"
        d_disp = f"{driver_display_name(str(r['driver']))} ({r['driver']})"
        lines.append(
            f"| {rank} | {d_disp} | {r['team_name']} | {grid_str} | {p_ens*100:.1f}% | {odds} | {h_s} | {pl_s} | {lg_s} | {sr_s} |"
        )

    if fam == "main_race" and strategy_forecast is not None and not getattr(strategy_forecast, "circuit_strategies", pd.DataFrame()).empty:
        ph = strategy_forecast.physics  # type: ignore[attr-defined]
        lines.extend(
            [
                "",
                "## Pit Stop Strategy & Race Pace",
                "",
                _compose_strategy_commentary(strategy_forecast),  # type: ignore[arg-type]
                "",
                f"- **Race Distance:** {ph.race_laps} laps ({ph.lap_length_km:.3f} km) | **Pit Loss:** {ph.pit_lane_loss_sec:.1f}s (SC: {ph.sc_pit_lane_loss_sec:.1f}s) | **SC/VSC Rate:** {ph.sc_vsc_race_prob * 100:.0f}%",
                "",
                "| Rank | Strategy | Pit Window | Time Delta | SC Saving |",
                "| :---: | :--- | :--- | :---: | :---: |",
            ]
        )
        for _, st_r in strategy_forecast.circuit_strategies.head(4).iterrows():  # type: ignore[attr-defined]
            d_s = "Baseline" if float(st_r["delta_to_best_sec"]) == 0.0 else f"+{float(st_r['delta_to_best_sec']):.1f}s"
            lines.append(
                f"| {int(st_r['rank'])} | {st_r['strategy_name']} | {st_r['pit_window']} | {d_s} | -{float(st_r['sc_saving_sec']):.1f}s |"
            )

    if fam == "qualifying" and quali_summary is not None and not getattr(quali_summary, "predictions", pd.DataFrame()).empty:
        q_df = quali_summary.predictions.head(10)  # type: ignore[attr-defined]
        lines.extend(
            [
                "",
                "## Projected Qualifying Lap Times (Top 10 / Q3 Cut-Off)",
                "",
                "| Pos | Driver | Constructor | Projected Lap | P10-P90 Window | Gap |",
                "| :---: | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for _, qr in q_df.iterrows():
            lines.append(
                f"| {int(qr['pred_quali_rank'])} | {driver_display_name(str(qr['driver']))} ({qr['driver']}) | {qr['team_name']} | {qr['pred_quali_formatted']} | {qr['pred_quali_range']} | +{float(qr['pred_gap_to_pole_sec']):.3f}s |"
            )

    lines.extend(["", "## Key Performance Drivers (Top 3 Contenders)", "", shap_note, ""])
    used_feats: list[str] = []
    for rank, (_, r) in enumerate(pred_df.head(3).iterrows(), start=1):
        drv = str(r["driver"])
        s = shap_by_driver.get(drv, pd.Series(dtype=float))
        if not s.empty:
            top3_pos = s[s > 0].sort_values(ascending=False).head(3)
            top2_neg = s[s < 0].sort_values(ascending=True).head(2)
            for k in list(top3_pos.index) + list(top2_neg.index):
                if str(k) not in used_feats:
                    used_feats.append(str(k))
            pos_str = ", ".join(f"{format_feature_label(str(k))} (+{v:.2f})" for k, v in top3_pos.items()) or "none"
            neg_str = ", ".join(f"{format_feature_label(str(k))} ({v:.2f})" for k, v in top2_neg.items()) or "none"
            lines.append(
                f"{rank}. {driver_display_name(drv)} ({drv}, {r['team_name']}, {r['ensemble_prob']*100:.1f}%). Positive drivers: {pos_str}. Negative drags: {neg_str}."
            )

    footnote = build_glossary_footnote(used_feats, max_items=8)
    if footnote:
        lines.extend(["", f"*{footnote}*"])

    lines.extend(["", "Full editorial dossier available in [report.pdf](report.pdf).", "", "![Prediction Card](prediction_card.png)", ""])
    return "\n".join(lines)


def export_prediction_card(
    pred_df: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, object],
    output_dir: Path,
    *,
    strategy_forecast: object | None = None,
    quali_summary: object | None = None,
) -> PredictionExportPaths:
    """Write CSV, JSON, Markdown briefing, PNG prediction card, and editorial PDF dossier."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"
    json_path = output_dir / "predictions.json"
    md_path = output_dir / "race_card.md"
    fig_path = output_dir / "prediction_card.png"
    pdf_path = output_dir / "report.pdf"

    export_df = pred_df.copy()
    export_df["fair_odds"] = (1.0 / np.clip(export_df["ensemble_prob"].to_numpy(dtype=float), 1e-4, 1.0)).round(2)
    export_df.to_csv(csv_path, index=False)

    fav_drv = str(pred_df.iloc[0]["driver"]) if not pred_df.empty else ""
    fav_shap = shap_by_driver.get(fav_drv, pd.Series(dtype=float))

    title = f"{metadata.get('season')} R{int(metadata.get('round', 0)):02d} {metadata.get('event_name')}: {metadata.get('target_label')} ({metadata.get('checkpoint')})"
    subtitle = (
        f"Active Model: {metadata.get('promoted_model')} | Grid: {metadata.get('n_drivers')} cars | "
        f"Scenario: {metadata.get('scenario', 'Baseline')}"
    )
    render_prediction_card_figure(
        pred_df, fav_shap, title=title, subtitle=subtitle, output_path=fig_path
    )

    generate_prediction_pdf_report(
        pred_df,
        shap_by_driver,
        metadata,
        output_path=pdf_path,
        strategy_forecast=strategy_forecast,
        quali_summary=quali_summary,
    )

    md_text = build_markdown_briefing(
        pred_df,
        shap_by_driver,
        metadata,
        strategy_forecast=strategy_forecast,
        quali_summary=quali_summary,
    )
    md_path.write_text(md_text, encoding="utf-8")

    payload: dict[str, object] = {
        "metadata": dict(metadata),
        "predictions": export_df.to_dict(orient="records"),
        "top3_shap": {
            drv: {
                format_feature_label(str(k)): round(float(v), 4)
                for k, v in s.reindex(s.abs().sort_values(ascending=False).index[:8]).items()
            }
            for drv, s in shap_by_driver.items()
            if drv in set(pred_df["driver"].head(3))
        },
    }
    if strategy_forecast is not None and not getattr(strategy_forecast, "circuit_strategies", pd.DataFrame()).empty:
        payload["strategy_top_plans"] = strategy_forecast.circuit_strategies.head(5).to_dict(orient="records")  # type: ignore[attr-defined]
        payload["driver_strategies"] = strategy_forecast.driver_strategies.to_dict(orient="records")  # type: ignore[attr-defined]
    if quali_summary is not None and not getattr(quali_summary, "predictions", pd.DataFrame()).empty:
        payload["quali_lap_time_predictions"] = quali_summary.predictions.to_dict(orient="records")  # type: ignore[attr-defined]

    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    return PredictionExportPaths(
        output_dir=output_dir,
        csv_path=csv_path,
        json_path=json_path,
        markdown_path=md_path,
        figure_path=fig_path,
        pdf_path=pdf_path,
    )
