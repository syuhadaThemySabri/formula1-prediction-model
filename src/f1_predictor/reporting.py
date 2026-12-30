"""Automated Visual Race-Weekend Prediction Cards & Structured Report Exporter.

Generates publication-grade prediction briefings for every 2027 race checkpoint:
- ``predictions.csv``: Full 20–22 car probability table (base models + promoted ensemble + fair odds).
- ``predictions.json``: Machine-readable payload for downstream apps, bots, or dashboards.
- ``race_card.md``: Crisp human-readable Markdown race briefing with Top-5 breakdown & SHAP drivers.
- ``prediction_card.png``: High-DPI 2-panel visual card (Top-10 Contenders Probability + Model Consensus
  on left; Local Exact TreeSHAP Waterfall for the #1 Favorite on right).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PredictionExportPaths:
    """Paths written by ``export_prediction_card``."""

    output_dir: Path
    csv_path: Path
    json_path: Path
    markdown_path: Path
    figure_path: Path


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
    """Render a 2-panel race prediction card (Top-N Probs + Favorite Local SHAP)."""
    top = pred_df.head(top_n).copy().reset_index(drop=True)
    y_pos = np.arange(len(top))

    fig, axes = plt.subplots(
        1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.3, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: Promoted Ensemble Probability Bars + Base Model Markers
    ax = axes[0]
    ax.set_facecolor("white")
    probs_pct = top["ensemble_prob"].to_numpy(dtype=float) * 100.0
    bar_colors = ["#059669" if i == 0 else ("#2563EB" if i < 3 else "#64748B") for i in range(len(top))]
    bars = ax.barh(y_pos, probs_pct, color=bar_colors, alpha=0.88, height=0.64, edgecolor="#0F172A", linewidth=0.5, label="Causal-Ensemble (Promoted)")

    # Overlay base model probability markers to show consensus vs disagreement
    base_styles = [
        ("prob_heuristic", "Heuristic", "#475569", "s"),
        ("prob_plackett_luce", "Plackett-Luce", "#1D4ED8", "^"),
        ("prob_listwise_lgbm", "Listwise-LGBM", "#DC2626", "o"),
        ("prob_set_ranker", "Neural-SetRanker", "#7C3AED", "D"),
    ]
    for col, lbl, col_hex, mk in base_styles:
        if col in top.columns and top[col].notna().any():
            ax.scatter(
                top[col].to_numpy(dtype=float) * 100.0,
                y_pos,
                color=col_hex,
                marker=mk,
                s=34,
                zorder=5,
                alpha=0.85,
                edgecolors="white",
                linewidth=0.5,
                label=lbl,
            )

    labels = []
    for _, r in top.iterrows():
        grid_tag = ""
        if "grid_position" in r and pd.notna(r["grid_position"]):
            grid_tag = f" [P{int(r['grid_position'])}]"
        elif "sprint_grid_position" in r and pd.notna(r["sprint_grid_position"]):
            grid_tag = f" [SP{int(r['sprint_grid_position'])}]"
        labels.append(f"{r['driver']} ({r['team_name']}){grid_tag}")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    max_x = max(float(probs_pct.max()) * 1.32, 25.0)
    for col, _, _, _ in base_styles:
        if col in top.columns and top[col].notna().any():
            max_x = max(max_x, float(top[col].max() * 100.0) * 1.15)
    ax.set_xlim(0, min(max_x, 102.0))
    for bar, p_val in zip(bars, probs_pct):
        ax.text(
            p_val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{p_val:.1f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlabel("Calibrated Win / Pole Probability (%)")
    ax.set_title("A. Top-10 Contenders: Causal-Ensemble & Model Consensus", fontweight="bold", fontsize=10.5)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel B: Local Exact TreeSHAP Explanation for the #1 Favorite
    ax2 = axes[1]
    ax2.set_facecolor("white")
    fav_row = top.iloc[0]
    if not shap_top_favorite.empty:
        s_top = shap_top_favorite.reindex(
            shap_top_favorite.abs().sort_values(ascending=False).index[:10]
        ).iloc[::-1]
        s_colors = ["#16A34A" if v >= 0 else "#DC2626" for v in s_top.values]
        ax2.barh(s_top.index, s_top.values, color=s_colors, edgecolor="#0F172A", linewidth=0.4)
        ax2.axvline(0.0, color="#334155", linewidth=0.9)
        ax2.set_xlabel("Exact TreeSHAP Log-Odds Contribution")
        ax2.set_title(
            f"B. Why {fav_row['driver']} ({fav_row['team_name']}) Is #1 Favorite ({fav_row['ensemble_prob']*100:.1f}%)",
            fontweight="bold",
            fontsize=10.0,
        )
        ax2.tick_params(axis="y", labelsize=8.3)
        ax2.grid(axis="x", alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "SHAP unavailable for this checkpoint", ha="center", va="center")
        ax2.set_axis_off()

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.text(0.5, 0.965, subtitle, ha="center", fontsize=9.5, color="#475569")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def build_markdown_briefing(
    pred_df: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, object],
) -> str:
    """Build a crisp Markdown race-weekend prediction briefing."""
    lines = [
        f"# F1 Prediction Briefing — {metadata.get('season')} Round {metadata.get('round')}: {metadata.get('event_name')}",
        "",
        f"- **Checkpoint / Task:** `{metadata.get('task_name')}` (`{metadata.get('checkpoint')}` → `{metadata.get('target_label')}`)",
        f"- **Promoted Model:** `{metadata.get('promoted_model')}` (`{metadata.get('n_drivers')}` cars on grid)",
        f"- **Weekend Format:** `{metadata.get('event_format', 'conventional')}` | **Scenario:** `{metadata.get('scenario', 'Baseline (Actual/Forecast)')}`",
        f"- **Probability Sum Check:** `{pred_df['ensemble_prob'].sum()*100:.2f}%` | **Top-3 Combined Share:** `{pred_df['ensemble_prob'].head(3).sum()*100:.1f}%`",
        "",
        "## Top-10 Predicted Contenders",
        "",
        "| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |",
        "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, (_, r) in enumerate(pred_df.head(10).iterrows(), start=1):
        grid_str = "-"
        if "grid_position" in r and pd.notna(r["grid_position"]):
            grid_str = f"P{int(r['grid_position'])}"
        elif "sprint_grid_position" in r and pd.notna(r["sprint_grid_position"]):
            grid_str = f"SP{int(r['sprint_grid_position'])}"
        p_ens = float(r["ensemble_prob"])
        odds = f"{1.0 / max(p_ens, 1e-4):.2f}x"
        h_s = f"{float(r['prob_heuristic'])*100:.1f}%" if pd.notna(r.get("prob_heuristic")) else "-"
        pl_s = f"{float(r['prob_plackett_luce'])*100:.1f}%" if pd.notna(r.get("prob_plackett_luce")) else "-"
        lg_s = f"{float(r['prob_listwise_lgbm'])*100:.1f}%" if pd.notna(r.get("prob_listwise_lgbm")) else "-"
        sr_s = f"{float(r['prob_set_ranker'])*100:.1f}%" if pd.notna(r.get("prob_set_ranker")) else "-"
        lines.append(
            f"| {rank} | **{r['driver']}** | {r['team_name']} | {grid_str} | **{p_ens*100:.1f}%** | {odds} | {h_s} | {pl_s} | {lg_s} | {sr_s} |"
        )

    lines.extend(["", "## Key Exact TreeSHAP Drivers (Top-3 Contenders)", ""])
    for rank, (_, r) in enumerate(pred_df.head(3).iterrows(), start=1):
        drv = str(r["driver"])
        s = shap_by_driver.get(drv, pd.Series(dtype=float))
        if not s.empty:
            top3_pos = s[s > 0].sort_values(ascending=False).head(3)
            top2_neg = s[s < 0].sort_values(ascending=True).head(2)
            pos_str = ", ".join(f"`{k}` (`+{v:.2f}`)" for k, v in top3_pos.items()) or "none"
            neg_str = ", ".join(f"`{k}` (`{v:.2f}`)" for k, v in top2_neg.items()) or "none"
            lines.append(
                f"{rank}. **{drv} ({r['team_name']} — {r['ensemble_prob']*100:.1f}%)**: "
                f"Boosters: {pos_str} | Drags: {neg_str}"
            )

    lines.extend(["", "![Prediction Card](prediction_card.png)", ""])
    return "\n".join(lines)


def export_prediction_card(
    pred_df: pd.DataFrame,
    shap_by_driver: Mapping[str, pd.Series],
    metadata: Mapping[str, object],
    output_dir: Path,
) -> PredictionExportPaths:
    """Write CSV, JSON, Markdown briefing, and PNG prediction card into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "predictions.csv"
    json_path = output_dir / "predictions.json"
    md_path = output_dir / "race_card.md"
    fig_path = output_dir / "prediction_card.png"

    export_df = pred_df.copy()
    export_df["fair_odds"] = (1.0 / np.clip(export_df["ensemble_prob"].to_numpy(dtype=float), 1e-4, 1.0)).round(2)
    export_df.to_csv(csv_path, index=False)

    fav_drv = str(pred_df.iloc[0]["driver"]) if not pred_df.empty else ""
    fav_shap = shap_by_driver.get(fav_drv, pd.Series(dtype=float))

    title = f"{metadata.get('season')} R{int(metadata.get('round', 0)):02d} {metadata.get('event_name')} — {metadata.get('target_label')} ({metadata.get('checkpoint')})"
    subtitle = (
        f"Promoted Model: {metadata.get('promoted_model')} | Grid: {metadata.get('n_drivers')} cars | "
        f"Scenario: {metadata.get('scenario', 'Baseline')}"
    )
    render_prediction_card_figure(
        pred_df, fav_shap, title=title, subtitle=subtitle, output_path=fig_path
    )

    md_text = build_markdown_briefing(pred_df, shap_by_driver, metadata)
    md_path.write_text(md_text, encoding="utf-8")

    payload = {
        "metadata": dict(metadata),
        "predictions": export_df.to_dict(orient="records"),
        "top3_shap": {
            drv: {k: round(float(v), 4) for k, v in s.reindex(s.abs().sort_values(ascending=False).index[:8]).items()}
            for drv, s in shap_by_driver.items()
            if drv in set(pred_df["driver"].head(3))
        },
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    return PredictionExportPaths(
        output_dir=output_dir,
        csv_path=csv_path,
        json_path=json_path,
        markdown_path=md_path,
        figure_path=fig_path,
    )
