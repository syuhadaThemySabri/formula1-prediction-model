"""Ergonomic short CLI wrapper (`f1` / `.\\f1`) for the F1 2027 Prediction System.

Examples:
    .\\f1 pre 1                      # 2027 R01 Australian GP (Pre-Weekend Pole + Win)
    .\\f1 pre 6 monaco               # 2027 R06 Monaco GP (fuzzy circuit/city match)
    .\\f1 live 1                     # Live 2027 R01 (auto-ingest + latest checkpoint)
    .\\f1 retrain 2027               # Pull completed 2027 races + update Bayesian + fast retrain
    .\\f1 replay 2026 2              # Replay 2026 R02 Chinese GP (latest checkpoint)
    .\\f1 replay 2026 2 all          # Replay all 6 checkpoints of a Sprint Weekend
    .\\f1 replay 2026 1 -p RUS:+10 -w  # What-If: +10 PU grid penalty + Wet Race
    .\\f1 circuits                   # List supported short circuit keys
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

from f1_predictor.predict_2027 import EXT_DIR, main as predict_main

TASK_ALIASES: dict[str, str] = {
    "auto": "auto",
    "all": "all",
    "cp0-pole": "CP-0_main_pole",
    "cp0-win": "CP-0_main_win",
    "sp": "CP-S1_sprint_pole",
    "s1": "CP-S1_sprint_pole",
    "sprint-pole": "CP-S1_sprint_pole",
    "sw": "CP-S2_sprint_win",
    "s2": "CP-S2_sprint_win",
    "sprint-win": "CP-S2_sprint_win",
    "q": "CP-Q_main_pole",
    "cpq": "CP-Q_main_pole",
    "pole": "CP-Q_main_pole",
    "r": "CP-R_main_win",
    "cpr": "CP-R_main_win",
    "win": "CP-R_main_win",
    "race": "CP-R_main_win",
}


def resolve_task_alias(task: str) -> str:
    """Resolve short task aliases (e.g. ``win``, ``pole``, ``sp``, ``sw``) to canonical task names."""
    key = task.strip().lower()
    if key in TASK_ALIASES:
        return TASK_ALIASES[key]
    return task.strip()


def resolve_circuit_name(query: str, circuits_csv: Path | None = None) -> str:
    """Fuzzy-match a short circuit/city/country token (e.g. ``monaco``, ``monza``, ``australia``)
    to its canonical ``event_name`` in ``data/external/circuits.csv``.
    """
    path = circuits_csv or (EXT_DIR / "circuits.csv")
    df = pd.read_csv(path)
    q = query.strip().lower()
    if not q:
        return "Australian Grand Prix"

    # Prefer active 2026/2027 calendar circuits on ties
    df = df.sort_values("is_2026_calendar", ascending=False).reset_index(drop=True)

    # 1. Exact match on circuit_key, event_name, location, or country
    for col in ("circuit_key", "event_name", "location", "country"):
        exact = df.loc[df[col].astype(str).str.lower() == q]
        if not exact.empty:
            return str(exact.iloc[0]["event_name"])

    # 2. Substring match across key metadata fields
    for col in ("circuit_key", "event_name", "location", "country"):
        sub = df.loc[df[col].astype(str).str.lower().str.contains(q, regex=False, na=False)]
        if not sub.empty:
            return str(sub.iloc[0]["event_name"])

    valid_keys = ", ".join(df.loc[df["is_2026_calendar"] == True, "circuit_key"].tolist())
    raise ValueError(f"Circuit '{query}' not found in circuits.csv. Try one of: {valid_keys}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="f1",
        description="Short CLI for the F1 2027 Probabilistic Predictor",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. pre <round> [circuit]
    p_pre = sub.add_parser("pre", help="2027 Pre-Weekend forecast (Post-Moderate Reset, 22 cars)")
    p_pre.add_argument("round", type=int, nargs="?", default=1, help="2027 round number (default: 1)")
    p_pre.add_argument("circuit", type=str, nargs="?", default="australia", help="Circuit/city/country (e.g. australia, monaco, monza)")
    p_pre.add_argument("-t", "--task", type=str, default="all", help="Task (all, cp0-pole, cp0-win)")
    p_pre.add_argument("--sprint", action="store_true", help="Mark as Sprint Weekend")
    p_pre.add_argument("-w", "--wet", action="store_true", help="Simulate wet forecast")
    p_pre.add_argument("-o", "--out", type=Path, default=None, help="Custom output directory")

    # 2. live <round> [season]
    p_live = sub.add_parser("live", help="Weekly live 2027 ingest + update + predict")
    p_live.add_argument("round", type=int, help="Target round number (e.g. 1)")
    p_live.add_argument("season", type=int, nargs="?", default=2027, help="Season year (default: 2027)")
    p_live.add_argument("-t", "--task", type=str, default="auto", help="Task alias (auto, all, pole, win, sp, sw)")
    p_live.add_argument("-p", "--penalty", nargs="*", default=None, help="Grid penalties, e.g. VER:+5 RUS:+10")
    p_live.add_argument("-w", "--wet", action="store_true", help="Simulate wet weather")
    p_live.add_argument("-r", "--retrain", action="store_true", help="Also run fast causal retrain on prior rounds")
    p_live.add_argument("-o", "--out", type=Path, default=None, help="Custom output directory")

    # 3. retrain [season]
    p_ret = sub.add_parser("retrain", help="Post-race weekly ingest + Bayesian update + fast model retrain")
    p_ret.add_argument("season", type=int, nargs="?", default=2027, help="Season year to ingest & retrain through (default: 2027)")
    p_ret.add_argument("--skip-ingest", action="store_true", help="Refit models using existing local Gold data without network calls")
    p_ret.add_argument("-b", "--bundle", type=Path, default=None, help="Custom bundle output path")

    # 4. replay <season> <round> [task]
    p_rep = sub.add_parser("replay", help="Replay any ingested race weekend + What-If scenarios")
    p_rep.add_argument("season", type=int, help="Season year (e.g. 2026)")
    p_rep.add_argument("round", type=int, help="Round number (e.g. 1 or 2)")
    p_rep.add_argument("task", type=str, nargs="?", default="auto", help="Task alias (auto, all, pole, win, sp, sw)")
    p_rep.add_argument("-p", "--penalty", nargs="*", default=None, help="Grid penalties, e.g. RUS:+10 VER:+5")
    p_rep.add_argument("-w", "--wet", action="store_true", help="Simulate wet weather")
    p_rep.add_argument("-o", "--out", type=Path, default=None, help="Custom output directory")

    # 5. strategy <season> <round> [circuit]
    p_str = sub.add_parser("strategy", help="Pit stop strategy, tyre stints, race pace & quali lap-time briefing")
    p_str.add_argument("season", type=int, help="Season year (e.g. 2026 or 2027)")
    p_str.add_argument("round", type=int, help="Round number (e.g. 1 or 2)")
    p_str.add_argument("circuit", type=str, nargs="?", default="australia", help="Circuit key for pre-season 2027 rounds")
    p_str.add_argument("-p", "--penalty", nargs="*", default=None, help="Grid penalties, e.g. RUS:+10")
    p_str.add_argument("-w", "--wet", action="store_true", help="Simulate wet race strategy")
    p_str.add_argument("-o", "--out", type=Path, default=None, help="Custom output directory")

    # 6. circuits
    sub.add_parser("circuits", help="List available short circuit keys for `f1 pre`")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "circuits":
        df = pd.read_csv(EXT_DIR / "circuits.csv")
        cal = df.loc[df["is_2026_calendar"] == True, ["circuit_key", "event_name", "location", "overtaking_difficulty"]]
        print(cal.to_string(index=False))
        return 0

    forward: list[str] = []
    if args.cmd == "pre":
        event_name = resolve_circuit_name(args.circuit)
        forward = [
            "--mode", "pre-season-2027",
            "--round", str(args.round),
            "--event", event_name,
            "--task", resolve_task_alias(args.task),
        ]
        if args.sprint:
            forward.append("--sprint")
        if args.wet:
            forward.append("--force-wet")
        if args.out is not None:
            forward.extend(["--output-dir", str(args.out)])

    elif args.cmd == "live":
        forward = [
            "--mode", "live",
            "--season", str(args.season),
            "--round", str(args.round),
            "--task", resolve_task_alias(args.task),
        ]
        if args.penalty:
            forward.extend(["--grid-penalty", *args.penalty])
        if args.wet:
            forward.append("--force-wet")
        if args.retrain:
            forward.append("--retrain")
        if args.out is not None:
            forward.extend(["--output-dir", str(args.out)])

    elif args.cmd == "retrain":
        forward = [
            "--mode", "retrain",
            "--season", str(args.season),
        ]
        if args.skip_ingest:
            forward.append("--skip-ingest")
        if args.bundle is not None:
            forward.extend(["--bundle", str(args.bundle)])

    elif args.cmd == "replay":
        forward = [
            "--mode", "replay",
            "--season", str(args.season),
            "--round", str(args.round),
            "--task", resolve_task_alias(args.task),
        ]
        if args.penalty:
            forward.extend(["--grid-penalty", *args.penalty])
        if args.wet:
            forward.append("--force-wet")
        if args.out is not None:
            forward.extend(["--output-dir", str(args.out)])

    elif args.cmd == "strategy":
        event_name = resolve_circuit_name(args.circuit)
        forward = [
            "--mode", "strategy",
            "--season", str(args.season),
            "--round", str(args.round),
            "--event", event_name,
        ]
        if args.penalty:
            forward.extend(["--grid-penalty", *args.penalty])
        if args.wet:
            forward.append("--force-wet")
        if args.out is not None:
            forward.extend(["--output-dir", str(args.out)])

    predict_main(forward)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
