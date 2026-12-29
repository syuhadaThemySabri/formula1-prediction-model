"""Rate-limit-friendly resumable historical backfill helper (2018–2026).

Usage (from project root using isolated venv):
    .\\.venv\\Scripts\\python.exe scripts/backfill_history.py --mode fast-results
    .\\.venv\\Scripts\\python.exe scripts/backfill_history.py --mode full-openf1 --seasons 2026 2025 2024 2023
    .\\.venv\\Scripts\\python.exe scripts/backfill_history.py --mode full-mirror --seasons 2022 2021

All steps are incremental and atomically flush after every round, so interrupting
and re-running resumes cleanly from the last completed round.
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

from f1_predictor.data.ingest import ingest_seasons


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable historical F1 backfill utility.")
    parser.add_argument(
        "--mode",
        choices=["fast-results", "full-openf1", "full-mirror"],
        required=True,
        help=(
            "fast-results: Jolpica/Ergast Q/S/R results only; "
            "full-openf1: complete FP/SQ/S/Q/R laps+weather via OpenF1 (2023-2026); "
            "full-mirror: complete FP/S/Q/R laps+weather via Fast-F1 mirror (2021-2022)."
        ),
    )
    parser.add_argument("--seasons", type=int, nargs="+", default=None)
    parser.add_argument("--rounds", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("fastf1").setLevel(logging.WARNING)

    if args.mode == "fast-results":
        seasons = args.seasons or [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
        summary = ingest_seasons(
            seasons,
            raw_dir="data/raw",
            cache_dir="data/cache",
            rounds=args.rounds,
            sessions_filter=["Q", "S", "R"],
            source="fastf1",
            results_only=True,
            request_delay_sec=0.1,
        )
    elif args.mode == "full-openf1":
        seasons = args.seasons or [2026, 2025, 2024, 2023]
        summary = ingest_seasons(
            seasons,
            raw_dir="data/raw",
            cache_dir="data/cache",
            rounds=args.rounds,
            source="openf1",
            request_delay_sec=0.0,
        )
    else:
        seasons = args.seasons or [2022, 2021]
        summary = ingest_seasons(
            seasons,
            raw_dir="data/raw",
            cache_dir="data/cache",
            rounds=args.rounds,
            source="fastf1",
            request_delay_sec=0.2,
        )

    logging.info(
        "Backfill complete | ingested=%d | skipped_existing=%d | failed=%d",
        len(summary.sessions_ingested),
        len(summary.sessions_skipped_existing),
        len(summary.sessions_failed),
    )
    return 1 if summary.sessions_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
