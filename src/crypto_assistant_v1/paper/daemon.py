"""Continuous paper-only operational daemon for CRYPTO_ASSISTANT_V1."""

from __future__ import annotations

import argparse
import json
import time

from crypto_assistant_v1.paper.runner import run_paper_cycle
from crypto_assistant_v1.safety import assert_safety_contract


def run_paper_daemon(cycles: int = 1, interval_seconds: int = 900) -> list[dict]:
    """Run N prospective paper research cycles spaced by interval_seconds (PAPER_RESEARCH_ONLY)."""
    assert_safety_contract()
    reports = []
    for i in range(cycles):
        rep = run_paper_cycle()
        reports.append(rep)
        print(
            json.dumps(
                {
                    "cycle": i + 1,
                    "cycle_at_utc": rep["cycle_at_utc"],
                    "frozen_count": rep["frozen_count"],
                    "reconciled_count": rep["reconciled_count"],
                    "ledger_integrity": rep["ledger_integrity"]["status"],
                },
                ensure_ascii=False,
            )
        )
        if i + 1 < cycles:
            time.sleep(interval_seconds)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="CRYPTO_ASSISTANT_V1 Paper Research Daemon (PAPER_RESEARCH_ONLY)")
    parser.add_argument("--cycles", type=int, default=1, help="Number of cycles to run (default: 1)")
    parser.add_argument("--interval-seconds", type=int, default=900, help="Sleep seconds between cycles")
    args = parser.parse_args()
    run_paper_daemon(cycles=args.cycles, interval_seconds=args.interval_seconds)


if __name__ == "__main__":
    main()
