#!/usr/bin/env python3
"""Run Phase 5: Freeze prospective paper predictions and reconcile matured outcomes."""

from __future__ import annotations

import argparse
import json

from crypto_assistant_v1.paper.runner import run_paper_cycle


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one live prospective paper research cycle")
    parser.add_argument("--offline", action="store_true", help="Use local cached data only (dry-test mode)")
    args = parser.parse_args()
    rep = run_paper_cycle(offline_replay_safe=args.offline)
    print(
        json.dumps(
            {
                "cycle_at_utc": rep["cycle_at_utc"],
                "frozen_count": rep["frozen_count"],
                "reconciled_count": rep["reconciled_count"],
                "ledger_integrity": rep["ledger_integrity"],
                "prospective_performance": rep["prospective_performance"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
