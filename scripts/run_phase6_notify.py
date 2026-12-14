#!/usr/bin/env python3
"""Run Phase 6: Evaluate notification evidence/risk gates and emit Chinese summary & dry-run outbox."""

from __future__ import annotations

import json

from crypto_assistant_v1.notifications.telegram import run_phase6_notifications


def main() -> None:
    rep = run_phase6_notifications()
    print(
        json.dumps(
            {
                "delivery_mode": rep["delivery_mode"],
                "oos_backtest_gate_passed": rep["oos_backtest_gate_passed"],
                "signals_evaluated": rep["signals_evaluated"],
                "actionable_alerts_emitted": rep["actionable_alerts_emitted"],
                "signals_rejected_by_gate": rep["signals_rejected_by_gate"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print("\n--- SAMPLE SIGNAL (ZH) ---")
    if rep["sample_formatted_signal_zh"]:
        print(rep["sample_formatted_signal_zh"][0])
    print("\n--- DAILY SUMMARY (ZH) ---")
    print(rep["daily_summary_zh"])


if __name__ == "__main__":
    main()
