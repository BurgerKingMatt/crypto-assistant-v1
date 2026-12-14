#!/usr/bin/env python3
"""Run Phase 2: External market intelligence ingestion, lag-alignment, and Gemini review."""

from __future__ import annotations

import json

from crypto_assistant_v1.intelligence.pipeline import run_phase2_intelligence


def main() -> None:
    report = run_phase2_intelligence()
    print(
        json.dumps(
            {
                "fred_series_loaded": report["fred_series_loaded"],
                "yahoo_series_loaded": report["yahoo_series_loaded"],
                "macro_panel_rows": report["macro_panel_rows"],
                "event_stats": report["event_stats"],
                "events_by_category": report["events_by_category"],
                "gemini_review": report["gemini_review"],
                "fetch_log_summary": report["fetch_log_summary"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
