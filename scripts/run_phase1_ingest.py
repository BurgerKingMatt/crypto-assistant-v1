#!/usr/bin/env python3
"""Run Phase 1: Official public market data ingestion and multi-exchange verification."""

from __future__ import annotations

import json

from crypto_assistant_v1.data.ingestion import run_phase1_ingestion


def main() -> None:
    report = run_phase1_ingestion()
    print(
        json.dumps(
            {
                "overall_status": report["quality_summary"],
                "api_audit_stats": report["api_audit_stats"],
                "cross_exchange_verification": {
                    sym: {
                        "binance_spot_bps": v["binance_spot_live"].get("diff_bps"),
                        "binance_perp_bps": v["binance_perp_live"].get("diff_bps"),
                        "bybit_spot_bps": v["bybit_spot_live"].get("diff_bps"),
                        "bybit_perp_bps": v["bybit_perp_live"].get("diff_bps"),
                        "binance_1h_overlap": v["binance_spot_1h_history"].get("overlap_bars"),
                        "bybit_1h_overlap": v["bybit_spot_1h_history"].get("overlap_bars"),
                    }
                    for sym, v in report["cross_exchange_verification"].items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
