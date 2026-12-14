#!/usr/bin/env python3
"""Run Phase 7: Strictly isolated Cybersecurity RWA and separate SOXL research module."""

from __future__ import annotations

import json

from crypto_assistant_v1.rwa.cybersecurity import run_phase7_rwa_research


def main() -> None:
    rep = run_phase7_rwa_research()
    print(
        json.dumps(
            {
                "strictly_isolated_from_core_btc_eth_sol": rep["strictly_isolated_from_core_btc_eth_sol"],
                "okx_instrument_verification": {
                    k: {
                        "okx_listed_verified": v["okx_listed_verified"],
                        "live_instrument_count": v["live_instrument_count"],
                    }
                    for k, v in rep["okx_instrument_verification"]["tickers"].items()
                },
                "other_equity_linked_spotted_on_okx": len(
                    rep["okx_instrument_verification"]["other_equity_linked_spotted_on_okx"]
                ),
                "cyber_equities_loaded": [
                    k for k, v in rep["cybersecurity_sector_module"]["equities"].items() if v.get("available")
                ],
                "soxl_loaded": rep["separate_soxl_module"]["soxl_underlying_stats"].get("available"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
