#!/usr/bin/env python3
"""Run Phase 3 (Quantitative Modelling) and Phase 4 (Purged Walk-Forward Backtesting & Profitability)."""

from __future__ import annotations

import json

from crypto_assistant_v1.models.training import run_phase3_and_phase4_research


def main() -> None:
    res = run_phase3_and_phase4_research()
    p3 = res["phase3"]
    p4 = res["phase4"]
    print(
        json.dumps(
            {
                "phase3_horizons_evaluated": list(p3["horizons"].keys()),
                "saved_model_artifacts": list(p3["saved_model_artifacts"].keys()),
                "primary_evaluated_horizon": p4["primary_evaluated_horizon"],
                "overall_profitability_verdict": p4["overall_profitability_verdict"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
