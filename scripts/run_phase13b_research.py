"""Run Phase 13B All-Regime Historical Research & Benchmarking Pipeline."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase13b.pipeline import run_phase13b_historical_research
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    res = run_phase13b_historical_research(cfg)
    print(
        json.dumps(
            {
                "phase": res["phase"],
                "total_strategies_evaluated": res["total_strategies_evaluated"],
                "qualifying_retrospective_candidates": res["qualifying_retrospective_candidates"],
                "preregistration_sha256": res["preregistration_sha256"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
