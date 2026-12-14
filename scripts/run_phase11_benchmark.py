"""CLI runner: Execute full Phase 11 upstream reproduction, 10,000 USDT benchmark, robustness suite,
prospective challenger freezing, and Chinese report generation (100% offline/sandboxed once data is fetched).
"""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase11.pipeline import run_phase11_full_benchmark
from crypto_assistant_v1.phase11.report_zh import generate_phase11_final_report_zh
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    bundle = run_phase11_full_benchmark(cfg)
    rep_path = generate_phase11_final_report_zh()
    print(
        json.dumps(
            {
                "status": "PHASE_11_BENCHMARK_COMPLETED",
                "selection_counts": bundle["selection"]["counts_by_status"],
                "eligible_challengers": bundle["integration_verdicts"]["eligible_prospective_challengers_integrated"],
                "ranking_preview": [
                    {
                        "rank": r["rank"],
                        "strategy_id": r["strategy_id"],
                        "status": r["selection_status"],
                        "net_pnl_10k_usdt": r["net_pnl_per_10k_usdt"],
                        "max_dd_pct": r["max_drawdown_pct"],
                        "sharpe": r["annualized_sharpe"],
                    }
                    for r in bundle["ranking"]
                ],
                "report_zh": str(rep_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
