"""Phase 9 Runner Part 3: Challengers (A–N), 5 Baselines, Unseen OOT Validation & Execution/Exit Research."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.challengers import run_phase9_challenger_research
from crypto_assistant_v1.phase9.execution_exits import run_phase9_execution_exit_research
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    chal = run_phase9_challenger_research(cfg)
    print("=== CHALLENGER RESEARCH SUMMARY ===")
    print(json.dumps(chal["multiple_testing_family_summary"], indent=2, ensure_ascii=False))
    for code, rec in chal["challengers"].items():
        if not rec["historical_backtest_attempted"]:
            print(f"  {code}: {rec['verdict']}")
        else:
            d = rec["dev_evaluation"]
            o = rec["unseen_oot_2025h2_evaluation"]
            o_str = (
                f"OOT net={o['net_profit_usdt']:+.1f}, sh={o['sharpe_ratio']:+.2f}, tr={o['trade_count']}, q={o['bh_fdr_q']:.3f}, dsr={o['deflated_sharpe_ratio']:.3f}"
                if o
                else "OOT=BLOCKED_LIMITED_HISTORY"
            )
            print(
                f"  {code}: DEV net={d['net_profit_usdt']:+.1f}, sh={d['sharpe_ratio']:+.2f}, tr={d['trade_count']}, q={d['bh_fdr_q']:.3f} | {o_str} => {rec['verdict']}"
            )

    ex = run_phase9_execution_exit_research(cfg)
    print("\n=== EXECUTION & EXIT SUMMARY ===")
    print("Intrabar phantom optimism bias (USDT):", ex["intrabar_ordering_audit"]["phantom_optimism_pnl_bias_usdt"])
    for item in ex["trade_abstention_ev_threshold_sweep"]:
        print(
            f"  {item['policy']}: tr={item['trade_count']}, net={item['net_profit_usdt']:+.1f}, sh={item['sharpe_ratio']:+.2f}, mdd={item['max_drawdown_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
