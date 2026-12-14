#!/usr/bin/env python3
"""Print concise structured summaries of all generated phase artifacts for reporting & auditing."""

from __future__ import annotations

import json
from pathlib import Path

from crypto_assistant_v1.safety import PROJECT_ROOT


def _load(rel: str) -> dict:
    p = PROJECT_ROOT / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    p1 = _load("data/core/quality_report.json")
    p2 = _load("data/intelligence/intelligence_report.json")
    p3 = _load("artifacts/models/phase3_modeling_report.json")
    p4 = _load("artifacts/backtest/phase4_backtest_report.json")
    p5 = _load("artifacts/paper/latest_paper_cycle_report.json")
    p6 = _load("artifacts/notifications/phase6_notification_report.json")
    p7 = _load("artifacts/rwa/phase7_rwa_report.json")

    print("=== PHASE 1 ===")
    print(json.dumps(p1.get("quality_summary", {}), indent=2))
    print(json.dumps(p1.get("api_audit_stats", {}), indent=2))

    print("\n=== PHASE 2 ===")
    print(json.dumps(p2.get("event_stats", {}), indent=2))
    print(json.dumps(p2.get("gemini_review", {}), indent=2, ensure_ascii=False))

    print("\n=== PHASE 3 (WF OOS ENSEMBLE BY HORIZON & ASSET) ===")
    for h, sym_map in p3.get("horizons", {}).items():
        for sym, rep in sym_map.items():
            ens = rep.get("family_directional_metrics", {}).get("calibrated_ensemble", {})
            ltp = rep.get("barrier_and_tp_before_sl_metrics", {}).get("long_tp_before_sl_cal", {})
            ex = rep.get("executable_signal_post_cost_summary", {})
            print(
                f"  {h:3s} {sym}: n={ens.get('n_samples')} acc={ens.get('directional_accuracy')} "
                f"auc={ens.get('roc_auc')} ece={ens.get('ece')} brier={ens.get('brier_score')} "
                f"bss={ens.get('brier_skill_score')} | ltp_ece={ltp.get('ece')} | "
                f"sigs={ex.get('n_signals')} mean_net_bps={ex.get('mean_net_return_bps')}"
            )

    print("\n=== PHASE 4 (WF OOS BACKTEST @ 50,000 USDT) ===")
    for h, lmap in p4.get("walk_forward_oos_by_horizon_and_leverage", {}).items():
        for k, m in lmap.items():
            ci = m.get("bootstrap_95_ci", {}).get("daily_pnl_ci95_usdt")
            print(
                f"  {h:3s} {k:8s}: net={m.get('net_profit_usdt'):+9.2f} roi={m.get('roi_pct'):+6.2f}% "
                f"avg_d={m.get('avg_daily_pnl_usdt'):+7.2f} med_d={m.get('median_daily_pnl_usdt'):+7.2f} "
                f"mdd={m.get('max_drawdown_pct'):5.2f}% sh={m.get('sharpe_ratio'):+6.3f} pf={m.get('profit_factor'):5.3f} "
                f"tr={m.get('trade_count'):3d} liq={m.get('liquidation_count')} ci95={ci} -> {m.get('oos_strategy_verdict')}"
            )

    print("\n=== PHASE 4 (UNTOUCHED 25% HOLDOUT @ 50,000 USDT) ===")
    for h, lmap in p4.get("untouched_holdout_oos_verification", {}).items():
        for k, m in lmap.items():
            print(
                f"  {h:3s} {k:8s}: net={m.get('net_profit_usdt'):+9.2f} roi={m.get('roi_pct'):+6.2f}% "
                f"mdd={m.get('max_drawdown_pct'):5.2f}% sh={m.get('sharpe_ratio'):+6.3f} tr={m.get('trade_count'):3d} "
                f"-> {m.get('oos_strategy_verdict')}"
            )

    print("\n=== PHASE 4 (STRESS TESTS UNAUTHORIZED) ===")
    for k, m in p4.get("high_leverage_risk_stress_tests_unauthorized", {}).items():
        print(
            f"  {k}: net={m.get('net_profit_usdt'):+9.2f} mdd={m.get('max_drawdown_pct'):5.2f}% "
            f"liq={m.get('liquidation_count')} ruin={m.get('bootstrap_95_ci', {}).get('mc_ruin_prob_180d_dd30')}"
        )

    print("\n=== PHASE 4 (CAPITAL MATRIX @ PRIMARY HORIZON) ===")
    for cap, lmap in p4.get("capital_scenario_200_usdt_matrix", {}).items():
        for k in ("spot_1x", "perp_1x", "perp_2x", "perp_3x", "perp_5x"):
            m = lmap.get(k, {})
            if not m:
                continue
            t200 = m.get("target_200_usdt_daily_evaluation", {})
            print(
                f"  {cap:12s} {k:8s}: avg_d={m.get('avg_daily_pnl_usdt'):+8.2f} "
                f"mdd={m.get('max_drawdown_pct'):5.2f}% liq={m.get('liquidation_count')} "
                f"min_cap_pt={t200.get('implied_min_capital_point_estimate_usdt')} "
                f"min_cap_ci95={t200.get('implied_min_capital_ci95_lower_usdt')}"
            )

    print("\n=== PHASE 5 & 6 ===")
    print("P5:", json.dumps(p5.get("prospective_performance", {}), indent=2))
    print("P6:", json.dumps({k: p6.get(k) for k in ("delivery_mode", "oos_backtest_gate_passed", "signals_evaluated", "actionable_alerts_emitted", "signals_rejected_by_gate")}, indent=2))

    print("\n=== PHASE 7 ===")
    print("P7 isolated:", p7.get("strictly_isolated_from_core_btc_eth_sol"), "mixed:", p7.get("core_training_data_mixed"))


if __name__ == "__main__":
    main()
