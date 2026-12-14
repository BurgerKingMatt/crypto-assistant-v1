"""macOS LaunchAgent entry point: Idempotent V1 paper inference + synchronized Cohort G refresh + Phase 10 cohorts + dynamic reporting."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.ops_service import run_idempotent_paper_ops_cycle
from crypto_assistant_v1.phase10.microstructure_extended import collect_synchronized_orderbook_refresh
from crypto_assistant_v1.phase10.prospective_cohorts import run_phase10_prospective_cohort_cycle
from crypto_assistant_v1.phase10a.dynamic_reporting import run_dynamic_performance_refresh
from crypto_assistant_v1.phase10b.live_ops import run_phase10b_live_portfolio_and_dashboard_cycle
from crypto_assistant_v1.safety import assert_safety_contract, redact_secrets


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    v1_res = run_idempotent_paper_ops_cycle(cfg)
    if v1_res.get("status") == "SKIPPED_LOCK_HELD":
        print(json.dumps({"v1_paper_ops": v1_res, "phase10_cohorts": {"status": "SKIPPED_LOCK_HELD"}}, indent=2, ensure_ascii=False))
        return
    # Strictly freeze new cohort rows ONLY when V1 cycle genuinely executed on a fresh confirmed bar;
    # on duplicate-bar runs (`OK_DUPLICATE_PREVENTED_RECONCILE_ONLY`) or degraded preflight, run reconcile-only!
    freeze_cohorts = v1_res.get("status") == "OK_CYCLE_EXECUTED"

    # Phase 10A Section 3: Synchronized pre-inference L2 orderbook refresh executes AFTER cohort reconciliation
    # and BEFORE capturing causal freeze_now_dt, resolving Cohort G's 300s-vs-180s mismatch without relaxing 180s!
    pre_hook = (lambda: collect_synchronized_orderbook_refresh(cfg)) if freeze_cohorts else None
    coh_res = run_phase10_prospective_cohort_cycle(cfg, freeze_new=freeze_cohorts, pre_freeze_hook=pre_hook)
    sync_ob_res = coh_res.get("pre_freeze_sync_result")

    # Phase 10A Section 6: Dynamic prospective performance & validation refresh (exception-safe)
    dyn_summary = None
    try:
        dyn = run_dynamic_performance_refresh(cfg)
        dyn_summary = {
            "status": "OK",
            "refreshed_at_utc": dyn.get("refreshed_at_utc"),
            "overall_verdict": (dyn.get("governance_guards") or {}).get("overall_profitability_verdict"),
            "v1_short_promoted": (dyn.get("governance_guards") or {}).get("v1_short_strategy_promoted"),
            "cohort_h_disabled": (dyn.get("governance_guards") or {}).get("cohort_h_disabled"),
        }
    except Exception as exc:
        dyn_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Phase 10B: Capital-constrained paper portfolios admission, settlement & rolling dashboard refresh (exception-safe)
    p10b_summary = None
    try:
        p10b = run_phase10b_live_portfolio_and_dashboard_cycle(cfg)
        p10b_summary = {
            "status": p10b.get("status"),
            "recorded_at_utc": p10b.get("recorded_at_utc"),
            "newly_recorded_prospective_admissions": p10b.get("newly_recorded_prospective_admissions"),
            "newly_recorded_prospective_settlements": p10b.get("newly_recorded_prospective_settlements"),
            "ledger_integrity": (p10b.get("portfolio_ledger_integrity") or {}).get("status"),
            "overall_profitability_verdict": p10b.get("overall_profitability_verdict"),
        }
    except Exception as exc:
        p10b_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    print(
        json.dumps(
            {
                "v1_paper_ops": v1_res,
                "cohort_g_sync_orderbook_refresh": sync_ob_res,
                "phase10_cohorts": coh_res,
                "dynamic_performance_refresh": dyn_summary,
                "phase10b_capital_constrained_portfolios": p10b_summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
