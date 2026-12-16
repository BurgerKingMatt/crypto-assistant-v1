"""macOS LaunchAgent entry point: Idempotent V1 paper inference + synchronized Cohort G refresh + Phase 10 cohorts + dynamic reporting."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config, utc_now
from crypto_assistant_v1.notifications.bilingual_ux import (
    render_bilingual_signal_notification,
    render_bilingual_system_alert,
)
from crypto_assistant_v1.notifications.wechat_serverchan import (
    ServerChanWeChatNotifier,
    dispatch_phase10b_settlement_alerts,
    dispatch_phase12a_immediate_signal_alerts,
    dispatch_phase13a_immediate_alerts,
    dispatch_phase13b_immediate_alerts,
    dispatch_phase14b_separate_research_signals,
)
from crypto_assistant_v1.phase9.ops_service import run_idempotent_paper_ops_cycle
from crypto_assistant_v1.phase10.microstructure_extended import collect_synchronized_orderbook_refresh
from crypto_assistant_v1.phase10.prospective_cohorts import run_phase10_prospective_cohort_cycle
from crypto_assistant_v1.phase10a.dynamic_reporting import run_dynamic_performance_refresh
from crypto_assistant_v1.phase10b.live_ops import run_phase10b_live_portfolio_and_dashboard_cycle
from crypto_assistant_v1.phase11.prospective_adapters import run_phase11_prospective_paper_cycle
from crypto_assistant_v1.phase12.signal_engine import run_phase12_live_signal_and_reporting_cycle
from crypto_assistant_v1.phase13a.live_paper_engine import run_phase13a_live_paper_cycle
from crypto_assistant_v1.phase13b.live_paper_engine import run_phase13b_live_paper_cycle
from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import run_phase13bc_7sleeve_live_cycle
from crypto_assistant_v1.phase14.live_10x_paper_engine import run_phase14_10x_live_paper_cycle
from crypto_assistant_v1.phase14b.live_phase14b_paper_engine import run_phase14b_live_paper_cycle
from crypto_assistant_v1.phase14c.prospective_validation import run_phase14c_live_validation_cycle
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

    # Phase 11: Isolated prospective paper challengers (exception-safe, zero shared capital with V1/Phase 10)
    p11_summary = None
    wx_event_receipts = []
    try:
        p11 = run_phase11_prospective_paper_cycle(cfg)
        p11_summary = {
            "status": p11.get("status") or p11.get("phase", "OK"),
            "ledger_integrity": (p11.get("ledger_integrity") or {}).get("status"),
            "new_signals_frozen": p11.get("new_signals_frozen_this_cycle", 0),
        }
        wx_notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=False)
        for ns in p11.get("new_signals", []):
            # Notify strictly on genuine directional/exposure transitions (bilingual UX, zero raw internal IDs!)
            if ns.get("state_changed"):
                sig = ns.get("signal") or {}
                sig_act = str(sig.get("signal_action", "NO_ACTION")).upper()
                if "LONG" in sig_act:
                    mapped_act = "OPEN_LONG"
                elif "SHORT" in sig_act:
                    mapped_act = "OPEN_SHORT"
                elif "FLAT" in sig_act or "CLOSE" in sig_act:
                    mapped_act = "CLOSE_SHORT" if "SHORT" in str(sig.get("previous_side", "")).upper() else "CLOSE_LONG"
                else:
                    mapped_act = "NO_ACTION"
                ttl, body = render_bilingual_signal_notification(
                    [
                        {
                            "channel": "INDEPENDENT_STRATEGY_EVENT",
                            "notification_severity": "HIGH",
                            "instrument": str(sig.get("instrument", "BTC-USDT")),
                            "exchange": "OKX",
                            "action": mapped_act,
                            "observed_price": sig.get("observed_price"),
                            "entry_reference": sig.get("entry_reference"),
                            "stop_loss": sig.get("stop_loss"),
                            "take_profit": sig.get("take_profit"),
                            "prediction_horizon": str(sig.get("horizon", "1d")),
                            "signal_timestamp_utc": sig.get("bar_close_utc"),
                            "market_regime": str(sig.get("market_regime", "UNKNOWN")),
                            "strategy_id": ns["strategy_id"],
                            "risk_level": "MEDIUM",
                        }
                    ]
                )
                wx_event_receipts.append(
                    wx_notifier.send_markdown(
                        ttl,
                        body,
                        category="research_signal",
                        dedup_key=f"p11_sig:{ns['event_id']}",
                        metadata={"strategy_id": ns["strategy_id"], "signal_action": sig_act, "bar_close_utc": sig.get("bar_close_utc")},
                    )
                )
    except Exception as exc:
        p11_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 10B settlement notifications (immediate STOP_LOSS / TAKE_PROFIT / settlement pushes!)
    try:
        if p10b_summary and int(p10b_summary.get("newly_recorded_prospective_settlements") or 0) > 0:
            rec_ts = str(p10b_summary.get("recorded_at_utc") or "")
            wx_event_receipts.extend(dispatch_phase10b_settlement_alerts(cfg, rec_ts, dry_run=False))
    except Exception as exc:
        wx_event_receipts.append({"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")})

    # Independent try/except for Phase 13A historically profitable Phase 12 candidate live paper execution
    # Runs BEFORE Phase 12 unified signals so CRYPTO_SIGNALS.json & PORTFOLIO_STATUS.json reflect freshest state!
    p13a_summary = None
    try:
        p13a = run_phase13a_live_paper_cycle(cfg)
        p13a_summary = {
            "status": p13a.get("status"),
            "updated_at_utc": p13a.get("updated_at_utc"),
            "strategies_count": p13a.get("strategies_count"),
            "open_positions": p13a.get("total_open_positions_across_isolated_accounts"),
            "newly_emitted_events": p13a.get("newly_emitted_events_count"),
            "ledger_integrity": (p13a.get("ledger_integrity") or {}).get("status"),
        }
        wx_event_receipts.extend(dispatch_phase13a_immediate_alerts(cfg, p13a, dry_run=False))
    except Exception as exc:
        p13a_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 13B all-regime qualifying challengers & adaptive portfolios
    p13b_summary = None
    try:
        p13b = run_phase13b_live_paper_cycle(cfg)
        p13b_summary = {
            "status": p13b.get("status"),
            "updated_at_utc": p13b.get("updated_at_utc"),
            "strategies_count": p13b.get("strategies_count"),
            "open_positions": p13b.get("total_open_positions_across_isolated_accounts"),
            "newly_emitted_events": p13b.get("newly_emitted_events_count"),
            "ledger_integrity": (p13b.get("ledger_integrity") or {}).get("status"),
        }
        wx_event_receipts.extend(dispatch_phase13b_immediate_alerts(cfg, p13b, dry_run=False))
    except Exception as exc:
        p13b_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 13BC 5x 7-Sleeve 14-Perp live paper portfolios (ZERO proxy substitution!)
    p13bc_7s_summary = None
    try:
        p13bc_7s = run_phase13bc_7sleeve_live_cycle(cfg)
        p13bc_7s_summary = {
            "status": p13bc_7s.get("status"),
            "updated_at_utc": p13bc_7s.get("updated_at_utc"),
            "strategies_count": p13bc_7s.get("strategies_count"),
            "perp_14_covered": (p13bc_7s.get("marketdata_14perp_parity") or {}).get("covered_count"),
            "ledger_integrity": (p13bc_7s.get("ledger_integrity") or {}).get("status"),
        }
    except Exception as exc:
        p13bc_7s_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 12/13BC live market regime, unified signals, WeChat rec ledger & immediate push
    p12_summary = None
    try:
        p12 = run_phase12_live_signal_and_reporting_cycle(cfg)
        p12_summary = {
            "status": p12.get("status"),
            "updated_at_utc": p12.get("updated_at_utc"),
            "primary_regime": p12.get("primary_regime"),
            "statistical_regime": p12.get("statistical_regime"),
            "selection_policy_id": p12.get("selection_policy_id"),
            "ledger_integrity": (p12.get("phase12_ledger_integrity") or {}).get("status"),
            "wechat_rec_ledger_integrity": (p12.get("wechat_recommendations_ledger_integrity") or {}).get("status"),
            "signals_summary": p12.get("signals_summary"),
        }
        wx_event_receipts.extend(dispatch_phase12a_immediate_signal_alerts(cfg, p12, dry_run=False))
    except Exception as exc:
        p12_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 14 isolated 10x leveraged paper portfolios (ZERO shared state/capital with Phase 13D!)
    # Runs BEFORE critical failure aggregation so any Phase 14 error/fail-closed/ledger failure alerts immediately!
    p14_10x_summary = None
    try:
        p14 = run_phase14_10x_live_paper_cycle(cfg)
        p14_10x_summary = {
            "status": p14.get("status"),
            "updated_at_utc": p14.get("updated_at_utc"),
            "portfolios_count": p14.get("portfolios_count"),
            "newly_emitted_events": p14.get("newly_emitted_events_count"),
            "ledger_integrity": (p14.get("ledger_integrity") or {}).get("status"),
        }
    except Exception as exc:
        p14_10x_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 14B qualified OI+Funding Close-Confirmed 10x isolated paper portfolios
    # (ZERO shared state/capital with Phase 13D or Phase 14!) + Separate Phase 14B WeChat Research Channel
    p14b_summary = None
    try:
        p14b = run_phase14b_live_paper_cycle(cfg)
        p14b_summary = {
            "status": p14b.get("status"),
            "updated_at_utc": p14b.get("updated_at_utc"),
            "portfolios_count": p14b.get("portfolios_count"),
            "newly_emitted_events": p14b.get("newly_emitted_events_count"),
            "ledger_integrity": (p14b.get("ledger_integrity") or {}).get("status"),
        }
        wx_event_receipts.extend(dispatch_phase14b_separate_research_signals(cfg, p14b, dry_run=False))
    except Exception as exc:
        p14b_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 14C prospective validation monitor, matched benchmarks & checkpoints
    p14c_summary = None
    try:
        p14c = run_phase14c_live_validation_cycle(cfg, write_root_deliverables=False)
        p14c_summary = {
            "status": p14c.get("status"),
            "updated_at_utc": p14c.get("updated_at_utc"),
            "ledger_integrity": (p14c.get("ledger_integrity") or {}).get("status"),
            "timestamp_audit": p14c.get("preregistration_timestamp_audit_status"),
            "pit_store_status": (p14c.get("okx_pit_evidence_store") or {}).get("status"),
        }
    except Exception as exc:
        p14c_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Immediate CRITICAL_SYSTEM_FAILURE push if any core pipeline step errored or ledger integrity failed
    sys_failures: list[str] = []
    sys_areas_bilingual: list[str] = []
    if p10b_summary and (p10b_summary.get("status") == "ERROR" or (p10b_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase10b:{p10b_summary.get('status')}/{p10b_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("模拟组合核算与账本更新异常 / Paper portfolio update error")
    if p13a_summary and (p13a_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p13a_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase13a:{p13a_summary.get('status')}/{p13a_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("历史盈利候选策略实时模拟异常或保护暂停 / Live candidate paper portfolio error or fail-closed")
    if p13b_summary and (p13b_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p13b_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase13b:{p13b_summary.get('status')}/{p13b_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("全状态多空挑战策略实时模拟异常或保护暂停 / All-regime challenger paper portfolio error or fail-closed")
    if p13bc_7s_summary and (p13bc_7s_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p13bc_7s_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase13bc_7sleeve:{p13bc_7s_summary.get('status')}/{p13bc_7s_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("7子策略14币永续组合实时模拟异常或保护暂停 / 7-sleeve 14-perp portfolio error or fail-closed")
    if p12_summary and (
        p12_summary.get("status") == "ERROR"
        or (p12_summary.get("ledger_integrity") not in (None, "PASS"))
        or (p12_summary.get("wechat_rec_ledger_integrity") not in (None, "PASS"))
    ):
        sys_failures.append(f"phase12:{p12_summary.get('status')}/{p12_summary.get('ledger_integrity')}/{p12_summary.get('wechat_rec_ledger_integrity')}")
        sys_areas_bilingual.append("实时市场状态与统一推荐账本刷新异常 / Live regime and unified recommendation ledger error")
    if p14_10x_summary and (p14_10x_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p14_10x_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase14_10x:{p14_10x_summary.get('status')}/{p14_10x_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("10倍逐仓隔离模拟盘异常或保护暂停 / Phase 14 10x isolated paper portfolio error or fail-closed")
    if p14b_summary and (p14b_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p14b_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase14b:{p14b_summary.get('status')}/{p14b_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("Phase 14B 10倍逐仓隔离模拟盘异常或保护暂停 / Phase 14B 10x isolated paper portfolio error or fail-closed")
    if p14c_summary and (p14c_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p14c_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase14c:{p14c_summary.get('status')}/{p14c_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("Phase 14C 前瞻验证与基准归因链路异常 / Phase 14C prospective validation error")
    if sys_failures:
        try:
            wx_notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=False)
            hour_tag = utc_now().strftime("%Y-%m-%dT%H")
            ttl_f, body_f = render_bilingual_system_alert(
                summary_zh=f"模拟运行链路异常（{len(sys_failures)}项）",
                summary_en=f"Paper pipeline issue detected ({len(sys_failures)} item(s))",
                affected_areas_bilingual=sys_areas_bilingual,
            )
            wx_event_receipts.append(
                wx_notifier.send_markdown(
                    ttl_f,
                    body_f,
                    category="critical_system_failure",
                    dedup_key=f"critical_sys_paper:{hour_tag}:{'+'.join(sorted(sys_failures))}",
                    metadata={"raw_failures": sys_failures},
                )
            )
        except Exception as exc:
            wx_event_receipts.append({"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")})

    # Independent try/except for Phase 13D multi-window prospective performance monitor refresh
    p13d_monitor_summary = None
    try:
        from crypto_assistant_v1.phase13d.prospective_monitor import build_prospective_performance_monitor

        mon_doc = build_prospective_performance_monitor(cfg, write_root_deliverables=False)
        p13d_monitor_summary = {
            "status": "OK",
            "generated_at_utc": mon_doc.get("generated_at_utc"),
            "strategies_tracked_count": mon_doc.get("strategies_tracked_count"),
        }
    except Exception as exc:
        p13d_monitor_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    print(
        json.dumps(
            {
                "v1_paper_ops": v1_res,
                "cohort_g_sync_orderbook_refresh": sync_ob_res,
                "phase10_cohorts": coh_res,
                "dynamic_performance_refresh": dyn_summary,
                "phase10b_capital_constrained_portfolios": p10b_summary,
                "phase11_prospective_challengers": p11_summary,
                "phase13a_profitable_candidates_live": p13a_summary,
                "phase13b_all_regime_challengers_live": p13b_summary,
                "phase13bc_7sleeve_14perp_portfolios_live": p13bc_7s_summary,
                "phase12_regime_and_unified_signals": p12_summary,
                "phase13d_prospective_monitor": p13d_monitor_summary,
                "phase14_10x_leveraged_paper_live": p14_10x_summary,
                "phase14b_oi_funding_closeconf_live": p14b_summary,
                "phase14c_prospective_validation": p14c_summary,
                "wechat_event_notifications": wx_event_receipts,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
