"""macOS LaunchAgent entry point: Heartbeat, dual+annotation ledger integrity, freshness, dynamic summary & DB maintenance watchdog."""

from __future__ import annotations

import json
import sys

from crypto_assistant_v1.config import load_config, to_utc, utc_now
from crypto_assistant_v1.notifications.bilingual_ux import render_bilingual_system_alert
from crypto_assistant_v1.notifications.wechat_serverchan import ServerChanWeChatNotifier
from crypto_assistant_v1.phase9.ops_service import run_watchdog_health_check
from crypto_assistant_v1.phase10.microstructure_extended import (
    run_storage_maintenance,
    validate_microstructure_database,
)
from crypto_assistant_v1.phase10.prospective_cohorts import ProspectiveCohortLedger
from crypto_assistant_v1.phase10a.dynamic_reporting import run_dynamic_performance_refresh
from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
from crypto_assistant_v1.phase10b.live_ops import run_phase10b_live_portfolio_and_dashboard_cycle
from crypto_assistant_v1.phase10b.portfolios import Phase10BPortfolioLedger
from crypto_assistant_v1.phase11.prospective_adapters import Phase11ProspectiveLedger
from crypto_assistant_v1.phase12.signal_engine import Phase12ProspectiveLedger, run_phase12_live_signal_and_reporting_cycle
from crypto_assistant_v1.phase13a.live_paper_engine import Phase13AProspectiveLedger
from crypto_assistant_v1.phase13b.live_paper_engine import Phase13BProspectiveLedger
from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import Phase13BCSevenSleeveLedger
from crypto_assistant_v1.phase13bc.recommendation_lifecycle import WeChatRecommendationProspectiveLedger
from crypto_assistant_v1.safety import assert_safety_contract, redact_secrets


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    wd = run_watchdog_health_check(cfg)
    ms_q = validate_microstructure_database(cfg)
    maint = run_storage_maintenance(cfg)
    coh_ledger = ProspectiveCohortLedger(cfg.artifacts_dir / "phase10", read_only=True)
    coh_integ = coh_ledger.verify_integrity()

    ann_ledger = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a")
    ann_integ = ann_ledger.verify_integrity(paper_db_path=cfg.artifacts_dir / "paper" / "paper_ledger.db")

    p10b_ledger_ro = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b", read_only=True)
    p10b_integ = p10b_ledger_ro.verify_integrity()

    # Refresh dynamic performance summary automatically if missing or > 1200s old
    dyn_path = cfg.artifacts_dir / "phase10a" / "dynamic_performance_report.json"
    need_dyn_refresh = True
    if dyn_path.is_file():
        try:
            prev_dyn = json.loads(dyn_path.read_text(encoding="utf-8"))
            ref_at = prev_dyn.get("refreshed_at_utc")
            if ref_at and (utc_now() - to_utc(str(ref_at))).total_seconds() <= 1200.0:
                need_dyn_refresh = False
        except Exception:
            need_dyn_refresh = True

    dyn_refresh_status: dict[str, object] = {"refreshed": False, "reason": "already_fresh"}
    if need_dyn_refresh:
        try:
            dyn_rep = run_dynamic_performance_refresh(cfg)
            dyn_refresh_status = {"refreshed": True, "refreshed_at_utc": dyn_rep.get("refreshed_at_utc")}
        except Exception as exc:
            dyn_refresh_status = {"refreshed": False, "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Refresh Phase 10B dashboard automatically if missing or > 1200s old
    p10b_dash_path = cfg.artifacts_dir / "phase10b" / "phase10b_dashboard_latest.json"
    need_p10b_refresh = True
    if p10b_dash_path.is_file():
        try:
            prev_p10b = json.loads(p10b_dash_path.read_text(encoding="utf-8"))
            gen_at = prev_p10b.get("generated_at_utc")
            if gen_at and (utc_now() - to_utc(str(gen_at))).total_seconds() <= 1200.0:
                need_p10b_refresh = False
        except Exception:
            need_p10b_refresh = True

    p10b_refresh_status: dict[str, object] = {"refreshed": False, "reason": "already_fresh"}
    if need_p10b_refresh:
        try:
            p10b_rep = run_phase10b_live_portfolio_and_dashboard_cycle(cfg)
            p10b_refresh_status = {"refreshed": True, "status": p10b_rep.get("status"), "recorded_at_utc": p10b_rep.get("recorded_at_utc")}
        except Exception as exc:
            p10b_refresh_status = {"refreshed": False, "error": redact_secrets(f"{type(exc).__name__}: {exc}")}
        # Re-verify Phase 10B ledger integrity AFTER refresh so any corruption triggers sys.exit(2) immediately!
        p10b_integ = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b", read_only=True).verify_integrity()

    p11_integ = Phase11ProspectiveLedger(cfg.artifacts_dir / "phase11", read_only=True).verify_integrity()

    # Refresh Phase 12 artifacts/latest/* automatically if missing or > 1200s old
    p12_latest_sig = cfg.artifacts_dir / "latest" / "CRYPTO_SIGNALS.json"
    need_p12_refresh = True
    if p12_latest_sig.is_file():
        try:
            prev_p12 = json.loads(p12_latest_sig.read_text(encoding="utf-8"))
            g12 = prev_p12.get("generated_at_utc")
            if g12 and (utc_now() - to_utc(str(g12))).total_seconds() <= 1200.0:
                need_p12_refresh = False
        except Exception:
            need_p12_refresh = True
    p12_refresh_status: dict[str, object] = {"refreshed": False, "reason": "already_fresh"}
    if need_p12_refresh:
        try:
            p12_rep = run_phase12_live_signal_and_reporting_cycle(cfg, record_ledger=False)
            p12_refresh_status = {"refreshed": True, "updated_at_utc": p12_rep.get("updated_at_utc"), "primary_regime": p12_rep.get("primary_regime")}
        except Exception as exc:
            p12_refresh_status = {"refreshed": False, "error": redact_secrets(f"{type(exc).__name__}: {exc}")}
    p12_integ = Phase12ProspectiveLedger(cfg.artifacts_dir / "phase12", read_only=True).verify_integrity()
    p13a_integ = Phase13AProspectiveLedger(cfg.artifacts_dir / "phase13a", read_only=True).verify_integrity()
    p13b_integ = Phase13BProspectiveLedger(cfg.artifacts_dir / "phase13b", read_only=True).verify_integrity()
    p13bc_wx_rec_integ = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity()
    p13bc_7s_integ = Phase13BCSevenSleeveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity()

    def _check_live_status_freshness(status_path: object) -> dict[str, object]:
        from pathlib import Path
        sp = Path(status_path)
        res: dict[str, object] = {"status": "NOT_INITIALIZED", "age_seconds": None, "fail_closed_strategies": []}
        if sp.is_file():
            try:
                doc = json.loads(sp.read_text(encoding="utf-8"))
                upd_u = doc.get("updated_at_utc")
                age_s = (utc_now() - to_utc(str(upd_u))).total_seconds() if upd_u else None
                fc_list = [str(s.get("strategy_id")) for s in (doc.get("strategies") or []) if s.get("fail_closed_reason")]
                st_lbl = "STALE" if (age_s is None or age_s > 2400.0) else ("DEGRADED_FAIL_CLOSED" if fc_list else "FRESH")
                res = {
                    "status": st_lbl,
                    "age_seconds": round(age_s, 1) if age_s is not None else None,
                    "updated_at_utc": upd_u,
                    "fail_closed_strategies": fc_list,
                }
            except Exception as exc:
                res = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}
        return res

    p13a_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json")
    p13b_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase13b" / "phase13b_live_status.json")
    p13bc_7s_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_live_status.json")

    critical_failures = []
    if wd.get("ledger_integrity", {}).get("status") != "PASS":
        critical_failures.append("v1_paper_ledger_integrity_fail")
    if coh_integ.get("status") != "PASS":
        critical_failures.append("phase10_cohort_ledger_integrity_fail")
    if ann_integ.get("status") != "PASS":
        critical_failures.append("phase10a_annotation_ledger_integrity_fail")
    if p10b_integ.get("status") != "PASS":
        critical_failures.append("phase10b_portfolio_ledger_integrity_fail")
    if p11_integ.get("status") != "PASS":
        critical_failures.append("phase11_prospective_ledger_integrity_fail")
    if p12_integ.get("status") != "PASS":
        critical_failures.append("phase12_prospective_ledger_integrity_fail")
    if p13a_integ.get("status") != "PASS":
        critical_failures.append("phase13a_prospective_ledger_integrity_fail")
    if p13b_integ.get("status") != "PASS":
        critical_failures.append("phase13b_prospective_ledger_integrity_fail")
    if p13bc_wx_rec_integ.get("status") != "PASS":
        critical_failures.append("phase13bc_wechat_rec_ledger_integrity_fail")
    if p13bc_7s_integ.get("status") != "PASS":
        critical_failures.append("phase13bc_7sleeve_ledger_integrity_fail")
    if p13a_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        critical_failures.append(f"phase13a_live_status_{str(p13a_freshness.get('status')).lower()}")
    if p13b_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        critical_failures.append(f"phase13b_live_status_{str(p13b_freshness.get('status')).lower()}")
    if p13bc_7s_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        critical_failures.append(f"phase13bc_7sleeve_live_status_{str(p13bc_7s_freshness.get('status')).lower()}")
    if str(wd.get("overall_status", "")).upper() == "CRITICAL":
        critical_failures.append("watchdog_overall_status_critical")

    wx_alert = None
    if critical_failures:
        try:
            wx_n = ServerChanWeChatNotifier.from_config(cfg, dry_run=False)
            day_tag = utc_now().strftime("%Y-%m-%d")
            fail_label_map = {
                "v1_paper_ledger_integrity_fail": "主预测账本完整性校验失败 / Primary ledger integrity check failed",
                "phase10_cohort_ledger_integrity_fail": "盘口微结构队列账本校验失败 / Microstructure cohort ledger check failed",
                "phase10a_annotation_ledger_integrity_fail": "历史修正注释账本校验失败 / Correction annotation ledger check failed",
                "phase10b_portfolio_ledger_integrity_fail": "模拟组合账本校验失败 / Paper portfolio ledger check failed",
                "phase11_prospective_ledger_integrity_fail": "外部策略前瞻账本校验失败 / External strategy ledger check failed",
                "phase12_prospective_ledger_integrity_fail": "实时信号账本校验失败 / Live signal ledger check failed",
                "phase13a_prospective_ledger_integrity_fail": "历史盈利候选实时模拟账本校验失败 / Live candidate paper ledger check failed",
                "phase13b_prospective_ledger_integrity_fail": "全状态多空挑战策略账本校验失败 / All-regime challenger paper ledger check failed",
                "phase13bc_wechat_rec_ledger_integrity_fail": "微信统一推荐专属账本校验失败 / Unified WeChat recommendation ledger check failed",
                "phase13bc_7sleeve_ledger_integrity_fail": "7子策略14币永续组合账本校验失败 / 7-sleeve 14-perp portfolio ledger check failed",
                "phase13a_live_status_stale": "历史盈利候选实时模拟盘更新超时 / Phase 13A live paper status stale",
                "phase13a_live_status_degraded_fail_closed": "历史盈利候选实时模拟盘触发保护暂停 / Phase 13A live strategy fail-closed",
                "phase13a_live_status_error": "历史盈利候选实时状态读取异常 / Phase 13A live status error",
                "phase13b_live_status_stale": "全状态挑战策略实时模拟盘更新超时 / Phase 13B live paper status stale",
                "phase13b_live_status_degraded_fail_closed": "全状态挑战策略实时模拟盘触发保护暂停 / Phase 13B live strategy fail-closed",
                "phase13b_live_status_error": "全状态挑战策略实时状态读取异常 / Phase 13B live status error",
                "phase13bc_7sleeve_live_status_stale": "7子策略14币永续组合实时状态更新超时 / Phase 13BC 7-sleeve live status stale",
                "phase13bc_7sleeve_live_status_degraded_fail_closed": "7子策略14币永续组合触发保护暂停 / Phase 13BC 7-sleeve fail-closed",
                "phase13bc_7sleeve_live_status_error": "7子策略14币永续组合状态读取异常 / Phase 13BC 7-sleeve status error",
                "watchdog_overall_status_critical": "运维监控状态严重异常 / System health monitor critical",
            }
            areas_bi = [fail_label_map.get(c, "系统完整性异常 / System integrity error") for c in critical_failures]
            ttl, body = render_bilingual_system_alert(
                summary_zh=f"账本或运维健康异常（{len(critical_failures)}项）",
                summary_en=f"Ledger or health check failed ({len(critical_failures)} item(s))",
                affected_areas_bilingual=areas_bi,
            )
            wx_alert = wx_n.send_markdown(
                ttl,
                body,
                category="critical_system_failure",
                dedup_key=f"critical_ops:{day_tag}:{'+'.join(sorted(critical_failures))}",
                metadata={"raw_critical_failures": critical_failures, "watchdog_status": wd.get("overall_status")},
            )
        except Exception as exc:
            wx_alert = {"error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    out = {
        "watchdog": wd,
        "microstructure_quality_status": ms_q.get("overall_status"),
        "storage_maintenance_status": maint.get("status"),
        "phase10_cohort_ledger_integrity": coh_integ,
        "phase10a_annotation_ledger_integrity": ann_integ,
        "phase10b_portfolio_ledger_integrity": p10b_integ,
        "phase11_prospective_ledger_integrity": p11_integ,
        "phase12_prospective_ledger_integrity": p12_integ,
        "phase13a_prospective_ledger_integrity": p13a_integ,
        "phase13a_live_status_freshness": p13a_freshness,
        "phase13b_prospective_ledger_integrity": p13b_integ,
        "phase13b_live_status_freshness": p13b_freshness,
        "phase13bc_wechat_rec_ledger_integrity": p13bc_wx_rec_integ,
        "phase13bc_7sleeve_ledger_integrity": p13bc_7s_integ,
        "phase13bc_7sleeve_live_status_freshness": p13bc_7s_freshness,
        "dynamic_performance_refresh": dyn_refresh_status,
        "phase10b_dashboard_refresh": p10b_refresh_status,
        "phase12_latest_signals_refresh": p12_refresh_status,
        "wechat_critical_ops_alert": wx_alert,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if critical_failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
