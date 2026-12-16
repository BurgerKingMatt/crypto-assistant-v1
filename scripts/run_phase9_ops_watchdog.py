"""macOS LaunchAgent entry point: Heartbeat, 10-ledger integrity, parameter-freeze guard,
freshness, dynamic & prospective monitoring refresh, confirmed critical failure & confirmed recovery watchdog."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.notifications.bilingual_ux import (
    render_bilingual_system_alert,
    render_bilingual_system_recovery,
)
from crypto_assistant_v1.notifications.wechat_serverchan import ServerChanWeChatNotifier
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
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
from crypto_assistant_v1.phase13d.parameter_freeze import verify_prospective_parameter_freeze
from crypto_assistant_v1.phase13d.prospective_monitor import build_prospective_performance_monitor
from crypto_assistant_v1.phase14.live_10x_paper_engine import Phase14LeveragedPaperLedger
from crypto_assistant_v1.phase14b.live_phase14b_paper_engine import Phase14BLivePaperLedger
from crypto_assistant_v1.phase14b.wechat_fill_audit import Phase14BWeChatFillAuditLedger
from crypto_assistant_v1.phase14b_r.wechat_fill_audit_v2 import Phase14BRWeChatFillAuditV2Ledger
from crypto_assistant_v1.phase14c.okx_point_in_time_collector import verify_okx_pit_evidence_store
from crypto_assistant_v1.phase14c.prospective_validation import Phase14CValidationLedger
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets

FAIL_LABEL_MAP: dict[str, str] = {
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
    "phase14_10x_paper_ledger_integrity_fail": "10倍逐仓模拟组合账本校验失败 / Phase 14 10x leveraged paper ledger check failed",
    "phase14b_paper_ledger_integrity_fail": "Phase 14B 10倍逐仓账本校验失败 / Phase 14B 10x paper ledger check failed",
    "phase14b_wechat_audit_ledger_integrity_fail": "Phase 14B 微信成交审计账本校验失败 / Phase 14B WeChat fill audit ledger check failed",
    "phase14b_r_wechat_audit_v2_ledger_integrity_fail": "Phase 14B-R 微信成交修正账本v2校验失败 / Phase 14B-R WeChat audit v2 ledger check failed",
    "phase14c_validation_ledger_integrity_fail": "Phase 14C 前瞻验证账本校验失败 / Phase 14C prospective validation ledger check failed",
    "phase14c_okx_pit_store_fail": "Phase 14C 原生OKX实盘取证库异常 / Phase 14C native OKX PIT evidence store failed",
    "phase14c_live_status_stale": "Phase 14C 前瞻验证状态更新超时 / Phase 14C live status stale",
    "phase14c_live_status_degraded_fail_closed": "Phase 14C 前瞻验证触发保护暂停 / Phase 14C live status fail-closed",
    "phase14c_live_status_error": "Phase 14C 前瞻验证状态读取异常 / Phase 14C live status error",
    "phase14b_live_status_stale": "Phase 14B 10倍逐仓模拟盘状态更新超时 / Phase 14B live paper status stale",
    "phase14b_live_status_degraded_fail_closed": "Phase 14B 10倍逐仓模拟盘触发保护暂停 / Phase 14B live paper fail-closed",
    "phase14b_live_status_error": "Phase 14B 10倍逐仓模拟盘状态读取异常 / Phase 14B live paper status error",
    "parameter_freeze_drift_detected": "策略参数或选择契约冻结漂移 / Frozen parameter or policy drift detected",
    "phase13a_live_status_stale": "历史盈利候选实时模拟盘更新超时 / Phase 13A live paper status stale",
    "phase13a_live_status_degraded_fail_closed": "历史盈利候选实时模拟盘触发保护暂停 / Phase 13A live strategy fail-closed",
    "phase13a_live_status_error": "历史盈利候选实时状态读取异常 / Phase 13A live status error",
    "phase13b_live_status_stale": "全状态挑战策略实时模拟盘更新超时 / Phase 13B live paper status stale",
    "phase13b_live_status_degraded_fail_closed": "全状态挑战策略实时模拟盘触发保护暂停 / Phase 13B live strategy fail-closed",
    "phase13b_live_status_error": "全状态挑战策略实时状态读取异常 / Phase 13B live status error",
    "phase13bc_7sleeve_live_status_stale": "7子策略14币永续组合实时状态更新超时 / Phase 13BC 7-sleeve live status stale",
    "phase13bc_7sleeve_live_status_degraded_fail_closed": "7子策略14币永续组合触发保护暂停 / Phase 13BC 7-sleeve fail-closed",
    "phase13bc_7sleeve_live_status_error": "7子策略14币永续组合状态读取异常 / Phase 13BC 7-sleeve status error",
    "phase14_10x_live_status_stale": "10倍逐仓模拟盘状态更新超时 / Phase 14 10x live paper status stale",
    "phase14_10x_live_status_degraded_fail_closed": "10倍逐仓模拟盘触发保护暂停 / Phase 14 10x live paper fail-closed",
    "phase14_10x_live_status_error": "10倍逐仓模拟盘状态读取异常 / Phase 14 10x live status error",
    "watchdog_overall_status_critical": "运维监控状态严重异常 / System health monitor critical",
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def evaluate_watchdog_incident_transition(
    incident_state_path: Path,
    confirmed_critical_failures: list[str],
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Maintain persistent active-incident state and emit exact transitions:
    - `CONFIRMED_FAILURE_ALERT`: active critical failures confirmed (new or expanded set).
    - `CONFIRMED_SYSTEM_RECOVERY`: previously active incident has cleanly cleared to 0 failures.
    - `NO_TRANSITION`: steady-state healthy or already-alerted identical incident.
    """
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    now_iso = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    prev: dict[str, Any] = {}
    if incident_state_path.is_file():
        try:
            prev = json.loads(incident_state_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    was_active = bool(prev.get("incident_active"))
    prev_failures = sorted(set(str(x) for x in (prev.get("failures") or [])))
    cur_failures = sorted(set(str(x) for x in confirmed_critical_failures))

    if cur_failures:
        started_at = str(prev.get("started_at_utc") or now_iso) if was_active else now_iso
        incident_id = str(prev.get("incident_id") or f"inc_{dt_utc.strftime('%Y%m%dT%H%M%SZ')}") if was_active else f"inc_{dt_utc.strftime('%Y%m%dT%H%M%SZ')}"
        new_state = {
            "incident_active": True,
            "incident_id": incident_id,
            "started_at_utc": started_at,
            "last_confirmed_at_utc": now_iso,
            "failures": cur_failures,
            "last_recovered_at_utc": prev.get("last_recovered_at_utc"),
        }
        _atomic_write_json(incident_state_path, new_state)
        if was_active and cur_failures == prev_failures:
            return {
                "transition": "NO_TRANSITION",
                "incident_id": incident_id,
                "started_at_utc": started_at,
                "failures": cur_failures,
                "state": new_state,
            }
        return {
            "transition": "CONFIRMED_FAILURE_ALERT",
            "incident_id": incident_id,
            "started_at_utc": started_at,
            "failures": cur_failures,
            "state": new_state,
        }

    if was_active:
        incident_id = str(prev.get("incident_id") or f"inc_{dt_utc.strftime('%Y%m%dT%H%M%SZ')}")
        started_at = str(prev.get("started_at_utc") or now_iso)
        new_state = {
            "incident_active": False,
            "incident_id": None,
            "started_at_utc": None,
            "last_confirmed_at_utc": now_iso,
            "failures": [],
            "last_recovered_at_utc": now_iso,
            "last_resolved_incident_id": incident_id,
            "last_resolved_failures": prev_failures,
        }
        _atomic_write_json(incident_state_path, new_state)
        return {
            "transition": "CONFIRMED_SYSTEM_RECOVERY",
            "incident_id": incident_id,
            "started_at_utc": started_at,
            "resolved_failures": prev_failures,
            "recovered_at_utc": now_iso,
            "state": new_state,
        }

    new_state = {
        "incident_active": False,
        "incident_id": None,
        "started_at_utc": None,
        "last_confirmed_at_utc": now_iso,
        "failures": [],
        "last_recovered_at_utc": prev.get("last_recovered_at_utc"),
        "last_resolved_incident_id": prev.get("last_resolved_incident_id"),
        "last_resolved_failures": prev.get("last_resolved_failures") or [],
    }
    _atomic_write_json(incident_state_path, new_state)
    return {
        "transition": "NO_TRANSITION",
        "incident_id": None,
        "failures": [],
        "state": new_state,
    }


def _check_live_status_freshness(status_path: object) -> dict[str, object]:
    sp = Path(status_path)
    res: dict[str, object] = {"status": "NOT_INITIALIZED", "age_seconds": None, "fail_closed_strategies": []}
    if sp.is_file():
        try:
            doc = json.loads(sp.read_text(encoding="utf-8"))
            upd_u = doc.get("updated_at_utc")
            age_s = (utc_now() - to_utc(str(upd_u))).total_seconds() if upd_u else None
            fc_list = [
                str(s.get("strategy_id") or s.get("portfolio_id"))
                for s in (doc.get("strategies") or doc.get("portfolios") or [])
                if s.get("fail_closed_reason")
            ]
            top_status = str(doc.get("status") or "").upper()
            if top_status == "DEGRADED_FAIL_CLOSED" and not fc_list:
                fc_list = [str(doc.get("reason") or "DEGRADED_FAIL_CLOSED")]
            st_lbl = (
                "STALE"
                if (age_s is None or age_s > 2400.0)
                else ("DEGRADED_FAIL_CLOSED" if (fc_list or top_status == "DEGRADED_FAIL_CLOSED") else ("ERROR" if top_status == "ERROR" else "FRESH"))
            )
            res = {
                "status": st_lbl,
                "age_seconds": round(age_s, 1) if age_s is not None else None,
                "updated_at_utc": upd_u,
                "fail_closed_strategies": fc_list,
            }
        except Exception as exc:
            res = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}
    return res


def _reconfirm_failures_once(cfg: AppConfig, initial_failures: list[str], delay_seconds: float = 1.5) -> tuple[list[str], list[str]]:
    """Re-verify ONLY initially failing checks after a short backoff so single-shot transient blips never trigger false alerts."""
    if not initial_failures:
        return [], []
    if delay_seconds > 0.0:
        time.sleep(delay_seconds)

    confirmed: list[str] = []
    transient_cleared: list[str] = []
    for fail_code in initial_failures:
        still_bad = True
        try:
            if fail_code == "v1_paper_ledger_integrity_fail":
                still_bad = ProspectivePaperLedger(cfg.artifacts_dir / "paper", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase10_cohort_ledger_integrity_fail":
                still_bad = ProspectiveCohortLedger(cfg.artifacts_dir / "phase10", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase10a_annotation_ledger_integrity_fail":
                still_bad = (
                    HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a", read_only=True)
                    .verify_integrity(paper_db_path=cfg.artifacts_dir / "paper" / "paper_ledger.db")
                    .get("status")
                    != "PASS"
                )
            elif fail_code == "phase10b_portfolio_ledger_integrity_fail":
                still_bad = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase11_prospective_ledger_integrity_fail":
                still_bad = Phase11ProspectiveLedger(cfg.artifacts_dir / "phase11", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase12_prospective_ledger_integrity_fail":
                still_bad = Phase12ProspectiveLedger(cfg.artifacts_dir / "phase12", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase13a_prospective_ledger_integrity_fail":
                still_bad = Phase13AProspectiveLedger(cfg.artifacts_dir / "phase13a", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase13b_prospective_ledger_integrity_fail":
                still_bad = Phase13BProspectiveLedger(cfg.artifacts_dir / "phase13b", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase13bc_wechat_rec_ledger_integrity_fail":
                still_bad = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase13bc_7sleeve_ledger_integrity_fail":
                still_bad = Phase13BCSevenSleeveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase14_10x_paper_ledger_integrity_fail":
                still_bad = Phase14LeveragedPaperLedger(cfg.artifacts_dir / "phase14", read_only=True).verify_integrity().get("status") != "PASS"
            elif fail_code == "phase14b_paper_ledger_integrity_fail":
                still_bad = Phase14BLivePaperLedger(cfg.artifacts_dir / "phase14b", read_only=True).verify_integrity(require_initialized=True).get("status") != "PASS"
            elif fail_code == "phase14b_wechat_audit_ledger_integrity_fail":
                still_bad = Phase14BWeChatFillAuditLedger(cfg.artifacts_dir / "phase14b", read_only=True).verify_integrity(require_initialized=True).get("status") != "PASS"
            elif fail_code == "phase14b_r_wechat_audit_v2_ledger_integrity_fail":
                still_bad = Phase14BRWeChatFillAuditV2Ledger(cfg.artifacts_dir / "phase14b_r", read_only=True).verify_integrity(require_initialized=True).get("status") != "PASS"
            elif fail_code == "phase14c_validation_ledger_integrity_fail":
                still_bad = Phase14CValidationLedger(cfg.artifacts_dir / "phase14c", read_only=True).verify_integrity(require_initialized=True).get("status") != "PASS"
            elif fail_code == "phase14c_okx_pit_store_fail":
                still_bad = verify_okx_pit_evidence_store(cfg).get("status") != "PASS"
            elif fail_code.startswith("phase14c_live_status_"):
                st_cur = str(_check_live_status_freshness(cfg.artifacts_dir / "phase14c" / "phase14c_live_status.json").get("status", ""))
                still_bad = st_cur in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR")
            elif fail_code == "parameter_freeze_drift_detected":
                still_bad = verify_prospective_parameter_freeze(cfg, require_initialized=True).get("status") != "PASS"
            elif fail_code.startswith("phase13a_live_status_"):
                st_cur = str(_check_live_status_freshness(cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json").get("status", ""))
                still_bad = st_cur in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR")
            elif fail_code.startswith("phase13b_live_status_"):
                st_cur = str(_check_live_status_freshness(cfg.artifacts_dir / "phase13b" / "phase13b_live_status.json").get("status", ""))
                still_bad = st_cur in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR")
            elif fail_code.startswith("phase13bc_7sleeve_live_status_"):
                st_cur = str(_check_live_status_freshness(cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_live_status.json").get("status", ""))
                still_bad = st_cur in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR")
            elif fail_code.startswith("phase14_10x_live_status_"):
                st_cur = str(_check_live_status_freshness(cfg.artifacts_dir / "phase14" / "phase14_10x_live_status.json").get("status", ""))
                still_bad = st_cur in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR")
            elif fail_code.startswith("phase14b_live_status_"):
                st_cur = str(_check_live_status_freshness(cfg.artifacts_dir / "phase14b" / "phase14b_live_status.json").get("status", ""))
                still_bad = st_cur in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR")
            elif fail_code == "watchdog_overall_status_critical":
                still_bad = str(run_watchdog_health_check(cfg).get("overall_status", "")).upper() == "CRITICAL"
            else:
                still_bad = True
        except Exception:
            still_bad = True

        if still_bad:
            confirmed.append(fail_code)
        else:
            transient_cleared.append(fail_code)
    return confirmed, transient_cleared


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    wd = run_watchdog_health_check(cfg)
    ms_q = validate_microstructure_database(cfg)
    maint = run_storage_maintenance(cfg)
    coh_ledger = ProspectiveCohortLedger(cfg.artifacts_dir / "phase10", read_only=True)
    coh_integ = coh_ledger.verify_integrity()

    ann_ledger = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a", read_only=True)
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

    # Refresh Phase 13D multi-window prospective monitor if missing or > 1200s old
    p13d_mon_path = cfg.artifacts_dir / "latest" / "PROSPECTIVE_MONITOR.json"
    need_p13d_mon = True
    if p13d_mon_path.is_file():
        try:
            pm_prev = json.loads(p13d_mon_path.read_text(encoding="utf-8"))
            gm = pm_prev.get("generated_at_utc")
            if gm and (utc_now() - to_utc(str(gm))).total_seconds() <= 1200.0:
                need_p13d_mon = False
        except Exception:
            need_p13d_mon = True
    p13d_mon_refresh: dict[str, object] = {"refreshed": False, "reason": "already_fresh"}
    if need_p13d_mon:
        try:
            mon_doc = build_prospective_performance_monitor(cfg, write_root_deliverables=False)
            p13d_mon_refresh = {"refreshed": True, "generated_at_utc": mon_doc.get("generated_at_utc")}
        except Exception as exc:
            p13d_mon_refresh = {"refreshed": False, "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    p12_integ = Phase12ProspectiveLedger(cfg.artifacts_dir / "phase12", read_only=True).verify_integrity()
    p13a_integ = Phase13AProspectiveLedger(cfg.artifacts_dir / "phase13a", read_only=True).verify_integrity()
    p13b_integ = Phase13BProspectiveLedger(cfg.artifacts_dir / "phase13b", read_only=True).verify_integrity()
    p13bc_wx_rec_integ = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity()
    p13bc_7s_integ = Phase13BCSevenSleeveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity()
    p14_10x_integ = Phase14LeveragedPaperLedger(cfg.artifacts_dir / "phase14", read_only=True).verify_integrity()
    p14b_paper_integ = Phase14BLivePaperLedger(cfg.artifacts_dir / "phase14b", read_only=True).verify_integrity(require_initialized=True)
    p14b_wx_audit_integ = Phase14BWeChatFillAuditLedger(cfg.artifacts_dir / "phase14b", read_only=True).verify_integrity(require_initialized=True)
    p14br_wx_v2_integ = Phase14BRWeChatFillAuditV2Ledger(cfg.artifacts_dir / "phase14b_r", read_only=True).verify_integrity(require_initialized=True)
    p14c_val_integ = Phase14CValidationLedger(cfg.artifacts_dir / "phase14c", read_only=True).verify_integrity(require_initialized=True)
    p14c_pit_check = verify_okx_pit_evidence_store(cfg)
    param_freeze_check = verify_prospective_parameter_freeze(cfg, require_initialized=True)

    p13a_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json")
    p13b_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase13b" / "phase13b_live_status.json")
    p13bc_7s_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_live_status.json")
    p14_10x_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase14" / "phase14_10x_live_status.json")
    p14b_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase14b" / "phase14b_live_status.json")
    p14c_freshness = _check_live_status_freshness(cfg.artifacts_dir / "phase14c" / "phase14c_live_status.json")

    initial_failures: list[str] = []
    if wd.get("ledger_integrity", {}).get("status") != "PASS":
        initial_failures.append("v1_paper_ledger_integrity_fail")
    if coh_integ.get("status") != "PASS":
        initial_failures.append("phase10_cohort_ledger_integrity_fail")
    if ann_integ.get("status") != "PASS":
        initial_failures.append("phase10a_annotation_ledger_integrity_fail")
    if p10b_integ.get("status") != "PASS":
        initial_failures.append("phase10b_portfolio_ledger_integrity_fail")
    if p11_integ.get("status") != "PASS":
        initial_failures.append("phase11_prospective_ledger_integrity_fail")
    if p12_integ.get("status") != "PASS":
        initial_failures.append("phase12_prospective_ledger_integrity_fail")
    if p13a_integ.get("status") != "PASS":
        initial_failures.append("phase13a_prospective_ledger_integrity_fail")
    if p13b_integ.get("status") != "PASS":
        initial_failures.append("phase13b_prospective_ledger_integrity_fail")
    if p13bc_wx_rec_integ.get("status") != "PASS":
        initial_failures.append("phase13bc_wechat_rec_ledger_integrity_fail")
    if p13bc_7s_integ.get("status") != "PASS":
        initial_failures.append("phase13bc_7sleeve_ledger_integrity_fail")
    if p14_10x_integ.get("status") != "PASS":
        initial_failures.append("phase14_10x_paper_ledger_integrity_fail")
    if p14b_paper_integ.get("status") != "PASS":
        initial_failures.append("phase14b_paper_ledger_integrity_fail")
    if p14b_wx_audit_integ.get("status") != "PASS":
        initial_failures.append("phase14b_wechat_audit_ledger_integrity_fail")
    if p14br_wx_v2_integ.get("status") != "PASS":
        initial_failures.append("phase14b_r_wechat_audit_v2_ledger_integrity_fail")
    if p14c_val_integ.get("status") != "PASS":
        initial_failures.append("phase14c_validation_ledger_integrity_fail")
    if p14c_pit_check.get("status") != "PASS":
        initial_failures.append("phase14c_okx_pit_store_fail")
    if param_freeze_check.get("status") != "PASS":
        initial_failures.append("parameter_freeze_drift_detected")
    if p13a_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        initial_failures.append(f"phase13a_live_status_{str(p13a_freshness.get('status')).lower()}")
    if p13b_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        initial_failures.append(f"phase13b_live_status_{str(p13b_freshness.get('status')).lower()}")
    if p13bc_7s_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        initial_failures.append(f"phase13bc_7sleeve_live_status_{str(p13bc_7s_freshness.get('status')).lower()}")
    if p14_10x_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        initial_failures.append(f"phase14_10x_live_status_{str(p14_10x_freshness.get('status')).lower()}")
    if p14b_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        initial_failures.append(f"phase14b_live_status_{str(p14b_freshness.get('status')).lower()}")
    if p14c_freshness.get("status") in ("STALE", "DEGRADED_FAIL_CLOSED", "ERROR"):
        initial_failures.append(f"phase14c_live_status_{str(p14c_freshness.get('status')).lower()}")
    if str(wd.get("overall_status", "")).upper() == "CRITICAL":
        initial_failures.append("watchdog_overall_status_critical")

    # Confirm any initial failure via re-check before alerting (prevents single-shot transient false alarms!)
    critical_failures, transient_cleared = _reconfirm_failures_once(cfg, initial_failures, delay_seconds=1.5)

    incident_state_path = cfg.artifacts_dir / "phase9" / "ops" / "ops_incident_state.json"
    prev_incident_snapshot = (
        json.loads(incident_state_path.read_text(encoding="utf-8"))
        if incident_state_path.is_file()
        else None
    )
    incident_transition = evaluate_watchdog_incident_transition(incident_state_path, critical_failures)

    wx_alert = None
    wx_recovery = None
    if incident_transition["transition"] == "CONFIRMED_FAILURE_ALERT":
        try:
            wx_n = ServerChanWeChatNotifier.from_config(cfg, dry_run=False)
            day_tag = utc_now().strftime("%Y-%m-%d")
            areas_bi = [FAIL_LABEL_MAP.get(c, "系统完整性异常 / System integrity error") for c in critical_failures]
            ttl, body = render_bilingual_system_alert(
                summary_zh=f"账本或运维健康异常（{len(critical_failures)}项·已复核确认）",
                summary_en=f"Confirmed ledger or health failure ({len(critical_failures)} item(s))",
                affected_areas_bilingual=areas_bi,
            )
            wx_alert = wx_n.send_markdown(
                ttl,
                body,
                category="critical_system_failure",
                dedup_key=f"critical_ops:{day_tag}:{incident_transition['incident_id']}:{'+'.join(sorted(critical_failures))}",
                metadata={
                    "incident_id": incident_transition["incident_id"],
                    "raw_critical_failures": critical_failures,
                    "watchdog_status": wd.get("overall_status"),
                    "confirmed_by_recheck": True,
                },
            )
        except Exception as exc:
            wx_alert = {"error": redact_secrets(f"{type(exc).__name__}: {exc}")}
    elif incident_transition["transition"] == "CONFIRMED_SYSTEM_RECOVERY":
        try:
            wx_n = ServerChanWeChatNotifier.from_config(cfg, dry_run=False)
            resolved_raw = incident_transition.get("resolved_failures") or []
            resolved_bi = [FAIL_LABEL_MAP.get(c, c) for c in resolved_raw]
            ttl_r, body_r = render_bilingual_system_recovery(
                summary_zh=f"系统异常已全部恢复（{len(resolved_raw) or 1}项）",
                summary_en=f"All system issues confirmed resolved ({len(resolved_raw) or 1} item(s))",
                resolved_areas_bilingual=resolved_bi,
                incident_started_at_utc=incident_transition.get("started_at_utc"),
            )
            wx_recovery = wx_n.send_markdown(
                ttl_r,
                body_r,
                category="system_recovery",
                dedup_key=f"system_recovery:{incident_transition['incident_id']}",
                metadata={
                    "incident_id": incident_transition["incident_id"],
                    "resolved_failures": resolved_raw,
                    "recovered_at_utc": incident_transition.get("recovered_at_utc"),
                },
            )
        except Exception as exc:
            wx_recovery = {"error": redact_secrets(f"{type(exc).__name__}: {exc}")}
        # Never swallow a confirmed recovery notification if ServerChan delivery failed due to transient network error!
        if not (isinstance(wx_recovery, dict) and wx_recovery.get("delivered") is True) and prev_incident_snapshot:
            _atomic_write_json(incident_state_path, prev_incident_snapshot)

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
        "phase14_10x_paper_ledger_integrity": p14_10x_integ,
        "phase14_10x_live_status_freshness": p14_10x_freshness,
        "phase14b_paper_ledger_integrity": p14b_paper_integ,
        "phase14b_wechat_audit_ledger_integrity": p14b_wx_audit_integ,
        "phase14b_r_wechat_audit_v2_ledger_integrity": p14br_wx_v2_integ,
        "phase14b_live_status_freshness": p14b_freshness,
        "phase14c_validation_ledger_integrity": p14c_val_integ,
        "phase14c_okx_pit_evidence_store": p14c_pit_check,
        "phase14c_live_status_freshness": p14c_freshness,
        "prospective_parameter_freeze_check": param_freeze_check,
        "dynamic_performance_refresh": dyn_refresh_status,
        "phase10b_dashboard_refresh": p10b_refresh_status,
        "phase12_latest_signals_refresh": p12_refresh_status,
        "phase13d_prospective_monitor_refresh": p13d_mon_refresh,
        "transient_failures_cleared_on_recheck": transient_cleared,
        "incident_transition": incident_transition.get("transition"),
        "wechat_critical_ops_alert": wx_alert,
        "wechat_system_recovery_alert": wx_recovery,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if critical_failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
