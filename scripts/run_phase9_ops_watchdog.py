"""macOS LaunchAgent entry point: Heartbeat, dual+annotation ledger integrity, freshness, dynamic summary & DB maintenance watchdog."""

from __future__ import annotations

import json
import sys

from crypto_assistant_v1.config import load_config, to_utc, utc_now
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

    out = {
        "watchdog": wd,
        "microstructure_quality_status": ms_q.get("overall_status"),
        "storage_maintenance_status": maint.get("status"),
        "phase10_cohort_ledger_integrity": coh_integ,
        "phase10a_annotation_ledger_integrity": ann_integ,
        "phase10b_portfolio_ledger_integrity": p10b_integ,
        "dynamic_performance_refresh": dyn_refresh_status,
        "phase10b_dashboard_refresh": p10b_refresh_status,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if (
        wd.get("ledger_integrity", {}).get("status") != "PASS"
        or coh_integ.get("status") != "PASS"
        or ann_integ.get("status") != "PASS"
        or p10b_integ.get("status") != "PASS"
    ):
        sys.exit(2)


if __name__ == "__main__":
    main()
