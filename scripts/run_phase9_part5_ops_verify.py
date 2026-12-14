"""Phase 9 Runner Part 5: Live Operational Readiness Verification (Microstructure, Paper Idempotency, Daily Summary, Watchdog)."""

from __future__ import annotations

import json
import subprocess

from crypto_assistant_v1.config import format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase9.microstructure_collector import collect_live_microstructure_burst
from crypto_assistant_v1.phase9.ops_service import (
    run_daily_chinese_summary_ops,
    run_idempotent_paper_ops_cycle,
    run_watchdog_health_check,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def main() -> None:
    safety = assert_safety_contract()
    cfg = load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ops" / "logs").mkdir(parents=True, exist_ok=True)

    # 1. Validate LaunchAgent plists with macOS native plutil -lint
    lint_proc = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts" / "install_launchagents.sh"), "lint"],
        capture_output=True,
        text=True,
        check=False,
    )
    plutil_result = {
        "returncode": lint_proc.returncode,
        "status": "PASS" if lint_proc.returncode == 0 else "FAIL",
        "stdout": lint_proc.stdout.strip(),
        "stderr": lint_proc.stderr.strip(),
    }

    # 2. Live prospective microstructure burst (6 consecutive OKX 50-lvl L2 depth snapshots + side-filtered trades + liquidations)
    ms_burst = collect_live_microstructure_burst(cfg, n_snapshots=6, interval_seconds=3.0)

    # 3. Live idempotent paper cycle #1 (reconciles matured Cycle #2 15m preds, freezes fresh predictions)
    paper_run_1 = run_idempotent_paper_ops_cycle(cfg)

    # 4. Immediate repeat call #2 in same 15m bar (MUST skip duplicate freeze cleanly!)
    paper_run_2_dedupe = run_idempotent_paper_ops_cycle(cfg)

    # 5. Daily Chinese research summary check (DRY_RUN_OUTBOX if Telegram env missing)
    daily_summary = run_daily_chinese_summary_ops(cfg)

    # 6. Watchdog health check
    watchdog = run_watchdog_health_check(cfg)

    now_utc = utc_now_iso()
    report = {
        "section": "PHASE_9_SECTION_7_OPERATIONAL_READINESS",
        "verified_at_utc": now_utc,
        "verified_at_beijing": format_beijing(now_utc),
        "safety_contract": safety,
        "launchd_plutil_lint": plutil_result,
        "launchd_installation_policy": "Generated & lint-verified inside workspace ops/launchd/; user-triggered via `bash scripts/install_launchagents.sh install` so development session strictly respects workspace isolation.",
        "microstructure_prospective_burst": ms_burst,
        "paper_ops_cycle_1_live": paper_run_1,
        "paper_ops_cycle_2_idempotency_check": paper_run_2_dedupe,
        "daily_chinese_summary_ops": daily_summary,
        "watchdog_health": watchdog,
    }
    (out_dir / "operational_readiness_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "plutil_lint": plutil_result["status"],
                "ms_totals": ms_burst["cumulative_totals"],
                "paper_run_1_status": paper_run_1["status"],
                "paper_run_1_reconciled": paper_run_1["cycle_report_summary"]["reconciled_this_cycle"],
                "paper_run_1_frozen": paper_run_1["cycle_report_summary"]["frozen_new_predictions"],
                "paper_run_2_status": paper_run_2_dedupe["status"],
                "paper_run_2_duplicate_prevented": paper_run_2_dedupe["duplicate_bar_detected"],
                "daily_summary_mode": daily_summary["delivery_mode"],
                "actionable_alerts_emitted": daily_summary["actionable_alerts_emitted"],
                "watchdog_health": watchdog["overall_ops_health"],
                "ledger_counts": watchdog["prospective_ledger_counts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
