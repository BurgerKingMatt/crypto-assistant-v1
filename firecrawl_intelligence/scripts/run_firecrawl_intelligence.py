#!/usr/bin/env python3
"""CLI & macOS LaunchAgent entry point for Isolated Firecrawl Market Intelligence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT / "src"))

from fc_intel.runner import run_intelligence_cycle
from fc_intel.safety import redact_secrets
from fc_intel.shadow_integration import ShadowResearchLedger


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated Firecrawl Market Intelligence Runner")
    parser.add_argument("--force-all-groups", action="store_true", help="Force collection across all cadence groups")
    parser.add_argument("--dry-run-wechat", action="store_true", help="Disable live ServerChan HTTP delivery")
    parser.add_argument("--controlled-wechat-test", action="store_true", help="Send one deduplicated controlled WeChat acceptance alert")
    parser.add_argument("--status", action="store_true", help="Print current heartbeat and shadow ledger status")
    args = parser.parse_args()

    if args.status:
        hb_p = MODULE_ROOT / "data" / "state" / "heartbeat.json"
        hb = json.loads(hb_p.read_text(encoding="utf-8")) if hb_p.is_file() else {"status": "NOT_INITIALIZED"}
        ledger_status = ShadowResearchLedger().verify_integrity()
        print(json.dumps({"heartbeat": hb, "shadow_ledger": ledger_status}, indent=2, ensure_ascii=False))
        return 0 if ledger_status.get("status") == "PASS" else 1

    res = run_intelligence_cycle(
        force_all_groups=args.force_all_groups,
        dry_run_wechat=args.dry_run_wechat,
        controlled_wechat_test=args.controlled_wechat_test,
    )
    summary = {
        "status": res.get("status"),
        "cycle_id": res.get("cycle_id"),
        "generated_at_utc": res.get("generated_at_utc"),
        "firecrawl_mode": (res.get("firecrawl_mode") or {}).get("selected_execution_mode"),
        "firecrawl_budget": res.get("firecrawl_budget_and_credits"),
        "groups_executed": res.get("groups_executed"),
        "fresh_records_collected": res.get("fresh_records_collected_this_cycle"),
        "rejected_or_stale_records": res.get("rejected_or_stale_records_this_cycle"),
        "valid_cross_market_quotes": ((res.get("analysis") or {}).get("cross_market_summary") or {}).get("valid_instruments_count"),
        "shadow_ledger_integrity": res.get("shadow_ledger_integrity"),
        "wechat_dispatches_count": len(res.get("wechat_dispatches") or []),
        "controlled_wechat_test_receipt": res.get("controlled_wechat_test_receipt"),
    }
    print(redact_secrets(json.dumps(summary, indent=2, ensure_ascii=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
