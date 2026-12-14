"""macOS LaunchAgent entry point: Single consolidated daily Chinese paper-only research summary (actionable alerts disabled)."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.ops_service import _append_ops_event
from crypto_assistant_v1.phase10.gemini_and_telegram import run_phase10_gemini_and_telegram_check
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    # Emit exactly ONE consolidated Chinese paper summary per daily LaunchAgent run (no double/triple dispatch!)
    p10_gt = run_phase10_gemini_and_telegram_check(cfg, force_dry_run=False, emit_summary=True)
    tg = p10_gt["telegram_notification"]
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    _append_ops_event(
        ops_dir,
        "DAILY_CHINESE_SUMMARY",
        {
            "delivery_mode": tg["delivery_mode"],
            "delivered": tg["delivered"],
            "alerts": tg["actionable_alerts_emitted"],
            "consolidated_single_dispatch": True,
        },
    )
    print(json.dumps({"phase10_daily_summary_consolidated": p10_gt}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
