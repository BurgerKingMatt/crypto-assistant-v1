"""macOS LaunchAgent entry point: Scheduled 08:00 & 20:00 Asia/Shanghai WeChat (ServerChan) profitability report.

Telegram delivery is strictly DISABLED. Enforces persistent deduplication, paid-subscription quota
and per-minute rate limits, secret redaction, and strict separation of historical backtest results
vs prospective paper results.
"""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.wechat_serverchan import dispatch_scheduled_wechat_profitability_summary
from crypto_assistant_v1.phase9.ops_service import _append_ops_event
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    wx = dispatch_scheduled_wechat_profitability_summary(cfg, category="scheduled_daily_report", dry_run=False)
    rec = wx["receipt"]
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    _append_ops_event(
        ops_dir,
        "DAILY_CHINESE_SUMMARY",
        {
            "channel": "WECHAT_SERVERCHAN",
            "telegram_delivery_disabled": True,
            "delivery_mode": rec["delivery_mode"],
            "delivered": rec["delivered"],
            "pushid": rec.get("pushid"),
            "quota_used_today": wx["quota_after"]["used_today"],
            "quota_limit": wx["quota_after"]["daily_quota_limit"],
            "consolidated_single_dispatch": True,
        },
    )
    print(json.dumps({"wechat_serverchan_daily_summary": wx}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
