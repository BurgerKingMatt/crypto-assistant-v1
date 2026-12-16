"""macOS LaunchAgent entry point: Scheduled 08:00 & 20:00 Asia/Shanghai WeChat (ServerChan) profitability report.

Telegram delivery is strictly DISABLED. Enforces persistent deduplication, paid-subscription quota
and per-minute rate limits, secret redaction, and strict separation of historical backtest results
vs prospective paper results.
"""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.wechat_serverchan import (
    dispatch_phase14_leveraged_daily_summary,
    dispatch_phase14c_prospective_daily_report,
    dispatch_scheduled_wechat_profitability_summary,
)
from crypto_assistant_v1.phase9.ops_service import _append_ops_event
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets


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

    # Phase 14 Addendum Req #14: Separate bilingual leveraged perpetual research daily WeChat summary
    p14_wx = None
    try:
        p14_wx = dispatch_phase14_leveraged_daily_summary(
            cfg,
            category="phase14_leveraged_daily_report",
            dry_run=False,
        )
        p14_rec = p14_wx["receipt"]
        _append_ops_event(
            ops_dir,
            "PHASE14_LEVERAGED_DAILY_SUMMARY",
            {
                "channel": "WECHAT_SERVERCHAN",
                "separate_leveraged_summary": True,
                "delivery_mode": p14_rec["delivery_mode"],
                "delivered": p14_rec["delivered"],
                "pushid": p14_rec.get("pushid"),
                "quota_used_today": p14_wx["quota_after"]["used_today"],
                "quota_limit": p14_wx["quota_after"]["daily_quota_limit"],
            },
        )
    except Exception as exc:
        p14_wx = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Phase 14C Req #10: Separate bilingual daily prospective validation & benchmark attribution WeChat report
    p14c_wx = None
    try:
        p14c_wx = dispatch_phase14c_prospective_daily_report(
            cfg,
            category="phase14c_prospective_daily_report",
            dry_run=False,
        )
        p14c_rec = p14c_wx["receipt"]
        _append_ops_event(
            ops_dir,
            "PHASE14C_PROSPECTIVE_DAILY_REPORT",
            {
                "channel": "WECHAT_SERVERCHAN",
                "separate_prospective_report": True,
                "delivery_mode": p14c_rec["delivery_mode"],
                "delivered": p14c_rec["delivered"],
                "pushid": p14c_rec.get("pushid"),
                "quota_used_today": p14c_wx["quota_after"]["used_today"],
                "quota_limit": p14c_wx["quota_after"]["daily_quota_limit"],
            },
        )
    except Exception as exc:
        p14c_wx = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    print(
        json.dumps(
            {
                "wechat_serverchan_daily_summary": wx,
                "phase14_separate_leveraged_daily_summary": {
                    k: v for k, v in p14_wx.items() if k != "body_rendered"
                } if isinstance(p14_wx, dict) else p14_wx,
                "phase14c_separate_prospective_daily_report": {
                    k: v for k, v in p14c_wx.items() if k != "body_rendered"
                } if isinstance(p14c_wx, dict) else p14c_wx,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
