"""Send today's verified Phase 11 historical backtest & profitability comparison report via ServerChan WeChat.

Prints ONLY redacted receipt metadata (never reads or exposes the raw SendKey).
"""

from __future__ import annotations

import json
import sys

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.wechat_serverchan import dispatch_scheduled_wechat_profitability_summary
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    result = dispatch_scheduled_wechat_profitability_summary(
        cfg,
        category="phase11_initial_report",
        slot_label="Phase11研究汇报",
        dedup_key="phase11_initial_report:2026-12-14",
        dry_run=False,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    rec = result.get("receipt") or {}
    if not rec.get("delivered") and rec.get("delivery_mode") != "SKIPPED_DUPLICATE":
        sys.exit(2)


if __name__ == "__main__":
    main()
