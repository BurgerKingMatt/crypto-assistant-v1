"""Standalone entry point: Separate Phase 14 10x Leveraged Perpetual Research WeChat Daily Summary."""

from __future__ import annotations

import argparse
import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.wechat_serverchan import dispatch_phase14_leveraged_daily_summary
from crypto_assistant_v1.phase14.live_10x_paper_engine import run_phase14_10x_live_paper_cycle
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    parser = argparse.ArgumentParser(description="Dispatch separate Phase 14 10x leveraged WeChat daily summary.")
    parser.add_argument("--dry-run", action="store_true", help="Do not call live ServerChan API.")
    parser.add_argument("--slot-label", type=str, default=None, help="Optional custom bilingual slot label.")
    parser.add_argument("--dedup-key", type=str, default=None, help="Optional explicit deduplication key.")
    parser.add_argument("--skip-refresh", action="store_true", help="Skip refreshing live 10x status prior to dispatch.")
    args = parser.parse_args()

    cfg = load_config()
    p14_refresh = None
    if not args.skip_refresh:
        p14_refresh = run_phase14_10x_live_paper_cycle(cfg)

    res = dispatch_phase14_leveraged_daily_summary(
        cfg,
        slot_label=args.slot_label,
        dedup_key=args.dedup_key,
        dry_run=bool(args.dry_run),
    )
    print(
        json.dumps(
            {
                "phase14_live_refresh_status": p14_refresh.get("status") if isinstance(p14_refresh, dict) else "SKIPPED",
                "phase14_leveraged_wechat_summary": {
                    k: v for k, v in res.items() if k != "body_rendered"
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
