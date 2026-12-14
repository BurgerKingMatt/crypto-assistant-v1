"""Push the latest valid actionable Phase 12 unified research signal(s) immediately to WeChat (ServerChan)
using the Phase 12B bilingual end-user notification UX renderer."""

from __future__ import annotations

import argparse
import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.wechat_serverchan import dispatch_latest_valid_unified_signal_to_wechat
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    parser = argparse.ArgumentParser(description="Push latest valid bilingual research signal to WeChat.")
    parser.add_argument("--dedup-prefix", default="p12b_bilingual_signal", help="Deduplication key prefix.")
    parser.add_argument("--dry-run", action="store_true", help="Render and log to dry-run outbox without live HTTP POST.")
    args = parser.parse_args()

    assert_safety_contract()
    cfg = load_config()
    res = dispatch_latest_valid_unified_signal_to_wechat(cfg, dry_run=bool(args.dry_run), dedup_prefix=str(args.dedup_prefix))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
