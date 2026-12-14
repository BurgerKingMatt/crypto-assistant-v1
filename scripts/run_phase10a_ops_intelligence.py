"""macOS LaunchAgent entry point: Dedicated periodic external market intelligence refresh with freshness monitoring."""

from __future__ import annotations

import json
import sys

from crypto_assistant_v1.config import format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.intelligence.pipeline import run_phase2_intelligence
from crypto_assistant_v1.phase9.ops_service import _append_ops_event, exclusive_ops_lock
from crypto_assistant_v1.safety import SafetyViolationError, assert_safety_contract, assert_workspace_path, redact_secrets


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    lock_path = ops_dir / "intelligence.lock"

    with exclusive_ops_lock(lock_path) as acquired:
        if not acquired:
            now_iso = utc_now_iso()
            out = {
                "status": "SKIPPED_LOCK_HELD",
                "timestamp_utc": now_iso,
                "timestamp_beijing": format_beijing(now_iso),
            }
            print(json.dumps(out, indent=2, ensure_ascii=False))
            return

        try:
            rep = run_phase2_intelligence(cfg)
            fresh = rep.get("intelligence_freshness", {})
            rev = rep.get("gemini_review", {})
            summary = {
                "status": "OK",
                "collected_at_utc": rep.get("collected_at_utc"),
                "collected_at_beijing": rep.get("collected_at_beijing"),
                "freshness_status": rep.get("freshness_status"),
                "sentiment_label_zh": rev.get("sentiment_label_zh"),
                "fresh_events_evaluated": rev.get("fresh_events_evaluated"),
                "stale_events_excluded": rev.get("stale_events_excluded"),
                "fresh_crypto_news_feeds": fresh.get("fresh_crypto_news_feeds"),
                "fresh_macro_series": fresh.get("fresh_macro_series"),
                "fetch_log_summary": rep.get("fetch_log_summary"),
                "frozen_strategy_contract_unchanged": True,
            }
            _append_ops_event(ops_dir, "INTELLIGENCE_REFRESH_COMPLETED", summary)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
        except SafetyViolationError:
            raise
        except Exception as exc:
            now_iso = utc_now_iso()
            err = redact_secrets(f"{type(exc).__name__}: {exc}")
            out = {
                "status": "ERROR_INTELLIGENCE_REFRESH",
                "timestamp_utc": now_iso,
                "timestamp_beijing": format_beijing(now_iso),
                "error": err,
            }
            _append_ops_event(ops_dir, "INTELLIGENCE_REFRESH_ERROR", {"error": err})
            print(json.dumps(out, indent=2, ensure_ascii=False))
            sys.exit(1)


if __name__ == "__main__":
    main()
