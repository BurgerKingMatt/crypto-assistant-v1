"""CLI entry point for Phase 12 full historical benchmark, regime validation, live signal cycle, and Chinese report."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase12.pipeline import run_phase12_full_pipeline
from crypto_assistant_v1.phase12.report_zh import generate_phase12_final_report_zh
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    summary = run_phase12_full_pipeline(cfg)
    rep = generate_phase12_final_report_zh()
    summary["report_zh"] = str(rep)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
