"""Phase 9 Runner Part 4: External Market Intelligence Validation & Gemini Runtime Verification."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.intel_validation import run_phase9_intel_validation
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    rep = run_phase9_intel_validation(cfg)
    print(
        json.dumps(
            {
                "events_checked": rep["four_timestamp_audit"]["events_checked"],
                "pub_after_ingest_violations": rep["four_timestamp_audit"]["publication_after_ingestion_violations"],
                "macro_panel_status": rep["four_timestamp_audit"]["macro_panel_audit"]["status"],
                "ablation_verdict": rep["paired_macro_ablation_m0_vs_m1"]["incremental_value_verdict"],
                "ablation_sig_count": rep["paired_macro_ablation_m0_vs_m1"]["statistically_significant_improvements_p05"],
                "mean_delta_auc": rep["paired_macro_ablation_m0_vs_m1"]["mean_delta_auc_m1_minus_m0"],
                "mean_delta_brier": rep["paired_macro_ablation_m0_vs_m1"]["mean_delta_brier_m1_minus_m0"],
                "gemini_runtime_status": rep["gemini_runtime_verification"]["runtime_status"],
                "gemini_contract_all_pass": rep["gemini_runtime_verification"]["all_contract_checks_pass"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
