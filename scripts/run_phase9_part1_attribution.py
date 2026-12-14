"""Phase 9 Runner Part 1: Evidence Reconciliation (Section 1) & Deep Loss Attribution (Section 2)."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.attribution import run_phase9_deep_loss_attribution
from crypto_assistant_v1.phase9.reconciliation import run_evidence_reconciliation
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    rec = run_evidence_reconciliation(cfg)
    print(
        json.dumps(
            {
                "reconciliation_manifest_status": rec["manifest_verification"]["status"],
                "expected_files": rec["manifest_verification"]["expected_files"],
                "verified_exact_sha256": rec["manifest_verification"]["verified_exact_sha256"],
                "frozen_models": rec["frozen_models_and_ledger"]["frozen_joblib_models_preserved"],
                "ledger_integrity": rec["frozen_models_and_ledger"]["ledger_integrity"]["status"],
                "wf_exact_repro": rec["phase4_wf_reproduction"]["all_exact_reproduced"],
                "wf_checked": rec["phase4_wf_reproduction"]["strategies_checked"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    attr = run_phase9_deep_loss_attribution(cfg)
    print(
        json.dumps(
            {
                "strategies_attributed": attr["strategies_attributed"],
                "phase4_parity_status": attr["phase4_parity_status"],
                "phase4_parity_errors": attr["phase4_parity_errors"],
                "cross_strategy_synthesis": attr["cross_strategy_synthesis"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
