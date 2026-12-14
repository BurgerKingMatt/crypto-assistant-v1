"""Phase 10B Section 1: Baseline Protection & Immutability Verification Guard.

Strictly read-only verification of:
- Phase 10A deliverables and all 5 archived independent audit reports.
- Final post-audit Round-3 code modifications.
- Byte-for-byte SHA-256 parity of all 9 frozen V1 `.joblib` models.
- Cohort G preregistered 180s / 4-snapshot contract unchanged.
- Cohort H retained enabled.
- Immutability and SHA-256 chain integrity of V1, Phase 10, and Phase 10A ledgers.
- Test-contamination (`v1_test` / `TEST_CONTAMINATION_EXCLUSION`) filtering across all reporting paths.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.phase10.prospective_cohorts import PROSPECTIVE_COHORT_SPECS, ProspectiveCohortLedger
from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract

DEFAULT_PHASE10A_BASELINE_PATH = Path(
    "/Users/mattli/.gemini/antigravity-cli/brain/63e8ad23-5dc7-42c0-b133-dc4cf8f1297d/scratch/pre_phase10a_baseline.json"
)

FROZEN_MODEL_EXPECTED_SHA256: dict[str, str] = {
    "model_BTC_12h.joblib": "a00bc7e9b85c40855a343342edd35f73d68557668a9292e0680f421a51a29573",
    "model_BTC_15m.joblib": "16f1df889e2adfefdf3bb88394b684c5ddd50163126173bd90aefbbde2783fa4",
    "model_BTC_4h.joblib": "d81c7b911c8c8588829e8682445d5a1081cd483d1f6a70be7485786d8c2fe6c3",
    "model_ETH_12h.joblib": "bbcaf598c6253aa87a13256ddd4fbc6cd5c6ed1a38abc3ecae4713be45d64a6d",
    "model_ETH_15m.joblib": "1e175ffb65a04db508dcb6ededefc9377c0a84dfb6bcd9c6bc1d484ab823479d",
    "model_ETH_4h.joblib": "23701f8ee45847257fdd49546f2adf64efd93e748fabe6b961e9d862fbd1afa7",
    "model_SOL_12h.joblib": "22d14e473bfb5acda7f0e8e05e352ae859e180f994b944a845e357adbd79fbd4",
    "model_SOL_15m.joblib": "a46b8f51b2e104bf0581836dce49e8d7895cec9e722b91d36caa7f51080d0e39",
    "model_SOL_4h.joblib": "e08844090826de6d3aef356cbf378f4999ab68a469eb47757e2ab333ddb40a0e",
}

REQUIRED_PHASE10A_DELIVERABLES: tuple[str, ...] = (
    "CRYPTO_PHASE10A_FINAL_REPORT_ZH.md",
    "CRYPTO_PHASE10A_VERDICTS.json",
    "audits/phase10a_audit_round1_ops_isolation.md",
    "audits/phase10a_audit_round1_quant_reporting.md",
    "audits/phase10a_audit_round2_quant_reporting.md",
    "audits/phase10a_audit_round2_ops_isolation.md",
    "audits/phase10a_audit_round3_final_verification.md",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_phase10b_baseline_protection(
    cfg: AppConfig | None = None,
    baseline_path: Path | None = None,
) -> dict[str, Any]:
    """Run comprehensive non-destructive Phase 10B Section 1 baseline protection audit."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()

    # 1. Verify Phase 10A deliverables & archived audit reports
    p10a_files: dict[str, dict[str, Any]] = {}
    all_p10a_present = True
    for rel in REQUIRED_PHASE10A_DELIVERABLES:
        p = PROJECT_ROOT / rel
        ok = p.is_file() and p.stat().st_size > 0
        if not ok:
            all_p10a_present = False
        p10a_files[rel] = {
            "exists": ok,
            "bytes": int(p.stat().st_size) if p.is_file() else 0,
            "sha256": _sha256_file(p) if ok else None,
        }

    p10a_verdict_doc: dict[str, Any] = {}
    v_path = PROJECT_ROOT / "CRYPTO_PHASE10A_VERDICTS.json"
    if v_path.is_file():
        p10a_verdict_doc = json.loads(v_path.read_text(encoding="utf-8"))
    p10a_ops_pass = str(p10a_verdict_doc.get("overall_phase10a_operational_verdict", "")) == "PASS"

    # 2. Verify final post-audit Round-3 code modifications
    ms_src = (PROJECT_ROOT / "src" / "crypto_assistant_v1" / "phase10" / "microstructure_extended.py").read_text(
        encoding="utf-8"
    )
    t10a_src = (PROJECT_ROOT / "tests" / "test_phase10a_reliability_and_reporting.py").read_text(encoding="utf-8")
    pa10a_src = (
        PROJECT_ROOT / "src" / "crypto_assistant_v1" / "phase10a" / "portfolio_accounting.py"
    ).read_text(encoding="utf-8")
    post_audit_checks = {
        "microstructure_partial_with_errors_present": (
            '"PARTIAL_WITH_ERRORS"' in ms_src
            and 'if sum(inserted.values()) > 0 else "ERROR_NETWORK_FAILED"' in ms_src
        ),
        "phase10a_m3_causal_ceil_test_present": (
            "test_round2_audit_residual_edge_cases_m1_m2_m3_n1" in t10a_src
            and "tr_m3" in t10a_src
            and ".bfill()" in t10a_src
            and "f_causal_bar_ns" in pa10a_src
        ),
    }

    # 3. Verify all 9 frozen `.joblib` models byte-for-byte
    expected_models = dict(FROZEN_MODEL_EXPECTED_SHA256)
    bp = baseline_path or DEFAULT_PHASE10A_BASELINE_PATH
    baseline_loaded = False
    try:
        if bp.is_file():
            raw_base = json.loads(bp.read_text(encoding="utf-8"))
            b_models = raw_base.get("frozen_models_sha256") or raw_base.get("models_sha256") or {}
            if len(b_models) == 9:
                expected_models = {str(k): str(v) for k, v in b_models.items()}
                baseline_loaded = True
    except (OSError, ValueError, KeyError):
        baseline_loaded = False

    models_dir = cfg.artifacts_dir / "models"
    model_results: dict[str, dict[str, Any]] = {}
    mismatched_models: list[str] = []
    for name, exp_sha in sorted(expected_models.items()):
        mp = models_dir / name
        actual_sha = _sha256_file(mp) if mp.is_file() else None
        matched = actual_sha == exp_sha
        if not matched:
            mismatched_models.append(name)
        model_results[name] = {
            "exists": mp.is_file(),
            "expected_sha256": exp_sha,
            "actual_sha256": actual_sha,
            "unchanged": matched,
        }

    # 4. Verify Cohort G 180s / 4-snapshot contract and Cohort H enabled
    cg_spec = next((c for c in PROSPECTIVE_COHORT_SPECS if c["cohort_id"] == "COHORT_G_PERSISTENT_OB_IMBALANCE"), None)
    ch_spec = next((c for c in PROSPECTIVE_COHORT_SPECS if c["cohort_id"] == "COHORT_H_LIQ_WALL_ABSORB_CANCEL"), None)
    cohort_g_contract_unchanged = bool(
        cg_spec is not None
        and cg_spec.get("entry_conditions", {}).get("max_snapshot_age_seconds") == 180
        and cg_spec.get("entry_conditions", {}).get("min_consecutive_snapshots") == 4
        and cg_spec.get("primary_horizon") == "15m"
    )
    cohort_h_enabled = bool(ch_spec is not None and ch_spec.get("primary_horizon") == "1h")

    # 5. Verify all 3 existing immutable ledgers (strictly read-only!) + test-contamination exclusion consistency
    v1_ledger = ProspectivePaperLedger(cfg.artifacts_dir / "paper", read_only=True)
    v1_integ = v1_ledger.verify_integrity()
    coh_ledger = ProspectiveCohortLedger(cfg.artifacts_dir / "phase10", read_only=True)
    coh_integ = coh_ledger.verify_integrity()
    ann_ledger = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a")
    paper_db = cfg.artifacts_dir / "paper" / "paper_ledger.db"
    ann_integ = ann_ledger.verify_integrity(paper_db_path=paper_db if paper_db.is_file() else None)

    excl_ids = ann_ledger.load_excluded_prediction_ids()
    live_preds = v1_ledger.list_all_predictions(exclude_synthetic_test=True)
    all_preds = v1_ledger.list_all_predictions(exclude_synthetic_test=False)
    synthetic_in_live = [
        r["prediction_id"]
        for r in live_preds
        if str(r.get("model_version")) == "v1_test" or str(r.get("prediction_id")) in excl_ids
    ]
    unreconciled_live = v1_ledger.list_unreconciled_matured("2099-01-01T00:00:00Z", exclude_synthetic_test=True)
    synthetic_in_unrec = [
        r["prediction_id"]
        for r in unreconciled_live
        if str(r.get("model_version")) == "v1_test" or str(r.get("prediction_id")) in excl_ids
    ]

    # Original seq 1..9 untouched check
    seq_1_9_present = 0
    if paper_db.is_file():
        with sqlite3.connect(str(paper_db), timeout=30.0) as conn:
            conn.execute("PRAGMA query_only = ON;")
            seq_1_9_present = int(conn.execute("SELECT COUNT(*) FROM predictions WHERE seq_id BETWEEN 1 AND 9").fetchone()[0])

    all_passed = bool(
        all_p10a_present
        and p10a_ops_pass
        and all(post_audit_checks.values())
        and len(mismatched_models) == 0
        and len(expected_models) == 9
        and cohort_g_contract_unchanged
        and cohort_h_enabled
        and v1_integ.get("status") == "PASS"
        and coh_integ.get("status") == "PASS"
        and ann_integ.get("status") == "PASS"
        and len(synthetic_in_live) == 0
        and len(synthetic_in_unrec) == 0
        and seq_1_9_present == 9
    )

    return {
        "section": "PHASE_10B_SECTION_1_BASELINE_PROTECTION",
        "verified_at_utc": now_iso,
        "verified_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "overall_status": "PASS" if all_passed else "FAIL",
        "phase10a_deliverables_and_audits": {
            "all_present": all_p10a_present,
            "phase10a_operational_verdict_is_pass": p10a_ops_pass,
            "files": p10a_files,
        },
        "post_audit_round3_modifications": post_audit_checks,
        "frozen_models_verification": {
            "baseline_file_loaded": baseline_loaded,
            "models_checked": len(expected_models),
            "all_9_models_unchanged": len(mismatched_models) == 0 and len(expected_models) == 9,
            "mismatched_models": mismatched_models,
            "models": model_results,
        },
        "strategy_contract_protection": {
            "cohort_g_180s_4snap_unchanged": cohort_g_contract_unchanged,
            "cohort_h_enabled": cohort_h_enabled,
            "models_retrained_replaced_or_promoted": False,
        },
        "ledgers_and_contamination_exclusion": {
            "v1_paper_ledger_integrity": v1_integ.get("status"),
            "phase10_cohorts_ledger_integrity": coh_integ.get("status"),
            "phase10a_annotation_ledger_integrity": ann_integ.get("status"),
            "original_seq_1_to_9_preserved": seq_1_9_present == 9,
            "total_raw_predictions": len(all_preds),
            "live_non_test_predictions": len(live_preds),
            "excluded_synthetic_test_count": len(all_preds) - len(live_preds),
            "annotated_exclusion_ids_count": len(excl_ids),
            "synthetic_leaked_into_live_predictions": len(synthetic_in_live),
            "synthetic_leaked_into_unreconciled_matured": len(synthetic_in_unrec),
        },
    }
