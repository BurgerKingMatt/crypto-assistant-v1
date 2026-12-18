"""Phase 13D Section 10: Prospective Observation Parameter & Selection Policy Freeze Guard.

Seals exact SHA-256 hashes of:
  1. All 9 frozen V1 `.joblib` model artifacts.
  2. Frozen `POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05` model selection contract.
  3. Frozen Phase 10B, 13A, 13B, and 13BC 7-Sleeve preregistration manifests.
  4. Frozen Phase 13D unified recommendation lifecycle & notification policy contracts.

Provides read-only runtime drift verification (`verify_prospective_parameter_freeze`)
integrated into the operational watchdog so any unauthorized parameter, model, or
selection-policy mutation during prospective observation fails closed immediately.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase10b.baseline_guard import FROZEN_MODEL_EXPECTED_SHA256
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

FREEZE_MANIFEST_REL_PATH = Path("phase13d") / "prospective_freeze_manifest.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_sha256(
    path: Path,
    *,
    ignore_keys: tuple[str, ...] = (),
    sealed_project_root: str | None = None,
) -> str:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        if ignore_keys:
            obj = {k: v for k, v in obj.items() if k not in ignore_keys}
        if (
            sealed_project_root
            and isinstance(obj.get("safety_contract"), dict)
            and obj["safety_contract"].get("PROJECT_ROOT") == str(PROJECT_ROOT)
        ):
            sc = dict(obj["safety_contract"])
            sc["PROJECT_ROOT"] = sealed_project_root
            obj = dict(obj, safety_contract=sc)
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _freeze_targets(cfg: AppConfig) -> list[dict[str, Any]]:
    root = PROJECT_ROOT
    return [
        {
            "key": "policy5_model_selection_contract",
            "path": root / "CRYPTO_PHASE13BC_MODEL_SELECTION_CONTRACT.json",
            "mode": "json_ignore_timestamps",
            "ignore_keys": ("generated_at_utc", "generated_at_beijing"),
        },
        {
            "key": "unified_recommendation_lifecycle_contract",
            "path": root / "CRYPTO_PHASE13BC_RECOMMENDATION_CONTRACT.json",
            "mode": "json_ignore_timestamps",
            "ignore_keys": ("generated_at_utc", "generated_at_beijing"),
        },
        {
            "key": "notification_severity_policy",
            "path": root / "CRYPTO_PHASE13BC_NOTIFICATION_POLICY.json",
            "mode": "json_ignore_timestamps",
            "ignore_keys": ("generated_at_utc", "generated_at_beijing"),
        },
        {
            "key": "phase10b_preregistration",
            "path": cfg.artifacts_dir / "phase10b" / "phase10b_preregistration.json",
            "mode": "raw_sha256",
            "ignore_keys": (),
        },
        {
            "key": "phase13a_preregistration",
            "path": cfg.artifacts_dir / "phase13a" / "phase13a_preregistered_strategies.json",
            "mode": "raw_sha256",
            "ignore_keys": (),
        },
        {
            "key": "phase13b_preregistration",
            "path": cfg.artifacts_dir / "phase13b" / "phase13b_preregistered_strategies.json",
            "mode": "raw_sha256",
            "ignore_keys": (),
        },
        {
            "key": "phase13bc_7sleeve_preregistration",
            "path": cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_preregistered.json",
            "mode": "raw_sha256",
            "ignore_keys": (),
        },
    ]


def _hash_target(spec: dict[str, Any], *, sealed_project_root: str | None = None) -> str | None:
    p = Path(spec["path"])
    if not p.is_file():
        return None
    if spec["mode"] == "json_ignore_timestamps":
        return _canonical_json_sha256(
            p,
            ignore_keys=tuple(spec.get("ignore_keys") or ()),
            sealed_project_root=sealed_project_root,
        )
    return _sha256_file(p)


def _resolve_models_dir(cfg: AppConfig) -> Path:
    cand = cfg.artifacts_dir / "models"
    if cand.is_dir():
        return cand
    return PROJECT_ROOT / "artifacts" / "models"


def seal_prospective_parameter_freeze(
    cfg: AppConfig | None = None,
    *,
    overwrite: bool = False,
    write_root_deliverable: bool = True,
) -> dict[str, Any]:
    """Seal immutable SHA-256 manifest freezing all models, strategy parameters, and selection policies."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    manifest_path = cfg.artifacts_dir / FREEZE_MANIFEST_REL_PATH
    if manifest_path.is_file() and not overwrite:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if write_root_deliverable:
            _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE13D_PARAMETER_FREEZE.json", existing)
        return existing

    # 1. Verify & record all 9 frozen V1 `.joblib` model hashes
    models_dir = _resolve_models_dir(cfg)
    frozen_v1_models: dict[str, str] = {}
    mismatches: list[str] = []
    for fname, expected_sha in sorted(FROZEN_MODEL_EXPECTED_SHA256.items()):
        fp = models_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing frozen V1 model artifact: {fp}")
        actual = _sha256_file(fp)
        if actual != expected_sha:
            mismatches.append(f"{fname}:expected={expected_sha}:actual={actual}")
        frozen_v1_models[fname] = actual
    if mismatches:
        raise RuntimeError(f"REFUSED_FREEZE_V1_MODEL_MISMATCH:{mismatches}")

    # 2. Record exact SHA-256 of all frozen selection policy & preregistration contracts
    contracts: dict[str, dict[str, Any]] = {}
    missing_contracts: list[str] = []
    for spec in _freeze_targets(cfg):
        hval = _hash_target(spec)
        if hval is None:
            missing_contracts.append(spec["key"])
            continue
        p = Path(spec["path"])
        rel = str(p.relative_to(PROJECT_ROOT)) if str(p).startswith(str(PROJECT_ROOT)) else str(p)
        contracts[spec["key"]] = {
            "path": rel,
            "hash_mode": spec["mode"],
            "sha256": hval,
        }
    if missing_contracts:
        raise FileNotFoundError(f"Cannot seal freeze manifest; missing required frozen contracts: {missing_contracts}")

    now_iso = utc_now_iso()
    manifest: dict[str, Any] = {
        "schema": "CRYPTO_PHASE13D_PROSPECTIVE_PARAMETER_FREEZE_MANIFEST_V1",
        "sealed_at_utc": now_iso,
        "sealed_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "freeze_policy": (
            "All V1 model weights, POLICY_5 model selection thresholds/allowlists, lifecycle rules, "
            "and Phase 10B/13A/13B/13BC strategy parameters are strictly frozen during prospective observation. "
            "Any modification requires a new preregistered research phase or legitimate causal 2027 annual reselection."
        ),
        "frozen_v1_models_sha256": frozen_v1_models,
        "frozen_contracts_sha256": contracts,
    }
    seal_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    manifest["freeze_manifest_sha256"] = seal_sha

    _atomic_write_json(manifest_path, manifest)
    if write_root_deliverable:
        _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE13D_PARAMETER_FREEZE.json", manifest)
    return manifest


def verify_prospective_parameter_freeze(
    cfg: AppConfig | None = None,
    *,
    require_initialized: bool = False,
) -> dict[str, Any]:
    """Read-only verification of all 9 frozen V1 models, selection policy, and all 7 frozen contracts.
    Fails closed (`status='FAIL'`) if the manifest is missing after initialization (e.g. deleted while
    `CRYPTO_PHASE13D_PARAMETER_FREEZE.json` exists or `require_initialized=True`), if any expected model
    or contract key was stripped, or if any SHA-256 hash drifted."""
    cfg = cfg or load_config()
    manifest_path = cfg.artifacts_dir / FREEZE_MANIFEST_REL_PATH
    root_copy_path = PROJECT_ROOT / "CRYPTO_PHASE13D_PARAMETER_FREEZE.json"
    default_artifacts = cfg.artifacts_dir.resolve() == (PROJECT_ROOT / "artifacts").resolve()

    if not manifest_path.is_file():
        should_fail_closed = bool(require_initialized or (default_artifacts and root_copy_path.is_file()))
        return {
            "status": "FAIL" if should_fail_closed else "NOT_INITIALIZED",
            "models_verified": 0,
            "models_expected": len(FROZEN_MODEL_EXPECTED_SHA256),
            "contracts_verified": 0,
            "contracts_expected": len(_freeze_targets(cfg)),
            "drifts": ["missing_freeze_manifest_after_initialization"] if should_fail_closed else [],
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    drifts: list[str] = []

    # Verify manifest internal SHA-256
    recorded_seal = manifest.get("freeze_manifest_sha256")
    body_no_seal = {k: v for k, v in manifest.items() if k != "freeze_manifest_sha256"}
    recomputed_seal = hashlib.sha256(json.dumps(body_no_seal, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if recorded_seal != recomputed_seal:
        drifts.append("freeze_manifest_sha256_tampered")

    # Verify parity with root deliverable when running against default workspace artifacts_dir
    if default_artifacts and root_copy_path.is_file():
        try:
            root_doc = json.loads(root_copy_path.read_text(encoding="utf-8"))
            if root_doc.get("freeze_manifest_sha256") != recorded_seal:
                drifts.append("root_freeze_deliverable_sha256_mismatch")
        except Exception:
            drifts.append("root_freeze_deliverable_unreadable")

    # Enforce exact key-set completeness AND SHA-256 parity across ALL 9 frozen V1 `.joblib` models
    models_dir = _resolve_models_dir(cfg)
    exp_models = manifest.get("frozen_v1_models_sha256") or {}
    expected_model_keys = set(FROZEN_MODEL_EXPECTED_SHA256.keys())
    if set(exp_models.keys()) != expected_model_keys:
        missing_mk = sorted(expected_model_keys - set(exp_models.keys()))
        extra_mk = sorted(set(exp_models.keys()) - expected_model_keys)
        if missing_mk:
            drifts.append(f"freeze_manifest_missing_v1_models:{missing_mk}")
        if extra_mk:
            drifts.append(f"freeze_manifest_unexpected_v1_models:{extra_mk}")

    models_ok = 0
    for fname in sorted(expected_model_keys):
        fp = models_dir / fname
        if not fp.is_file():
            drifts.append(f"missing_v1_model:{fname}")
        else:
            actual = _sha256_file(fp)
            if actual != exp_models.get(fname) or actual != FROZEN_MODEL_EXPECTED_SHA256.get(fname):
                drifts.append(f"v1_model_hash_drift:{fname}")
            else:
                models_ok += 1

    # Enforce exact key-set completeness AND SHA-256 parity across ALL 7 frozen contracts/preregistrations
    spec_by_key = {s["key"]: s for s in _freeze_targets(cfg)}
    expected_contract_keys = set(spec_by_key.keys())
    exp_contracts = manifest.get("frozen_contracts_sha256") or {}
    if set(exp_contracts.keys()) != expected_contract_keys:
        missing_ck = sorted(expected_contract_keys - set(exp_contracts.keys()))
        extra_ck = sorted(set(exp_contracts.keys()) - expected_contract_keys)
        if missing_ck:
            drifts.append(f"freeze_manifest_missing_contracts:{missing_ck}")
        if extra_ck:
            drifts.append(f"freeze_manifest_unexpected_contracts:{extra_ck}")

    sealed_root = (manifest.get("safety_contract") or {}).get("PROJECT_ROOT")
    contracts_ok = 0
    for key in sorted(expected_contract_keys):
        spec = spec_by_key[key]
        info = exp_contracts.get(key) or {}
        actual_h = _hash_target(spec, sealed_project_root=sealed_root)
        if actual_h is None:
            drifts.append(f"missing_frozen_contract:{key}")
        elif actual_h != info.get("sha256"):
            drifts.append(f"frozen_contract_drift:{key}")
        else:
            contracts_ok += 1

    return {
        "status": "PASS" if not drifts else "FAIL",
        "sealed_at_utc": manifest.get("sealed_at_utc"),
        "freeze_manifest_sha256": recorded_seal,
        "models_verified": models_ok,
        "models_expected": len(expected_model_keys),
        "contracts_verified": contracts_ok,
        "contracts_expected": len(expected_contract_keys),
        "drifts": drifts,
    }
