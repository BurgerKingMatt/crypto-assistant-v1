"""Evidence manifest generator with SHA-256 checksums for full auditability."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import format_beijing, utc_now_iso
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_evidence_manifest(output_path: Path | None = None) -> dict[str, Any]:
    """Scan project evidence artifacts and produce a reproducible SHA-256 manifest."""
    safety_state = assert_safety_contract()
    out_path = assert_workspace_path(
        output_path or (PROJECT_ROOT / "manifests" / "evidence_manifest.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    categories = {
        "configs": PROJECT_ROOT / "configs",
        "source": PROJECT_ROOT / "src",
        "scripts": PROJECT_ROOT / "scripts",
        "tests": PROJECT_ROOT / "tests",
        "data_core": PROJECT_ROOT / "data" / "core",
        "data_intel": PROJECT_ROOT / "data" / "intelligence",
        "data_rwa_isolated": PROJECT_ROOT / "data" / "rwa",
        "data_phase9": PROJECT_ROOT / "data" / "phase9",
        "data_phase10": PROJECT_ROOT / "data" / "phase10",
        "ops_launchd": PROJECT_ROOT / "ops" / "launchd",
        "artifacts": PROJECT_ROOT / "artifacts",
        "audits": PROJECT_ROOT / "audits",
    }

    entries: dict[str, list[dict[str, Any]]] = {}
    total_files = 0
    total_bytes = 0

    for cat, directory in categories.items():
        cat_items: list[dict[str, Any]] = []
        if directory.exists():
            for file_path in sorted(directory.rglob("*")):
                if not file_path.is_file():
                    continue
                if "__pycache__" in file_path.parts or file_path.suffix == ".pyc":
                    continue
                rel = str(file_path.relative_to(PROJECT_ROOT))
                size = file_path.stat().st_size
                cat_items.append(
                    {
                        "path": rel,
                        "size_bytes": size,
                        "sha256": sha256_file(file_path),
                    }
                )
                total_files += 1
                total_bytes += size
        entries[cat] = cat_items

    # Include top-level deliverables if generated
    top_reports: list[dict[str, Any]] = []
    for fname in (
        "CRYPTO_ASSISTANT_V1_FINAL_REPORT_ZH.md",
        "CRYPTO_ASSISTANT_V1_VERDICTS.json",
        "CRYPTO_ASSISTANT_V1_PROFITABILITY_REPORT_ZH.md",
        "CRYPTO_PHASE9_LOSS_ATTRIBUTION_ZH.md",
        "CRYPTO_PHASE9_CHALLENGER_RESEARCH_ZH.md",
        "CRYPTO_PHASE9_OPERATIONAL_READINESS_ZH.md",
        "CRYPTO_PHASE9_FINAL_REPORT_ZH.md",
        "CRYPTO_PHASE9_VERDICTS.json",
        "CRYPTO_PHASE10_DEPLOYMENT_ZH.md",
        "CRYPTO_PHASE10_MICROSTRUCTURE_RESEARCH_ZH.md",
        "CRYPTO_PHASE10_PROSPECTIVE_PROTOCOL_ZH.md",
        "CRYPTO_PHASE10_OPERATIONAL_AUDIT_ZH.md",
        "CRYPTO_PHASE10_VERDICTS.json",
        "pyproject.toml",
        "requirements-lock.txt",
    ):
        fp = PROJECT_ROOT / fname
        if fp.is_file():
            size = fp.stat().st_size
            top_reports.append(
                {
                    "path": fname,
                    "size_bytes": size,
                    "sha256": sha256_file(fp),
                }
            )
            total_files += 1
            total_bytes += size
    entries["deliverables_and_root"] = top_reports

    now_utc = utc_now_iso()
    manifest = {
        "schema_version": "1.0.0",
        "project": "CRYPTO_ASSISTANT_V1",
        "generated_at_utc": now_utc,
        "generated_at_beijing": format_beijing(now_utc),
        "safety_contract": safety_state,
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "workspace_root": str(PROJECT_ROOT),
        },
        "summary": {
            "total_indexed_files": total_files,
            "total_bytes": total_bytes,
            "counts_by_category": {k: len(v) for k, v in entries.items()},
        },
        "files": entries,
    }

    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    return manifest
