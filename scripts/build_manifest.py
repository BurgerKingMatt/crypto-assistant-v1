#!/usr/bin/env python3
"""Build SHA-256 evidence manifest for CRYPTO_ASSISTANT_V1."""

from __future__ import annotations

import json

from crypto_assistant_v1.manifest import build_evidence_manifest


def main() -> None:
    manifest = build_evidence_manifest()
    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
