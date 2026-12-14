#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
.venv/bin/python -c "from crypto_assistant_v1.safety import assert_safety_contract; print(assert_safety_contract())"
.venv/bin/python -m pytest
.venv/bin/python scripts/build_manifest.py
