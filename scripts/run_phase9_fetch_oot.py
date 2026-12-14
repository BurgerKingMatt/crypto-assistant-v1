"""Phase 9 Runner: Fetch genuinely unseen 2025H2 OOT dataset (strictly after pre-registration)."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.oot_data import fetch_unseen_oot_2025h2
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    report = fetch_unseen_oot_2025h2(cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
