"""Phase 9 Runner: Seal Pre-Registered Challenger Hypotheses BEFORE touching unseen OOT data."""

from __future__ import annotations

import json

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.preregistration import create_preregistration_artifact
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    prereg = create_preregistration_artifact(cfg, overwrite=False)
    print(
        json.dumps(
            {
                "preregistered_at_utc": prereg["preregistered_at_utc"],
                "preregistration_sha256": prereg["preregistration_sha256"],
                "summary_counts": prereg["summary_counts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
