"""macOS LaunchAgent entry point: Continuous public market microstructure & multi-TF OHLCV collector."""

from __future__ import annotations

import json
import sys

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase10.microstructure_extended import collect_phase10_full_microstructure_cycle
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    # 6 sequential 50-level L2 book snapshots (spaced 4s) + wall creation/absorption/cancellation
    # + liquidity deterioration + spot/perp taker CVD + 5m/1h OI + funding/basis/discrepancy
    # + deduplicated liquidations + live 36-feed multi-TF OHLCV (strictly isolated from V1 data/core).
    res = collect_phase10_full_microstructure_cycle(
        cfg,
        n_snapshots=6,
        interval_seconds=4.0,
        collect_ohlcv_all_tfs=True,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res.get("status") == "ERROR_NETWORK_FAILED":
        sys.exit(1)


if __name__ == "__main__":
    main()
