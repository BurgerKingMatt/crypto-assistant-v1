"""macOS LaunchAgent entry point: Continuous public market microstructure & multi-TF OHLCV collector."""

from __future__ import annotations

import json
import sys

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase10.microstructure_extended import collect_phase10_full_microstructure_cycle
from crypto_assistant_v1.phase13a.live_marketdata import collect_phase13a_market_data
from crypto_assistant_v1.phase13bc.live_14perp_marketdata import collect_phase13bc_14perp_market_data
from crypto_assistant_v1.phase14c.okx_point_in_time_collector import collect_okx_point_in_time_evidence
from crypto_assistant_v1.safety import assert_safety_contract, redact_secrets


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
    # Isolated Phase 13A 7-asset spot 1D + live spot tickers + official OKX 8h settled funding history
    # (exception-isolated so it NEVER disrupts core microstructure collection!)
    try:
        res["phase13a_basket_and_funding"] = collect_phase13a_market_data(cfg)
    except Exception as exc:
        res["phase13a_basket_and_funding"] = {
            "status": "ERROR",
            "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
        }
    # Isolated Phase 13BC 14-coin OKX perpetual 1D OHLCV + live perp tickers + settled funding
    # (completes live coverage for AVAX, LINK, LTC, DOT, ATOM, NEAR, UNI + 7 majors!)
    try:
        res["phase13bc_14perp_marketdata"] = collect_phase13bc_14perp_market_data(cfg)
    except Exception as exc:
        res["phase13bc_14perp_marketdata"] = {
            "status": "ERROR",
            "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
        }
    # Isolated Phase 14C native OKX point-in-time OI, funding, mark price, L2 book & public tick trades
    try:
        res["phase14c_okx_pit_evidence"] = collect_okx_point_in_time_evidence(cfg)
    except Exception as exc:
        res["phase14c_okx_pit_evidence"] = {
            "status": "ERROR",
            "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
        }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if res.get("status") == "ERROR_NETWORK_FAILED":
        sys.exit(1)


if __name__ == "__main__":
    main()
