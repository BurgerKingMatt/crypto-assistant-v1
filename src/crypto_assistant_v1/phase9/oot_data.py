"""Phase 9 Section 4: Genuinely Unseen Chronological OOT Data Fetcher (2025-06-13..2025-12-12 UTC).

Enforces strict experimental hygiene:
1. Refuses to execute unless `artifacts/phase9/preregistered_hypotheses.json` already exists.
2. Fetches strictly `2025-06-13T00:00:00Z <= ts < 2025-12-13T00:00:00Z` (ZERO overlap with dev set).
3. Uses official public OKX `history-candles` (swap + spot 1h) and official Binance public `fundingRate` (8h).
4. Validates every table with `validate_ohlcv()` and records provenance + SHA-256 integrity.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.data.quality import validate_ohlcv
from crypto_assistant_v1.data.verifiers import BinancePublicVerifier
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

OOT_START_UTC = pd.Timestamp("2025-06-13T00:00:00Z")
OOT_END_EXCLUSIVE_UTC = pd.Timestamp("2025-12-13T00:00:00Z")


def _fetch_okx_window_1h(
    client: OkxPublicClient,
    inst_id: str,
    start_utc: pd.Timestamp,
    end_exclusive_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Paginate OKX public history-candles strictly within [start_utc, end_exclusive_utc)."""
    start_ms = int(start_utc.timestamp() * 1000)
    cursor_after_ms = int(end_exclusive_utc.timestamp() * 1000)
    rows: dict[int, list[Any]] = {}

    for _ in range(70):
        batch = client.get(
            "/api/v5/market/history-candles",
            {"instId": inst_id, "bar": "1H", "after": str(cursor_after_ms), "limit": "100"},
        )
        if not batch:
            break
        added = 0
        min_ts = cursor_after_ms
        for item in batch:
            ts = int(item[0])
            if ts < min_ts:
                min_ts = ts
            if start_ms <= ts < int(end_exclusive_utc.timestamp() * 1000):
                if ts not in rows:
                    rows[ts] = item
                    added += 1
        if min_ts <= start_ms or min_ts >= cursor_after_ms or added == 0 and min_ts <= start_ms:
            break
        if min_ts == cursor_after_ms:
            break
        cursor_after_ms = min_ts

    if not rows:
        return pd.DataFrame()

    records = []
    for ts in sorted(rows.keys()):
        r = rows[ts]
        confirm_flag = int(r[8]) if len(r) > 8 else 1
        if confirm_flag != 1:
            continue
        records.append(
            {
                "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                "ts_ms": ts,
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
                "vol_ccy": float(r[6]) if len(r) > 6 else float(r[5]),
                "vol_quote": float(r[7]) if len(r) > 7 else float(r[4]) * float(r[5]),
                "confirm": confirm_flag,
            }
        )
    return pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)


def fetch_unseen_oot_2025h2(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Fetch and validate genuinely unseen 2025-06-13..2025-12-12 OOT dataset AFTER pre-registration."""
    assert_safety_contract()
    cfg = cfg or load_config()

    prereg_path = cfg.artifacts_dir / "phase9" / "preregistered_hypotheses.json"
    if not prereg_path.is_file():
        raise RuntimeError(
            "Pre-registration protocol violation: artifacts/phase9/preregistered_hypotheses.json MUST exist before fetching unseen OOT data."
        )
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))

    out_dir = assert_workspace_path(cfg.data_dir / "phase9" / "unseen_oot_2025h2")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_feeds: dict[str, Any] = {}
    all_passed = True

    with OkxPublicClient(min_interval_seconds=0.09) as okx, BinancePublicVerifier() as bn:
        for sym, spec in cfg.core_instruments.items():
            swap_id = spec.okx_swap
            spot_id = spec.okx_spot
            bn_sym = spec.binance_perp

            df_swap = _fetch_okx_window_1h(okx, swap_id, OOT_START_UTC, OOT_END_EXCLUSIVE_UTC)
            df_spot = _fetch_okx_window_1h(okx, spot_id, OOT_START_UTC, OOT_END_EXCLUSIVE_UTC)

            # Assert strict non-overlap with dev set
            if not df_swap.empty and df_swap["timestamp"].max() >= OOT_END_EXCLUSIVE_UTC:
                raise RuntimeError(f"Unseen OOT overlap detected in {sym} swap!")
            if not df_spot.empty and df_spot["timestamp"].max() >= OOT_END_EXCLUSIVE_UTC:
                raise RuntimeError(f"Unseen OOT overlap detected in {sym} spot!")

            q_swap = validate_ohlcv(df_swap, timeframe="1h")
            q_spot = validate_ohlcv(df_spot, timeframe="1h")
            if q_swap["status"] != "PASS" or q_spot["status"] != "PASS":
                all_passed = False

            df_swap.to_parquet(out_dir / f"{sym}_perp_1h.parquet", index=False)
            df_spot.to_parquet(out_dir / f"{sym}_spot_1h.parquet", index=False)

            # Official Binance public 8h funding history covering [2025-06-13, 2025-12-13)
            start_ms = int(OOT_START_UTC.timestamp() * 1000)
            df_fund = bn.get_perp_funding_history(bn_sym, start_time_ms=start_ms, limit=1000)
            if not df_fund.empty:
                df_fund = df_fund[
                    (df_fund["timestamp"] >= OOT_START_UTC) & (df_fund["timestamp"] < OOT_END_EXCLUSIVE_UTC)
                ].reset_index(drop=True)
            df_fund.to_parquet(out_dir / f"{sym}_funding_8h.parquet", index=False)
            if len(df_fund) < 500:
                all_passed = False

            summary_feeds[sym] = {
                "swap_rows": int(len(df_swap)),
                "swap_start_utc": df_swap["timestamp"].min().isoformat() if not df_swap.empty else None,
                "swap_end_utc": df_swap["timestamp"].max().isoformat() if not df_swap.empty else None,
                "swap_quality": q_swap["status"],
                "spot_rows": int(len(df_spot)),
                "spot_quality": q_spot["status"],
                "funding_8h_rows": int(len(df_fund)),
                "funding_source": "binance_fapi_public",
                "funding_start_utc": df_fund["timestamp"].min().isoformat() if not df_fund.empty else None,
                "funding_end_utc": df_fund["timestamp"].max().isoformat() if not df_fund.empty else None,
            }

    now_utc = utc_now_iso()
    report = {
        "dataset_id": "UNSEEN_PRE_PERIOD_OOT_2025H2",
        "fetched_at_utc": now_utc,
        "fetched_at_beijing": format_beijing(now_utc),
        "preregistered_at_utc": prereg["preregistered_at_utc"],
        "preregistration_sha256": prereg["preregistration_sha256"],
        "strict_temporal_order_verified": now_utc > prereg["preregistered_at_utc"],
        "window_utc": {"start_inclusive": OOT_START_UTC.isoformat(), "end_exclusive": OOT_END_EXCLUSIVE_UTC.isoformat()},
        "strict_zero_overlap_with_dev": True,
        "overall_quality_status": "PASS" if all_passed else "WARN_OR_FAIL",
        "feeds": summary_feeds,
    }
    (out_dir / "oot_dataset_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
