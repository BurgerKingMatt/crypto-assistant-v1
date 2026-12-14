"""Tests for Phase 1 OHLCV validation, order book quality checks, cross-exchange verification, and timezones."""

from __future__ import annotations

import pandas as pd

from crypto_assistant_v1.config import format_beijing, format_utc
from crypto_assistant_v1.data.quality import (
    analyze_orderbook_snapshot,
    compare_cross_exchange_prices,
    validate_ohlcv,
)


def test_utc_and_beijing_timezone_formatting() -> None:
    iso = "2026-12-13T00:00:00Z"
    assert format_utc(iso) == "2026-12-13T00:00:00Z"
    assert format_beijing(iso) == "2026-12-13 08:00:00 CST (UTC+8)"


def test_validate_ohlcv_pass_warn_and_fail() -> None:
    ts = pd.date_range("2026-01-01", periods=10, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "ts_ms": (ts.astype("int64") // 10**6).to_numpy(),
            "open": [100.0] * 10,
            "high": [102.0] * 10,
            "low": [99.0] * 10,
            "close": [101.0] * 10,
            "volume": [50.0] * 10,
        }
    )
    server_ms = int(df["ts_ms"].iloc[-1]) + 3600 * 1000
    assert validate_ohlcv(df, "1h", server_time_ms=server_ms)["status"] == "PASS"

    # Introduce missing bar gap -> WARN
    df_gap = df.drop(index=[4]).reset_index(drop=True)
    q_gap = validate_ohlcv(df_gap, "1h", server_time_ms=server_ms)
    assert q_gap["status"] == "WARN"
    assert q_gap["gap_count"] == 1
    assert q_gap["missing_bars_total"] == 1

    # Introduce OHLC violation (high < close) -> FAIL
    df_bad = df.copy()
    df_bad.loc[2, "high"] = 95.0
    assert validate_ohlcv(df_bad, "1h", server_time_ms=server_ms)["status"] == "FAIL"

    # Introduce future timestamp -> FAIL
    df_fut = df.copy()
    df_fut.loc[9, "ts_ms"] = server_ms + 3600 * 1000 * 10
    assert validate_ohlcv(df_fut, "1h", server_time_ms=server_ms)["status"] == "FAIL"


def test_orderbook_validation_and_imbalance() -> None:
    now_ms = 1_797_000_000_000
    valid_book = {
        "ts": str(now_ms - 1000),
        "bids": [["100.0", "10"], ["99.5", "20"]],
        "asks": [["100.5", "5"], ["101.0", "5"]],
    }
    res = analyze_orderbook_snapshot(valid_book, now_ms=now_ms)
    assert res["status"] == "PASS"
    assert res["imbalance_top5"] > 0.0

    # Crossed book -> FAIL
    crossed = {"ts": str(now_ms), "bids": [["101.0", "1"]], "asks": [["100.0", "1"]]}
    assert analyze_orderbook_snapshot(crossed, now_ms=now_ms)["status"] == "FAIL"

    # Stale book -> WARN
    stale = {
        "ts": str(now_ms - 500_000),
        "bids": [["100.0", "1"]],
        "asks": [["100.5", "1"]],
    }
    assert analyze_orderbook_snapshot(stale, now_ms=now_ms, stale_threshold_seconds=120.0)["status"] == "WARN"


def test_cross_exchange_discrepancy_thresholds() -> None:
    assert compare_cross_exchange_prices(100_000.0, 100_050.0)["status"] == "PASS"
    assert compare_cross_exchange_prices(100_000.0, 100_400.0)["status"] == "WARN"
    assert compare_cross_exchange_prices(100_000.0, 101_000.0)["status"] == "HALT"
    assert compare_cross_exchange_prices(100_000.0, None)["status"] == "UNVERIFIED"
