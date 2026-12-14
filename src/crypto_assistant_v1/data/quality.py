"""Data quality checks: staleness, orderbook integrity, timestamps, gaps, cross-exchange discrepancies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def validate_ohlcv(
    df: pd.DataFrame,
    timeframe: str,
    server_time_ms: int | None = None,
) -> dict[str, Any]:
    """Validate OHLCV integrity, UTC monotonicity, future-timestamp safety, and gaps."""
    expected_step_ms = TIMEFRAME_SECONDS[timeframe] * 1000
    issues: list[str] = []

    if df.empty:
        return {
            "status": "FAIL",
            "row_count": 0,
            "issues": ["empty_dataframe"],
        }

    ts = df["ts_ms"].to_numpy(dtype=np.int64)
    is_monotonic = bool(np.all(np.diff(ts) > 0))
    if not is_monotonic:
        issues.append("non_monotonic_or_duplicate_timestamps")

    diffs = np.diff(ts)
    gap_mask = diffs > expected_step_ms
    gap_count = int(gap_mask.sum())
    missing_bars_total = int(np.sum((diffs[gap_mask] // expected_step_ms) - 1)) if gap_count > 0 else 0
    if gap_count > 0:
        issues.append(f"detected_{gap_count}_gaps_{missing_bars_total}_missing_bars")

    # Future / unclosed bar timestamp check: confirmed bar [ts, ts + step) must close <= server_time_ms
    future_bars = 0
    if server_time_ms is not None:
        future_bars = int(np.sum((ts + expected_step_ms) > (server_time_ms + 5000)))
        if future_bars > 0:
            issues.append(f"future_or_unclosed_timestamps_{future_bars}")

    # OHLC consistency checks
    max_oc = np.maximum(df["open"].to_numpy(), df["close"].to_numpy())
    min_oc = np.minimum(df["open"].to_numpy(), df["close"].to_numpy())
    ohlc_violations = int(
        np.sum(
            (df["high"].to_numpy() < max_oc - 1e-12)
            | (df["low"].to_numpy() > min_oc + 1e-12)
            | (df["close"].to_numpy() <= 0)
            | (df["volume"].to_numpy() < 0)
        )
    )
    if ohlc_violations > 0:
        issues.append(f"ohlc_violations_{ohlc_violations}")

    nan_count = int(df[["open", "high", "low", "close", "volume"]].isna().sum().sum())
    if nan_count > 0:
        issues.append(f"nan_values_{nan_count}")

    status = "PASS"
    if not is_monotonic or future_bars > 0 or ohlc_violations > 0 or nan_count > 0:
        status = "FAIL"
    elif gap_count > 0:
        status = "WARN"

    return {
        "status": status,
        "row_count": int(len(df)),
        "start_utc": df["timestamp"].iloc[0].isoformat(),
        "end_utc": df["timestamp"].iloc[-1].isoformat(),
        "is_monotonic_unique": is_monotonic,
        "gap_count": gap_count,
        "missing_bars_total": missing_bars_total,
        "future_bars": future_bars,
        "ohlc_violations": ohlc_violations,
        "nan_count": nan_count,
        "issues": issues,
    }


def analyze_orderbook_snapshot(
    book: dict[str, Any],
    now_ms: int,
    stale_threshold_seconds: float = 120.0,
    contract_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Validate order book completeness, staleness, crossed levels, and compute true USDT depth & imbalance.

    For OKX USDT-SWAP contracts, pass `contract_multiplier = ctVal` (e.g. 0.01 BTC, 0.1 ETH, 1 SOL)
    so notional depth reflects true USDT value (`px * sz * ctVal`) rather than raw contract counts.
    """
    if not book or not book.get("bids") or not book.get("asks"):
        return {
            "status": "FAIL",
            "issues": ["incomplete_or_empty_orderbook"],
        }

    issues: list[str] = []
    ts_ms = int(book.get("ts", 0))
    age_seconds = (now_ms - ts_ms) / 1000.0 if ts_ms > 0 else float("inf")
    if age_seconds > stale_threshold_seconds or age_seconds < -30.0:
        issues.append(f"stale_or_clock_skew_orderbook_{age_seconds:.1f}s")

    bids = [(float(lvl[0]), float(lvl[1])) for lvl in book["bids"]]
    asks = [(float(lvl[0]), float(lvl[1])) for lvl in book["asks"]]

    best_bid = bids[0][0]
    best_ask = asks[0][0]
    if best_bid >= best_ask:
        issues.append(f"crossed_book_bid_{best_bid}_ask_{best_ask}")

    bids_sorted = all(bids[i][0] > bids[i + 1][0] for i in range(len(bids) - 1))
    asks_sorted = all(asks[i][0] < asks[i + 1][0] for i in range(len(asks) - 1))
    if not bids_sorted or not asks_sorted:
        issues.append("unsorted_orderbook_levels")

    mid = (best_bid + best_ask) / 2.0
    spread_bps = ((best_ask - best_bid) / mid) * 10000.0 if mid > 0 else float("nan")

    def _imbalance(depth: int) -> tuple[float, float, float]:
        b_notional = sum(px * sz * contract_multiplier for px, sz in bids[:depth])
        a_notional = sum(px * sz * contract_multiplier for px, sz in asks[:depth])
        denom = b_notional + a_notional
        imb = (b_notional - a_notional) / denom if denom > 0 else 0.0
        return b_notional, a_notional, imb

    b5, a5, imb5 = _imbalance(5)
    b20, a20, imb20 = _imbalance(20)
    b50, a50, imb50 = _imbalance(50)

    status = "FAIL" if any(x.startswith("crossed") or x.startswith("incomplete") for x in issues) else (
        "WARN" if issues else "PASS"
    )
    return {
        "status": status,
        "ts_ms": ts_ms,
        "age_seconds": round(age_seconds, 2),
        "bid_levels": len(bids),
        "ask_levels": len(asks),
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid": mid,
        "spread_bps": round(spread_bps, 4),
        "imbalance_top5": round(imb5, 6),
        "imbalance_top20": round(imb20, 6),
        "imbalance_top50": round(imb50, 6),
        "bid_notional_top20": round(b20, 2),
        "ask_notional_top20": round(a20, 2),
        "bid_notional_top50": round(b50, 2),
        "ask_notional_top50": round(a50, 2),
        "issues": issues,
    }


def compare_cross_exchange_prices(
    okx_price: float,
    ref_price: float | None,
    warn_bps: float = 25.0,
    halt_bps: float = 75.0,
) -> dict[str, Any]:
    """Compute cross-exchange price discrepancy in basis points."""
    if ref_price is None or not np.isfinite(ref_price) or not np.isfinite(okx_price) or okx_price <= 0:
        return {"available": False, "status": "UNVERIFIED", "diff_bps": None}
    diff_bps = abs(okx_price - ref_price) / okx_price * 10000.0
    if diff_bps >= halt_bps:
        status = "HALT"
    elif diff_bps >= warn_bps:
        status = "WARN"
    else:
        status = "PASS"
    return {
        "available": True,
        "status": status,
        "okx_price": round(okx_price, 6),
        "ref_price": round(ref_price, 6),
        "diff_bps": round(diff_bps, 4),
    }


def compare_kline_series(
    okx_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    warn_bps: float = 25.0,
) -> dict[str, Any]:
    """Compare overlapping historical 1h close series between OKX and an independent exchange."""
    if okx_df.empty or ref_df.empty:
        return {"available": False, "overlap_bars": 0}
    merged = pd.merge(
        okx_df[["ts_ms", "close"]].rename(columns={"close": "okx_close"}),
        ref_df[["ts_ms", "close"]].rename(columns={"close": "ref_close"}),
        on="ts_ms",
        how="inner",
    )
    if merged.empty:
        return {"available": False, "overlap_bars": 0}
    diff_bps = (merged["okx_close"] - merged["ref_close"]).abs() / merged["okx_close"] * 10000.0
    med = float(diff_bps.median())
    p95 = float(diff_bps.quantile(0.95))
    mx = float(diff_bps.max())
    return {
        "available": True,
        "overlap_bars": int(len(merged)),
        "median_abs_diff_bps": round(med, 4),
        "p95_abs_diff_bps": round(p95, 4),
        "max_abs_diff_bps": round(mx, 4),
        "status": "PASS" if p95 < warn_bps else "WARN",
    }
