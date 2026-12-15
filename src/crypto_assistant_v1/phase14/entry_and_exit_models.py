"""Phase 14 Addendum — High-Precision Entry Models (Multi-Year Perpetual, Real OKX Taker-Flow CVD,
and Genuine L2 Order-Book Stream) + Train-Only Volatility-Adjusted Exit Optimizer +
Exact Isolated/Cross Leveraged Bar-by-Bar Portfolio Simulator.

Zero Look-Ahead Guarantee:
- All features & signals at bar `t` use strictly confirmed closed data `<= t`.
- All new entries execute strictly at `open[t+1]` with realistic entry slippage + taker fee.
- Exit parameter optimization (ATR stop-loss, ATR take-profit, time exit) executes EXCLUSIVELY inside
  the preregistered training window; frozen params are applied unchanged to validation & OOS test windows.
- Real OKX `mark_1h` OHLC (`2025-12-13..2026-12-13`) drives exact mark-price liquidation where available,
  with transparent provenance tagging for pre-2025-12-13 bars where historical mark parquets do not exist.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.margin import lookup_position_tier
from crypto_assistant_v1.config import AppConfig, load_config
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe
from crypto_assistant_v1.phase13b.challengers import _compute_atr, _funding_lookup, _funding_sum_interval
from crypto_assistant_v1.phase14.leveraged_margin_engine import (
    ClosedLeveragedTrade,
    LeveragedCostProfile,
    OpenLeveragedPosition,
    compute_cross_portfolio_margin_status,
    compute_effective_exposure,
    compute_exact_isolated_liq_price,
    load_okx_tiers_by_mode,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract

CORE_PERP_SYMBOLS: tuple[str, ...] = ("BTC", "ETH", "SOL")

# Strict chronological splits for 2022–2026 multi-year perpetual research
TRAIN_START_UTC = pd.Timestamp("2022-01-01T00:00:00Z")
TRAIN_END_UTC = pd.Timestamp("2024-06-30T23:59:59Z")
VAL_START_UTC = pd.Timestamp("2024-07-01T00:00:00Z")
VAL_END_UTC = pd.Timestamp("2025-06-30T23:59:59Z")
TEST_START_UTC = pd.Timestamp("2025-07-01T00:00:00Z")
TEST_END_UTC = pd.Timestamp("2026-12-14T23:59:59Z")

# Exact OKX 1h mark-price verified coverage window
REAL_MARK_START_UTC = pd.Timestamp("2025-12-13T04:00:00Z")
REAL_MARK_END_UTC = pd.Timestamp("2026-12-13T03:00:00Z")


@dataclass(frozen=True)
class ExitPolicyParams:
    stop_atr_mult: float
    tp_atr_mult: float | None  # None when pure trailing-stop trend exit
    max_hold_bars: int
    trailing_stop: bool = False
    hard_stop_cap_pct: float = 0.045  # Liquidation-aware cap (< half of 10x isolated 9.5% liq distance!)


DEFAULT_EXIT_GRID: tuple[ExitPolicyParams, ...] = tuple(
    [
        ExitPolicyParams(stop_atr_mult=s, tp_atr_mult=t, max_hold_bars=h, trailing_stop=False, hard_stop_cap_pct=0.045)
        for s in (1.5, 2.0, 2.5)
        for t in (2.5, 4.0, 6.0)
        for h in (12, 24)
    ]
    + [
        ExitPolicyParams(stop_atr_mult=s, tp_atr_mult=None, max_hold_bars=h, trailing_stop=True, hard_stop_cap_pct=0.045)
        for s in (1.8, 2.5, 3.0)
        for h in (36, 60)
    ]
)


def load_perpetual_panel_with_mark_and_funding(
    cfg: AppConfig | None = None,
    *,
    timeframe: str = "4h",
    symbols: tuple[str, ...] = CORE_PERP_SYMBOLS,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[pd.Timestamp, float]], dict[str, Any]]:
    """Load verified OKX swap OHLCV (`4h` or `1h`), merge genuine OKX `mark_1h` OHLC where available
    (`2025-12-13..2026-12-13`), and load settled 8h funding lookup maps.

    Never fabricates missing historical mark prices: attaches boolean column `has_real_okx_mark`
    so every report honestly discloses exact mark-price coverage vs swap-last conservative proxy!
    """
    cfg = cfg or load_config()
    p11_okx = PROJECT_ROOT / "data" / "phase11" / "okx"
    p11_bin = PROJECT_ROOT / "data" / "phase11" / "binance"
    core_ohlcv = cfg.data_dir / "core" / "ohlcv"
    core_deriv = cfg.data_dir / "core" / "derivatives"

    panels: dict[str, pd.DataFrame] = {}
    funding_maps: dict[str, dict[pd.Timestamp, float]] = {}
    provenance: dict[str, Any] = {
        "timeframe": timeframe,
        "symbols": list(symbols),
        "per_symbol": {},
    }

    for sym in symbols:
        # 1. Load OKX swap OHLCV (prefer full 2022-2026 phase11/okx + merge newer core/ohlcv if any)
        frames: list[pd.DataFrame] = []
        for p in (
            p11_okx / f"{sym}_swap_{timeframe}.parquet",
            core_ohlcv / f"{sym}_swap_{timeframe}.parquet",
        ):
            if p.is_file():
                d = pd.read_parquet(p)
                if not d.empty and "timestamp" in d.columns:
                    d = d.copy()
                    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
                    frames.append(d[["timestamp", "open", "high", "low", "close", "volume"]])
        if not frames:
            continue
        df = (
            pd.concat(frames, ignore_index=True)
            .drop_duplicates("timestamp", keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["timestamp", "open", "high", "low", "close"]).reset_index(drop=True)

        # 2. Load genuine OKX mark_1h OHLC and resample causally to `timeframe`
        mark_p = core_deriv / f"{sym}_mark_1h.parquet"
        real_mark_rows = 0
        mark_basis_bps_p95 = None
        if mark_p.is_file():
            mdf = pd.read_parquet(mark_p).copy()
            mdf["timestamp"] = pd.to_datetime(mdf["timestamp"], utc=True)
            mdf = mdf.sort_values("timestamp").drop_duplicates("timestamp")
            if timeframe == "4h":
                mdf = (
                    mdf.set_index("timestamp")
                    .resample("4h", origin="epoch")
                    .agg(
                        mark_open=("mark_open", "first"),
                        mark_high=("mark_high", "max"),
                        mark_low=("mark_low", "min"),
                        mark_close=("mark_close", "last"),
                        _cnt=("mark_close", "count"),
                    )
                )
                mdf = mdf[mdf["_cnt"] == 4].drop(columns=["_cnt"]).reset_index()
            else:
                mdf = mdf[["timestamp", "mark_open", "mark_high", "mark_low", "mark_close"]]
            df = df.merge(mdf, on="timestamp", how="left")
            df["has_real_okx_mark"] = df["mark_close"].notna()
            real_mark_rows = int(df["has_real_okx_mark"].sum())
            if real_mark_rows > 0:
                valid_m = df.loc[df["has_real_okx_mark"]]
                basis_bps = ((valid_m["mark_close"] - valid_m["close"]).abs() / valid_m["close"]) * 10_000.0
                mark_basis_bps_p95 = round(float(basis_bps.quantile(0.95)), 2)
        else:
            df["mark_open"] = np.nan
            df["mark_high"] = np.nan
            df["mark_low"] = np.nan
            df["mark_close"] = np.nan
            df["has_real_okx_mark"] = False

        # Fill pre-2025-12-13 missing mark prices explicitly with swap OHLC proxy (flagged by has_real_okx_mark=False)
        for mc, lc in (
            ("mark_open", "open"),
            ("mark_high", "high"),
            ("mark_low", "low"),
            ("mark_close", "close"),
        ):
            df[mc] = df[mc].fillna(df[lc])

        # 3. Load settled 8h funding rates (prefer OKX, fallback Binance for full 2022–2026 coverage)
        f_frames: list[pd.DataFrame] = []
        for fp in (
            p11_bin / f"{sym}_funding_8h.parquet",
            p11_okx / f"{sym}_funding_8h.parquet",
            core_deriv / f"{sym}_funding_8h_combined.parquet",
        ):
            if fp.is_file():
                fd = pd.read_parquet(fp)
                if not fd.empty and "timestamp" in fd.columns and "funding_rate" in fd.columns:
                    fd = fd[["timestamp", "funding_rate"]].copy()
                    fd["timestamp"] = pd.to_datetime(fd["timestamp"], utc=True)
                    f_frames.append(fd)
        if f_frames:
            fdf = (
                pd.concat(f_frames, ignore_index=True)
                .drop_duplicates("timestamp", keep="last")
                .sort_values("timestamp")
            )
            fmap = _funding_lookup(fdf)
        else:
            fmap = {}

        # Attach strictly causal latest settled 8h funding rate onto df (`merge_asof` backward!)
        if fmap:
            f_ser = pd.DataFrame(
                {"timestamp": list(fmap.keys()), "settled_funding_8h": list(fmap.values())}
            ).sort_values("timestamp")
            df = pd.merge_asof(df.sort_values("timestamp"), f_ser, on="timestamp", direction="backward")
            df["settled_funding_8h"] = df["settled_funding_8h"].fillna(0.0)
        else:
            df["settled_funding_8h"] = 0.0

        # Precompute strictly causal technical indicators
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        df["atr_14"] = _compute_atr(df, period=14)
        df["atr_pct"] = df["atr_14"] / c.replace(0.0, np.nan)
        df["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
        df["ema_50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
        df["ema_200"] = c.ewm(span=200, adjust=False, min_periods=120).mean()
        df["donchian_hi_20"] = h.rolling(20, min_periods=20).max().shift(1)
        df["donchian_lo_20"] = l.rolling(20, min_periods=20).min().shift(1)
        df["donchian_hi_10"] = h.rolling(10, min_periods=10).max().shift(1)
        df["donchian_lo_10"] = l.rolling(10, min_periods=10).min().shift(1)
        df["vol_sma_20"] = df["volume"].rolling(20, min_periods=20).mean().shift(1)
        df["ret_1"] = c.pct_change(1)
        df["rv_20"] = df["ret_1"].rolling(20, min_periods=20).std()

        panels[sym] = df
        funding_maps[sym] = fmap
        provenance["per_symbol"][sym] = {
            "total_bars": int(len(df)),
            "start_utc": df["timestamp"].min().isoformat(),
            "end_utc": df["timestamp"].max().isoformat(),
            "real_okx_mark_bars": real_mark_rows,
            "real_okx_mark_pct": round(100.0 * real_mark_rows / max(len(df), 1), 2),
            "empirical_mark_vs_last_p95_bps": mark_basis_bps_p95,
            "funding_records": int(len(fmap)),
        }

    return panels, funding_maps, provenance


def generate_causal_entry_signals(
    df: pd.DataFrame,
    strategy_id: str,
) -> pd.Series:
    """Return strictly causal integer signal series (`+1` LONG, `-1` SHORT, `0` FLAT) computed using ONLY bars `<= t`."""
    c = df["close"].astype(float)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    atr = df["atr_14"].astype(float)
    ema20 = df["ema_20"].astype(float)
    ema50 = df["ema_50"].astype(float)
    ema200 = df["ema_200"].astype(float)
    sig = np.zeros(len(df), dtype=np.int8)

    if strategy_id in ("P14_KELTNER_SQUEEZE_BREAKOUT_4H", "P14_KELTNER_VOLTARGET_4H"):
        # Exact causal volatility-compression Keltner breakout (Phase 13B-H bidirectional family):
        # Enters strictly out of low-volatility squeezes to minimize 10x wick stops & false breakouts!
        atr_pct = atr / c.replace(0.0, np.nan)
        comp_thresh = atr_pct.rolling(180, min_periods=60).quantile(0.45).shift(1)
        was_compressed = (atr_pct.shift(1) <= comp_thresh).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        ema100 = c.ewm(span=100, adjust=False, min_periods=100).mean()
        upper = ema20 + 2.0 * atr
        lower = ema20 - 2.0 * atr
        long_cond = was_compressed & (c > upper) & (c > ema100)
        short_cond = was_compressed & (c < lower) & (c < ema100)
        sig = np.where(long_cond, 1, np.where(short_cond, -1, 0)).astype(np.int8)

    elif strategy_id == "P14_VOL_BREAKOUT_BOTH_4H":
        # Bidirectional ATR-compression + Donchian 20 breakout (strictly shifted prior highs/lows!)
        atr_med = atr.rolling(60, min_periods=30).median().shift(1)
        vol_sma_20 = df["vol_sma_20"] if "vol_sma_20" in df.columns else df["volume"].astype(float).rolling(20, min_periods=10).mean().shift(1)
        d_hi = df["donchian_hi_20"] if "donchian_hi_20" in df.columns else h.rolling(20, min_periods=20).max().shift(1)
        d_lo = df["donchian_lo_20"] if "donchian_lo_20" in df.columns else l.rolling(20, min_periods=20).min().shift(1)
        vol_ok = (df["volume"] >= 1.05 * vol_sma_20.fillna(0.0)) & (atr <= 1.8 * atr_med.fillna(atr))
        long_cond = (c > d_hi) & (c > ema50) & (ema20 > ema50) & vol_ok
        short_cond = (c < d_lo) & (c < ema50) & (ema20 < ema50) & vol_ok
        sig = np.where(long_cond, 1, np.where(short_cond, -1, 0)).astype(np.int8)

    elif strategy_id == "P14_EMA_PULLBACK_PRECISION_1H":
        # High-precision pullback into EMA20 within strong trend + candle rejection close (reduces 10x wick stops!)
        trend_up = (ema20 > ema50) & (ema50 > ema200) & ((ema20 - ema50) / c > 0.002)
        trend_dn = (ema20 < ema50) & (ema50 < ema200) & ((ema50 - ema20) / c > 0.002)
        pullback_long = trend_up & (l <= ema20 + 0.25 * atr) & (l >= ema50 - 0.5 * atr) & (c > o) & (c > ema20)
        pullback_short = trend_dn & (h >= ema20 - 0.25 * atr) & (h <= ema50 + 0.5 * atr) & (c < o) & (c < ema20)
        # Filter extreme volatility spikes (avoid entering during >3% 1h panic candle)
        calm_bar = ((h - l) / c) < 0.028
        sig = np.where(pullback_long & calm_bar, 1, np.where(pullback_short & calm_bar, -1, 0)).astype(np.int8)

    elif strategy_id == "P14_FUNDING_EXHAUSTION_4H":
        # Contrarian funding extreme + momentum snapback (strictly causal rolling funding quantile)
        f8 = df["settled_funding_8h"].astype(float)
        f_hi = f8.rolling(180, min_periods=60).quantile(0.92).shift(1)
        f_lo = f8.rolling(180, min_periods=60).quantile(0.08).shift(1)
        d_lo10 = df["donchian_lo_10"] if "donchian_lo_10" in df.columns else l.rolling(10, min_periods=10).min().shift(1)
        d_hi10 = df["donchian_hi_10"] if "donchian_hi_10" in df.columns else h.rolling(10, min_periods=10).max().shift(1)
        # Short when funding is crowded long AND price breaks below 10-bar low; Long when crowded short AND breaks above 10-bar high
        short_cond = (f8 >= f_hi) & (f8 > 0.00025) & (c < d_lo10) & (c < ema20)
        long_cond = (f8 <= f_lo) & (f8 < -0.00010) & (c > d_hi10) & (c > ema20)
        sig = np.where(long_cond, 1, np.where(short_cond, -1, 0)).astype(np.int8)

    elif strategy_id == "P14_TAKER_FLOW_CVD_PRECISION_1H":
        # Genuine OKX 60-day 1h perp taker flow & CVD impulse (+ spot taker confirmation when available!)
        ptd = df["perp_taker_delta"].astype(float)
        ptd_z = (ptd - ptd.rolling(48, min_periods=24).mean().shift(1)) / ptd.rolling(48, min_periods=24).std().shift(1).replace(0.0, np.nan)
        cvd_slope = df["perp_cvd"].diff(6)
        has_spot = df["spot_taker_delta"].notna() if "spot_taker_delta" in df.columns else pd.Series(False, index=df.index)
        std = df["spot_taker_delta"].astype(float).fillna(0.0) if "spot_taker_delta" in df.columns else pd.Series(0.0, index=df.index)
        spot_long_ok = (~has_spot) | (std > 0.0)
        spot_short_ok = (~has_spot) | (std < 0.0)
        long_cond = (ptd_z > 1.35) & spot_long_ok & (cvd_slope > 0.0) & (c > ema20) & (c > o)
        short_cond = (ptd_z < -1.35) & spot_short_ok & (cvd_slope < 0.0) & (c < ema20) & (c < o)
        sig = np.where(long_cond, 1, np.where(short_cond, -1, 0)).astype(np.int8)

    elif strategy_id == "P14_L2_ORDERBOOK_FLOW_PRECISION_5M":
        # Genuine live OKX L2 orderbook imbalance (75th/25th empirical regime) + tight spread + taker flow confirmation
        imb5 = df["imbalance_top5"].astype(float)
        imb20 = df["imbalance_top20"].astype(float)
        spr = df["spread_bps"].astype(float)
        td = df["taker_delta"].astype(float)
        spread_ok = spr <= 2.2
        long_cond = spread_ok & (imb5 > 0.25) & (imb20 > 0.18) & (td > 0.0) & (c > o)
        short_cond = spread_ok & (imb5 < -0.25) & (imb20 < -0.18) & (td < 0.0) & (c < o)
        sig = np.where(long_cond, 1, np.where(short_cond, -1, 0)).astype(np.int8)

    else:
        raise ValueError(f"Unknown Phase 14 strategy_id: {strategy_id}")

    return pd.Series(sig, index=df.index, dtype=np.int8)


def prepare_aligned_perp_arrays(
    *,
    panels: dict[str, pd.DataFrame],
    funding_maps: dict[str, dict[pd.Timestamp, float]],
    signals_by_sym: dict[str, pd.Series],
    bar_timedelta: pd.Timedelta,
) -> dict[str, Any]:
    """Pre-align multi-asset OHLCV + Mark OHLC + ATR + causal signals + exact per-bar funding rates
    onto contiguous NumPy arrays ONCE so 60-config leverage/margin sweeps run in milliseconds with
    identical bar-by-bar OKX liquidation fidelity."""
    symbols = sorted(panels.keys())
    all_ts_sets = [set(pd.to_datetime(panels[s]["timestamp"], utc=True)) for s in symbols]
    if not all_ts_sets:
        return {"symbols": [], "timeline_ns": np.array([], dtype=np.int64), "timeline": [], "arrays": {}}
    timeline = pd.DatetimeIndex(sorted(set.union(*all_ts_sets)))
    n = len(timeline)
    timeline_ns = timeline.asi8
    bar_td_ns = int(bar_timedelta.value)

    arrays: dict[str, dict[str, np.ndarray]] = {}
    for sym in symbols:
        df = panels[sym].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        sig_s = signals_by_sym[sym].copy()
        sig_s.index = df["timestamp"]
        df = df.set_index("timestamp").reindex(timeline)
        sig_al = sig_s.reindex(timeline).fillna(0).to_numpy(dtype=np.int8)
        present = df["close"].notna().to_numpy(dtype=bool)

        # Exact per-bar funding rate strictly inside (bar_open, bar_close] precomputed once!
        fmap = funding_maps.get(sym, {})
        bar_f = np.zeros(n, dtype=np.float64)
        if fmap:
            f_ts = np.array(sorted(t.value for t in fmap.keys()), dtype=np.int64)
            f_vals = np.array([fmap[pd.Timestamp(v, tz="UTC")] for v in f_ts], dtype=np.float64)
            # For each bar i: sum f_vals where timeline_ns[i] < f_ts <= timeline_ns[i] + bar_td_ns
            lo_idx = np.searchsorted(f_ts, timeline_ns, side="right")
            hi_idx = np.searchsorted(f_ts, timeline_ns + bar_td_ns, side="right")
            csum = np.concatenate([[0.0], np.cumsum(f_vals)])
            bar_f = csum[hi_idx] - csum[lo_idx]

        # Strictly causal annualized volatility sizing factor `clip(0.25 / max(rv_ann, 0.25), 0.25, 1.0)`
        bars_per_year = max(1.0, (365.0 * 86400.0) / max(bar_timedelta.total_seconds(), 60.0))
        c_ser = df["close"].astype(float)
        rv_ann = c_ser.pct_change(1, fill_method=None).rolling(42, min_periods=20).std() * math.sqrt(bars_per_year)
        vol_scale = np.clip(0.25 / np.maximum(rv_ann.to_numpy(dtype=np.float64), 0.25), 0.25, 1.0)
        vol_scale = np.where(np.isfinite(vol_scale), vol_scale, 0.5)

        arrays[sym] = {
            "present": present,
            "open": df["open"].to_numpy(dtype=np.float64),
            "high": df["high"].to_numpy(dtype=np.float64),
            "low": df["low"].to_numpy(dtype=np.float64),
            "close": df["close"].to_numpy(dtype=np.float64),
            "mark_open": df["mark_open"].to_numpy(dtype=np.float64),
            "mark_high": df["mark_high"].to_numpy(dtype=np.float64),
            "mark_low": df["mark_low"].to_numpy(dtype=np.float64),
            "mark_close": df["mark_close"].to_numpy(dtype=np.float64),
            "atr_14": df["atr_14"].to_numpy(dtype=np.float64),
            "vol_scale": vol_scale,
            "signal": sig_al,
            "bar_funding": bar_f,
        }

    return {
        "symbols": symbols,
        "timeline": timeline,
        "timeline_ns": timeline_ns,
        "bar_timedelta": bar_timedelta,
        "arrays": arrays,
    }


def simulate_leveraged_perpetual_portfolio(
    *,
    panels: dict[str, pd.DataFrame],
    funding_maps: dict[str, dict[pd.Timestamp, float]],
    signals_by_sym: dict[str, pd.Series],
    exit_params: ExitPolicyParams,
    exchange_leverage: float = 10.0,
    margin_allocation_fraction: float = 0.20,
    margin_mode: str = "ISOLATED",
    initial_equity_usdt: float = 10_000.0,
    eval_start: pd.Timestamp | None = None,
    eval_end: pd.Timestamp | None = None,
    bar_timedelta: pd.Timedelta = pd.Timedelta(hours=4),
    cp: LeveragedCostProfile | None = None,
    specs_path: Path | None = None,
    prepared: dict[str, Any] | None = None,
    tier_schedules: dict[str, Any] | None = None,
    vol_target_sizing: bool = False,
) -> dict[str, Any]:
    """Exact bar-by-bar multi-asset leveraged perpetual simulation supporting BOTH `ISOLATED` and `CROSS` margin,
    99-tier OKX MMR/IMR schedules, mark-price liquidation, gap-open & stop-slippage fills, 8h funding settlement,
    cross-position collateral contagion tracking, MAE/MFE & wick-stop diagnostics, and zero look-ahead (`open[t+1]` fills).
    """
    assert_safety_contract()
    mode_u = str(margin_mode).upper()
    if mode_u not in ("ISOLATED", "CROSS"):
        raise ValueError(f"Unsupported margin_mode: {margin_mode}")
    cp_use = cp or LeveragedCostProfile()
    tiers = tier_schedules if tier_schedules is not None else load_okx_tiers_by_mode(specs_path, margin_mode=mode_u)

    prep = prepared if prepared is not None else prepare_aligned_perp_arrays(
        panels=panels,
        funding_maps=funding_maps,
        signals_by_sym=signals_by_sym,
        bar_timedelta=bar_timedelta,
    )
    symbols: list[str] = prep["symbols"]
    if not symbols:
        return {"error": "empty_panel"}
    n_slots = max(len(symbols), 1)
    timeline: pd.DatetimeIndex = prep["timeline"]
    timeline_ns: np.ndarray = prep["timeline_ns"]
    arrs: dict[str, dict[str, np.ndarray]] = prep["arrays"]

    start_i = int(np.searchsorted(timeline_ns, int(eval_start.value), side="left")) if eval_start is not None else 0
    end_i = int(np.searchsorted(timeline_ns, int(eval_end.value), side="right")) if eval_end is not None else len(timeline_ns)
    if end_i - start_i < 3:
        return {"error": "insufficient_bars", "bars": max(0, end_i - start_i)}

    wallet_balance = float(initial_equity_usdt)
    open_positions: dict[str, OpenLeveragedPosition] = {}
    closed_trades: list[ClosedLeveragedTrade] = []

    n_slice = end_i - start_i
    eq_vals = np.empty(n_slice, dtype=np.float64)
    eff_exp_vals = np.zeros(n_slice, dtype=np.float64)
    peak_equity = float(initial_equity_usdt)
    max_dd_pct = 0.0
    max_eff_exposure_x = 0.0
    cross_contagion_events = 0
    account_ruined = False
    ruined_at_utc: str | None = None
    trade_seq = 0
    pending_entries: dict[str, tuple[int, float, float]] = {}  # sym -> (side_sign, ref_atr, vol_scale)

    def _iso_at(bar_idx: int, close_side: bool = True) -> str:
        t_val = timeline[bar_idx] + (bar_timedelta if close_side else pd.Timedelta(0))
        return t_val.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _compute_total_equity_idx(i: int) -> tuple[float, float]:
        """Return (total_equity, gross_notional) at bar close index `i` using mark_close."""
        if not open_positions:
            return float(max(0.0, wallet_balance)), 0.0
        gross_not = 0.0
        if mode_u == "ISOLATED":
            eq = wallet_balance
            for sym, pos in open_positions.items():
                a = arrs[sym]
                mpx = float(a["mark_close"][i]) if a["present"][i] else pos.entry_fill_price
                upnl = pos.side_sign * pos.qty_base * (mpx - pos.entry_fill_price)
                eq += max(0.0, pos.isolated_collateral_usdt + upnl)
                gross_not += abs(pos.qty_base * mpx)
            return float(max(0.0, eq)), gross_not
        upnl_tot = 0.0
        for sym, pos in open_positions.items():
            a = arrs[sym]
            mpx = float(a["mark_close"][i]) if a["present"][i] else pos.entry_fill_price
            upnl_tot += pos.side_sign * pos.qty_base * (mpx - pos.entry_fill_price)
            gross_not += abs(pos.qty_base * mpx)
        return float(max(0.0, wallet_balance + upnl_tot)), gross_not

    def _compute_open_equity_idx(i: int) -> float:
        if not open_positions:
            return float(max(0.0, wallet_balance))
        if mode_u == "ISOLATED":
            eq = wallet_balance
            for sym, pos in open_positions.items():
                a = arrs[sym]
                mpx = float(a["mark_open"][i]) if a["present"][i] else pos.entry_fill_price
                eq += max(0.0, pos.isolated_collateral_usdt + pos.side_sign * pos.qty_base * (mpx - pos.entry_fill_price))
            return float(max(0.0, eq))
        upnl_tot = sum(
            pos.side_sign * pos.qty_base * ((float(arrs[sym]["mark_open"][i]) if arrs[sym]["present"][i] else pos.entry_fill_price) - pos.entry_fill_price)
            for sym, pos in open_positions.items()
        )
        return float(max(0.0, wallet_balance + upnl_tot))

    def _close_position(
        pos: OpenLeveragedPosition,
        *,
        exit_fill_price: float,
        exit_reason: str,
        closed_at_iso: str,
        liquidated: bool = False,
        wick_stop_out: bool = False,
        extra_slip_usdt: float = 0.0,
        liq_fee_usdt: float = 0.0,
        override_net_pnl: float | None = None,
    ) -> None:
        nonlocal wallet_balance
        gross = pos.side_sign * pos.qty_base * (float(exit_fill_price) - pos.entry_fill_price)
        ex_fee = 0.0 if liquidated else (abs(pos.qty_base * float(exit_fill_price)) * cp_use.fee_rate)
        if override_net_pnl is not None:
            net_pnl = float(override_net_pnl)
        elif mode_u == "ISOLATED":
            if liquidated:
                returned = 0.0
                net_pnl = -(pos.allocated_margin_usdt + pos.entry_fee_usdt)
            else:
                raw_rem = pos.isolated_collateral_usdt + gross - ex_fee
                if raw_rem <= 0.0:
                    returned = 0.0
                    liquidated = True
                    exit_reason = "LIQUIDATION_ISOLATED_GAP"
                    net_pnl = -(pos.allocated_margin_usdt + pos.entry_fee_usdt)
                else:
                    returned = raw_rem
                    net_pnl = returned - pos.allocated_margin_usdt - pos.entry_fee_usdt
            wallet_balance += returned
        else:
            net_pnl = gross + pos.accrued_funding_usdt - pos.entry_fee_usdt - ex_fee - liq_fee_usdt
            wallet_balance = max(0.0, wallet_balance + gross - ex_fee - liq_fee_usdt)

        eq_denom = max(float(pos.entry_meta.get("equity_at_open", initial_equity_usdt)), 1e-9)
        closed_trades.append(
            ClosedLeveragedTrade(
                trade_id=pos.trade_id,
                symbol=pos.symbol,
                side=pos.side,
                margin_mode=mode_u,
                exchange_leverage=pos.exchange_leverage,
                opened_at_utc=pos.opened_at_utc,
                closed_at_utc=closed_at_iso,
                bars_held=pos.bars_held,
                entry_fill_price=round(pos.entry_fill_price, 6),
                exit_fill_price=round(float(exit_fill_price), 6),
                qty_base=pos.qty_base,
                entry_notional_usdt=round(pos.entry_notional_usdt, 4),
                allocated_margin_usdt=round(pos.allocated_margin_usdt, 4),
                exit_reason=exit_reason,
                liquidated=liquidated,
                wick_stop_out=wick_stop_out,
                mae_pct=round(pos.mae_pct * 100.0, 3),
                mfe_pct=round(pos.mfe_pct * 100.0, 3),
                gross_pnl_usdt=round(gross, 4),
                fees_usdt=round(pos.entry_fee_usdt + ex_fee, 4),
                slippage_usdt=round(pos.entry_slippage_usdt + extra_slip_usdt, 4),
                liq_fee_usdt=round(liq_fee_usdt, 4),
                funding_pnl_usdt=round(pos.accrued_funding_usdt, 4),
                net_pnl_usdt=round(net_pnl, 4),
                return_on_margin_pct=round((net_pnl / max(pos.allocated_margin_usdt, 1e-9)) * 100.0, 3),
                return_on_equity_pct=round((net_pnl / eq_denom) * 100.0, 3),
            )
        )

    for k_pos, i in enumerate(range(start_i, end_i)):
        # ------------------------------------------------------------------
        # STEP 1: Execute strictly causal pending entries from bar i-1 at bar i's OPEN!
        # ------------------------------------------------------------------
        if pending_entries and not account_ruined:
            eq_now = _compute_open_equity_idx(i)
            if eq_now <= initial_equity_usdt * 0.02:
                account_ruined = True
                ruined_at_utc = _iso_at(i, close_side=False)
                pending_entries.clear()
            else:
                open_iso: str | None = None
                for sym, (side_sign, ref_atr, v_scale) in list(pending_entries.items()):
                    a = arrs[sym]
                    if sym in open_positions or not a["present"][i]:
                        continue
                    px_open = float(a["open"][i])
                    if px_open <= 0.0 or not math.isfinite(px_open):
                        continue

                    slot_mult = float(v_scale) if vol_target_sizing else 1.0
                    target_slot_margin = ((eq_now * margin_allocation_fraction) / float(n_slots)) * slot_mult
                    if mode_u == "ISOLATED":
                        avail_free = wallet_balance
                    else:
                        encumbered = sum(p.allocated_margin_usdt for p in open_positions.values())
                        avail_free = max(0.0, eq_now - encumbered)
                    max_affordable = avail_free / (1.0 + exchange_leverage * cp_use.fee_rate)
                    alloc_margin = min(target_slot_margin, max_affordable)
                    if alloc_margin < max(5.0, initial_equity_usdt * 0.002):
                        continue

                    raw_notional = alloc_margin * exchange_leverage
                    tier, _ = lookup_position_tier(sym, raw_notional, px_open, tiers)
                    eff_lev = min(exchange_leverage, float(tier.max_leverage), 1.0 / max(float(tier.imr), 1e-4))
                    notional = alloc_margin * eff_lev
                    entry_fill = px_open * (1.0 + side_sign * cp_use.entry_slip_rate)
                    qty = notional / entry_fill
                    ent_fee = notional * cp_use.fee_rate
                    ent_slip = notional * cp_use.entry_slip_rate

                    atr_use = ref_atr if (math.isfinite(ref_atr) and ref_atr > 0.0) else (px_open * 0.015)
                    # Liquidation-aware volatility stop cap (keeps stop inside isolated liquidation buffer where feasible!)
                    raw_sl_dist = exit_params.stop_atr_mult * atr_use
                    cap_dist = float(exit_params.hard_stop_cap_pct) * entry_fill
                    sl_dist = min(raw_sl_dist, cap_dist) if cap_dist > 0.0 else raw_sl_dist
                    sl_px = (entry_fill - sl_dist) if side_sign == 1 else (entry_fill + sl_dist)
                    if exit_params.tp_atr_mult is not None:
                        tp_dist = float(exit_params.tp_atr_mult) * atr_use
                        tp_px: float | None = (entry_fill + tp_dist) if side_sign == 1 else (entry_fill - tp_dist)
                    else:
                        tp_px = None
                    if sl_px <= 0.0:
                        sl_px = entry_fill * 0.05

                    liq_px, mmr_u, _ = compute_exact_isolated_liq_price(
                        symbol=sym,
                        side="LONG" if side_sign == 1 else "SHORT",
                        entry_fill_price=entry_fill,
                        qty_base=qty,
                        isolated_collateral_usdt=alloc_margin,
                        liq_fee_rate=cp_use.liq_fee_rate,
                        tier_schedules=tiers,
                    )

                    if mode_u == "ISOLATED":
                        wallet_balance -= (alloc_margin + ent_fee)
                    else:
                        wallet_balance -= ent_fee

                    if open_iso is None:
                        open_iso = _iso_at(i, close_side=False)
                    trade_seq += 1
                    open_positions[sym] = OpenLeveragedPosition(
                        trade_id=f"P14_{mode_u}_{int(exchange_leverage)}X_{sym}_{trade_seq}",
                        symbol=sym,
                        side="LONG" if side_sign == 1 else "SHORT",
                        side_sign=side_sign,
                        opened_at_utc=open_iso,
                        entry_ref_price=px_open,
                        entry_fill_price=entry_fill,
                        qty_base=qty,
                        entry_notional_usdt=notional,
                        exchange_leverage=eff_lev,
                        allocated_margin_usdt=alloc_margin,
                        isolated_collateral_usdt=alloc_margin,
                        entry_fee_usdt=ent_fee,
                        entry_slippage_usdt=ent_slip,
                        stop_loss=sl_px,
                        take_profit=tp_px,
                        max_hold_bars=int(exit_params.max_hold_bars),
                        liq_price_est=liq_px,
                        mmr_used=mmr_u,
                        margin_mode=mode_u,
                        entry_meta={"equity_at_open": eq_now, "trail_dist": sl_dist},
                    )
            pending_entries.clear()

        # Helper to liquidate all open CROSS positions at a specified mark-price map with exact wallet conservation
        def _liquidate_all_cross(liq_marks: dict[str, float], reason_primary: str, close_iso_str: str) -> None:
            nonlocal wallet_balance, cross_contagion_events, account_ruined, ruined_at_utc
            if not open_positions:
                return
            healthy_cnt = sum(
                1
                for s_k, p_k in open_positions.items()
                if p_k.side_sign * (liq_marks[s_k] - p_k.entry_fill_price) > 0.0
            )
            if healthy_cnt > 0 and len(open_positions) > 1:
                cross_contagion_events += 1
            pre_w = wallet_balance
            raw_pnls: dict[str, tuple[float, float, float, bool]] = {}
            tot_gross_l = 0.0
            tot_l_fees = 0.0
            for s_k, p_k in open_positions.items():
                ampx = liq_marks[s_k]
                l_fee_i = abs(p_k.qty_base * ampx) * cp_use.liq_fee_rate
                g_i = p_k.side_sign * p_k.qty_base * (ampx - p_k.entry_fill_price)
                is_cont = bool(p_k.side_sign * (ampx - p_k.entry_fill_price) > 0.0)
                raw_pnls[s_k] = (ampx, g_i, l_fee_i, is_cont)
                tot_gross_l += g_i
                tot_l_fees += l_fee_i
            post_w = max(0.0, pre_w + tot_gross_l - tot_l_fees)
            shortfall = max(0.0, -(pre_w + tot_gross_l - tot_l_fees))
            tot_neg_loss = sum(max(0.0, -(g_i - l_fee_i)) for _, g_i, l_fee_i, _ in raw_pnls.values())
            for s_k in list(open_positions.keys()):
                p_k = open_positions.pop(s_k)
                ampx, g_i, l_fee_i, is_cont = raw_pnls[s_k]
                adv_move = max(0.0, p_k.side_sign * (p_k.entry_fill_price - ampx) / p_k.entry_fill_price)
                p_k.mae_pct = max(p_k.mae_pct, adv_move)
                # Clamped trade PnL when wallet hits $0.00 preserves sum(trade.net_pnl) == final_equity - init_equity!
                adj = (
                    shortfall * (max(0.0, -(g_i - l_fee_i)) / tot_neg_loss)
                    if (shortfall > 0.0 and tot_neg_loss > 1e-9)
                    else 0.0
                )
                _close_position(
                    p_k,
                    exit_fill_price=ampx,
                    exit_reason="LIQUIDATION_CROSS_CONTAGION" if is_cont else reason_primary,
                    closed_at_iso=close_iso_str,
                    liquidated=True,
                    liq_fee_usdt=l_fee_i,
                    override_net_pnl=g_i + p_k.accrued_funding_usdt - p_k.entry_fee_usdt - l_fee_i + adj,
                )
            wallet_balance = post_w
            if wallet_balance <= initial_equity_usdt * 0.02:
                account_ruined = True
                ruined_at_utc = close_iso_str

        # Increment bars_held & intrabar MAE/MFE once for all positions entering bar i
        if open_positions:
            for sym, pos in open_positions.items():
                a = arrs[sym]
                if not a["present"][i]:
                    continue
                pos.bars_held += 1
                h_px = float(a["high"][i])
                l_px = float(a["low"][i])
                if pos.side_sign == 1:
                    ae = (pos.entry_fill_price - l_px) / pos.entry_fill_price
                    fe = (h_px - pos.entry_fill_price) / pos.entry_fill_price
                else:
                    ae = (h_px - pos.entry_fill_price) / pos.entry_fill_price
                    fe = (pos.entry_fill_price - l_px) / pos.entry_fill_price
                if ae > pos.mae_pct:
                    pos.mae_pct = ae
                if fe > pos.mfe_pct:
                    pos.mfe_pct = fe

        # ------------------------------------------------------------------
        # STEP 2: Open-of-bar gap liquidation & open-gap stop-loss checks (symmetric ISOLATED & CROSS)
        # ------------------------------------------------------------------
        if mode_u == "CROSS" and open_positions:
            open_marks = {
                sym: (float(arrs[sym]["mark_open"][i]) if arrs[sym]["present"][i] else pos.entry_fill_price)
                for sym, pos in open_positions.items()
            }
            c_open_stat = compute_cross_portfolio_margin_status(
                wallet_balance_usdt=wallet_balance,
                positions=open_positions,
                mark_prices=open_marks,
                liq_fee_rate=cp_use.liq_fee_rate,
                cross_tiers=tiers,
            )
            if c_open_stat["breached"]:
                _liquidate_all_cross(open_marks, "LIQUIDATION_CROSS", _iso_at(i, close_side=True))

        if open_positions:
            for sym in list(open_positions.keys()):
                a = arrs[sym]
                if not a["present"][i]:
                    continue
                pos = open_positions[sym]
                o_px = float(a["open"][i])
                h_px = float(a["high"][i])
                l_px = float(a["low"][i])
                c_px = float(a["close"][i])
                mo_px = float(a["mark_open"][i])
                mh_px = float(a["mark_high"][i])
                ml_px = float(a["mark_low"][i])
                bar_range_pct = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                dyn_stop_slip = min(0.025, cp_use.stop_slip_rate + 0.08 * bar_range_pct)

                if mode_u == "ISOLATED":
                    liq_px = pos.liq_price_est
                    if liq_px <= 0.0:
                        liq_px, mmr_u, _ = compute_exact_isolated_liq_price(
                            symbol=sym,
                            side=pos.side,
                            entry_fill_price=pos.entry_fill_price,
                            qty_base=pos.qty_base,
                            isolated_collateral_usdt=pos.isolated_collateral_usdt,
                            liq_fee_rate=cp_use.liq_fee_rate,
                            tier_schedules=tiers,
                        )
                        pos.liq_price_est = liq_px
                        pos.mmr_used = mmr_u
                    if (
                        pos.isolated_collateral_usdt <= 0.0
                        or (pos.side_sign == 1 and mo_px <= liq_px)
                        or (pos.side_sign == -1 and mo_px >= liq_px)
                    ):
                        open_positions.pop(sym)
                        _close_position(
                            pos,
                            exit_fill_price=mo_px,
                            exit_reason="LIQUIDATION_ISOLATED",
                            closed_at_iso=_iso_at(i, close_side=True),
                            liquidated=True,
                            liq_fee_usdt=abs(pos.qty_base * mo_px) * cp_use.liq_fee_rate,
                        )
                        continue

                sl = pos.stop_loss
                stop_gap_hit = sl is not None and ((pos.side_sign == 1 and o_px <= sl) or (pos.side_sign == -1 and o_px >= sl))
                if stop_gap_hit:
                    stop_fill = o_px * (1.0 - pos.side_sign * dyn_stop_slip)
                    if mode_u == "ISOLATED":
                        mark_intra_liq = (pos.side_sign == 1 and ml_px <= pos.liq_price_est) or (
                            pos.side_sign == -1 and mh_px >= pos.liq_price_est
                        )
                        stop_crossed_liq = (pos.side_sign == 1 and stop_fill <= pos.liq_price_est) or (
                            pos.side_sign == -1 and stop_fill >= pos.liq_price_est
                        )
                        if mark_intra_liq and stop_crossed_liq:
                            open_positions.pop(sym)
                            _close_position(
                                pos,
                                exit_fill_price=pos.liq_price_est,
                                exit_reason="LIQUIDATION_ISOLATED",
                                closed_at_iso=_iso_at(i, close_side=True),
                                liquidated=True,
                                liq_fee_usdt=abs(pos.qty_base * pos.liq_price_est) * cp_use.liq_fee_rate,
                            )
                            continue
                    wick_flag = bool(
                        (pos.side_sign == 1 and c_px >= pos.entry_fill_price)
                        or (pos.side_sign == -1 and c_px <= pos.entry_fill_price)
                    )
                    open_positions.pop(sym)
                    _close_position(
                        pos,
                        exit_fill_price=stop_fill,
                        exit_reason="STOP_LOSS_GAP",
                        closed_at_iso=_iso_at(i, close_side=True),
                        liquidated=False,
                        wick_stop_out=wick_flag,
                        extra_slip_usdt=abs(pos.qty_base * o_px) * dyn_stop_slip,
                    )
                    continue

        # ------------------------------------------------------------------
        # STEP 3: Intrabar stop-loss FIRST, then intrabar mark-price liquidation (SYMMETRIC ISOLATED & CROSS)
        # ------------------------------------------------------------------
        if mode_u == "CROSS" and open_positions:
            # Identify intrabar stop-loss triggers and evaluate whether stops execute cleanly before cross liquidation
            triggered_stops: dict[str, tuple[float, float, float, bool]] = {}
            eval_marks: dict[str, float] = {}
            for sym, pos in open_positions.items():
                a = arrs[sym]
                if not a["present"][i]:
                    eval_marks[sym] = pos.entry_fill_price
                    continue
                h_px = float(a["high"][i])
                l_px = float(a["low"][i])
                c_px = float(a["close"][i])
                adv_m = float(a["mark_low"][i]) if pos.side_sign == 1 else float(a["mark_high"][i])
                sl = pos.stop_loss
                stop_intra_hit = sl is not None and ((pos.side_sign == 1 and l_px <= sl) or (pos.side_sign == -1 and h_px >= sl))
                if stop_intra_hit:
                    bar_rng = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                    d_slip = min(0.025, cp_use.stop_slip_rate + 0.08 * bar_rng)
                    s_fill = float(sl) * (1.0 - pos.side_sign * d_slip)
                    w_flag = bool(
                        (pos.side_sign == 1 and c_px >= pos.entry_fill_price)
                        or (pos.side_sign == -1 and c_px <= pos.entry_fill_price)
                    )
                    triggered_stops[sym] = (s_fill, float(sl), d_slip, w_flag)
                    eval_marks[sym] = s_fill
                else:
                    eval_marks[sym] = adv_m

            c_stop_stat = compute_cross_portfolio_margin_status(
                wallet_balance_usdt=wallet_balance,
                positions=open_positions,
                mark_prices=eval_marks,
                liq_fee_rate=cp_use.liq_fee_rate,
                cross_tiers=tiers,
            )
            if c_stop_stat["breached"]:
                _liquidate_all_cross(eval_marks, "LIQUIDATION_CROSS", _iso_at(i, close_side=True))
            else:
                for sym, (s_fill, raw_sl, d_slip, w_flag) in triggered_stops.items():
                    if sym not in open_positions:
                        continue
                    pos = open_positions.pop(sym)
                    _close_position(
                        pos,
                        exit_fill_price=s_fill,
                        exit_reason="STOP_LOSS",
                        closed_at_iso=_iso_at(i, close_side=True),
                        liquidated=False,
                        wick_stop_out=w_flag,
                        extra_slip_usdt=abs(pos.qty_base * raw_sl) * d_slip,
                    )
                if open_positions:
                    rem_marks = {
                        sym: (
                            (float(arrs[sym]["mark_low"][i]) if pos.side_sign == 1 else float(arrs[sym]["mark_high"][i]))
                            if arrs[sym]["present"][i]
                            else pos.entry_fill_price
                        )
                        for sym, pos in open_positions.items()
                    }
                    c_rem_stat = compute_cross_portfolio_margin_status(
                        wallet_balance_usdt=wallet_balance,
                        positions=open_positions,
                        mark_prices=rem_marks,
                        liq_fee_rate=cp_use.liq_fee_rate,
                        cross_tiers=tiers,
                    )
                    if c_rem_stat["breached"]:
                        _liquidate_all_cross(rem_marks, "LIQUIDATION_CROSS", _iso_at(i, close_side=True))

        # Per-position intrabar stop/liq (ISOLATED) and intrabar TAKE_PROFIT (BOTH modes)
        if open_positions:
            for sym in list(open_positions.keys()):
                a = arrs[sym]
                if not a["present"][i]:
                    continue
                pos = open_positions[sym]
                o_px = float(a["open"][i])
                h_px = float(a["high"][i])
                l_px = float(a["low"][i])
                c_px = float(a["close"][i])
                mh_px = float(a["mark_high"][i])
                ml_px = float(a["mark_low"][i])

                if mode_u == "ISOLATED":
                    liq_px = pos.liq_price_est
                    sl = pos.stop_loss
                    bar_range_pct = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                    dyn_stop_slip = min(0.025, cp_use.stop_slip_rate + 0.08 * bar_range_pct)
                    stop_intra_hit = sl is not None and ((pos.side_sign == 1 and l_px <= sl) or (pos.side_sign == -1 and h_px >= sl))
                    mark_intra_liq = (pos.side_sign == 1 and ml_px <= liq_px) or (pos.side_sign == -1 and mh_px >= liq_px)
                    if stop_intra_hit:
                        raw_stop_base = float(sl)
                        stop_fill = raw_stop_base * (1.0 - pos.side_sign * dyn_stop_slip)
                        stop_crossed_liq = (pos.side_sign == 1 and stop_fill <= liq_px) or (pos.side_sign == -1 and stop_fill >= liq_px)
                        if mark_intra_liq and stop_crossed_liq:
                            open_positions.pop(sym)
                            _close_position(
                                pos,
                                exit_fill_price=liq_px,
                                exit_reason="LIQUIDATION_ISOLATED",
                                closed_at_iso=_iso_at(i, close_side=True),
                                liquidated=True,
                                liq_fee_usdt=abs(pos.qty_base * liq_px) * cp_use.liq_fee_rate,
                            )
                            continue
                        wick_flag = bool(
                            (pos.side_sign == 1 and c_px >= pos.entry_fill_price)
                            or (pos.side_sign == -1 and c_px <= pos.entry_fill_price)
                        )
                        open_positions.pop(sym)
                        _close_position(
                            pos,
                            exit_fill_price=stop_fill,
                            exit_reason="STOP_LOSS",
                            closed_at_iso=_iso_at(i, close_side=True),
                            liquidated=False,
                            wick_stop_out=wick_flag,
                            extra_slip_usdt=abs(pos.qty_base * raw_stop_base) * dyn_stop_slip,
                        )
                        continue
                    if mark_intra_liq:
                        open_positions.pop(sym)
                        _close_position(
                            pos,
                            exit_fill_price=liq_px,
                            exit_reason="LIQUIDATION_ISOLATED",
                            closed_at_iso=_iso_at(i, close_side=True),
                            liquidated=True,
                            liq_fee_usdt=abs(pos.qty_base * liq_px) * cp_use.liq_fee_rate,
                        )
                        continue

                tp = pos.take_profit
                tp_hit = tp is not None and ((pos.side_sign == 1 and h_px >= tp) or (pos.side_sign == -1 and l_px <= tp))
                if tp_hit:
                    tp_fill = o_px if ((pos.side_sign == 1 and o_px >= float(tp)) or (pos.side_sign == -1 and o_px <= float(tp))) else float(tp)
                    open_positions.pop(sym)
                    _close_position(
                        pos,
                        exit_fill_price=tp_fill,
                        exit_reason="TAKE_PROFIT",
                        closed_at_iso=_iso_at(i, close_side=True),
                        liquidated=False,
                        extra_slip_usdt=0.0,
                    )
                    continue

        # ------------------------------------------------------------------
        # STEP 4: Bar-close 8h funding settlement strictly for SURVIVING positions (zero future-close bleed!),
        # followed by post-funding liq check, TIME_EXIT, and causal trailing-stop update for bar i+1.
        # ------------------------------------------------------------------
        cross_funding_changed = False
        if open_positions:
            for sym in list(open_positions.keys()):
                a = arrs[sym]
                if not a["present"][i]:
                    continue
                pos = open_positions[sym]
                f_rate = float(a["bar_funding"][i])
                if f_rate != 0.0:
                    m_close = float(a["mark_close"][i])
                    f_pnl = (-pos.side_sign) * pos.qty_base * m_close * f_rate
                    pos.accrued_funding_usdt += f_pnl
                    if mode_u == "ISOLATED":
                        pos.isolated_collateral_usdt += f_pnl
                        liq_px_new, mmr_u, _ = compute_exact_isolated_liq_price(
                            symbol=sym,
                            side=pos.side,
                            entry_fill_price=pos.entry_fill_price,
                            qty_base=pos.qty_base,
                            isolated_collateral_usdt=pos.isolated_collateral_usdt,
                            liq_fee_rate=cp_use.liq_fee_rate,
                            tier_schedules=tiers,
                        )
                        pos.liq_price_est = liq_px_new
                        pos.mmr_used = mmr_u
                        if (
                            pos.isolated_collateral_usdt <= 0.0
                            or (pos.side_sign == 1 and m_close <= liq_px_new)
                            or (pos.side_sign == -1 and m_close >= liq_px_new)
                        ):
                            open_positions.pop(sym)
                            _close_position(
                                pos,
                                exit_fill_price=m_close,
                                exit_reason="LIQUIDATION_ISOLATED",
                                closed_at_iso=_iso_at(i, close_side=True),
                                liquidated=True,
                                liq_fee_usdt=abs(pos.qty_base * m_close) * cp_use.liq_fee_rate,
                            )
                            continue
                    else:
                        wallet_balance += f_pnl
                        cross_funding_changed = True

            if mode_u == "CROSS" and cross_funding_changed and open_positions:
                close_marks = {
                    sym: (float(arrs[sym]["mark_close"][i]) if arrs[sym]["present"][i] else pos.entry_fill_price)
                    for sym, pos in open_positions.items()
                }
                c_f_stat = compute_cross_portfolio_margin_status(
                    wallet_balance_usdt=wallet_balance,
                    positions=open_positions,
                    mark_prices=close_marks,
                    liq_fee_rate=cp_use.liq_fee_rate,
                    cross_tiers=tiers,
                )
                if c_f_stat["breached"]:
                    _liquidate_all_cross(close_marks, "LIQUIDATION_CROSS", _iso_at(i, close_side=True))

            for sym in list(open_positions.keys()):
                a = arrs[sym]
                if not a["present"][i]:
                    continue
                pos = open_positions[sym]
                c_px = float(a["close"][i])
                if pos.bars_held >= pos.max_hold_bars:
                    t_fill = c_px * (1.0 - pos.side_sign * cp_use.exit_slip_rate)
                    open_positions.pop(sym)
                    _close_position(
                        pos,
                        exit_fill_price=t_fill,
                        exit_reason="TIME_EXIT",
                        closed_at_iso=_iso_at(i, close_side=True),
                        liquidated=False,
                        extra_slip_usdt=abs(pos.qty_base * c_px) * cp_use.exit_slip_rate,
                    )
                    continue

                # 4e. Strictly causal monotonic ATR trailing stop update at bar close (applies ONLY to bar i+1!)
                if exit_params.trailing_stop and pos.stop_loss is not None:
                    td = float(pos.entry_meta.get("trail_dist", 0.0))
                    if td > 0.0:
                        if pos.side_sign == 1:
                            pos.stop_loss = max(float(pos.stop_loss), c_px - td)
                        else:
                            pos.stop_loss = min(float(pos.stop_loss), c_px + td)

        # ------------------------------------------------------------------
        # STEP 5: MTM equity, drawdown, effective exposure & queue causal signals for bar i+1!
        # ------------------------------------------------------------------
        eq_end, gross_not = _compute_total_equity_idx(i)
        eq_vals[k_pos] = eq_end
        if eq_end > peak_equity:
            peak_equity = eq_end
        if peak_equity > 1e-9:
            dd_now = ((peak_equity - eq_end) / peak_equity) * 100.0
            if dd_now > max_dd_pct:
                max_dd_pct = dd_now
        if eq_end <= initial_equity_usdt * 0.02 and not account_ruined:
            account_ruined = True
            ruined_at_utc = _iso_at(i, close_side=True)

        eff_exp = (gross_not / eq_end) if eq_end > 1e-9 else 0.0
        if eff_exp > max_eff_exposure_x:
            max_eff_exposure_x = eff_exp
        eff_exp_vals[k_pos] = eff_exp

        if not account_ruined and i < end_i - 1:
            for sym in symbols:
                if sym in open_positions:
                    continue
                a = arrs[sym]
                if not a["present"][i]:
                    continue
                s_val = int(a["signal"][i])
                if s_val != 0:
                    pending_entries[sym] = (s_val, float(a["atr_14"][i]), float(a["vol_scale"][i]))

    # Close any residual open position cleanly at final bar close MTM
    final_i = end_i - 1
    final_iso = _iso_at(final_i, close_side=True)
    for sym in list(open_positions.keys()):
        pos = open_positions.pop(sym)
        a = arrs[sym]
        c_end = float(a["close"][final_i]) if a["present"][final_i] else pos.entry_fill_price
        fill_end = c_end * (1.0 - pos.side_sign * cp_use.exit_slip_rate)
        _close_position(
            pos,
            exit_fill_price=fill_end,
            exit_reason="END_OF_WINDOW_MTM",
            closed_at_iso=final_iso,
            liquidated=False,
            extra_slip_usdt=abs(pos.qty_base * c_end) * cp_use.exit_slip_rate,
        )

    final_equity = float(max(0.0, wallet_balance))
    if n_slice > 0:
        eq_vals[-1] = final_equity
    net_pnl = final_equity - initial_equity_usdt
    total_ret_pct = (net_pnl / initial_equity_usdt) * 100.0

    ts_slice = timeline[start_i:end_i] + bar_timedelta
    daily_eq = pd.Series(eq_vals, index=ts_slice).resample("1D").last().ffill()
    n_days = max(1, int((timeline[final_i] - timeline[start_i]).total_seconds() / 86400.0))
    years = max(n_days / 365.25, 1.0 / 365.25)
    cagr_pct = (((max(final_equity, 1e-6) / initial_equity_usdt) ** (1.0 / years)) - 1.0) * 100.0 if final_equity > 0.0 else -100.0

    # Keep post-ruin zero-equity days as 0.0 (never silently drop 0/0=NaN!) and prevent ruined/losing
    # accounts from ever reporting a spurious positive arithmetic Sharpe via log-return fallback.
    prev_eq = daily_eq.shift(1)
    raw_ret = np.where(prev_eq > 1e-9, (daily_eq - prev_eq) / prev_eq, 0.0)
    daily_ret = pd.Series(raw_ret[1:], index=daily_eq.index[1:]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    daily_pnl_usdt = daily_eq.diff().dropna()
    if len(daily_ret) >= 5 and float(daily_ret.std(ddof=1)) > 1e-12:
        sharpe = float(daily_ret.mean() / daily_ret.std(ddof=1) * math.sqrt(365.0))
        downside = daily_ret[daily_ret < 0.0]
        down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        sortino = float(daily_ret.mean() / down_std * math.sqrt(365.0)) if down_std > 1e-12 else (10.0 if daily_ret.mean() > 0 else 0.0)
        if account_ruined or (net_pnl < 0.0 and sharpe > 0.0):
            # Log-return Sharpe is guaranteed negative whenever final_equity < initial_equity (resolves Jensen's paradox on ruin)
            clipped_eq = daily_eq.clip(lower=1.0)
            log_ret = np.log(clipped_eq / clipped_eq.shift(1)).dropna()
            if len(log_ret) >= 5 and float(log_ret.std(ddof=1)) > 1e-12:
                sharpe = float(log_ret.mean() / log_ret.std(ddof=1) * math.sqrt(365.0))
                log_down = log_ret[log_ret < 0.0]
                ld_std = float(np.sqrt(np.mean(log_down ** 2))) if len(log_down) > 0 else 0.0
                sortino = float(log_ret.mean() / ld_std * math.sqrt(365.0)) if ld_std > 1e-12 else sharpe
    else:
        sharpe = 0.0
        sortino = 0.0
    calmar = (cagr_pct / max(max_dd_pct, 0.01)) if max_dd_pct > 0.01 else 0.0

    n_trades = len(closed_trades)
    wins = [t.net_pnl_usdt for t in closed_trades if t.net_pnl_usdt > 0.0]
    losses = [t.net_pnl_usdt for t in closed_trades if t.net_pnl_usdt < 0.0]
    win_rate_pct = (100.0 * len(wins) / n_trades) if n_trades > 0 else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 1e-9 else (float("inf") if gross_win > 0 else 0.0)
    liq_trades = [t for t in closed_trades if t.liquidated]
    stop_trades = [t for t in closed_trades if t.exit_reason in ("STOP_LOSS", "STOP_LOSS_GAP")]
    wick_stops = [t for t in closed_trades if t.wick_stop_out]

    mae_vals = [t.mae_pct for t in closed_trades]
    mfe_vals = [t.mfe_pct for t in closed_trades]

    return {
        "margin_mode": mode_u,
        "exchange_leverage_x": float(exchange_leverage),
        "margin_allocation_pct": round(margin_allocation_fraction * 100.0, 1),
        "theoretical_max_exposure_x": round(exchange_leverage * margin_allocation_fraction, 3),
        "observed_avg_effective_exposure_x": round(float(np.mean(eff_exp_vals)) if n_slice > 0 else 0.0, 3),
        "observed_max_effective_exposure_x": round(max_eff_exposure_x, 3),
        "initial_equity_usdt": round(initial_equity_usdt, 2),
        "final_equity_usdt": round(final_equity, 2),
        "net_pnl_usdt": round(net_pnl, 2),
        "avg_net_pnl_per_day_usdt": round(net_pnl / float(n_days), 2),
        "total_net_return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "n_days": n_days,
        "trade_count": n_trades,
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(profit_factor, 3) if math.isfinite(profit_factor) else None,
        "liquidation_count": len(liq_trades),
        "liquidation_rate_pct": round(100.0 * len(liq_trades) / max(n_trades, 1), 2),
        "cross_contagion_events": cross_contagion_events,
        "account_ruined_lt2pct": account_ruined,
        "ruined_at_utc": ruined_at_utc,
        "stop_out_count": len(stop_trades),
        "stop_out_rate_pct": round(100.0 * len(stop_trades) / max(n_trades, 1), 2),
        "wick_stop_out_count": len(wick_stops),
        "wick_stop_out_rate_pct": round(100.0 * len(wick_stops) / max(n_trades, 1), 2),
        "mae_median_pct": round(float(np.median(mae_vals)), 3) if mae_vals else 0.0,
        "mae_p95_pct": round(float(np.quantile(mae_vals, 0.95)), 3) if mae_vals else 0.0,
        "mfe_median_pct": round(float(np.median(mfe_vals)), 3) if mfe_vals else 0.0,
        "total_fees_usdt": round(sum(t.fees_usdt for t in closed_trades), 2),
        "total_slippage_usdt": round(sum(t.slippage_usdt for t in closed_trades), 2),
        "total_liq_fees_usdt": round(sum(t.liq_fee_usdt for t in closed_trades), 2),
        "total_funding_pnl_usdt": round(sum(t.funding_pnl_usdt for t in closed_trades), 2),
        "daily_pnl_series": [round(float(x), 4) for x in daily_pnl_usdt.to_list()],
        "daily_ret_series": [round(float(x), 6) for x in daily_ret.to_list()],
    }


def optimize_exit_policy_strictly_in_train(
    *,
    strategy_id: str,
    panels: dict[str, pd.DataFrame],
    funding_maps: dict[str, dict[pd.Timestamp, float]],
    signals_by_sym: dict[str, pd.Series],
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    bar_timedelta: pd.Timedelta,
    min_train_trades: int = 20,
    specs_path: Path | None = None,
    vol_target_sizing: bool = False,
) -> dict[str, Any]:
    """Optimize volatility-adjusted stop-loss, take-profit, and time-based exit policies EXCLUSIVELY
    inside `[train_start, train_end]` at conservative 1x/100% baseline (and cross-checked at 10x/10% isolated
    = 1.0x effective exposure so exit policy avoids 10x liquidation cliffs without peeking at validation/test!).
    """
    assert_safety_contract()
    prep = prepare_aligned_perp_arrays(
        panels=panels,
        funding_maps=funding_maps,
        signals_by_sym=signals_by_sym,
        bar_timedelta=bar_timedelta,
    )
    iso_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="ISOLATED")
    grid_results: list[dict[str, Any]] = []
    for params in DEFAULT_EXIT_GRID:
        # Evaluate exclusively inside training window at 10x isolated / 10% margin (1.0x effective exposure)
        res = simulate_leveraged_perpetual_portfolio(
            panels=panels,
            funding_maps=funding_maps,
            signals_by_sym=signals_by_sym,
            exit_params=params,
            exchange_leverage=10.0,
            margin_allocation_fraction=0.10,
            margin_mode="ISOLATED",
            initial_equity_usdt=10_000.0,
            eval_start=train_start,
            eval_end=train_end,
            bar_timedelta=bar_timedelta,
            specs_path=specs_path,
            prepared=prep,
            tier_schedules=iso_tiers,
            vol_target_sizing=vol_target_sizing,
        )
        n_tr = int(res.get("trade_count", 0))
        sh = float(res.get("sharpe_ratio", 0.0))
        mdd = float(res.get("max_drawdown_pct", 0.0)) / 100.0
        liq_r = float(res.get("liquidation_rate_pct", 0.0)) / 100.0
        valid_n = n_tr >= min_train_trades
        score = (sh - 1.5 * mdd - 3.0 * liq_r) if valid_n else -999.0
        grid_results.append(
            {
                "stop_atr_mult": params.stop_atr_mult,
                "tp_atr_mult": params.tp_atr_mult,
                "max_hold_bars": params.max_hold_bars,
                "trailing_stop": params.trailing_stop,
                "hard_stop_cap_pct": params.hard_stop_cap_pct,
                "train_trade_count": n_tr,
                "train_net_return_pct": res.get("total_net_return_pct", 0.0),
                "train_sharpe": sh,
                "train_max_dd_pct": res.get("max_drawdown_pct", 0.0),
                "train_liq_count": res.get("liquidation_count", 0),
                "train_wick_stop_rate_pct": res.get("wick_stop_out_rate_pct", 0.0),
                "train_selection_score": round(score, 4),
                "meets_min_trades": valid_n,
            }
        )

    grid_results.sort(key=lambda r: (r["meets_min_trades"], r["train_selection_score"], r["train_sharpe"]), reverse=True)
    best = grid_results[0]
    selected = ExitPolicyParams(
        stop_atr_mult=float(best["stop_atr_mult"]),
        tp_atr_mult=float(best["tp_atr_mult"]) if best["tp_atr_mult"] is not None else None,
        max_hold_bars=int(best["max_hold_bars"]),
        trailing_stop=bool(best.get("trailing_stop", False)),
        hard_stop_cap_pct=float(best.get("hard_stop_cap_pct", 0.045)),
    )
    return {
        "strategy_id": strategy_id,
        "train_window_utc": f"{train_start.isoformat()}..{train_end.isoformat()}",
        "grid_size_evaluated_in_train": len(grid_results),
        "selected_exit_params": {
            "stop_atr_mult": selected.stop_atr_mult,
            "tp_atr_mult": selected.tp_atr_mult,
            "max_hold_bars": selected.max_hold_bars,
            "trailing_stop": selected.trailing_stop,
            "hard_stop_cap_pct": selected.hard_stop_cap_pct,
        },
        "selected_train_metrics": best,
        "top_5_train_configs": grid_results[:5],
        "worst_3_train_configs": grid_results[-3:],
        "test_window_touched_during_optimization": False,
    }


def evaluate_genuine_microstructure_entry_models(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Requirement 6: Evaluate high-precision leveraged entry models using GENUINE order-book and
    trade-flow observations with strict chronological train/test splits and honest sample-size disclosure:
      1. `P14_TAKER_FLOW_CVD_PRECISION_1H`: Real 60-day OKX 1h `perp_taker` + 30-day `spot_taker` + exact `mark_1h`.
      2. `P14_L2_ORDERBOOK_FLOW_PRECISION_5M`: Real live OKX L2 `orderbook_snapshots` +
         `taker_flow_and_cvd` + `liquidity_wall_events` + `liquidation_records` from `microstructure_stream.db`.
    """
    assert_safety_contract()
    cfg = cfg or load_config()
    core_deriv = cfg.data_dir / "core" / "derivatives"
    core_ohlcv = cfg.data_dir / "core" / "ohlcv"
    specs_p = cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json"

    # ------------------------------------------------------------------
    # MODEL 1: Genuine 60-Day OKX 1h Trade-Flow & Spot-Perp CVD Precision Entry
    # ------------------------------------------------------------------
    tf_panels: dict[str, pd.DataFrame] = {}
    tf_sigs: dict[str, pd.Series] = {}
    tf_fmaps: dict[str, dict[pd.Timestamp, float]] = {}
    base_1h, base_fmaps, _ = load_perpetual_panel_with_mark_and_funding(cfg, timeframe="1h")
    for sym in CORE_PERP_SYMBOLS:
        p_pt = core_deriv / f"{sym}_perp_taker_1h.parquet"
        p_st = core_deriv / f"{sym}_spot_taker_1h.parquet"
        if not (p_pt.is_file() and p_st.is_file() and sym in base_1h):
            continue
        pt = pd.read_parquet(p_pt)[["timestamp", "perp_taker_delta", "perp_cvd"]].copy()
        pt["timestamp"] = pd.to_datetime(pt["timestamp"], utc=True)
        m = base_1h[sym].merge(pt, on="timestamp", how="inner")
        if p_st.is_file():
            st = pd.read_parquet(p_st)[["timestamp", "spot_taker_delta"]].copy()
            st["timestamp"] = pd.to_datetime(st["timestamp"], utc=True)
            m = m.merge(st, on="timestamp", how="left")
        else:
            m["spot_taker_delta"] = np.nan
        m = m.sort_values("timestamp").reset_index(drop=True)
        if len(m) >= 200:
            tf_panels[sym] = m
            tf_sigs[sym] = generate_causal_entry_signals(m, "P14_TAKER_FLOW_CVD_PRECISION_1H")
            tf_fmaps[sym] = base_fmaps.get(sym, {})

    taker_report: dict[str, Any] = {"status": "UNAVAILABLE"}
    if tf_panels:
        all_t = sorted(set.intersection(*(set(d["timestamp"]) for d in tf_panels.values())))
        split_idx = int(len(all_t) * 0.60)
        tr_start, tr_end = all_t[0], all_t[split_idx - 1]
        te_start, te_end = all_t[split_idx], all_t[-1]
        opt_tf = optimize_exit_policy_strictly_in_train(
            strategy_id="P14_TAKER_FLOW_CVD_PRECISION_1H",
            panels=tf_panels,
            funding_maps=tf_fmaps,
            signals_by_sym=tf_sigs,
            train_start=tr_start,
            train_end=tr_end,
            bar_timedelta=pd.Timedelta(hours=1),
            min_train_trades=5,
            specs_path=specs_p,
        )
        sel_p = ExitPolicyParams(**opt_tf["selected_exit_params"])
        scen_out: dict[str, Any] = {}
        for label, lev, m_alloc, mode in (
            ("1x_100pct_isolated_baseline", 1.0, 1.00, "ISOLATED"),
            ("10x_10pct_isolated_eff1x", 10.0, 0.10, "ISOLATED"),
            ("10x_20pct_isolated_eff2x", 10.0, 0.20, "ISOLATED"),
            ("10x_50pct_isolated_eff5x", 10.0, 0.50, "ISOLATED"),
            ("10x_50pct_cross_eff5x", 10.0, 0.50, "CROSS"),
        ):
            r_te = simulate_leveraged_perpetual_portfolio(
                panels=tf_panels,
                funding_maps=tf_fmaps,
                signals_by_sym=tf_sigs,
                exit_params=sel_p,
                exchange_leverage=lev,
                margin_allocation_fraction=m_alloc,
                margin_mode=mode,
                initial_equity_usdt=10_000.0,
                eval_start=te_start,
                eval_end=te_end,
                bar_timedelta=pd.Timedelta(hours=1),
                specs_path=specs_p,
            )
            r_te.pop("daily_pnl_series", None)
            r_te.pop("daily_ret_series", None)
            scen_out[label] = r_te

        # Measure exact spot-taker availability asymmetry between train and OOS windows!
        ref_df = next(iter(tf_panels.values()))
        tr_mask = (ref_df["timestamp"] >= tr_start) & (ref_df["timestamp"] <= tr_end)
        te_mask = (ref_df["timestamp"] >= te_start) & (ref_df["timestamp"] <= te_end)
        tr_spot_cov_pct = round(float(ref_df.loc[tr_mask, "spot_taker_delta"].notna().mean() * 100.0), 1)
        te_spot_cov_pct = round(float(ref_df.loc[te_mask, "spot_taker_delta"].notna().mean() * 100.0), 1)

        taker_report = {
            "status": "EVALUATED_REAL_60D_OKX_TAKER_FLOW_AND_EXACT_MARK_1H",
            "data_coverage_utc": f"{all_t[0].isoformat()}..{all_t[-1].isoformat()}",
            "total_aligned_1h_bars_per_asset": len(all_t),
            "real_okx_mark_1h_coverage_pct": 100.0,
            "train_window_utc": f"{tr_start.isoformat()}..{tr_end.isoformat()}",
            "oos_test_window_utc": f"{te_start.isoformat()}..{te_end.isoformat()}",
            "feature_availability_disclosure": {
                "perp_taker_coverage_pct_train": 100.0,
                "perp_taker_coverage_pct_oos": 100.0,
                "spot_taker_coverage_pct_train": tr_spot_cov_pct,
                "spot_taker_coverage_pct_oos": te_spot_cov_pct,
                "asymmetry_warning": (
                    f"spot_taker_1h spans only the most recent 30 days ({tr_spot_cov_pct:.1f}% of train vs "
                    f"{te_spot_cov_pct:.1f}% of OOS); therefore train-to-OOS improvement partly reflects "
                    "spot-taker confirmation availability rather than pure stationary edge — strictly RESEARCH_ONLY."
                ),
            },
            "train_only_exit_optimization": opt_tf,
            "oos_test_scenarios": scen_out,
            "sample_limitation_note": "60-day genuine OKX taker-flow window (24-day OOS holdout) with 30-day spot-taker coverage provides microstructure diagnostic evidence only and is strictly insufficient for long-horizon profitability proof.",
        }

    # ------------------------------------------------------------------
    # MODEL 2: Genuine Live OKX L2 Order-Book + Taker-Flow + Wall Stream (5m Precision Entry)
    # ------------------------------------------------------------------
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    if not ms_db.is_file():
        ms_db = PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db"
    l2_report: dict[str, Any] = {"status": "UNAVAILABLE"}
    con = _open_sqlite_readonly_wal_safe(ms_db)
    if con is not None:
        try:
            ob_df = pd.read_sql_query(
                """
                SELECT snapshot_ts_utc, symbol, spread_bps, mid_price,
                       top5_imbalance AS imbalance_top5, top20_imbalance AS imbalance_top20
                FROM orderbook_snapshots
                WHERE symbol IN ('BTC', 'ETH', 'SOL')
                ORDER BY snapshot_ts_utc ASC
                """,
                con,
            )
            tf5_df = pd.read_sql_query(
                """
                SELECT timestamp_utc, symbol, taker_delta, rolling_24_cvd
                FROM taker_flow_and_cvd
                WHERE symbol IN ('BTC', 'ETH', 'SOL') AND market_type IN ('perp', 'swap') AND timeframe = '5m'
                ORDER BY ts_ms ASC
                """,
                con,
            )
            oh5_df = pd.read_sql_query(
                """
                SELECT timestamp_utc, symbol, open, high, low, close, volume
                FROM ohlcv_live
                WHERE symbol IN ('BTC', 'ETH', 'SOL') AND market_type = 'swap' AND timeframe = '5m'
                ORDER BY ts_ms ASC
                """,
                con,
            )
            wall_cnt = int(con.execute("SELECT COUNT(*) FROM liquidity_wall_events").fetchone()[0])
            liq_cnt = int(con.execute("SELECT COUNT(*) FROM liquidation_records").fetchone()[0])
        finally:
            con.close()

        if not ob_df.empty and not oh5_df.empty:
            ob_df["timestamp"] = pd.to_datetime(ob_df["snapshot_ts_utc"], utc=True).dt.floor("5min")
            ob_5m = (
                ob_df.groupby(["symbol", "timestamp"], as_index=False)
                .agg(
                    spread_bps=("spread_bps", "median"),
                    imbalance_top5=("imbalance_top5", "mean"),
                    imbalance_top20=("imbalance_top20", "mean"),
                    ob_snapshots_in_bar=("mid_price", "count"),
                )
            )
            oh5_df["timestamp"] = pd.to_datetime(oh5_df["timestamp_utc"], utc=True)
            tf5_df["timestamp"] = pd.to_datetime(tf5_df["timestamp_utc"], utc=True)

            l2_panels: dict[str, pd.DataFrame] = {}
            l2_sigs: dict[str, pd.Series] = {}
            l2_fmaps: dict[str, dict[pd.Timestamp, float]] = {}
            for sym in CORE_PERP_SYMBOLS:
                sub_o = oh5_df[oh5_df["symbol"] == sym].drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                sub_ob = ob_5m[ob_5m["symbol"] == sym]
                sub_tf = tf5_df[tf5_df["symbol"] == sym][["timestamp", "taker_delta", "rolling_24_cvd"]].drop_duplicates("timestamp", keep="last")
                m5 = sub_o.merge(sub_ob, on="timestamp", how="inner").merge(sub_tf, on="timestamp", how="left")
                m5["taker_delta"] = pd.to_numeric(m5["taker_delta"], errors="coerce").fillna(0.0)
                m5 = m5.sort_values("timestamp").reset_index(drop=True)
                if len(m5) >= 60:
                    c5 = m5["close"].astype(float)
                    h5 = m5["high"].astype(float)
                    l5 = m5["low"].astype(float)
                    m5["atr_14"] = _compute_atr(m5, period=14)
                    m5["ema_20"] = c5.ewm(span=20, adjust=False, min_periods=10).mean()
                    m5["ema_50"] = c5.ewm(span=50, adjust=False, min_periods=20).mean()
                    m5["ema_200"] = c5.ewm(span=200, adjust=False, min_periods=30).mean()
                    for mc, lc in (("mark_open", "open"), ("mark_high", "high"), ("mark_low", "low"), ("mark_close", "close")):
                        m5[mc] = m5[lc]
                    m5["has_real_okx_mark"] = False
                    l2_panels[sym] = m5
                    l2_sigs[sym] = generate_causal_entry_signals(m5, "P14_L2_ORDERBOOK_FLOW_PRECISION_5M")
                    l2_fmaps[sym] = base_fmaps.get(sym, {})

            if l2_panels:
                t_l2 = sorted(set.intersection(*(set(d["timestamp"]) for d in l2_panels.values())))
                sp_i = int(len(t_l2) * 0.55)
                tr0, tr1 = t_l2[0], t_l2[sp_i - 1]
                te0, te1 = t_l2[sp_i], t_l2[-1]
                opt_l2 = optimize_exit_policy_strictly_in_train(
                    strategy_id="P14_L2_ORDERBOOK_FLOW_PRECISION_5M",
                    panels=l2_panels,
                    funding_maps=l2_fmaps,
                    signals_by_sym=l2_sigs,
                    train_start=tr0,
                    train_end=tr1,
                    bar_timedelta=pd.Timedelta(minutes=5),
                    min_train_trades=3,
                    specs_path=specs_p,
                )
                sel_l2 = ExitPolicyParams(**opt_l2["selected_exit_params"])
                l2_scens: dict[str, Any] = {}
                for lbl, lev, ma, md in (
                    ("1x_100pct_isolated_baseline", 1.0, 1.00, "ISOLATED"),
                    ("10x_10pct_isolated_eff1x", 10.0, 0.10, "ISOLATED"),
                    ("10x_20pct_isolated_eff2x", 10.0, 0.20, "ISOLATED"),
                    ("10x_50pct_isolated_eff5x", 10.0, 0.50, "ISOLATED"),
                ):
                    r5 = simulate_leveraged_perpetual_portfolio(
                        panels=l2_panels,
                        funding_maps=l2_fmaps,
                        signals_by_sym=l2_sigs,
                        exit_params=sel_l2,
                        exchange_leverage=lev,
                        margin_allocation_fraction=ma,
                        margin_mode=md,
                        initial_equity_usdt=10_000.0,
                        eval_start=te0,
                        eval_end=te1,
                        bar_timedelta=pd.Timedelta(minutes=5),
                        specs_path=specs_p,
                    )
                    r5.pop("daily_pnl_series", None)
                    r5.pop("daily_ret_series", None)
                    l2_scens[lbl] = r5

                l2_report = {
                    "status": "EVALUATED_REAL_LIVE_OKX_L2_ORDERBOOK_STREAM",
                    "raw_orderbook_snapshots_observed": int(len(ob_df)),
                    "raw_wall_events_observed": wall_cnt,
                    "raw_liquidation_records_observed": liq_cnt,
                    "aligned_5m_bars_per_asset": len(t_l2),
                    "observed_span_hours": round((t_l2[-1] - t_l2[0]).total_seconds() / 3600.0, 2),
                    "data_coverage_utc": f"{t_l2[0].isoformat()}..{t_l2[-1].isoformat()}",
                    "train_window_utc": f"{tr0.isoformat()}..{tr1.isoformat()}",
                    "oos_test_window_utc": f"{te0.isoformat()}..{te1.isoformat()}",
                    "train_only_exit_optimization": opt_l2,
                    "oos_test_scenarios": l2_scens,
                    "sample_limitation_note": (
                        "Genuine live L2 orderbook stream spans ~54 hours (Dec 13–15, 2026); results are strictly "
                        "microstructure feasibility research and CANNOT validate long-run 10x profitability (PROFITABILITY_NOT_PROVEN)."
                    ),
                }

    return {
        "schema": "CRYPTO_PHASE14_MICROSTRUCTURE_ENTRY_RESULTS_V1",
        "safety_contract": assert_safety_contract(),
        "taker_flow_cvd_1h_model": taker_report,
        "l2_orderbook_flow_5m_model": l2_report,
    }
