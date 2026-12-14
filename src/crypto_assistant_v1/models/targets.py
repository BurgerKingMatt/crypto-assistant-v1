"""Multi-horizon forward target construction with conservative intrabar barrier resolution."""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_MINUTES: dict[str, int] = {
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "8h": 480,
    "12h": 720,
    "24h": 1440,
}

TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def horizon_to_bars(horizon: str, timeframe: str) -> int:
    """Convert prediction horizon (e.g. '4h') into integer bars for a given timeframe."""
    h_min = HORIZON_MINUTES[horizon]
    tf_min = TIMEFRAME_MINUTES[timeframe]
    if h_min % tf_min != 0 or h_min < tf_min:
        raise ValueError(f"Horizon {horizon} is not an integer multiple of timeframe {timeframe}")
    return h_min // tf_min


def build_horizon_targets(
    df: pd.DataFrame,
    horizon: str,
    timeframe: str,
    tp_atr_mult: float = 1.5,
    sl_atr_mult: float = 1.0,
    min_barrier_pct: float = 0.005,
    max_barrier_pct: float = 0.08,
) -> pd.DataFrame:
    """Build direction, return, upper/lower touch, target-before-stop, and MFE/MAE labels.

    CRITICAL ANTI-LEAKAGE & CONSERVATIVE BARRIER RULES:
    - Signal is computed at bar `t` close.
    - Executable entry is bar `t+1` open (`open[t+1]`) to enforce 1-bar execution delay.
    - Future scan covers bars `t+1 .. t+h_bars`.
    - When BOTH TP and SL lie inside the same bar's [low, high], resolution is strictly
      CONSERVATIVE (STOP HIT FIRST) to prevent optimistic intrabar bias.
    """
    h_bars = horizon_to_bars(horizon, timeframe)
    n = len(df)

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    atr_pct = df["atr_pct_14"].to_numpy(dtype=np.float64)

    # Scale barrier distance cleanly with horizon sqrt(h_bars) so barriers match horizon volatility
    scale = np.sqrt(max(1.0, float(h_bars)))
    base_vol = np.clip(np.where(np.isfinite(atr_pct), atr_pct * scale * 0.65, 0.015), min_barrier_pct, max_barrier_pct)
    tp_dist = np.clip(base_vol * tp_atr_mult, min_barrier_pct * 1.2, max_barrier_pct * 1.5)
    sl_dist = np.clip(base_vol * sl_atr_mult, min_barrier_pct, max_barrier_pct)

    fwd_ret_cc = np.full(n, np.nan)
    fwd_ret_exec = np.full(n, np.nan)
    y_dir = np.full(n, np.nan)
    y_touch_upper = np.full(n, np.nan)
    y_touch_lower = np.full(n, np.nan)
    y_long_tp_before_sl = np.full(n, np.nan)
    y_short_tp_before_sl = np.full(n, np.nan)
    long_barrier_ret = np.full(n, np.nan)
    short_barrier_ret = np.full(n, np.nan)
    mfe_long = np.full(n, np.nan)
    mae_long = np.full(n, np.nan)
    mfe_short = np.full(n, np.nan)
    mae_short = np.full(n, np.nan)

    # Need at least t + h_bars < n and t + 1 < n
    max_t = n - h_bars - 1
    for t in range(max(0, max_t + 1)):
        entry_idx = t + 1
        end_idx = t + h_bars
        entry_px = opens[entry_idx]
        c_t = closes[t]
        c_end = closes[end_idx]
        if entry_px <= 0 or c_t <= 0 or not np.isfinite(entry_px):
            continue

        fwd_ret_cc[t] = (c_end / c_t) - 1.0
        fwd_ret_exec[t] = (c_end / entry_px) - 1.0
        y_dir[t] = 1.0 if fwd_ret_cc[t] > 0.0 else 0.0

        hi_win = highs[entry_idx : end_idx + 1]
        lo_win = lows[entry_idx : end_idx + 1]
        max_hi = float(np.max(hi_win))
        min_lo = float(np.min(lo_win))

        mfe_long[t] = (max_hi / entry_px) - 1.0
        mae_long[t] = (min_lo / entry_px) - 1.0
        mfe_short[t] = 1.0 - (min_lo / entry_px)
        mae_short[t] = 1.0 - (max_hi / entry_px)

        up_lvl = entry_px * (1.0 + tp_dist[t])
        dn_lvl = entry_px * (1.0 - tp_dist[t])
        y_touch_upper[t] = 1.0 if max_hi >= up_lvl else 0.0
        y_touch_lower[t] = 1.0 if min_lo <= dn_lvl else 0.0

        # Long triple-barrier first passage (CONSERVATIVE: SL wins ties within same bar)
        long_tp = entry_px * (1.0 + tp_dist[t])
        long_sl = entry_px * (1.0 - sl_dist[t])
        long_hit = 0.0
        long_exit_r = (c_end / entry_px) - 1.0
        for j in range(entry_idx, end_idx + 1):
            hit_sl = lows[j] <= long_sl
            hit_tp = highs[j] >= long_tp
            if hit_sl:
                long_hit = 0.0
                long_exit_r = -sl_dist[t]
                break
            if hit_tp:
                long_hit = 1.0
                long_exit_r = tp_dist[t]
                break
        y_long_tp_before_sl[t] = long_hit
        long_barrier_ret[t] = long_exit_r

        # Short triple-barrier first passage (CONSERVATIVE: SL wins ties within same bar)
        short_tp = entry_px * (1.0 - tp_dist[t])
        short_sl = entry_px * (1.0 + sl_dist[t])
        short_hit = 0.0
        short_exit_r = 1.0 - (c_end / entry_px)
        for j in range(entry_idx, end_idx + 1):
            hit_sl = highs[j] >= short_sl
            hit_tp = lows[j] <= short_tp
            if hit_sl:
                short_hit = 0.0
                short_exit_r = -sl_dist[t]
                break
            if hit_tp:
                short_hit = 1.0
                short_exit_r = tp_dist[t]
                break
        y_short_tp_before_sl[t] = short_hit
        short_barrier_ret[t] = short_exit_r

    return pd.DataFrame(
        {
            "tp_dist": tp_dist,
            "sl_dist": sl_dist,
            "fwd_ret_cc": fwd_ret_cc,
            "fwd_ret_exec": fwd_ret_exec,
            "y_dir": y_dir,
            "y_touch_upper": y_touch_upper,
            "y_touch_lower": y_touch_lower,
            "y_long_tp_before_sl": y_long_tp_before_sl,
            "y_short_tp_before_sl": y_short_tp_before_sl,
            "long_barrier_ret": long_barrier_ret,
            "short_barrier_ret": short_barrier_ret,
            "mfe_long": mfe_long,
            "mae_long": mae_long,
            "mfe_short": mfe_short,
            "mae_short": mae_short,
        },
        index=df.index,
    )
