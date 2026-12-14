"""Audited pure-Python execution harness for pinned upstream NostalgiaForInfinityX8.py.

Loads the UNMODIFIED quarantined file `external_research/upstream_repos/NostalgiaForInfinity/NostalgiaForInfinityX8.py`
dynamically without copying any GPL-3.0 code into `src/crypto_assistant_v1/`. Provides exact vectorized
NumPy/Pandas implementations of the 21 TA-Lib functions referenced (7 direct calls + 14 aliased references)
by NFI X8 plus minimal causal Freqtrade `IStrategy` / `merge_informative_pair` / `DataProvider` / `Trade` /
`Order` shims so genuine upstream `populate_indicators`, `populate_entry_trend`, `populate_exit_trend`, and
`custom_exit` execute unmodified. Note: `confirm_trade_entry` and `adjust_trade_position` (grinding) are not
invoked in the baseline 1x non-martingale harness and are explicitly disclosed in methodology notes.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

NFI_X8_PATH = PROJECT_ROOT / "external_research" / "upstream_repos" / "NostalgiaForInfinity" / "NostalgiaForInfinityX8.py"


# ---------------------------------------------------------------------------
# Exact vectorized TA-Lib mathematical equivalents for the 21 NFI X8 functions
# ---------------------------------------------------------------------------

def _to_arr(x: Any) -> np.ndarray:
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)


def _extract_series(args: tuple[Any, ...], names: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    if len(args) == 1 and isinstance(args[0], (pd.DataFrame, dict)):
        src = args[0]
        return tuple(_to_arr(src[n]) for n in names)
    return tuple(_to_arr(a) for a in args[: len(names)])


def _ta_sma(arr: np.ndarray, timeperiod: int = 30) -> np.ndarray:
    return pd.Series(arr).rolling(timeperiod, min_periods=timeperiod).mean().to_numpy(dtype=np.float64)


def _ta_ema(arr: np.ndarray, timeperiod: int = 30) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < timeperiod or timeperiod <= 0:
        return out
    # Match TA-Lib EMA: seeded with SMA of first `timeperiod` finite values
    valid = np.flatnonzero(np.isfinite(arr))
    if len(valid) < timeperiod:
        return out
    start = int(valid[0])
    if start + timeperiod > n:
        return out
    s = pd.Series(arr[start:])
    # Seed first value at index timeperiod-1 with exact SMA, then exponential recursion
    seed = float(np.mean(arr[start : start + timeperiod]))
    seeded = s.copy()
    seeded.iloc[: timeperiod - 1] = np.nan
    seeded.iloc[timeperiod - 1] = seed
    out[start:] = seeded.ewm(alpha=2.0 / (timeperiod + 1.0), adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)
    out[: start + timeperiod - 1] = np.nan
    return out


def _ta_wilder_ema(arr: np.ndarray, timeperiod: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(arr))
    if len(valid) < timeperiod:
        return out
    start = int(valid[0])
    if start + timeperiod > n:
        return out
    seed = float(np.mean(arr[start : start + timeperiod]))
    s = pd.Series(arr[start:])
    seeded = s.copy()
    seeded.iloc[: timeperiod - 1] = np.nan
    seeded.iloc[timeperiod - 1] = seed
    out[start:] = seeded.ewm(alpha=1.0 / timeperiod, adjust=False, min_periods=1).mean().to_numpy(dtype=np.float64)
    out[: start + timeperiod - 1] = np.nan
    return out


def _ta_rsi(*args: Any, timeperiod: int = 14) -> np.ndarray:
    (close,) = _extract_series(args, ("close",))
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= timeperiod:
        return out
    delta = np.diff(close, prepend=np.nan)
    gain = np.where(delta > 0.0, delta, 0.0)
    loss = np.where(delta < 0.0, -delta, 0.0)
    gain[0] = np.nan
    loss[0] = np.nan
    avg_gain = _ta_wilder_ema(gain, timeperiod)
    avg_loss = _ta_wilder_ema(loss, timeperiod)
    denom = avg_gain + avg_loss
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(denom == 0.0, 0.0, 100.0 * avg_gain / denom)
    rsi[:timeperiod] = np.nan
    return rsi


def _ta_roc(*args: Any, timeperiod: int = 10) -> np.ndarray:
    (close,) = _extract_series(args, ("close",))
    s = pd.Series(close)
    prev = s.shift(timeperiod)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = ((s - prev) / prev) * 100.0
    return out.to_numpy(dtype=np.float64)


def _ta_max(*args: Any, timeperiod: int = 30) -> np.ndarray:
    (arr,) = _extract_series(args, ("close",))
    return pd.Series(arr).rolling(timeperiod, min_periods=timeperiod).max().to_numpy(dtype=np.float64)


def _ta_min(*args: Any, timeperiod: int = 30) -> np.ndarray:
    (arr,) = _extract_series(args, ("close",))
    return pd.Series(arr).rolling(timeperiod, min_periods=timeperiod).min().to_numpy(dtype=np.float64)


def _ta_maxindex(*args: Any, timeperiod: int = 30) -> np.ndarray:
    (arr,) = _extract_series(args, ("close",))
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < timeperiod:
        return out
    win = np.lib.stride_tricks.sliding_window_view(arr, timeperiod)
    has_nan = np.isnan(win).any(axis=1)
    safe = np.where(np.isnan(win), -np.inf, win)
    rel = np.argmax(safe, axis=1)
    vals = np.arange(0, n - timeperiod + 1, dtype=np.float64) + rel
    vals[has_nan] = np.nan
    out[timeperiod - 1 :] = vals
    return out


def _ta_minindex(*args: Any, timeperiod: int = 30) -> np.ndarray:
    (arr,) = _extract_series(args, ("close",))
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < timeperiod:
        return out
    win = np.lib.stride_tricks.sliding_window_view(arr, timeperiod)
    has_nan = np.isnan(win).any(axis=1)
    safe = np.where(np.isnan(win), np.inf, win)
    rel = np.argmin(safe, axis=1)
    vals = np.arange(0, n - timeperiod + 1, dtype=np.float64) + rel
    vals[has_nan] = np.nan
    out[timeperiod - 1 :] = vals
    return out


def _ta_aroon(*args: Any, timeperiod: int = 14) -> tuple[np.ndarray, np.ndarray]:
    high, low = _extract_series(args, ("high", "low"))
    n = len(high)
    down = np.full(n, np.nan, dtype=np.float64)
    up = np.full(n, np.nan, dtype=np.float64)
    w = timeperiod + 1
    if n < w:
        return down, up
    # TA-Lib AROON scans timeperiod+1 points [i-timeperiod .. i]; tie breaks to most recent
    hw = np.lib.stride_tricks.sliding_window_view(high, w)
    lw = np.lib.stride_tricks.sliding_window_view(low, w)
    idx_hi = (w - 1) - np.argmax(hw[:, ::-1], axis=1)
    idx_lo = (w - 1) - np.argmin(lw[:, ::-1], axis=1)
    bars_since_hi = (w - 1) - idx_hi
    bars_since_lo = (w - 1) - idx_lo
    up[timeperiod:] = 100.0 * (timeperiod - bars_since_hi) / timeperiod
    down[timeperiod:] = 100.0 * (timeperiod - bars_since_lo) / timeperiod
    return down, up


def _ta_bbands(*args: Any, timeperiod: int = 5, nbdevup: float = 2.0, nbdevdn: float = 2.0, matype: int = 0):
    (close,) = _extract_series(args, ("close",))
    s = pd.Series(close)
    mid = _ta_sma(close, timeperiod) if matype == 0 else _ta_ema(close, timeperiod)
    std = s.rolling(timeperiod, min_periods=timeperiod).std(ddof=0).to_numpy(dtype=np.float64)
    upper = mid + nbdevup * std
    lower = mid - nbdevdn * std
    return upper, mid, lower


def _ta_stochf(*args: Any, fastk_period: int = 5, fastd_period: int = 3, fastd_matype: int = 0):
    high, low, close = _extract_series(args, ("high", "low", "close"))
    hh = pd.Series(high).rolling(fastk_period, min_periods=fastk_period).max().to_numpy(dtype=np.float64)
    ll = pd.Series(low).rolling(fastk_period, min_periods=fastk_period).min().to_numpy(dtype=np.float64)
    rng = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        fastk = np.where(rng == 0.0, 0.0, 100.0 * (close - ll) / rng)
    fastk[: fastk_period - 1] = np.nan
    fastd = _ta_sma(fastk, fastd_period) if fastd_matype == 0 else _ta_ema(fastk, fastd_period)
    return fastk, fastd


def _ta_willr(*args: Any, timeperiod: int = 14) -> np.ndarray:
    high, low, close = _extract_series(args, ("high", "low", "close"))
    hh = pd.Series(high).rolling(timeperiod, min_periods=timeperiod).max().to_numpy(dtype=np.float64)
    ll = pd.Series(low).rolling(timeperiod, min_periods=timeperiod).min().to_numpy(dtype=np.float64)
    rng = hh - ll
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(rng == 0.0, 0.0, -100.0 * (hh - close) / rng)
    out[: timeperiod - 1] = np.nan
    return out


def _ta_mfi(*args: Any, timeperiod: int = 14) -> np.ndarray:
    high, low, close, vol = _extract_series(args, ("high", "low", "close", "volume"))
    tp = (high + low + close) / 3.0
    rmf = tp * vol
    diff = np.diff(tp, prepend=np.nan)
    pos = np.where(diff > 0.0, rmf, 0.0)
    neg = np.where(diff < 0.0, rmf, 0.0)
    pos[0] = np.nan
    neg[0] = np.nan
    pos_sum = pd.Series(pos).rolling(timeperiod, min_periods=timeperiod).sum().to_numpy(dtype=np.float64)
    neg_sum = pd.Series(neg).rolling(timeperiod, min_periods=timeperiod).sum().to_numpy(dtype=np.float64)
    tot = pos_sum + neg_sum
    with np.errstate(divide="ignore", invalid="ignore"):
        mfi = np.where(tot == 0.0, 0.0, 100.0 * pos_sum / tot)
    mfi[:timeperiod] = np.nan
    return mfi


def _ta_cci(*args: Any, timeperiod: int = 14) -> np.ndarray:
    high, low, close = _extract_series(args, ("high", "low", "close"))
    tp = (high + low + close) / 3.0
    n = len(tp)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < timeperiod:
        return out
    win = np.lib.stride_tricks.sliding_window_view(tp, timeperiod)
    ma = win.mean(axis=1)
    mad = np.abs(win - ma[:, None]).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = np.where(mad == 0.0, 0.0, (tp[timeperiod - 1 :] - ma) / (0.015 * mad))
    out[timeperiod - 1 :] = vals
    return out


def _ta_ultosc(*args: Any, timeperiod1: int = 7, timeperiod2: int = 14, timeperiod3: int = 28) -> np.ndarray:
    high, low, close = _extract_series(args, ("high", "low", "close"))
    prev_c = np.roll(close, 1)
    prev_c[0] = np.nan
    bp = close - np.minimum(low, prev_c)
    tr = np.maximum(high, prev_c) - np.minimum(low, prev_c)
    s_bp = pd.Series(bp)
    s_tr = pd.Series(tr)
    with np.errstate(divide="ignore", invalid="ignore"):
        a1 = (s_bp.rolling(timeperiod1).sum() / s_tr.rolling(timeperiod1).sum()).to_numpy(dtype=np.float64)
        a2 = (s_bp.rolling(timeperiod2).sum() / s_tr.rolling(timeperiod2).sum()).to_numpy(dtype=np.float64)
        a3 = (s_bp.rolling(timeperiod3).sum() / s_tr.rolling(timeperiod3).sum()).to_numpy(dtype=np.float64)
        uo = 100.0 * (4.0 * a1 + 2.0 * a2 + a3) / 7.0
    uo[:timeperiod3] = np.nan
    return uo


def _ta_directional(high: np.ndarray, low: np.ndarray, close: np.ndarray, timeperiod: int = 14):
    n = len(close)
    prev_h = np.roll(high, 1)
    prev_l = np.roll(low, 1)
    prev_c = np.roll(close, 1)
    prev_h[0] = prev_l[0] = prev_c[0] = np.nan
    up_move = high - prev_h
    down_move = prev_l - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)
    plus_dm[0] = minus_dm[0] = np.nan
    tr = np.maximum.reduce([high - low, np.abs(high - prev_c), np.abs(low - prev_c)])
    tr[0] = np.nan
    tr_s = _ta_wilder_ema(tr, timeperiod)
    pdm_s = _ta_wilder_ema(plus_dm, timeperiod)
    mdm_s = _ta_wilder_ema(minus_dm, timeperiod)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(tr_s == 0.0, 0.0, 100.0 * pdm_s / tr_s)
        mdi = np.where(tr_s == 0.0, 0.0, 100.0 * mdm_s / tr_s)
        dx = np.where((pdi + mdi) == 0.0, 0.0, 100.0 * np.abs(pdi - mdi) / (pdi + mdi))
    pdi[:timeperiod] = np.nan
    mdi[:timeperiod] = np.nan
    dx[:timeperiod] = np.nan
    adx = _ta_wilder_ema(dx, timeperiod)
    return adx, pdi, mdi


def _ta_adx(*args: Any, timeperiod: int = 14) -> np.ndarray:
    high, low, close = _extract_series(args, ("high", "low", "close"))
    return _ta_directional(high, low, close, timeperiod)[0]


def _ta_plus_di(*args: Any, timeperiod: int = 14) -> np.ndarray:
    high, low, close = _extract_series(args, ("high", "low", "close"))
    return _ta_directional(high, low, close, timeperiod)[1]


def _ta_minus_di(*args: Any, timeperiod: int = 14) -> np.ndarray:
    high, low, close = _extract_series(args, ("high", "low", "close"))
    return _ta_directional(high, low, close, timeperiod)[2]


def _ta_obv(*args: Any) -> np.ndarray:
    close, vol = _extract_series(args, ("close", "volume"))
    diff = np.diff(close, prepend=close[0] if len(close) else 0.0)
    signed = np.where(diff > 0.0, vol, np.where(diff < 0.0, -vol, 0.0))
    if len(signed):
        signed[0] = vol[0]
    return np.cumsum(signed, dtype=np.float64)


def _ta_stddev(*args: Any, timeperiod: int = 5, nbdev: float = 1.0) -> np.ndarray:
    (arr,) = _extract_series(args, ("close",))
    return (pd.Series(arr).rolling(timeperiod, min_periods=timeperiod).std(ddof=0) * nbdev).to_numpy(dtype=np.float64)


def _ta_sum(*args: Any, timeperiod: int = 30) -> np.ndarray:
    (arr,) = _extract_series(args, ("close",))
    return pd.Series(arr).rolling(timeperiod, min_periods=timeperiod).sum().to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Minimal Causal Freqtrade & Rapidjson Shims (in-process, read-only backtest)
# ---------------------------------------------------------------------------

def _tf_to_minutes(tf: str) -> int:
    tf = tf.strip().lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    raise ValueError(f"Unsupported timeframe: {tf}")


def _merge_informative_pair(
    dataframe: pd.DataFrame,
    informative: pd.DataFrame,
    timeframe: str,
    timeframe_inf: str,
    ffill: bool = True,
    append_timeframe: bool = True,
    date_column: str = "date",
    suffix: str | None = None,
) -> pd.DataFrame:
    """Exact causal Freqtrade merge_informative_pair (shifts informative close to base bar close, zero look-ahead)."""
    inf = informative.copy()
    minutes_base = _tf_to_minutes(timeframe)
    minutes_inf = _tf_to_minutes(timeframe_inf)
    if minutes_inf < minutes_base:
        raise ValueError("Informative timeframe cannot be smaller than base timeframe")
    shift_min = minutes_inf - minutes_base
    inf["date_merge"] = pd.to_datetime(inf[date_column], utc=True) + pd.Timedelta(minutes=shift_min)

    sfx = suffix if suffix is not None else (f"_{timeframe_inf}" if append_timeframe else "")
    rename_map = {c: f"{c}{sfx}" for c in inf.columns if c != "date_merge"}
    inf = inf.rename(columns=rename_map)

    base = dataframe.copy()
    base[date_column] = pd.to_datetime(base[date_column], utc=True)
    merged = pd.merge(base, inf, left_on=date_column, right_on="date_merge", how="left")
    merged = merged.drop(columns=["date_merge"])
    if ffill:
        merged = merged.ffill()
    return merged


@dataclass
class _MockRunMode:
    value: str = "backtest"


@dataclass
class _ShimOrder:
    ft_order_side: str
    safe_filled: float
    safe_price: float
    status: str = "closed"
    order_filled_date: datetime | None = None
    ft_order_tag: str = ""
    order_id: str = "ord_0"

    @property
    def filled(self) -> float:
        return self.safe_filled

    @property
    def average(self) -> float:
        return self.safe_price

    @property
    def cost(self) -> float:
        return self.safe_filled * self.safe_price


@dataclass
class _ShimTrade:
    pair: str
    open_rate: float
    amount: float
    stake_amount: float
    open_date_utc: datetime
    enter_tag: str = ""
    is_short: bool = False
    fee_open: float = 0.001
    fee_close: float = 0.001
    leverage: float = 1.0
    id: int = 1
    orders: list[_ShimOrder] = field(default_factory=list)
    _custom_data: dict[str, Any] = field(default_factory=dict)

    @property
    def entry_side(self) -> str:
        return "sell" if self.is_short else "buy"

    @property
    def exit_side(self) -> str:
        return "buy" if self.is_short else "sell"

    @property
    def nr_of_successful_entries(self) -> int:
        return sum(1 for o in self.orders if o.ft_order_side == self.entry_side and o.status == "closed")

    @property
    def nr_of_successful_exits(self) -> int:
        return sum(1 for o in self.orders if o.ft_order_side == self.exit_side and o.status == "closed")

    @property
    def min_rate(self) -> float:
        return self.open_rate

    @property
    def max_rate(self) -> float:
        return self.open_rate

    def select_filled_orders(self, order_side: str | None = None) -> list[_ShimOrder]:
        if order_side is None:
            return [o for o in self.orders if o.status == "closed"]
        return [o for o in self.orders if o.status == "closed" and o.ft_order_side == order_side]

    def calc_profit_ratio(self, rate: float) -> float:
        if self.open_rate <= 0:
            return 0.0
        if self.is_short:
            return ((self.open_rate - rate) / self.open_rate) - (self.fee_open + self.fee_close)
        return ((rate - self.open_rate) / self.open_rate) - (self.fee_open + self.fee_close)

    def get_custom_data(self, key: str, default: Any = None) -> Any:
        return self._custom_data.get(key, default)

    def set_custom_data(self, key: str, value: Any) -> None:
        self._custom_data[key] = value


class _FastRow:
    """Zero-allocation O(1) lazy candle row proxy matching pandas Series indexing for NFI custom_exit."""

    __slots__ = ("_cols", "_idx")

    def __init__(self, cols: dict[str, np.ndarray], idx: int) -> None:
        self._cols = cols
        self._idx = idx

    def __getitem__(self, key: str) -> Any:
        return self._cols[key][self._idx]

    def get(self, key: str, default: Any = None) -> Any:
        arr = self._cols.get(key)
        return arr[self._idx] if arr is not None else default

    def __contains__(self, key: object) -> bool:
        return key in self._cols

    def __getattr__(self, item: str) -> Any:
        arr = self._cols.get(item)
        if arr is not None:
            return arr[self._idx]
        raise AttributeError(item)


class _FastIloc:
    __slots__ = ("_cols", "_idx")

    def __init__(self, cols: dict[str, np.ndarray], idx: int) -> None:
        self._cols = cols
        self._idx = idx

    def __getitem__(self, pos: int) -> _FastRow:
        k = self._idx if pos == -1 or pos == 1 else (self._idx - 1)
        return _FastRow(self._cols, k)


class _FastTwoRowFrame:
    """Zero-copy 2-bar DataFrame facade exposing len() == 2 and .iloc[-1] / .iloc[-2] to NFI custom_exit."""

    __slots__ = ("_cols", "_idx", "iloc")

    def __init__(self, cols: dict[str, np.ndarray], idx: int) -> None:
        self._cols = cols
        self._idx = idx
        self.iloc = _FastIloc(cols, idx)

    def __len__(self) -> int:
        return 2


class _ShimDataProvider:
    def __init__(self, frames: dict[tuple[str, str], pd.DataFrame], whitelist: list[str]) -> None:
        self._frames = frames
        self._analyzed: dict[tuple[str, str], pd.DataFrame] = {}
        self._whitelist = list(whitelist)
        self.runmode = _MockRunMode("backtest")

    def current_whitelist(self) -> list[str]:
        return list(self._whitelist)

    def get_pair_dataframe(self, pair: str, timeframe: str) -> pd.DataFrame:
        df = self._frames.get((pair, timeframe))
        return df.copy() if df is not None else pd.DataFrame()

    def set_analyzed_window(self, pair: str, timeframe: str, df_window: pd.DataFrame) -> None:
        self._analyzed[(pair, timeframe)] = df_window

    def get_analyzed_dataframe(self, pair: str, timeframe: str) -> tuple[pd.DataFrame, datetime]:
        df = self._analyzed.get((pair, timeframe), pd.DataFrame())
        return df, datetime.now(timezone.utc)

    def orderbook(self, pair: str, maximum: int = 1) -> dict[str, Any]:
        return {"bids": [[0.0, 0.0]], "asks": [[0.0, 0.0]]}

    def send_msg(self, msg: str, always_send: bool = False) -> None:
        return None


class _ShimIStrategy:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.dp: _ShimDataProvider | None = None
        self.wallets: Any = None


def _install_shims() -> None:
    if "rapidjson" not in sys.modules:
        rj = types.ModuleType("rapidjson")
        rj.NM_NATIVE = 1
        rj.PM_COMMENTS = 2
        rj.PM_TRAILING_COMMAS = 4
        rj.MM_COERCE_KEYS_TO_STRINGS = 8
        rj.JSONDecodeError = json.JSONDecodeError

        def _strip_jsonc(text: str) -> str:
            text = re.sub(r"//.*", "", text)
            text = re.sub(r",(\s*[}\]])", r"\1", text)
            return text

        rj.loads = lambda s, **kw: json.loads(_strip_jsonc(s))
        rj.load = lambda fh, **kw: json.loads(_strip_jsonc(fh.read()))
        rj.dumps = lambda obj, **kw: json.dumps(obj)
        rj.dump = lambda obj, fh, **kw: json.dump(obj, fh)
        sys.modules["rapidjson"] = rj

    if "talib.abstract" not in sys.modules:
        talib_pkg = types.ModuleType("talib")
        ta_mod = types.ModuleType("talib.abstract")
        ta_mod.EMA = lambda *a, timeperiod=30: _ta_ema(_extract_series(a, ("close",))[0], timeperiod=timeperiod)
        ta_mod.SMA = lambda *a, timeperiod=30: _ta_sma(_extract_series(a, ("close",))[0], timeperiod=timeperiod)
        ta_mod.RSI = _ta_rsi
        ta_mod.ROC = _ta_roc
        ta_mod.MAX = _ta_max
        ta_mod.MIN = _ta_min
        ta_mod.MAXINDEX = _ta_maxindex
        ta_mod.MININDEX = _ta_minindex
        ta_mod.AROON = _ta_aroon
        ta_mod.BBANDS = _ta_bbands
        ta_mod.STOCHF = _ta_stochf
        ta_mod.WILLR = _ta_willr
        ta_mod.MFI = _ta_mfi
        ta_mod.CCI = _ta_cci
        ta_mod.ULTOSC = _ta_ultosc
        ta_mod.ADX = _ta_adx
        ta_mod.PLUS_DI = _ta_plus_di
        ta_mod.MINUS_DI = _ta_minus_di
        ta_mod.OBV = _ta_obv
        ta_mod.STDDEV = _ta_stddev
        ta_mod.SUM = _ta_sum
        talib_pkg.abstract = ta_mod
        sys.modules["talib"] = talib_pkg
        sys.modules["talib.abstract"] = ta_mod

    if "freqtrade.strategy" not in sys.modules:
        ft = types.ModuleType("freqtrade")
        ft_strat = types.ModuleType("freqtrade.strategy")
        ft_iface = types.ModuleType("freqtrade.strategy.interface")
        ft_pers = types.ModuleType("freqtrade.persistence")
        ft_iface.IStrategy = _ShimIStrategy
        ft_strat.IStrategy = _ShimIStrategy
        ft_strat.merge_informative_pair = _merge_informative_pair
        ft_pers.Trade = _ShimTrade
        ft_pers.Order = _ShimOrder
        ft.strategy = ft_strat
        ft.persistence = ft_pers
        sys.modules["freqtrade"] = ft
        sys.modules["freqtrade.strategy"] = ft_strat
        sys.modules["freqtrade.strategy.interface"] = ft_iface
        sys.modules["freqtrade.persistence"] = ft_pers


_CACHED_NFI_CLS: Any = None


def load_pinned_nfi_x8_class() -> Any:
    """Dynamically load the unmodified NostalgiaForInfinityX8 class from quarantined upstream repo."""
    global _CACHED_NFI_CLS
    assert_safety_contract()
    if _CACHED_NFI_CLS is not None:
        return _CACHED_NFI_CLS
    if not NFI_X8_PATH.is_file():
        raise FileNotFoundError(f"Pinned upstream NFI X8 file not found: {NFI_X8_PATH}")
    _install_shims()
    spec = importlib.util.spec_from_file_location("_pinned_nfi_x8_upstream", str(NFI_X8_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create module spec for NostalgiaForInfinityX8")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CACHED_NFI_CLS = mod.NostalgiaForInfinityX8
    return _CACHED_NFI_CLS


def _resample_5m(df_5m: pd.DataFrame, rule: str) -> pd.DataFrame:
    tmp = df_5m.set_index("date")[["open", "high", "low", "close", "volume"]]
    res = tmp.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["open", "close"]).reset_index()
    return res


def simulate_nfi_x8_from_prepared(
    prepared: dict[str, Any],
    *,
    initial_capital_usdt: float = 10_000.0,
    max_open_trades: int = 6,
    fee_rate_per_side: float = 0.0010,
    half_spread_rate: float = 0.00015,
    slippage_rate: float = 0.0003,
    max_bar_volume_participation: float = 0.02,
) -> dict[str, Any]:
    """Run exact compounded 1x spot portfolio simulation on prepared NFI X8 frames at any cost profile.

    Enforces causal previous-bar 2% quote-volume participation caps (partial-fill sizing on thin altcoin
    5m bars) and records end-of-day UTC (23:55) MTM snapshots for strictly causal regime attribution.
    """
    strat = prepared["strat"]
    dp = prepared["dp"]
    whitelist = prepared["whitelist"]
    aligned = prepared["aligned"]
    dates_arr = prepared["dates_arr"]
    signal_counts = prepared["signal_counts"]
    n_bars = len(dates_arr)

    strat.custom_fee_open_rate = fee_rate_per_side
    strat.custom_fee_close_rate = fee_rate_per_side

    cash = float(initial_capital_usdt)
    open_positions: dict[str, dict[str, Any]] = {}
    pending_entries: dict[str, str] = {}
    pending_exits: dict[str, str] = {}
    trades: list[dict[str, Any]] = []
    daily_equity: list[tuple[pd.Timestamp, float]] = []
    cost_rate_side = fee_rate_per_side + half_spread_rate + slippage_rate
    trade_seq = 0
    custom_exit_errors = 0
    liquidity_capped_entries = 0
    liquidity_skipped_entries = 0

    for i in range(n_bars):
        ts = dates_arr[i]

        # 1. Execute pending exits at bar i OPEN (causal fill for signal on bar i-1 close)
        if pending_exits:
            for pair, reason in list(pending_exits.items()):
                pos = open_positions.get(pair)
                if pos is None:
                    continue
                px_open = aligned[pair]["open"][i]
                if not np.isfinite(px_open) or px_open <= 0:
                    continue
                exit_fill_px = px_open * (1.0 - half_spread_rate - slippage_rate)
                gross_proceeds = pos["qty"] * exit_fill_px
                exit_fee = gross_proceeds * fee_rate_per_side
                net_proceeds = gross_proceeds - exit_fee
                cash += net_proceeds
                net_pnl = net_proceeds - pos["total_entry_cost"]
                gross_pnl = (px_open - pos["entry_raw_px"]) * pos["qty"]
                trades.append(
                    {
                        "pair": pair,
                        "enter_tag": pos["enter_tag"],
                        "exit_reason": reason,
                        "entry_time": pos["entry_time"].isoformat(),
                        "exit_time": ts.isoformat(),
                        "entry_price": float(pos["entry_fill_px"]),
                        "exit_price": float(exit_fill_px),
                        "stake_usdt": float(pos["total_entry_cost"]),
                        "gross_pnl_usdt": float(gross_pnl),
                        "fees_usdt": float(pos["entry_fee"] + exit_fee),
                        "spread_slippage_usdt": float(pos["entry_slip"] + pos["qty"] * px_open * (half_spread_rate + slippage_rate)),
                        "funding_pnl_usdt": 0.0,
                        "net_pnl_usdt": float(net_pnl),
                        "return_pct": float(100.0 * net_pnl / max(pos["total_entry_cost"], 1e-9)),
                        "hold_hours": float((ts - pos["entry_time"]).total_seconds() / 3600.0),
                    }
                )
                del open_positions[pair]
            pending_exits.clear()

        # 2. Execute pending entries at bar i OPEN with causal previous-bar 2% quote-volume liquidity cap
        if pending_entries:
            for pair, tag in list(pending_entries.items()):
                if pair in open_positions or len(open_positions) >= max_open_trades:
                    continue
                px_open = aligned[pair]["open"][i]
                if not np.isfinite(px_open) or px_open <= 0:
                    continue
                slots_left = max(1, max_open_trades - len(open_positions))
                desired_alloc = min(cash, cash / slots_left) * 0.99
                # Strictly causal previous-bar quote volume (bar i-1) for 2% liquidity participation cap
                prev_qvol = aligned[pair]["quote_volume"][i - 1] if i > 0 else np.nan
                if np.isfinite(prev_qvol) and prev_qvol > 0:
                    liq_cap = float(prev_qvol) * max_bar_volume_participation
                    if desired_alloc > liq_cap:
                        alloc = liq_cap
                        liquidity_capped_entries += 1
                    else:
                        alloc = desired_alloc
                else:
                    alloc = desired_alloc
                if alloc < 50.0:
                    liquidity_skipped_entries += 1
                    continue
                entry_fill_px = px_open * (1.0 + half_spread_rate + slippage_rate)
                entry_fee = alloc * fee_rate_per_side
                net_stake = alloc - entry_fee
                qty = net_stake / entry_fill_px
                cash -= alloc
                trade_seq += 1
                ord_obj = _ShimOrder(
                    ft_order_side="buy",
                    safe_filled=qty,
                    safe_price=entry_fill_px,
                    order_filled_date=ts.to_pydatetime(),
                    ft_order_tag=tag,
                    order_id=f"e_{trade_seq}",
                )
                tr_obj = _ShimTrade(
                    pair=pair,
                    open_rate=entry_fill_px,
                    amount=qty,
                    stake_amount=net_stake,
                    open_date_utc=ts.to_pydatetime(),
                    enter_tag=tag,
                    is_short=False,
                    fee_open=fee_rate_per_side,
                    fee_close=fee_rate_per_side,
                    id=trade_seq,
                    orders=[ord_obj],
                )
                open_positions[pair] = {
                    "trade": tr_obj,
                    "qty": qty,
                    "entry_raw_px": px_open,
                    "entry_fill_px": entry_fill_px,
                    "entry_fee": entry_fee,
                    "entry_slip": qty * px_open * (half_spread_rate + slippage_rate),
                    "total_entry_cost": alloc,
                    "enter_tag": tag,
                    "entry_time": ts,
                }
            pending_entries.clear()

        # 3. Evaluate genuine upstream custom_exit & stoploss on open positions at bar i CLOSE
        if open_positions and i >= 1 and i + 1 < n_bars:
            for pair, pos in list(open_positions.items()):
                px_close = aligned[pair]["close"][i]
                if not np.isfinite(px_close) or px_close <= 0:
                    continue
                tr_obj: _ShimTrade = pos["trade"]
                cur_profit = tr_obj.calc_profit_ratio(px_close)
                if cur_profit <= float(getattr(strat, "stoploss", -0.99)):
                    pending_exits[pair] = "stoploss"
                    continue
                dp.set_analyzed_window(pair, "5m", _FastTwoRowFrame(aligned[pair]["cols"], i))
                try:
                    ex_sig = strat.custom_exit(
                        pair=pair,
                        trade=tr_obj,
                        current_time=ts.to_pydatetime(),
                        current_rate=float(px_close),
                        current_profit=float(cur_profit),
                    )
                    if ex_sig:
                        pending_exits[pair] = str(ex_sig)
                except Exception:
                    custom_exit_errors += 1

        # 4. Queue new entries from genuine upstream enter_long signal at bar i CLOSE -> fill at i+1 OPEN
        if i + 1 < n_bars and len(open_positions) + len(pending_entries) < max_open_trades:
            for pair in whitelist:
                if pair in open_positions or pair in pending_entries:
                    continue
                if aligned[pair]["enter_long"][i] == 1:
                    pending_entries[pair] = str(aligned[pair]["enter_tag"][i] or "nfi_x8")
                    if len(open_positions) + len(pending_entries) >= max_open_trades:
                        break

        # End-of-day UTC MTM snapshot (23:55 5m bar closes at 00:00 UTC next day -> zero regime look-ahead!)
        if (ts.hour == 23 and ts.minute == 55) or i == n_bars - 1:
            mtm = cash
            for pair, pos in open_positions.items():
                px_c = aligned[pair]["close"][i]
                if not np.isfinite(px_c):
                    px_c = pos["entry_fill_px"]
                mtm += pos["qty"] * px_c * (1.0 - cost_rate_side)
            daily_equity.append((ts, float(mtm)))

    open_unrealized = 0.0
    if open_positions and n_bars > 0:
        for pair, pos in open_positions.items():
            px_c = aligned[pair]["close"][n_bars - 1]
            if not np.isfinite(px_c):
                px_c = pos["entry_fill_px"]
            open_unrealized += pos["qty"] * px_c * (1.0 - cost_rate_side) - pos["total_entry_cost"]

    final_equity = daily_equity[-1][1] if daily_equity else initial_capital_usdt
    eq_df = pd.DataFrame(daily_equity, columns=["timestamp", "equity"])
    return {
        "strategy_version": strat.version(),
        "pairs_tested": whitelist,
        "raw_entry_signals_by_pair": signal_counts,
        "total_raw_entry_signals": int(sum(signal_counts.values())),
        "closed_trades": trades,
        "open_positions_at_cutoff": len(open_positions),
        "open_positions_unrealized_pnl_usdt": round(float(open_unrealized), 2),
        "liquidity_capped_entries": int(liquidity_capped_entries),
        "liquidity_skipped_entries": int(liquidity_skipped_entries),
        "custom_exit_callback_errors": int(custom_exit_errors),
        "initial_capital_usdt": float(initial_capital_usdt),
        "final_equity_usdt": float(final_equity),
        "daily_equity": eq_df,
        "equity_df": eq_df,
        "trades": trades,
    }


def verify_nfi_x8_lookahead_truncation(
    btc_5m: pd.DataFrame,
    alt_5m: pd.DataFrame,
    pair: str = "ETH/USDT",
) -> dict[str, Any]:
    """Execute a genuine future-bar mutation look-ahead audit directly on unmodified NostalgiaForInfinityX8."""
    assert_safety_contract()
    cls = load_pinned_nfi_x8_class()
    nfi_cache_dir = assert_workspace_path(PROJECT_ROOT / "artifacts" / "phase11" / "nfi_cache")
    nfi_cache_dir.mkdir(parents=True, exist_ok=True)
    # Use a 60-day recent slice (~17,280 5m bars) so all 15m/1h/4h/1d indicators warm up cleanly
    tail_n = min(len(btc_5m), len(alt_5m), 18_000)
    b0 = btc_5m.tail(tail_n).copy().reset_index(drop=True)
    a0 = alt_5m.tail(tail_n).copy().reset_index(drop=True)
    for df in (b0, a0):
        df["date"] = pd.to_datetime(df["timestamp"], utc=True)

    def _run_signals(btc_df: pd.DataFrame, alt_df: pd.DataFrame) -> pd.Series:
        cfg = {
            "stake_currency": "USDT",
            "trading_mode": "spot",
            "margin_mode": "",
            "dry_run": True,
            "dry_run_wallet": 10_000.0,
            "max_open_trades": 6,
            "stake_amount": "unlimited",
            "tradable_balance_ratio": 0.99,
            "grinding_enable": False,
            "timeframe": "5m",
            "runmode": _MockRunMode("backtest"),
            "user_data_dir": nfi_cache_dir,
            "exchange": {"name": "okx"},
        }
        st = cls(cfg)
        st.hold_support_enabled = False
        frames: dict[tuple[str, str], pd.DataFrame] = {}
        for p_name, d5 in (("BTC/USDT", btc_df), (pair, alt_df)):
            dd = d5[["date", "open", "high", "low", "close", "volume"]].sort_values("date").drop_duplicates("date").reset_index(drop=True)
            frames[(p_name, "5m")] = dd
            frames[(p_name, "15m")] = _resample_5m(dd, "15min")
            frames[(p_name, "1h")] = _resample_5m(dd, "1h")
            frames[(p_name, "4h")] = _resample_5m(dd, "4h")
            frames[(p_name, "1d")] = _resample_5m(dd, "1D")
        st.dp = _ShimDataProvider(frames, ["BTC/USDT", pair])
        ind = st.populate_indicators(frames[(pair, "5m")].copy(), {"pair": pair})
        sig = st.populate_entry_trend(ind, {"pair": pair})
        return sig["enter_long"].fillna(0).astype(int)

    # Cut strictly at mid-day/mid-hour boundary to verify zero informative-timeframe leakage
    cut = int(tail_n * 0.75)
    s_orig = _run_signals(b0, a0).iloc[:cut]
    b_mut = b0.copy()
    a_mut = a0.copy()
    for d_m in (b_mut, a_mut):
        for col in ("open", "high", "low", "close"):
            d_m.iloc[cut:, d_m.columns.get_loc(col)] = d_m.iloc[cut:, d_m.columns.get_loc(col)] * 2.5 + 100.0
    s_mut = _run_signals(b_mut, a_mut).iloc[:cut]
    mismatches = int((s_orig.to_numpy() != s_mut.to_numpy()).sum())
    return {
        "passed": mismatches == 0,
        "method": "Executed future-bar 2.5x price mutation truncation test directly on unmodified NostalgiaForInfinityX8.py (5m+15m+1h+4h+1d)",
        "pair_audited": pair,
        "bars_checked": int(cut),
        "mismatches": mismatches,
    }


def run_pinned_nfi_x8_spot_backtest(
    pair_5m_frames: dict[str, pd.DataFrame],
    *,
    initial_capital_usdt: float = 10_000.0,
    max_open_trades: int = 6,
    fee_rate_per_side: float = 0.0010,
    half_spread_rate: float = 0.00015,
    slippage_rate: float = 0.0003,
    start_utc: str = "2022-01-01T00:00:00Z",
    end_utc: str = "2026-12-14T00:00:00Z",
    return_prepared: bool = False,
) -> dict[str, Any]:
    """Execute the ACTUAL unmodified pinned NostalgiaForInfinityX8 spot strategy on verified 5m multi-pair data."""
    assert_safety_contract()
    cls = load_pinned_nfi_x8_class()
    whitelist = sorted(pair_5m_frames.keys())
    if "BTC/USDT" not in pair_5m_frames:
        raise ValueError("NFI X8 requires BTC/USDT informative pair in pair_5m_frames")

    nfi_cache_dir = assert_workspace_path(PROJECT_ROOT / "artifacts" / "phase11" / "nfi_cache")
    nfi_cache_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "stake_currency": "USDT",
        "trading_mode": "spot",
        "margin_mode": "",
        "dry_run": True,
        "dry_run_wallet": initial_capital_usdt,
        "max_open_trades": max_open_trades,
        "stake_amount": "unlimited",
        "tradable_balance_ratio": 0.99,
        "grinding_enable": False,
        "timeframe": "5m",
        "runmode": _MockRunMode("backtest"),
        "user_data_dir": nfi_cache_dir,
        "exchange": {"name": "okx"},
    }
    strat = cls(config)
    strat.hold_support_enabled = False

    dp_frames: dict[tuple[str, str], pd.DataFrame] = {}
    qvol_frames: dict[str, pd.Series] = {}
    t_start = pd.Timestamp(start_utc)
    t_end = pd.Timestamp(end_utc)

    for pair, raw in pair_5m_frames.items():
        df5 = raw.copy()
        if "date" not in df5.columns:
            df5["date"] = pd.to_datetime(df5["timestamp"], utc=True)
        else:
            df5["date"] = pd.to_datetime(df5["date"], utc=True)
        df5 = df5[df5["date"] < t_end]
        df5 = df5.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        if "quote_volume" in df5.columns:
            qvol_frames[pair] = df5.set_index("date")["quote_volume"].astype(float)
        else:
            qvol_frames[pair] = (df5.set_index("date")["close"].astype(float) * df5.set_index("date")["volume"].astype(float))
        df5_ohlcv = df5[["date", "open", "high", "low", "close", "volume"]].copy()
        dp_frames[(pair, "5m")] = df5_ohlcv
        dp_frames[(pair, "15m")] = _resample_5m(df5_ohlcv, "15min")
        dp_frames[(pair, "1h")] = _resample_5m(df5_ohlcv, "1h")
        dp_frames[(pair, "4h")] = _resample_5m(df5_ohlcv, "4h")
        dp_frames[(pair, "1d")] = _resample_5m(df5_ohlcv, "1D")

    dp = _ShimDataProvider(dp_frames, whitelist)
    strat.dp = dp

    analyzed: dict[str, pd.DataFrame] = {}
    signal_counts: dict[str, int] = {}
    for pair in whitelist:
        df_base = dp_frames[(pair, "5m")].copy()
        meta = {"pair": pair}
        df_ind = strat.populate_indicators(df_base, meta)
        df_sig = strat.populate_entry_trend(df_ind, meta)
        df_sig = strat.populate_exit_trend(df_sig, meta)
        mask = (df_sig["date"] >= t_start) & (df_sig["date"] < t_end)
        df_sub = df_sig.loc[mask].reset_index(drop=True)
        analyzed[pair] = df_sub
        signal_counts[pair] = int((df_sub["enter_long"] == 1).sum())

    master_dates = analyzed["BTC/USDT"]["date"]
    aligned: dict[str, dict[str, Any]] = {}
    for pair in whitelist:
        dfp = analyzed[pair].set_index("date").reindex(master_dates)
        dfp_reset = dfp.reset_index()
        col_arrays = {c: dfp_reset[c].to_numpy(copy=False) for c in dfp_reset.columns}
        qv_arr = qvol_frames[pair].reindex(master_dates).to_numpy(dtype=np.float64)
        aligned[pair] = {
            "cols": col_arrays,
            "open": col_arrays["open"].astype(np.float64, copy=False),
            "high": col_arrays["high"].astype(np.float64, copy=False),
            "low": col_arrays["low"].astype(np.float64, copy=False),
            "close": col_arrays["close"].astype(np.float64, copy=False),
            "quote_volume": qv_arr,
            "enter_long": dfp_reset["enter_long"].fillna(0).to_numpy(dtype=np.int8),
            "enter_tag": dfp_reset["enter_tag"].fillna("").astype(str).to_numpy(),
        }

    prepared = {
        "strat": strat,
        "dp": dp,
        "whitelist": whitelist,
        "aligned": aligned,
        "dates_arr": master_dates.to_list(),
        "signal_counts": signal_counts,
    }
    res = simulate_nfi_x8_from_prepared(
        prepared,
        initial_capital_usdt=initial_capital_usdt,
        max_open_trades=max_open_trades,
        fee_rate_per_side=fee_rate_per_side,
        half_spread_rate=half_spread_rate,
        slippage_rate=slippage_rate,
    )
    if return_prepared:
        res["_prepared"] = prepared
    return res
