"""Phase 12 Section 2: Strictly Causal Market Regime Detection (Deterministic & Statistical).

Classifies crypto market states into:
    BULL_TREND, BEAR_TREND, SIDEWAYS, HIGH_VOLATILITY, UNKNOWN

Strict methodological guarantees:
1. 100% causal: every feature and classification at timestamp `t` uses ONLY confirmed closed
   bars and observables available at or before `t` (zero future returns, zero backward smoothing).
2. Explicit feature-availability provenance: features unavailable historically (OKX OI before
   2026-10-14, L2 order-book snapshots before 2026-12-13, fresh news intelligence before live ops,
   official market-cap BTC dominance) are NEVER fabricated — they are marked unavailable in
   historical runs and populated strictly when causally fresh in live runs.
3. Compares a deterministic hysteresis-stabilized multi-factor classifier (`REGIME_DET_V1`)
   against an expanding-window forward-only Gaussian Markov filter (`REGIME_STAT_GAUSSIAN_HMM_V1`).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract

REGIME_STATES: tuple[str, ...] = (
    "BULL_TREND",
    "BEAR_TREND",
    "SIDEWAYS",
    "HIGH_VOLATILITY",
    "UNKNOWN",
)

CUTOFF_UTC_STR = "2026-12-14T00:00:00Z"
CUTOFF_TS = pd.Timestamp(CUTOFF_UTC_STR)


def _open_sqlite_readonly_wal_safe(db_path: Path) -> sqlite3.Connection | None:
    """Three-stage immediate-probe WAL-safe read-only SQLite connector."""
    if not db_path.is_file():
        return None

    def _open_qo() -> sqlite3.Connection:
        c = sqlite3.connect(str(db_path), timeout=15.0)
        c.execute("PRAGMA query_only = ON;")
        return c

    for opener in (
        lambda: sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=15.0),
        _open_qo,
        lambda: sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True, timeout=15.0),
    ):
        cand = None
        try:
            cand = opener()
            cand.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return cand
        except sqlite3.OperationalError:
            if cand is not None:
                cand.close()
    return None


def _compute_adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Strictly causal Wilder-smoothed (+DI, -DI, ADX)."""
    prev_h = high.shift(1)
    prev_l = low.shift(1)
    prev_c = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_c).abs(),
            (low - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    up_move = high - prev_h
    down_move = prev_l - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=close.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=close.index)

    alpha = 1.0 / float(period)
    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    p_di = 100.0 * (plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr.replace(0.0, np.nan))
    m_di = 100.0 * (minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr.replace(0.0, np.nan))
    dx = 100.0 * ((p_di - m_di).abs() / (p_di + m_di).replace(0.0, np.nan))
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return p_di, m_di, adx


def _rolling_causal_pct_rank(series: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    """Strictly causal rolling percentile rank in [0, 1] using ONLY current and prior bars."""
    vals = series.to_numpy(dtype=np.float64)
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for i in range(len(vals)):
        v = vals[i]
        if not np.isfinite(v):
            continue
        start = max(0, i - window + 1)
        win = vals[start : i + 1]
        win = win[np.isfinite(win)]
        if len(win) >= min_periods:
            out[i] = float(np.mean(win <= v))
    return pd.Series(out, index=series.index, dtype=np.float64)


def build_causal_daily_regime_features(
    btc_1d: pd.DataFrame,
    *,
    btc_4h: pd.DataFrame | None = None,
    btc_funding_8h: pd.DataFrame | None = None,
    btc_spot_1h: pd.DataFrame | None = None,
    btc_swap_1h: pd.DataFrame | None = None,
    alt_1d_frames: dict[str, pd.DataFrame] | None = None,
    oi_1h: pd.DataFrame | None = None,
    cutoff_utc: pd.Timestamp | None = CUTOFF_TS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build strictly causal daily regime feature panel using ONLY confirmed closed bars <= cutoff_utc.

    Returns (feature_df_indexed_by_utc_date, feature_provenance_dict).
    """
    d = btc_1d.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).dt.normalize()
    if cutoff_utc is not None:
        # Strictly confirmed closed daily candles: bar_open + 1d <= cutoff_utc
        d = d[(d["timestamp"] + pd.Timedelta(days=1)) <= cutoff_utc]
    d = d.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    close = d["close"].astype(float)
    high = d["high"].astype(float)
    low = d["low"].astype(float)
    vol = d["volume"].astype(float) if "volume" in d.columns else pd.Series(np.nan, index=d.index)

    feat = pd.DataFrame(index=d.index)
    feat["close"] = close
    feat["ret_1d"] = close.pct_change(1, fill_method=None)
    feat["ret_7d"] = close.pct_change(7, fill_method=None)
    feat["ret_20d"] = close.pct_change(20, fill_method=None)
    feat["ret_60d"] = close.pct_change(60, fill_method=None)

    # Multi-horizon EMAs and slopes
    feat["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    feat["ema50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()
    feat["ema200"] = close.ewm(span=200, adjust=False, min_periods=120).mean()
    feat["ema20_slope_5d"] = feat["ema20"].pct_change(5, fill_method=None)
    feat["ema50_slope_10d"] = feat["ema50"].pct_change(10, fill_method=None)
    feat["ema200_slope_20d"] = feat["ema200"].pct_change(20, fill_method=None)
    feat["dist_ema50_pct"] = (close / feat["ema50"] - 1.0) * 100.0
    feat["dist_ema200_pct"] = (close / feat["ema200"] - 1.0) * 100.0

    # Trend strength (Wilder ADX-14)
    p_di, m_di, adx14 = _compute_adx_wilder(high, low, close, period=14)
    feat["plus_di_14"] = p_di
    feat["minus_di_14"] = m_di
    feat["adx_14"] = adx14

    # Volatility & ATR
    tr = pd.concat(
        [(high - low).abs(), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    feat["atr_14_pct"] = (tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / close) * 100.0
    feat["rv_20d_ann"] = feat["ret_1d"].rolling(20, min_periods=15).std(ddof=1) * np.sqrt(365.0)
    feat["rv_20d_pct_rank"] = _rolling_causal_pct_rank(feat["rv_20d_ann"], window=252, min_periods=60)
    feat["atr_14_pct_rank"] = _rolling_causal_pct_rank(feat["atr_14_pct"], window=252, min_periods=60)
    feat["abs_ret_1d_3d_max"] = feat["ret_1d"].abs().rolling(3, min_periods=1).max()

    # Volume anomaly (causal rolling 20d ratio & z-score)
    vol_ma20 = vol.rolling(20, min_periods=10).mean()
    vol_sd20 = vol.rolling(20, min_periods=10).std(ddof=1).replace(0.0, np.nan)
    feat["vol_ratio_20d"] = vol / vol_ma20.replace(0.0, np.nan)
    feat["vol_zscore_20d"] = (vol - vol_ma20) / vol_sd20

    provenance: dict[str, Any] = {
        "price_ema_adx_rv_atr_volume_1d": {
            "available_historically": True,
            "start_utc": d.index.min().isoformat() if not d.empty else None,
            "end_utc": d.index.max().isoformat() if not d.empty else None,
            "rows": int(len(d)),
        }
    }

    # Multi-timeframe 4H confirmation (strictly aggregated within same UTC day up to 20:00Z bar close = 00:00Z next day)
    if btc_4h is not None and not btc_4h.empty:
        d4 = btc_4h.copy()
        d4["timestamp"] = pd.to_datetime(d4["timestamp"], utc=True)
        if cutoff_utc is not None:
            d4 = d4[(d4["timestamp"] + pd.Timedelta(hours=4)) <= cutoff_utc]
        d4 = d4.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
        if not d4.empty:
            e20_4h = d4["close"].ewm(span=20, adjust=False, min_periods=20).mean()
            e50_4h = d4["close"].ewm(span=50, adjust=False, min_periods=50).mean()
            _, _, adx_4h = _compute_adx_wilder(d4["high"].astype(float), d4["low"].astype(float), d4["close"].astype(float), 14)
            mtf_align = pd.Series(np.where(e20_4h > e50_4h, 1.0, np.where(e20_4h < e50_4h, -1.0, 0.0)), index=d4.index)
            # Sample strictly at daily end-of-day (last 4H bar of each UTC day, i.e., 20:00 UTC bar closing at 24:00 UTC)
            day_key = d4.index.normalize()
            mtf_daily = mtf_align.groupby(day_key).last()
            adx4_daily = adx_4h.groupby(day_key).last()
            feat["mtf_4h_trend_sign"] = mtf_daily.reindex(feat.index)
            feat["mtf_4h_adx14"] = adx4_daily.reindex(feat.index)
            provenance["mtf_4h_trend_and_adx"] = {
                "available_historically": True,
                "start_utc": mtf_daily.index.min().isoformat(),
                "end_utc": mtf_daily.index.max().isoformat(),
                "coverage_pct": round(float(feat["mtf_4h_trend_sign"].notna().mean() * 100.0), 2),
            }
    if "mtf_4h_trend_sign" not in feat.columns:
        feat["mtf_4h_trend_sign"] = np.nan
        feat["mtf_4h_adx14"] = np.nan
        provenance["mtf_4h_trend_and_adx"] = {"available_historically": False, "reason": "no_4h_frame_provided"}

    # Funding rate (full 2022-2026 causal trailing 7d annualized)
    if btc_funding_8h is not None and not btc_funding_8h.empty:
        f = btc_funding_8h.copy()
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True)
        if cutoff_utc is not None:
            f = f[f["timestamp"] < cutoff_utc]
        f["day"] = f["timestamp"].dt.normalize()
        daily_f = f.groupby("day")["funding_rate"].sum()
        feat["funding_1d_sum"] = daily_f.reindex(feat.index)
        feat["funding_7d_ann"] = feat["funding_1d_sum"].rolling(7, min_periods=3).mean() * 365.0
        provenance["funding_rates_8h"] = {
            "available_historically": True,
            "start_utc": daily_f.index.min().isoformat(),
            "end_utc": daily_f.index.max().isoformat(),
            "coverage_pct": round(float(feat["funding_7d_ann"].notna().mean() * 100.0), 2),
        }
    else:
        feat["funding_1d_sum"] = np.nan
        feat["funding_7d_ann"] = np.nan
        provenance["funding_rates_8h"] = {"available_historically": False, "reason": "no_funding_frame"}

    # Spot-perpetual basis divergence (full 2022-2026 OKX 1H spot vs swap EOD rolling 24h mean bps)
    if btc_spot_1h is not None and btc_swap_1h is not None and not btc_spot_1h.empty and not btc_swap_1h.empty:
        sp = btc_spot_1h.copy()
        sp["timestamp"] = pd.to_datetime(sp["timestamp"], utc=True)
        sw = btc_swap_1h.copy()
        sw["timestamp"] = pd.to_datetime(sw["timestamp"], utc=True)
        if cutoff_utc is not None:
            sp = sp[(sp["timestamp"] + pd.Timedelta(hours=1)) <= cutoff_utc]
            sw = sw[(sw["timestamp"] + pd.Timedelta(hours=1)) <= cutoff_utc]
        sp = sp.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"].astype(float)
        sw = sw.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"].astype(float)
        aligned_b = pd.DataFrame({"sp": sp, "sw": sw}).dropna()
        if not aligned_b.empty:
            basis_bps = (aligned_b["sw"] / aligned_b["sp"] - 1.0) * 10_000.0
            day_basis = basis_bps.groupby(basis_bps.index.normalize()).mean()
            feat["basis_24h_bps"] = day_basis.reindex(feat.index)
            feat["basis_7d_bps"] = feat["basis_24h_bps"].rolling(7, min_periods=3).mean()
            provenance["spot_perp_basis_divergence"] = {
                "available_historically": True,
                "start_utc": day_basis.index.min().isoformat(),
                "end_utc": day_basis.index.max().isoformat(),
                "coverage_pct": round(float(feat["basis_24h_bps"].notna().mean() * 100.0), 2),
            }
    if "basis_24h_bps" not in feat.columns:
        feat["basis_24h_bps"] = np.nan
        feat["basis_7d_bps"] = np.nan
        provenance["spot_perp_basis_divergence"] = {"available_historically": False, "reason": "missing_spot_or_swap_1h"}

    # BTC relative strength vs liquid alt basket (honest proxy — NEVER mislabeled as official market-cap BTC.D!)
    if alt_1d_frames:
        alt_rets = []
        for sym, adf in alt_1d_frames.items():
            if sym == "BTC" or adf.empty:
                continue
            tmp = adf.copy()
            tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True).dt.normalize()
            if cutoff_utc is not None:
                tmp = tmp[(tmp["timestamp"] + pd.Timedelta(days=1)) <= cutoff_utc]
            tmp = tmp.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
            alt_rets.append(tmp["close"].astype(float).pct_change(30))
        if alt_rets:
            alt_mean_30d = pd.concat(alt_rets, axis=1).mean(axis=1).reindex(feat.index)
            btc_30d = close.pct_change(30)
            feat["btc_vs_alts_30d_rel_proxy"] = btc_30d - alt_mean_30d
            provenance["btc_dominance_official"] = {
                "available_historically": False,
                "status": "UNAVAILABLE_NO_VERIFIED_MARKET_CAP_FEED",
                "proxy_provided": "btc_vs_alts_30d_rel_proxy (BTC 30d return minus equal-weight major alts 30d return; NOT market-cap BTC.D)",
            }
    if "btc_vs_alts_30d_rel_proxy" not in feat.columns:
        feat["btc_vs_alts_30d_rel_proxy"] = np.nan
        provenance["btc_dominance_official"] = {"available_historically": False, "status": "UNAVAILABLE_NO_VERIFIED_MARKET_CAP_FEED"}

    # Open Interest changes (honestly available ONLY from 2026-10-14 onward!)
    if oi_1h is not None and not oi_1h.empty:
        o = oi_1h.copy()
        o["timestamp"] = pd.to_datetime(o["timestamp"], utc=True)
        if cutoff_utc is not None:
            o = o[(o["timestamp"] + pd.Timedelta(hours=1)) <= cutoff_utc]
        o = o.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
        col_oi = "oi_usd" if "oi_usd" in o.columns else ("oi_ccy" if "oi_ccy" in o.columns else None)
        if col_oi and not o.empty:
            daily_oi = o[col_oi].astype(float).groupby(o.index.normalize()).last()
            feat["oi_change_24h_pct"] = daily_oi.pct_change(1).reindex(feat.index) * 100.0
            provenance["open_interest_changes"] = {
                "available_historically": False,
                "partial_recent_window_utc": f"{daily_oi.index.min().isoformat()}..{daily_oi.index.max().isoformat()}",
                "note": "Available only from 2026-10-14 (60 days); excluded from 2022-2026 historical classifiers and surfaced live when fresh.",
            }
    if "oi_change_24h_pct" not in feat.columns:
        feat["oi_change_24h_pct"] = np.nan
        provenance["open_interest_changes"] = {"available_historically": False, "status": "UNAVAILABLE_HISTORICAL"}

    # Explicitly record historical unavailability of live-only feeds (never fabricated!)
    provenance["orderbook_imbalance_top20"] = {
        "available_historically": False,
        "live_available_since_utc": "2026-12-13",
        "note": "Real OKX L2 orderbook snapshots began 2026-12-13 in data/phase9/microstructure_stream.db; excluded from 2022-2026 historical classification and surfaced live.",
    }
    provenance["external_market_intelligence"] = {
        "available_historically": False,
        "live_available_since_utc": "2026-12-14",
        "note": "Freshness-verified RSS/macro external intelligence is evaluated live via Phase 10A freshness gate; never backfilled onto 2022-2025.",
    }
    return feat, provenance


def classify_deterministic_regime_causal(
    feat: pd.DataFrame,
    *,
    rv_enter_pct: float = 0.85,
    rv_enter_floor: float = 0.72,
    rv_exit_pct: float = 0.75,
    rv_exit_floor: float = 0.62,
    atr_shock_pct: float = 5.5,
    ret_shock_1d: float = 0.095,
    adx_trend_enter: float = 20.0,
    adx_trend_exit: float = 16.0,
    confirm_bars: int = 2,
) -> pd.DataFrame:
    """Strictly causal deterministic regime classifier (`REGIME_DET_V1`) with hysteresis & confirmation.

    Returns DataFrame with columns: `regime`, `raw_regime`, `confidence`, `reason`.
    """
    n = len(feat)
    regimes: list[str] = []
    raw_regimes: list[str] = []
    confs: list[float] = []
    reasons: list[str] = []

    close_v = feat["close"].to_numpy(dtype=np.float64)
    e20_v = feat["ema20"].to_numpy(dtype=np.float64)
    e50_v = feat["ema50"].to_numpy(dtype=np.float64)
    e200_v = feat["ema200"].to_numpy(dtype=np.float64)
    s50_v = feat["ema50_slope_10d"].to_numpy(dtype=np.float64)
    adx_v = feat["adx_14"].to_numpy(dtype=np.float64)
    pdi_v = feat["plus_di_14"].to_numpy(dtype=np.float64)
    mdi_v = feat["minus_di_14"].to_numpy(dtype=np.float64)
    rv_v = feat["rv_20d_ann"].to_numpy(dtype=np.float64)
    rvp_v = feat["rv_20d_pct_rank"].to_numpy(dtype=np.float64)
    atr_v = feat["atr_14_pct"].to_numpy(dtype=np.float64)
    shk_v = feat["abs_ret_1d_3d_max"].to_numpy(dtype=np.float64)
    mtf_v = feat["mtf_4h_trend_sign"].to_numpy(dtype=np.float64)

    cur_state = "UNKNOWN"
    pending_state: str | None = None
    pending_count = 0

    for i in range(n):
        c = close_v[i]
        e20, e50, e200 = e20_v[i], e50_v[i], e200_v[i]
        s50, adx, pdi, mdi = s50_v[i], adx_v[i], pdi_v[i], mdi_v[i]
        rv, rvp, atr, shk = rv_v[i], rvp_v[i], atr_v[i], shk_v[i]
        mtf = mtf_v[i]

        # Fail-closed UNKNOWN when core causal features are unavailable (warmup or missing data)
        if not (np.isfinite(c) and np.isfinite(e50) and np.isfinite(e200) and np.isfinite(adx) and np.isfinite(rv) and np.isfinite(rvp)):
            raw = "UNKNOWN"
            cur_state = "UNKNOWN"
            pending_state = None
            pending_count = 0
            regimes.append("UNKNOWN")
            raw_regimes.append(raw)
            confs.append(0.0)
            reasons.append("insufficient_warmup_or_missing_core_features")
            continue

        # 1. Volatility shock / HIGH_VOLATILITY gate (immediate entry for risk safety; hysteresis exit)
        is_hv_enter = ((rvp >= rv_enter_pct) and (rv >= rv_enter_floor)) or (np.isfinite(atr) and atr >= atr_shock_pct) or (np.isfinite(shk) and shk >= ret_shock_1d)
        is_hv_stay = (cur_state == "HIGH_VOLATILITY") and (((rvp >= rv_exit_pct) and (rv >= rv_exit_floor)) or (np.isfinite(atr) and atr >= (atr_shock_pct - 0.8)))

        if is_hv_enter or is_hv_stay:
            raw = "HIGH_VOLATILITY"
            conf = float(np.clip(0.55 + 0.45 * max(rvp - 0.70, 0.0) / 0.30, 0.55, 0.98))
            rsn = f"rv20={rv:.2f}(pct={rvp:.2f}),atr={atr:.2f}%,shock3d={shk*100:.1f}%"
        else:
            # 2. Directional trend check with hysteresis on ADX
            adx_req_bull = adx_trend_exit if cur_state == "BULL_TREND" else adx_trend_enter
            adx_req_bear = adx_trend_exit if cur_state == "BEAR_TREND" else adx_trend_enter
            bull_cond = (c > e200) and (e20 > e50) and (s50 > 0.0) and (adx >= adx_req_bull) and (pdi > mdi)
            bear_cond = (c < e200) and (e20 < e50) and (s50 < 0.0) and (adx >= adx_req_bear) and (mdi > pdi)
            if bull_cond:
                raw = "BULL_TREND"
                mtf_bonus = 0.08 if (np.isfinite(mtf) and mtf > 0) else 0.0
                conf = float(np.clip(0.55 + 0.35 * min((adx - 15.0) / 25.0, 1.0) + mtf_bonus, 0.55, 0.96))
                rsn = f"c>ema200,ema20>ema50,slope50={s50*100:+.2f}%,adx={adx:.1f}"
            elif bear_cond:
                raw = "BEAR_TREND"
                mtf_bonus = 0.08 if (np.isfinite(mtf) and mtf < 0) else 0.0
                conf = float(np.clip(0.55 + 0.35 * min((adx - 15.0) / 25.0, 1.0) + mtf_bonus, 0.55, 0.96))
                rsn = f"c<ema200,ema20<ema50,slope50={s50*100:+.2f}%,adx={adx:.1f}"
            else:
                raw = "SIDEWAYS"
                conf = float(np.clip(0.50 + 0.35 * max(0.0, (25.0 - adx) / 25.0), 0.50, 0.90))
                rsn = f"non_trending_or_mixed_emas,adx={adx:.1f},rv20={rv:.2f}"

        # Immediate risk-off into HIGH_VOLATILITY (or exit from UNKNOWN); 2-bar confirmation for normal transitions
        if cur_state == "UNKNOWN" or raw == "HIGH_VOLATILITY" or raw == cur_state:
            cur_state = raw
            pending_state = None
            pending_count = 0
        else:
            if pending_state == raw:
                pending_count += 1
            else:
                pending_state = raw
                pending_count = 1
            if pending_count >= max(1, int(confirm_bars)):
                cur_state = raw
                pending_state = None
                pending_count = 0

        regimes.append(cur_state)
        raw_regimes.append(raw)
        confs.append(round(conf, 4))
        reasons.append(rsn)

    return pd.DataFrame(
        {
            "regime": regimes,
            "raw_regime": raw_regimes,
            "confidence": confs,
            "reason": reasons,
        },
        index=feat.index,
    )


def _fit_diagonal_gaussian_markov_from_train(
    x_train: np.ndarray,
    det_labels_train: np.ndarray,
    *,
    stay_prob: float = 0.90,
) -> dict[str, Any]:
    """Fit causal 4-state diagonal-covariance Gaussian emission + empirical Markov transition model strictly on train data."""
    states = ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY")
    d = x_train.shape[1]
    mu_g = np.zeros(d, dtype=np.float64)
    sd_g = np.ones(d, dtype=np.float64)
    valid_cols = np.zeros(d, dtype=bool)
    for j in range(d):
        col = x_train[:, j]
        fin = col[np.isfinite(col)]
        if len(fin) >= 15:
            mu_g[j] = float(np.mean(fin))
            s_v = float(np.std(fin))
            if np.isfinite(s_v) and s_v >= 1e-6:
                sd_g[j] = s_v
                valid_cols[j] = True
    if not np.any(valid_cols):
        valid_cols[: min(4, d)] = True
    z = (x_train - mu_g) / sd_g
    z = np.clip(np.where(np.isfinite(z), z, 0.0), -4.0, 4.0)

    k = len(states)
    means = np.zeros((k, d), dtype=np.float64)
    vars_ = np.ones((k, d), dtype=np.float64)

    # Initialize & estimate per-state emissions from strictly past training observations (regularized shrinkage)
    for idx, st in enumerate(states):
        mask = det_labels_train == st
        if int(mask.sum()) >= 12:
            means[idx] = np.mean(z[mask], axis=0)
            vars_[idx] = np.maximum(np.var(z[mask], axis=0), 0.25)
        else:
            # Conservative archetype prior when a regime was rare in early warmup window
            if st == "BULL_TREND":
                means[idx] = np.array([0.8, 0.8, 0.5, -0.1, 0.3, 0.3])[:d]
            elif st == "BEAR_TREND":
                means[idx] = np.array([-0.8, -0.8, 0.5, 0.2, -0.3, -0.3])[:d]
            elif st == "HIGH_VOLATILITY":
                means[idx] = np.array([0.0, 0.0, 0.5, 1.8, 0.0, 0.0])[:d]
            else:
                means[idx] = np.array([0.0, 0.0, -0.7, -0.4, 0.0, 0.0])[:d]
            vars_[idx] = np.full(d, 0.85)

    # Empirical transition matrix with strong Dirichlet smoothing (prevents zero-probability collapse)
    trans = np.full((k, k), (1.0 - stay_prob) / float(k - 1), dtype=np.float64)
    np.fill_diagonal(trans, stay_prob)
    counts = np.zeros((k, k), dtype=np.float64)
    st_to_i = {s: idx for idx, s in enumerate(states)}
    for t in range(1, len(det_labels_train)):
        a = st_to_i.get(str(det_labels_train[t - 1]))
        b = st_to_i.get(str(det_labels_train[t]))
        if a is not None and b is not None:
            counts[a, b] += 1.0
    for r in range(k):
        if counts[r].sum() >= 15.0:
            emp = (counts[r] + 1.0) / (counts[r].sum() + float(k))
            trans[r] = 0.5 * trans[r] + 0.5 * emp
            trans[r] /= trans[r].sum()

    return {
        "states": states,
        "mu_g": mu_g,
        "sd_g": sd_g,
        "valid_cols": valid_cols,
        "means": means,
        "vars": vars_,
        "trans": trans,
    }


def _forward_hamilton_step(model: dict[str, Any], prev_post: np.ndarray, x_row: np.ndarray) -> np.ndarray:
    """Strictly causal single-step forward Hamilton filter P(S_t | x_{1:t}) — ZERO backward smoothing."""
    vcols = model["valid_cols"] & np.isfinite(x_row)
    if not np.any(vcols):
        return prev_post @ model["trans"]
    z = (x_row[vcols] - model["mu_g"][vcols]) / model["sd_g"][vcols]
    z = np.clip(z, -4.0, 4.0)
    means = model["means"][:, vcols]
    vars_ = model["vars"][:, vcols]
    # Log-likelihood of diagonal Gaussian strictly over calibrated finite columns
    log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * vars_) + ((z[None, :] - means) ** 2) / vars_, axis=1)
    log_lik -= np.max(log_lik)
    lik = np.exp(log_lik)
    prior = prev_post @ model["trans"]
    unnorm = prior * lik
    s = float(np.sum(unnorm))
    if s <= 1e-18 or not np.isfinite(s):
        return np.full(len(prev_post), 1.0 / len(prev_post), dtype=np.float64)
    return unnorm / s


def classify_statistical_regime_causal(
    feat: pd.DataFrame,
    det_df: pd.DataFrame,
    *,
    min_train_bars: int = 240,
    refit_every_bars: int = 180,
    min_posterior_conf: float = 0.45,
) -> pd.DataFrame:
    """Expanding-window strictly causal Gaussian Markov filter (`REGIME_STAT_GAUSSIAN_HMM_V1`).

    Refits strictly on past observations `[:t]` every `refit_every_bars` (zero look-ahead!) and runs
    forward-only Hamilton filtering for `[t, t + refit_every_bars)`. Emits `UNKNOWN` when warmup is
    insufficient or max posterior < `min_posterior_conf`.
    """
    cols = ["ret_20d", "ema50_slope_10d", "adx_14", "rv_20d_ann", "funding_7d_ann", "basis_24h_bps"]
    x_mat = feat[cols].to_numpy(dtype=np.float64)
    close_ok = np.isfinite(feat["close"].to_numpy(dtype=np.float64))
    core_ok = close_ok & np.all(np.isfinite(x_mat[:, :4]), axis=1)
    det_labels = det_df["regime"].to_numpy()
    n = len(feat)

    states = ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY")
    out_regimes: list[str] = []
    out_confs: list[float] = []
    out_probs: list[dict[str, float]] = []

    model: dict[str, Any] | None = None
    last_fit_i = -10**9
    post = np.full(4, 0.25, dtype=np.float64)

    for i in range(n):
        if not core_ok[i] or i < min_train_bars:
            out_regimes.append("UNKNOWN")
            out_confs.append(0.0)
            out_probs.append({s: 0.25 for s in states})
            continue

        # Strictly causal refit using ONLY bars [0 .. i-1] (strictly before current bar i!)
        if model is None or (i - last_fit_i) >= refit_every_bars:
            tr_mask = core_ok[:i] & (det_labels[:i] != "UNKNOWN")
            if int(tr_mask.sum()) >= 90:
                model = _fit_diagonal_gaussian_markov_from_train(x_mat[:i][tr_mask], det_labels[:i][tr_mask])
                last_fit_i = i

        if model is None:
            out_regimes.append("UNKNOWN")
            out_confs.append(0.0)
            out_probs.append({s: 0.25 for s in states})
            continue

        post = _forward_hamilton_step(model, post, x_mat[i])
        best_idx = int(np.argmax(post))
        best_p = float(post[best_idx])
        if best_p < min_posterior_conf:
            out_regimes.append("UNKNOWN")
        else:
            out_regimes.append(states[best_idx])
        out_confs.append(round(best_p, 4))
        out_probs.append({states[j]: round(float(post[j]), 4) for j in range(4)})

    return pd.DataFrame(
        {
            "regime": out_regimes,
            "confidence": out_confs,
            "posterior_probs": out_probs,
        },
        index=feat.index,
    )


def verify_regime_classifiers_zero_lookahead(
    btc_1d: pd.DataFrame,
    btc_4h: pd.DataFrame | None = None,
    btc_funding_8h: pd.DataFrame | None = None,
    btc_spot_1h: pd.DataFrame | None = None,
    btc_swap_1h: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Automated future-mutation truncation invariance audit for BOTH deterministic & statistical classifiers."""
    f_orig, _ = build_causal_daily_regime_features(
        btc_1d, btc_4h=btc_4h, btc_funding_8h=btc_funding_8h, btc_spot_1h=btc_spot_1h, btc_swap_1h=btc_swap_1h
    )
    det_orig = classify_deterministic_regime_causal(f_orig)
    stat_orig = classify_statistical_regime_causal(f_orig, det_orig)

    split_idx = int(len(btc_1d) * 0.72)
    split_ts = pd.to_datetime(btc_1d["timestamp"], utc=True).sort_values().iloc[split_idx].normalize()

    def _mutate(df: pd.DataFrame | None) -> pd.DataFrame | None:
        if df is None or df.empty:
            return df
        m = df.copy()
        ts = pd.to_datetime(m["timestamp"], utc=True)
        mask = ts >= (split_ts + pd.Timedelta(days=1))
        for col in ("open", "high", "low", "close"):
            if col in m.columns:
                m.loc[mask, col] = m.loc[mask, col].astype(float) * 2.5
        if "funding_rate" in m.columns:
            m.loc[mask, "funding_rate"] = m.loc[mask, "funding_rate"].astype(float) * -5.0
        return m

    f_mut, _ = build_causal_daily_regime_features(
        _mutate(btc_1d),
        btc_4h=_mutate(btc_4h),
        btc_funding_8h=_mutate(btc_funding_8h),
        btc_spot_1h=_mutate(btc_spot_1h),
        btc_swap_1h=_mutate(btc_swap_1h),
    )
    det_mut = classify_deterministic_regime_causal(f_mut)
    stat_mut = classify_statistical_regime_causal(f_mut, det_mut)

    check_idx = f_orig.index[f_orig.index <= split_ts]
    det_mm = int((det_orig.loc[check_idx, "regime"] != det_mut.loc[check_idx, "regime"]).sum())
    stat_mm = int((stat_orig.loc[check_idx, "regime"] != stat_mut.loc[check_idx, "regime"]).sum())
    return {
        "passed": (det_mm == 0) and (stat_mm == 0),
        "split_date_utc": split_ts.isoformat(),
        "bars_checked": int(len(check_idx)),
        "deterministic_mismatches": det_mm,
        "statistical_mismatches": stat_mm,
        "method": "2.5x future OHLCV + -5x future funding mutation strictly after split_date_utc; zero mismatches required on <= split_date_utc",
    }


def compute_regime_validation_diagnostics(
    feat: pd.DataFrame,
    regime_series: pd.Series,
    *,
    eval_start: str = "2022-01-01T00:00:00Z",
) -> dict[str, Any]:
    """Compute occupancy, duration, transition matrix, whipsaw rate, and descriptive next-day return separation."""
    sub_mask = feat.index >= pd.Timestamp(eval_start)
    f = feat.loc[sub_mask]
    reg = regime_series.reindex(f.index).fillna("UNKNOWN")
    next_ret = f["close"].pct_change().shift(-1)

    n_bars = len(reg)
    transitions = 0
    runs: list[tuple[str, int]] = []
    cur_r = None
    cur_len = 0
    trans_counts: dict[str, dict[str, int]] = {s: {t: 0 for t in REGIME_STATES} for s in REGIME_STATES}

    vals = reg.to_list()
    for i, r in enumerate(vals):
        if i > 0:
            prev = vals[i - 1]
            trans_counts.setdefault(prev, {t: 0 for t in REGIME_STATES})[r] = trans_counts.get(prev, {}).get(r, 0) + 1
            if r != prev:
                transitions += 1
        if r == cur_r:
            cur_len += 1
        else:
            if cur_r is not None:
                runs.append((cur_r, cur_len))
            cur_r = r
            cur_len = 1
    if cur_r is not None:
        runs.append((cur_r, cur_len))

    avg_dur = float(np.mean([ln for _, ln in runs])) if runs else 0.0
    whipsaw_pct = float(100.0 * sum(1 for _, ln in runs if ln <= 2) / max(len(runs), 1))

    per_state: dict[str, Any] = {}
    for st in REGIME_STATES:
        m = reg == st
        cnt = int(m.sum())
        nr = next_ret[m].dropna()
        rv_m = f.loc[m, "rv_20d_ann"].dropna()
        adx_m = f.loc[m, "adx_14"].dropna()
        per_state[st] = {
            "days": cnt,
            "occupancy_pct": round(100.0 * cnt / max(n_bars, 1), 2),
            "avg_run_length_days": round(float(np.mean([ln for s0, ln in runs if s0 == st])), 2) if any(s0 == st for s0, _ in runs) else 0.0,
            "mean_next_day_return_bps": round(float(nr.mean() * 10_000.0), 2) if len(nr) else None,
            "annualized_next_day_vol_pct": round(float(nr.std(ddof=1) * np.sqrt(365.0) * 100.0), 2) if len(nr) > 2 else None,
            "median_rv20_ann_pct": round(float(rv_m.median() * 100.0), 2) if len(rv_m) else None,
            "median_adx14": round(float(adx_m.median()), 2) if len(adx_m) else None,
        }

    return {
        "eval_start_utc": eval_start,
        "eval_end_utc": f.index.max().isoformat() if not f.empty else None,
        "total_days": int(n_bars),
        "total_transitions": int(transitions),
        "transitions_per_year": round(float(transitions / max(n_bars / 365.25, 0.1)), 2),
        "avg_regime_duration_days": round(avg_dur, 2),
        "whipsaw_runs_le_2d_pct": round(whipsaw_pct, 2),
        "per_state_summary": per_state,
        "transition_counts": trans_counts,
    }


def load_live_ohlcv_merged(
    cfg: AppConfig,
    symbol: str,
    market_type: str,
    timeframe: str,
) -> pd.DataFrame:
    """Merge historical OKX parquets + live `data/phase9/microstructure_stream.db` (`ohlcv_live`, WAL-safe)."""
    frames: list[pd.DataFrame] = []
    p11_p = PROJECT_ROOT / "data" / "phase11" / "okx" / f"{symbol}_{market_type}_{timeframe}.parquet"
    core_p = cfg.data_dir / "core" / "ohlcv" / f"{symbol}_{market_type}_{timeframe}.parquet"
    for p in (p11_p, core_p):
        if p.is_file():
            try:
                d = pd.read_parquet(p)
                if "timestamp" in d.columns and not d.empty:
                    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
                    frames.append(d[["timestamp", "open", "high", "low", "close", "volume"]])
            except Exception:
                pass

    ms_db = PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db"
    con = _open_sqlite_readonly_wal_safe(ms_db)
    if con is not None:
        try:
            rows = con.execute(
                """
                SELECT timestamp_utc, open, high, low, close, volume
                FROM ohlcv_live
                WHERE symbol = ? AND market_type = ? AND timeframe = ?
                ORDER BY ts_ms ASC
                """,
                (symbol, market_type, timeframe),
            ).fetchall()
            if rows:
                dl = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
                dl["timestamp"] = pd.to_datetime(dl["timestamp"], utc=True)
                frames.append(dl)
        except Exception:
            pass
        finally:
            con.close()

    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    out = pd.concat(frames, ignore_index=True)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["timestamp", "open", "high", "low", "close"]).drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)


def evaluate_live_market_regime(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute strictly causal LIVE market regime snapshot combining live `ohlcv_live` + historical OHLCV + funding + basis + OI + L2 OB + fresh intel.

    Returns fail-closed `UNKNOWN` if core price feeds are missing or stale (>48h behind `now_utc`).
    """
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_ts = pd.Timestamp(now_dt)

    p11_dir = PROJECT_ROOT / "data" / "phase11"
    core_deriv = cfg.data_dir / "core" / "derivatives"

    def _load_merged_parquet(rel_p11: str, rel_core: str | None = None) -> pd.DataFrame:
        frames = []
        p1 = p11_dir / rel_p11
        if p1.is_file():
            frames.append(pd.read_parquet(p1))
        if rel_core:
            p2 = cfg.data_dir / "core" / rel_core
            if p2.is_file():
                frames.append(pd.read_parquet(p2))
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        return out.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)

    btc_1d = load_live_ohlcv_merged(cfg, "BTC", "spot", "1d")
    btc_4h = load_live_ohlcv_merged(cfg, "BTC", "swap", "4h")
    btc_sp_1h = load_live_ohlcv_merged(cfg, "BTC", "spot", "1h")
    btc_sw_1h = load_live_ohlcv_merged(cfg, "BTC", "swap", "1h")
    btc_fund = _load_merged_parquet("binance/BTC_funding_8h.parquet", "derivatives/BTC_funding_8h_combined.parquet")
    btc_oi = pd.read_parquet(core_deriv / "BTC_oi_1h.parquet") if (core_deriv / "BTC_oi_1h.parquet").is_file() else None

    # Merge live OI snapshots (strictly 1h timeframe) & live funding snapshots from microstructure_stream.db
    ms_db = PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db"
    con_oi = _open_sqlite_readonly_wal_safe(ms_db)
    if con_oi is not None:
        try:
            oi_rows = con_oi.execute(
                "SELECT timestamp_utc, oi_usd FROM open_interest_snapshots WHERE symbol = 'BTC' AND timeframe = '1h' ORDER BY ts_ms ASC"
            ).fetchall()
            if oi_rows:
                dl_oi = pd.DataFrame(oi_rows, columns=["timestamp", "oi_usd"])
                dl_oi["timestamp"] = pd.to_datetime(dl_oi["timestamp"], utc=True)
                if btc_oi is not None and not btc_oi.empty:
                    btc_oi = btc_oi.copy()
                    btc_oi["timestamp"] = pd.to_datetime(btc_oi["timestamp"], utc=True)
                    btc_oi = pd.concat([btc_oi[["timestamp", "oi_usd"]], dl_oi], ignore_index=True).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                else:
                    btc_oi = dl_oi
            fund_rows = con_oi.execute(
                """
                SELECT snapshot_ts_utc, funding_rate_current
                FROM funding_and_basis_snapshots
                WHERE symbol = 'BTC' AND funding_rate_current IS NOT NULL
                ORDER BY id ASC
                """
            ).fetchall()
            if fund_rows:
                dl_f = pd.DataFrame(fund_rows, columns=["timestamp", "funding_rate"])
                dl_f["timestamp"] = pd.to_datetime(dl_f["timestamp"], utc=True).dt.floor("8h")
                dl_f["funding_rate"] = pd.to_numeric(dl_f["funding_rate"], errors="coerce")
                dl_f = dl_f.dropna(subset=["funding_rate"]).drop_duplicates("timestamp", keep="last")
                if not dl_f.empty:
                    if btc_fund is not None and not btc_fund.empty:
                        bf = btc_fund.copy()
                        bf["timestamp"] = pd.to_datetime(bf["timestamp"], utc=True)
                        btc_fund = (
                            pd.concat([bf[["timestamp", "funding_rate"]], dl_f], ignore_index=True)
                            .drop_duplicates("timestamp", keep="last")
                            .sort_values("timestamp")
                            .reset_index(drop=True)
                        )
                    else:
                        btc_fund = dl_f.sort_values("timestamp").reset_index(drop=True)
        except Exception:
            pass
        finally:
            con_oi.close()

    alt_frames = {
        s: (load_live_ohlcv_merged(cfg, s, "spot", "1d") if s in ("ETH", "SOL") else _load_merged_parquet(f"binance/{s}_spot_1d.parquet"))
        for s in ("ETH", "BNB", "SOL", "ADA", "XRP", "DOGE")
        if (p11_dir / f"binance/{s}_spot_1d.parquet").is_file()
    }

    feat, prov = build_causal_daily_regime_features(
        btc_1d,
        btc_4h=btc_4h,
        btc_funding_8h=btc_fund,
        btc_spot_1h=btc_sp_1h,
        btc_swap_1h=btc_sw_1h,
        alt_1d_frames=alt_frames,
        oi_1h=btc_oi,
        cutoff_utc=now_ts,
    )
    det_df = classify_deterministic_regime_causal(feat)
    stat_df = classify_statistical_regime_causal(feat, det_df)

    # Read latest live L2 orderbook imbalance + cross-exchange basis/funding verification (WAL-safe)
    ob_live: dict[str, Any] = {"available": False, "status": "UNAVAILABLE"}
    quote_verif_by_sym: dict[str, dict[str, Any]] = {}
    con = _open_sqlite_readonly_wal_safe(ms_db)
    if con is not None:
        try:
            ob_by_inst: dict[str, Any] = {}
            for inst in ("BTC-USDT-SWAP", "ETH-USDT-SWAP", "SOL-USDT-SWAP"):
                row = con.execute(
                    """
                    SELECT snapshot_ts_utc, mid_price, spread_bps, top20_imbalance
                    FROM orderbook_snapshots
                    WHERE inst_id = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (inst,),
                ).fetchone()
                if row:
                    snap_dt = to_utc(str(row[0]))
                    age_s = (now_dt - snap_dt).total_seconds()
                    ob_by_inst[inst] = {
                        "snapshot_ts_utc": str(row[0]),
                        "age_seconds": round(max(0.0, age_s), 1),
                        "fresh": 0.0 <= age_s <= 600.0,
                        "mid_price": round(float(row[1]), 4) if row[1] is not None else None,
                        "spread_bps": round(float(row[2]), 4) if row[2] is not None else None,
                        "imbalance_top20": round(float(row[3]), 4) if row[3] is not None else None,
                    }
                sym_k = inst.split("-")[0]
                fb_row = con.execute(
                    """
                    SELECT snapshot_ts_utc, okx_swap_mid, binance_perp_mid, bybit_perp_mid,
                           max_exchange_discrepancy_bps, discrepancy_status, funding_rate_current
                    FROM funding_and_basis_snapshots
                    WHERE symbol = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (sym_k,),
                ).fetchone()
                if fb_row:
                    fb_dt = to_utc(str(fb_row[0]))
                    fb_age = (now_dt - fb_dt).total_seconds()
                    quote_verif_by_sym[sym_k] = {
                        "snapshot_ts_utc": str(fb_row[0]),
                        "age_seconds": round(max(0.0, fb_age), 1),
                        "fresh": 0.0 <= fb_age <= 600.0,
                        "okx_swap_mid": float(fb_row[1]) if fb_row[1] is not None else None,
                        "binance_perp_mid": float(fb_row[2]) if fb_row[2] is not None else None,
                        "bybit_perp_mid": float(fb_row[3]) if fb_row[3] is not None else None,
                        "max_exchange_discrepancy_bps": float(fb_row[4]) if fb_row[4] is not None else None,
                        "discrepancy_status": str(fb_row[5]) if fb_row[5] is not None else "UNKNOWN",
                        "funding_rate_current": float(fb_row[6]) if fb_row[6] is not None else None,
                    }
            if ob_by_inst:
                ob_live = {"available": True, "by_instrument": ob_by_inst}
        except Exception as exc:
            ob_live = {"available": False, "status": f"ERROR:{type(exc).__name__}"}
        finally:
            con.close()

    # Read latest fresh external market intelligence (Phase 10A freshness gate!)
    intel_live: dict[str, Any] = {"available": False, "intel_status": "UNKNOWN", "effective_label_zh": "未知"}
    paper_latest = cfg.artifacts_dir / "paper" / "latest_paper_cycle_report.json"
    fresh_path = PROJECT_ROOT / "data" / "intelligence" / "freshness_status.json"
    if paper_latest.is_file():
        try:
            pr = json.loads(paper_latest.read_text(encoding="utf-8"))
            inf = pr.get("intelligence_freshness") or {}
            if inf:
                # Re-verify age against now_dt so stale reports are NEVER reused!
                col_at = inf.get("collected_at_utc")
                age_s = max(0.0, (now_dt - to_utc(str(col_at))).total_seconds()) if col_at else 999999.0
                max_age = float(inf.get("max_report_age_seconds", 7200.0))
                is_fresh = bool(inf.get("intel_status") == "FRESH" and age_s <= max_age)
                intel_live = {
                    "available": True,
                    "intel_status": "FRESH" if is_fresh else "STALE",
                    "effective_label_zh": str(inf.get("effective_label_zh", "未知")) if is_fresh else "未知(情报过期)",
                    "collected_at_utc": col_at,
                    "age_seconds": round(age_s, 1),
                    "fresh_events_evaluated": int(inf.get("fresh_events_evaluated", 0)),
                    "stale_events_excluded": int(inf.get("stale_events_excluded", 0)),
                }
        except Exception:
            pass
    elif fresh_path.is_file():
        try:
            fr = json.loads(fresh_path.read_text(encoding="utf-8"))
            intel_live = {
                "available": True,
                "intel_status": str(fr.get("overall_status", "UNKNOWN")),
                "collected_at_utc": fr.get("evaluated_at_utc"),
                "fresh_events_evaluated": int(fr.get("valid_fresh_events_count", 0)),
            }
        except Exception:
            pass

    if feat.empty:
        return {
            "evaluated_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evaluated_at_beijing": format_beijing(now_dt),
            "safety_contract": safety,
            "primary_regime": "UNKNOWN",
            "reason": "empty_ohlcv_history",
            "feature_provenance": prov,
            "live_orderbook": ob_live,
            "live_external_intelligence": intel_live,
        }

    last_bar_open = feat.index[-1]
    last_bar_close = last_bar_open + pd.Timedelta(days=1)
    bar_age_hours = max(0.0, (now_ts - last_bar_close).total_seconds() / 3600.0)
    stale_ohlcv = bar_age_hours > 48.0

    det_last = det_df.iloc[-1]
    stat_last = stat_df.iloc[-1]
    f_last = feat.iloc[-1]

    primary_regime = "UNKNOWN" if stale_ohlcv else str(det_last["regime"])
    stat_regime = "UNKNOWN" if stale_ohlcv else str(stat_last["regime"])

    # Per-instrument local trend context (BTC, ETH, SOL on latest confirmed live+hist 4H + 1D)
    per_instrument: dict[str, Any] = {}
    for sym in ("BTC", "ETH", "SOL"):
        d4 = load_live_ohlcv_merged(cfg, sym, "swap", "4h")
        d1 = load_live_ohlcv_merged(cfg, sym, "spot", "1d")
        if d4.empty or d1.empty:
            per_instrument[f"{sym}-USDT"] = {"local_regime": "UNKNOWN", "reason": "missing_ohlcv"}
            continue
        f_sym, _ = build_causal_daily_regime_features(d1, btc_4h=d4, cutoff_utc=now_ts)
        det_sym = classify_deterministic_regime_causal(f_sym)
        fl = f_sym.iloc[-1]
        dl = det_sym.iloc[-1]
        per_instrument[f"{sym}-USDT"] = {
            "bar_close_utc": (f_sym.index[-1] + pd.Timedelta(days=1)).isoformat(),
            "observed_daily_close": round(float(fl["close"]), 4),
            "local_regime": "UNKNOWN" if stale_ohlcv else str(dl["regime"]),
            "confidence": float(dl["confidence"]),
            "adx_14": round(float(fl["adx_14"]), 2) if np.isfinite(fl["adx_14"]) else None,
            "rv_20d_ann_pct": round(float(fl["rv_20d_ann"] * 100.0), 2) if np.isfinite(fl["rv_20d_ann"]) else None,
            "dist_ema200_pct": round(float(fl["dist_ema200_pct"]), 2) if np.isfinite(fl["dist_ema200_pct"]) else None,
            "mtf_4h_trend_sign": float(fl["mtf_4h_trend_sign"]) if np.isfinite(fl["mtf_4h_trend_sign"]) else None,
            "orderbook": (ob_live.get("by_instrument") or {}).get(f"{sym}-USDT-SWAP"),
            "quote_verification": quote_verif_by_sym.get(sym),
        }

    def _safe_f(val: Any, mult: float = 1.0, digits: int = 3) -> float | None:
        try:
            fv = float(val)
            return round(fv * mult, digits) if np.isfinite(fv) else None
        except Exception:
            return None

    return {
        "phase": "PHASE_12_LIVE_MARKET_REGIME",
        "evaluated_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evaluated_at_beijing": format_beijing(now_dt),
        "safety_contract": safety,
        "confirmed_daily_bar_close_utc": last_bar_close.isoformat(),
        "ohlcv_bar_age_hours": round(bar_age_hours, 2),
        "ohlcv_stale_guard_triggered": stale_ohlcv,
        "primary_classifier_id": "REGIME_DET_V1",
        "primary_regime": primary_regime,
        "primary_confidence": 0.0 if stale_ohlcv else float(det_last["confidence"]),
        "primary_reason": "stale_ohlcv_gt_48h" if stale_ohlcv else str(det_last["reason"]),
        "statistical_classifier_id": "REGIME_STAT_GAUSSIAN_HMM_V1",
        "statistical_regime": stat_regime,
        "statistical_confidence": 0.0 if stale_ohlcv else float(stat_last["confidence"]),
        "statistical_posteriors": stat_last["posterior_probs"],
        "classifiers_agree": primary_regime == stat_regime,
        "btc_causal_features": {
            "close": _safe_f(f_last["close"], 1.0, 2),
            "ret_7d_pct": _safe_f(f_last["ret_7d"], 100.0, 2),
            "ret_20d_pct": _safe_f(f_last["ret_20d"], 100.0, 2),
            "ret_60d_pct": _safe_f(f_last["ret_60d"], 100.0, 2),
            "ema20": _safe_f(f_last["ema20"], 1.0, 2),
            "ema50": _safe_f(f_last["ema50"], 1.0, 2),
            "ema200": _safe_f(f_last["ema200"], 1.0, 2),
            "ema50_slope_10d_pct": _safe_f(f_last["ema50_slope_10d"], 100.0, 2),
            "adx_14": _safe_f(f_last["adx_14"], 1.0, 2),
            "plus_di_14": _safe_f(f_last["plus_di_14"], 1.0, 2),
            "minus_di_14": _safe_f(f_last["minus_di_14"], 1.0, 2),
            "rv_20d_ann_pct": _safe_f(f_last["rv_20d_ann"], 100.0, 2),
            "rv_20d_pct_rank": _safe_f(f_last["rv_20d_pct_rank"], 1.0, 3),
            "atr_14_pct": _safe_f(f_last["atr_14_pct"], 1.0, 2),
            "vol_ratio_20d": _safe_f(f_last["vol_ratio_20d"], 1.0, 2),
            "mtf_4h_trend_sign": _safe_f(f_last["mtf_4h_trend_sign"], 1.0, 1),
            "funding_7d_ann_pct": _safe_f(f_last["funding_7d_ann"], 100.0, 2),
            "basis_24h_bps": _safe_f(f_last["basis_24h_bps"], 1.0, 2),
            "oi_change_24h_pct": _safe_f(f_last["oi_change_24h_pct"], 1.0, 2),
            "btc_vs_alts_30d_rel_proxy_pct": _safe_f(f_last["btc_vs_alts_30d_rel_proxy"], 100.0, 2),
        },
        "per_instrument_regime": per_instrument,
        "live_orderbook": ob_live,
        "live_external_intelligence": intel_live,
        "feature_provenance": prov,
    }
