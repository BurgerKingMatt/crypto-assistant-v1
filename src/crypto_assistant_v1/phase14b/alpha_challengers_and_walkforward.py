"""Phase 14B Requirements #6, #7, #10, #11, #12, #13, #14:
1. Multi-Timeframe (`15m`, `30m`, `1h`, `2h`, `4h`) Causal Perpetual Alpha Suite on 5-Year Real Data (BTC/ETH/SOL,
   `2022-01-01..2026-12-14`, `173,569` 15m bars/asset + 3.65y genuine 4h Bybit OI + 5y funding + 1y real OKX mark).
2. Full 14-Asset Perpetual Futures Universe Suite (`ADA, ATOM, AVAX, BNB, BTC, DOGE, DOT, ETH, LINK, LTC, NEAR, SOL, UNI, XRP`,
   `2021-01-01..2026-12-14`, `2,174` daily bars + `6,520` 8h funding records/asset) evaluated at 1x AND 10x Isolated Margin.
3. Strict Causal Nested Chronological Walk-Forward Validation with 72h Purging + 24h Embargo across 4 Expanding Outer Folds
   (`2023-H2`, `2024`, `2025`, `2026`), inner train-only selection, 1.0x/1.5x/2.0x Cost Stress, Newey-West HAC p-values,
   Benjamini-Hochberg FDR q-values, Holm-Bonferroni p-values, and Bailey–López de Prado Deflated Sharpe Ratio (DSR).
4. Direct Baseline Comparison against `P14_KELTNER_VOLTARGET_4H`, `P13B_H_VOL_BREAKOUT_BOTH_4H`, `POLICY_5`, `V1_12H_SHORT`,
   and Exposure-Matched Market Benchmarks (`BTC_1X_LONG`, `EW3_1X_LONG`, `EW3_1X_SHORT`, `EW14_1X_LONG`, `EW14_2X_LONG_10X_ISO`).
5. Regime-Conditional Daily Net Profitability Matrix (`BULL_TREND`, `BEAR_TREND`, `SIDEWAYS`, `HIGH_VOLATILITY` ×
   `$1k / $3k / $5k / $10k / $30k / $50k / $100k` vs `$200/day` aspirational target) + Strict Non-Relaxed Qualification Gates.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import (
    build_causal_daily_regime_features,
    classify_deterministic_regime_causal,
)
from crypto_assistant_v1.phase13b.challengers import _compute_atr, _funding_lookup
from crypto_assistant_v1.phase14.entry_and_exit_models import (
    CORE_PERP_SYMBOLS,
    ExitPolicyParams,
    generate_causal_entry_signals,
    load_perpetual_panel_with_mark_and_funding,
    prepare_aligned_perp_arrays,
)
from crypto_assistant_v1.phase14.leveraged_margin_engine import (
    LeveragedCostProfile,
    compute_exact_isolated_liq_price,
    load_okx_tiers_by_mode,
)
from crypto_assistant_v1.phase14b.microstructure_and_wick_research import (
    _simulate_custom_protective_exit,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

UNIVERSE_14_PERPS: tuple[str, ...] = (
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA",
    "AVAX", "LINK", "LTC", "DOT", "ATOM", "NEAR", "UNI",
)

# 4 Expanding Outer Nested Walk-Forward Folds with 72h Purge + 24h Embargo (= 96h gap before each outer OOS!)
OUTER_WF_FOLDS: tuple[tuple[str, pd.Timestamp, pd.Timestamp, pd.Timestamp], ...] = (
    # (fold_id, train_cutoff_utc, oos_start_utc, oos_end_utc)
    ("FOLD1_2023H2", pd.Timestamp("2023-06-27T00:00:00Z"), pd.Timestamp("2023-07-01T00:00:00Z"), pd.Timestamp("2023-12-31T23:59:59Z")),
    ("FOLD2_2024",   pd.Timestamp("2023-12-27T00:00:00Z"), pd.Timestamp("2024-01-01T00:00:00Z"), pd.Timestamp("2024-12-31T23:59:59Z")),
    ("FOLD3_2025",   pd.Timestamp("2024-12-27T00:00:00Z"), pd.Timestamp("2025-01-01T00:00:00Z"), pd.Timestamp("2025-12-31T23:59:59Z")),
    ("FOLD4_2026",   pd.Timestamp("2025-12-27T00:00:00Z"), pd.Timestamp("2026-01-01T00:00:00Z"), pd.Timestamp("2026-12-14T23:59:59Z")),
)

CAPITAL_TIERS_USDT: tuple[float, ...] = (1_000.0, 3_000.0, 5_000.0, 10_000.0, 30_000.0, 50_000.0, 100_000.0)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to standard normal inverse CDF (exact to <1e-9)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def compute_hac_stats_and_dsr(daily_rets: np.ndarray, *, trial_count: int, sr_var_trials: float) -> dict[str, float]:
    """Compute annualized Sharpe, Newey-West HAC t-stat, right-tail profitability p-value (`hac_p_value`, H1: E[r] > 0),
    two-sided p-value (`hac_p_two_sided`), skewness, kurtosis, and Bailey & López de Prado (2014) Deflated Sharpe Ratio
    under both H0 null variance (`dsr`, V_null = 1/(T-1)) and empirical cross-sectional family variance (`dsr_empirical_family_var`)."""
    r = np.asarray(daily_rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 30:
        return {"sharpe_ann": 0.0, "daily_sr": 0.0, "hac_t_stat": 0.0, "hac_p_value": 1.0, "dsr": 0.0, "skew": 0.0, "kurtosis": 3.0}
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return {"sharpe_ann": 0.0, "daily_sr": 0.0, "hac_t_stat": 0.0, "hac_p_value": 1.0, "dsr": 0.0, "skew": 0.0, "kurtosis": 3.0}

    daily_sr = mu / sd
    sharpe_ann = daily_sr * math.sqrt(365.0)
    # Newey-West HAC variance of mean with Bartlett kernel
    max_lag = max(1, int(round(4.0 * ((t_len / 100.0) ** (2.0 / 9.0)))))
    xc = r - mu
    gamma0 = float(np.dot(xc, xc) / t_len)
    lrv = gamma0
    for lag in range(1, min(max_lag + 1, t_len - 1)):
        w = 1.0 - lag / (max_lag + 1.0)
        g_k = float(np.dot(xc[lag:], xc[:-lag]) / t_len)
        lrv += 2.0 * w * g_k
    lrv = max(lrv, 1e-15)
    se_mu = math.sqrt(lrv / t_len)
    hac_t = mu / se_mu
    hac_p_two = max(1e-12, 2.0 * (1.0 - _norm_cdf(abs(hac_t))))
    # Right-tail one-sided p-value for profitability hypothesis H0: E[r] <= 0 vs H1: E[r] > 0
    # (prevents massively losing strategies with t=-6 from falsely occupying top ranks in BH-FDR!)
    hac_p_one = max(1e-12, 1.0 - _norm_cdf(hac_t))

    # Skewness and Pearson kurtosis
    z = xc / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    # Bailey & López de Prado (2014) Deflated Sharpe Ratio (in daily SR units to match T days!)
    # Exact H0 null variance of non-annualized Sharpe estimate across M independent trials: V_null = 1 / (T - 1)
    # Also compute ultra-conservative empirical family-variance DSR transparently alongside V_null!
    gamma_e = 0.5772156649015329
    m_eff = max(2, int(trial_count))
    e_max_z = (
        (1.0 - gamma_e) * _norm_ppf(1.0 - 1.0 / m_eff)
        + gamma_e * _norm_ppf(1.0 - 1.0 / (m_eff * math.e))
    )
    denom_inner = max(1e-6, 1.0 - skew * daily_sr + ((kurt - 1.0) / 4.0) * (daily_sr ** 2))
    sr_star_null = math.sqrt(1.0 / max(t_len - 1.0, 1.0)) * e_max_z
    z_dsr_null = ((daily_sr - sr_star_null) * math.sqrt(t_len - 1.0)) / math.sqrt(denom_inner)
    dsr_null = _norm_cdf(z_dsr_null)

    sr_star_emp = math.sqrt(max(sr_var_trials, 1.0 / max(t_len - 1.0, 1.0))) * e_max_z
    z_dsr_emp = ((daily_sr - sr_star_emp) * math.sqrt(t_len - 1.0)) / math.sqrt(denom_inner)
    dsr_emp = _norm_cdf(z_dsr_emp)
    return {
        "sharpe_ann": round(sharpe_ann, 3),
        "daily_sr": round(daily_sr, 5),
        "hac_t_stat": round(hac_t, 3),
        "hac_p_value": round(hac_p_one, 6),
        "hac_p_two_sided": round(hac_p_two, 6),
        "dsr": round(dsr_null, 4),
        "dsr_empirical_family_var": round(dsr_emp, 4),
        "sr_star_null_ann": round(sr_star_null * math.sqrt(365.0), 3),
        "skew": round(skew, 3),
        "kurtosis": round(kurt, 3),
    }


def apply_multiple_testing_corrections(rows: list[dict[str, Any]], *, p_key: str = "hac_p_value") -> None:
    """In-place Benjamini-Hochberg FDR q-value, Benjamini-Yekutieli dependence-robust FDR (`by_fdr_q_value`),
    and Holm-Bonferroni adjusted p-value across the provided family."""
    m = len(rows)
    if m == 0:
        return
    indexed = sorted(enumerate(rows), key=lambda x: float(x[1].get(p_key, 1.0)))
    c_m = sum(1.0 / float(k) for k in range(1, m + 1))  # Benjamini-Yekutieli harmonic penalty
    # Holm-Bonferroni (step-down)
    prev_holm = 0.0
    for rank_0, (orig_i, row) in enumerate(indexed):
        p = float(row.get(p_key, 1.0))
        holm = min(1.0, max(prev_holm, p * (m - rank_0)))
        prev_holm = holm
        rows[orig_i]["holm_p_value"] = round(holm, 6)
    # Benjamini-Hochberg FDR (step-up) & Benjamini-Yekutieli FDR (arbitrary dependence)
    q_vals = [1.0] * m
    by_vals = [1.0] * m
    min_q = 1.0
    min_by = 1.0
    for rank_0 in range(m - 1, -1, -1):
        orig_i, row = indexed[rank_0]
        p = float(row.get(p_key, 1.0))
        q = min(min_q, p * m / float(rank_0 + 1))
        by_q = min(min_by, p * m * c_m / float(rank_0 + 1))
        min_q = q
        min_by = by_q
        q_vals[orig_i] = min(1.0, q)
        by_vals[orig_i] = min(1.0, by_q)
    for orig_i in range(m):
        rows[orig_i]["bh_fdr_q_value"] = round(q_vals[orig_i], 6)
        rows[orig_i]["by_fdr_q_value"] = round(by_vals[orig_i], 6)


# ---------------------------------------------------------------------------
# PART 1: MULTI-TIMEFRAME (`15m`, `30m`, `1h`, `2h`, `4h`) 5-YEAR DATA & CHALLENGERS
# ---------------------------------------------------------------------------


def load_resampled_mtf_panels(
    cfg: AppConfig,
    *,
    timeframe: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[pd.Timestamp, float]]]:
    """Load 5-year genuine perpetual swap OHLCV causally resampled to `15m`, `30m`, `1h`, `2h`, or `4h`,
    merged with genuine OKX `mark_1h`, 5-year settled 8h funding, and 3.65-year genuine 4h Bybit OI."""
    if timeframe == "4h":
        panels, fmaps, _ = load_perpetual_panel_with_mark_and_funding(cfg, timeframe="4h")
        # Attach genuine 3.65y 4h Bybit OI (`2023-04-20..2026-12-14`) strictly causally (no fabrication prior!)
        oi_dir = PROJECT_ROOT / "data" / "phase13b" / "bybit_oi"
        for sym, df in list(panels.items()):
            oip = oi_dir / f"{sym}_oi_4h.parquet"
            if oip.is_file():
                oid = pd.read_parquet(oip)[["timestamp", "open_interest_ccy"]].copy()
                oid["timestamp"] = pd.to_datetime(oid["timestamp"], utc=True)
                oid = oid.sort_values("timestamp").drop_duplicates("timestamp")
                df = df.merge(oid, on="timestamp", how="left")
                df["oi_chg_4h"] = df["open_interest_ccy"].pct_change(1, fill_method=None)
                df["oi_chg_12h"] = df["open_interest_ccy"].pct_change(3, fill_method=None)
                df["has_real_oi"] = df["open_interest_ccy"].notna()
            else:
                df["open_interest_ccy"] = np.nan
                df["oi_chg_4h"] = np.nan
                df["oi_chg_12h"] = np.nan
                df["has_real_oi"] = False
            panels[sym] = df
        return panels, fmaps

    bv_dir = PROJECT_ROOT / "data" / "phase11" / "binance_vision"
    p11_bin = PROJECT_ROOT / "data" / "phase11" / "binance"
    p11_okx = PROJECT_ROOT / "data" / "phase11" / "okx"
    core_deriv = PROJECT_ROOT / "data" / "core" / "derivatives"
    freq_map = {"15m": "15min", "30m": "30min", "1h": "1h", "2h": "2h"}
    freq = freq_map[timeframe]

    panels: dict[str, pd.DataFrame] = {}
    fmaps: dict[str, dict[pd.Timestamp, float]] = {}

    for sym in CORE_PERP_SYMBOLS:
        p15 = bv_dir / f"{sym}_swap_15m.parquet"
        if not p15.is_file():
            continue
        raw = pd.read_parquet(p15)[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
        raw = raw.sort_values("timestamp").drop_duplicates("timestamp")
        if timeframe == "15m":
            df = raw.reset_index(drop=True)
        else:
            df = (
                raw.set_index("timestamp")
                .resample(freq, origin="epoch")
                .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
                .dropna(subset=["open", "high", "low", "close"])
                .reset_index()
            )
        # Merge real OKX mark_1h backward where available (strictly causal)
        mp = core_deriv / f"{sym}_mark_1h.parquet"
        if mp.is_file():
            mdf = pd.read_parquet(mp)[["timestamp", "mark_open", "mark_high", "mark_low", "mark_close"]].copy()
            mdf["timestamp"] = pd.to_datetime(mdf["timestamp"], utc=True)
            mdf = mdf.sort_values("timestamp").drop_duplicates("timestamp")
            if timeframe == "2h":
                mdf = mdf.set_index("timestamp").resample("2h", origin="epoch").agg(
                    mark_open=("mark_open", "first"), mark_high=("mark_high", "max"),
                    mark_low=("mark_low", "min"), mark_close=("mark_close", "last"),
                ).dropna().reset_index()
            elif timeframe in ("15m", "30m"):
                # BLOCKING-5 FIX: `mark_1h` timestamp=T is bar OPEN of [T, T+1h), so `mark_close` is realized at T+1h!
                # Shift `mdf_causal["timestamp"]` forward by +1h prior to backward `merge_asof` -> ZERO future leakage!
                mdf_causal = mdf[["timestamp", "mark_close"]].copy()
                mdf_causal["timestamp"] = mdf_causal["timestamp"] + pd.Timedelta(hours=1)
                mdf_causal = mdf_causal.rename(columns={"mark_close": "_mref"}).sort_values("timestamp")
                df = pd.merge_asof(df, mdf_causal, on="timestamp", direction="backward", tolerance=pd.Timedelta(hours=1))
                df["has_real_okx_mark"] = df["_mref"].notna()
                ratio = (df["_mref"] / df["close"]).fillna(1.0).clip(0.99, 1.01)
                for mc, lc in (("mark_open", "open"), ("mark_high", "high"), ("mark_low", "low"), ("mark_close", "close")):
                    df[mc] = df[lc] * ratio
                df = df.drop(columns=["_mref"])
            if timeframe in ("1h", "2h"):
                df = df.merge(mdf, on="timestamp", how="left")
                df["has_real_okx_mark"] = df["mark_close"].notna()
                for mc, lc in (("mark_open", "open"), ("mark_high", "high"), ("mark_low", "low"), ("mark_close", "close")):
                    df[mc] = df[mc].fillna(df[lc])
        else:
            for mc, lc in (("mark_open", "open"), ("mark_high", "high"), ("mark_low", "low"), ("mark_close", "close")):
                df[mc] = df[lc]
            df["has_real_okx_mark"] = False

        # Settled 8h funding
        f_frames = []
        for fp in (p11_bin / f"{sym}_funding_8h.parquet", p11_okx / f"{sym}_funding_8h.parquet"):
            if fp.is_file():
                fd = pd.read_parquet(fp)[["timestamp", "funding_rate"]].copy()
                fd["timestamp"] = pd.to_datetime(fd["timestamp"], utc=True)
                f_frames.append(fd)
        fmap = _funding_lookup(pd.concat(f_frames, ignore_index=True).drop_duplicates("timestamp", keep="last").sort_values("timestamp")) if f_frames else {}
        if fmap:
            f_ser = pd.DataFrame({"timestamp": list(fmap.keys()), "settled_funding_8h": list(fmap.values())}).sort_values("timestamp")
            df = pd.merge_asof(df.sort_values("timestamp"), f_ser, on="timestamp", direction="backward")
            df["settled_funding_8h"] = df["settled_funding_8h"].fillna(0.0)
        else:
            df["settled_funding_8h"] = 0.0

        c = df["close"].astype(float)
        df["atr_14"] = _compute_atr(df, period=14)
        df["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
        df["ema_50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
        df["ema_100"] = c.ewm(span=100, adjust=False, min_periods=100).mean()
        df["ema_200"] = c.ewm(span=200, adjust=False, min_periods=120).mean()
        # Higher-timeframe causal EMA (equivalent to ~4h EMA50 & ~1d EMA20)
        mult_to_4h = {"15m": 16, "30m": 8, "1h": 4, "2h": 2}[timeframe]
        df["ema_htf_fast"] = c.ewm(span=20 * mult_to_4h, adjust=False, min_periods=10 * mult_to_4h).mean()
        df["ema_htf_slow"] = c.ewm(span=50 * mult_to_4h, adjust=False, min_periods=20 * mult_to_4h).mean()
        panels[sym] = df.reset_index(drop=True)
        fmaps[sym] = fmap

    return panels, fmaps


def generate_mtf_challenger_signals(df: pd.DataFrame, strategy_id: str, *, k_mult: float = 2.0, comp_q: float = 0.45) -> pd.Series:
    """Strictly causal signal generation for all 7 Phase 14B MTF challengers."""
    c = df["close"].astype(float)
    atr = df["atr_14"].astype(float)
    ema20 = df["ema_20"].astype(float)
    ema100 = df["ema_100"].astype(float) if "ema_100" in df.columns else c.ewm(span=100, adjust=False, min_periods=100).mean()
    atr_pct = atr / c.replace(0.0, np.nan)
    sig = np.zeros(len(df), dtype=np.int8)

    if strategy_id == "P14B_MTF_KELTNER_CLOSECONF_4H":
        comp_t = atr_pct.rolling(180, min_periods=60).quantile(comp_q).shift(1)
        was_c = (atr_pct.shift(1) <= comp_t).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        long_c = was_c & (c > ema20 + k_mult * atr) & (c > ema100)
        short_c = was_c & (c < ema20 - k_mult * atr) & (c < ema100)
        sig = np.where(long_c, 1, np.where(short_c, -1, 0)).astype(np.int8)

    elif strategy_id == "P14B_MTF_OI_FUNDING_BREAKOUT_4H":
        # Genuine 3.65y 4h Bybit OI expansion + non-crowded funding + Keltner squeeze breakout
        comp_t = atr_pct.rolling(180, min_periods=60).quantile(comp_q).shift(1)
        was_c = (atr_pct.shift(1) <= comp_t).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        has_oi = df["has_real_oi"].astype(bool) if "has_real_oi" in df.columns else pd.Series(False, index=df.index)
        oi_exp = df["oi_chg_4h"].fillna(0.0) > 0.0
        f8 = df["settled_funding_8h"].astype(float)
        # Avoid entering longs into extreme positive funding (>4 bps/8h) or shorts into extreme negative funding (<-2 bps/8h)
        long_c = has_oi & was_c & oi_exp & (f8 < 0.0004) & (c > ema20 + k_mult * atr) & (c > ema100)
        short_c = has_oi & was_c & oi_exp & (f8 > -0.0002) & (c < ema20 - k_mult * atr) & (c < ema100)
        sig = np.where(long_c, 1, np.where(short_c, -1, 0)).astype(np.int8)

    elif strategy_id == "P14B_MTF_CARRY_TREND_ASYM_4H":
        # Asymmetric carry-aware trend: longs require squeeze + non-crowded funding; shorts add crowded-long breakdown!
        comp_t = atr_pct.rolling(180, min_periods=60).quantile(comp_q).shift(1)
        was_c = (atr_pct.shift(1) <= comp_t).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        f8 = df["settled_funding_8h"].astype(float)
        f_hi = f8.rolling(180, min_periods=60).quantile(0.80).shift(1)
        long_c = was_c & (f8 < 0.0003) & (c > ema20 + k_mult * atr) & (c > ema100)
        short_c = ((was_c & (c < ema20 - k_mult * atr)) | ((f8 >= f_hi) & (f8 > 0.00012) & (c < ema20 - 1.5 * atr))) & (c < ema100)
        sig = np.where(long_c, 1, np.where(short_c, -1, 0)).astype(np.int8)

    elif strategy_id in ("P14B_MTF_KELTNER_BREAKOUT_2H", "P14B_MTF_TREND_BREAKOUT_1H", "P14B_MTF_MOM_SQUEEZE_30M", "P14B_MTF_BREAKOUT_15M"):
        # Multi-timeframe Keltner squeeze with strict HTF trend alignment (reduces false whipsaws at sub-4h horizons!)
        comp_t = atr_pct.rolling(240, min_periods=80).quantile(comp_q).shift(1)
        was_c = (atr_pct.shift(1) <= comp_t).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        htf_f = df["ema_htf_fast"].astype(float)
        htf_s = df["ema_htf_slow"].astype(float)
        long_c = was_c & (c > ema20 + k_mult * atr) & (c > htf_f) & (htf_f > htf_s)
        short_c = was_c & (c < ema20 - k_mult * atr) & (c < htf_f) & (htf_f < htf_s)
        sig = np.where(long_c, 1, np.where(short_c, -1, 0)).astype(np.int8)

    else:
        raise ValueError(f"Unknown MTF challenger: {strategy_id}")

    return pd.Series(sig, index=df.index, dtype=np.int8)


def _run_mtf_nested_wf(
    *,
    strategy_id: str,
    timeframe: str,
    panels: dict[str, pd.DataFrame],
    fmaps: dict[str, dict[pd.Timestamp, float]],
    tiers: dict[str, Any],
    exchange_leverage: float = 10.0,
    margin_allocation_fraction: float = 0.20,
    use_close_confirm_exit: bool = False,
) -> dict[str, Any]:
    """Run strict causal nested chronological walk-forward (4 outer folds with 72h purge + 24h embargo)
    plus 1.0x / 1.5x / 2.0x cost stress on the exact frozen outer fold parameters.
    Uses ONE unified simulator (`_simulate_custom_protective_exit` with `trail_anchor='close'`) for BOTH inner train
    AND outer OOS across ALL MTF strategies -> ZERO train/OOS mismatch (BLOCKING-3), unified 00:00 UTC day-close
    clock (BLOCKING-1), and uniform trade-level & daily-level Profit Factors (MAJOR-3)."""
    td_map = {"15m": pd.Timedelta(minutes=15), "30m": pd.Timedelta(minutes=30), "1h": pd.Timedelta(hours=1), "2h": pd.Timedelta(hours=2), "4h": pd.Timedelta(hours=4)}
    bar_td = td_map[timeframe]
    cp_1x = LeveragedCostProfile(cost_mult=1.0)
    cp_15x = LeveragedCostProfile(cost_mult=1.5)
    cp_2x = LeveragedCostProfile(cost_mult=2.0)

    # Compact preregistered inner grid (selected strictly inside EACH outer fold's training window ONLY!)
    if timeframe == "4h":
        inner_grid = [
            (2.0, 0.45, ExitPolicyParams(2.5, None, 60, True, 0.045)),
            (2.2, 0.45, ExitPolicyParams(2.5, None, 60, True, 0.045)),
            (2.0, 0.40, ExitPolicyParams(3.0, None, 60, True, 0.045)),
        ]
    elif timeframe in ("2h", "1h"):
        hold_b = 72 if timeframe == "2h" else 96
        inner_grid = [
            (2.2, 0.40, ExitPolicyParams(2.5, None, hold_b, True, 0.040)),
            (2.5, 0.35, ExitPolicyParams(3.0, None, hold_b, True, 0.045)),
        ]
    else:
        hold_b = 64 if timeframe == "30m" else 96
        inner_grid = [
            (2.5, 0.35, ExitPolicyParams(2.5, None, hold_b, True, 0.035)),
            (2.8, 0.30, ExitPolicyParams(3.0, None, hold_b, True, 0.040)),
        ]

    # Pre-build prepared arrays ONCE per distinct (k_mult, comp_q)
    prep_cache: dict[tuple[float, float], dict[str, Any]] = {}
    for km, cq, _ in inner_grid:
        if (km, cq) not in prep_cache:
            sigs = {s: generate_mtf_challenger_signals(df, strategy_id, k_mult=km, comp_q=cq) for s, df in panels.items()}
            prep_cache[(km, cq)] = prepare_aligned_perp_arrays(panels=panels, funding_maps=fmaps, signals_by_sym=sigs, bar_timedelta=bar_td)

    stop_mode = "CLOSE_CONFIRM_PLUS_HARD" if use_close_confirm_exit else "INTRABAR_TRAIL"
    stitched_daily_1x: list[pd.Series] = []
    stitched_daily_15x: list[pd.Series] = []
    stitched_daily_2x: list[pd.Series] = []
    fold_details: list[dict[str, Any]] = []
    tot_trades = 0
    tot_wins = 0
    tot_liqs = 0
    tot_gross_win = 0.0
    tot_gross_loss = 0.0

    for fold_id, tr_cutoff, oos_start, oos_end in OUTER_WF_FOLDS:
        # Real Bybit 4h OI begins 2023-04-20T20:00Z -> Fold 1 inner train uses exact 67-day real OI span (2023-04-21..2023-06-27)
        tr_start = pd.Timestamp("2023-04-21T00:00:00Z") if strategy_id == "P14B_MTF_OI_FUNDING_BREAKOUT_4H" else pd.Timestamp("2022-01-01T00:00:00Z")
        best_cfg = inner_grid[0]
        best_tr_score = -1e9
        for cfg_tuple in inner_grid:
            km, cq, ex_p = cfg_tuple
            prep = prep_cache[(km, cq)]
            s_mult = (1.8 if ex_p.stop_atr_mult <= 2.5 else 2.2) if use_close_confirm_exit else ex_p.stop_atr_mult
            tr_r = _simulate_custom_protective_exit(
                prep=prep, stop_mode=stop_mode, stop_atr_mult=s_mult,
                hard_stop_cap_pct=ex_p.hard_stop_cap_pct, max_hold_bars=ex_p.max_hold_bars,
                confirm_bars=0, time_decay_cut_bars=None,
                exchange_leverage=exchange_leverage, margin_allocation_fraction=margin_allocation_fraction,
                eval_start=tr_start, eval_end=tr_cutoff, cp=cp_1x, tiers=tiers,
                trail_anchor="close", vol_target_sizing=True,
            )
            score = float(tr_r["sharpe_ratio"]) - (50.0 if int(tr_r["liquidations"]) > 0 else 0.0)
            if score > best_tr_score:
                best_tr_score = score
                best_cfg = cfg_tuple

        # Evaluate frozen train-selected config STRICTLY OUT-OF-SAMPLE on [oos_start, oos_end] at 1.0x, 1.5x, 2.0x costs!
        km_b, cq_b, ex_b = best_cfg
        prep_b = prep_cache[(km_b, cq_b)]
        s_mult_b = (1.8 if ex_b.stop_atr_mult <= 2.5 else 2.2) if use_close_confirm_exit else ex_b.stop_atr_mult

        def _eval_oos(cp_use: LeveragedCostProfile) -> dict[str, Any]:
            return _simulate_custom_protective_exit(
                prep=prep_b, stop_mode=stop_mode, stop_atr_mult=s_mult_b,
                hard_stop_cap_pct=ex_b.hard_stop_cap_pct, max_hold_bars=ex_b.max_hold_bars,
                confirm_bars=0, time_decay_cut_bars=None,
                exchange_leverage=exchange_leverage, margin_allocation_fraction=margin_allocation_fraction,
                eval_start=oos_start, eval_end=oos_end, cp=cp_use, tiers=tiers,
                trail_anchor="close", vol_target_sizing=True,
            )

        oos_1x = _eval_oos(cp_1x)
        oos_15x = _eval_oos(cp_15x)
        oos_2x = _eval_oos(cp_2x)
        d1x = oos_1x["daily_ret_series"]
        d15x = oos_15x["daily_ret_series"]
        d2x = oos_2x["daily_ret_series"]
        f_tr = int(oos_1x["trades"])
        f_liqs = int(oos_1x["liquidations"])
        f_wins = int(round(f_tr * float(oos_1x["win_rate_pct"]) / 100.0))
        tot_gross_win += float(oos_1x["gross_win_usdt"])
        tot_gross_loss += float(oos_1x["gross_loss_usdt"])

        stitched_daily_1x.append(d1x)
        stitched_daily_15x.append(d15x)
        stitched_daily_2x.append(d2x)
        tot_trades += f_tr
        tot_wins += f_wins
        tot_liqs += f_liqs
        fold_details.append({
            "fold_id": fold_id,
            "selected_k_mult": km_b,
            "selected_comp_q": cq_b,
            "selected_stop_atr": s_mult_b,
            "oos_trades": f_tr,
            "oos_net_pnl_1x": round(float(oos_1x["net_pnl_usdt"]), 2),
            "oos_net_pnl_2x": round(float(oos_2x["net_pnl_usdt"]), 2),
            "oos_sharpe_1x": round(float(oos_1x["sharpe_ratio"]), 3),
            "oos_max_dd_pct": round(float(oos_1x["max_drawdown_pct"]), 2),
            "oos_liquidations": f_liqs,
        })

    return _summarize_stitched_oos(
        strategy_id=strategy_id,
        universe="BTC_ETH_SOL_3PERP",
        timeframe=timeframe,
        leverage_label=f"{int(exchange_leverage)}x_ISO_{int(round(margin_allocation_fraction*100))}pct",
        eff_max_exp_x=round(exchange_leverage * margin_allocation_fraction, 2),
        s_1x=pd.concat(stitched_daily_1x).sort_index() if stitched_daily_1x else pd.Series(dtype=float),
        s_15x=pd.concat(stitched_daily_15x).sort_index() if stitched_daily_15x else pd.Series(dtype=float),
        s_2x=pd.concat(stitched_daily_2x).sort_index() if stitched_daily_2x else pd.Series(dtype=float),
        tot_trades=tot_trades,
        tot_wins=tot_wins,
        tot_liqs=tot_liqs,
        tot_gross_win=tot_gross_win,
        tot_gross_loss=tot_gross_loss,
        fold_details=fold_details,
    )



# ---------------------------------------------------------------------------
# PART 2: 14-ASSET PERPETUAL FUTURES UNIVERSE ENGINE (2021–2026)
# ---------------------------------------------------------------------------


def load_14_asset_daily_perps() -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    """Load all 14 verified perpetual futures (`2021-01-01..2026-12-14`, 2,174 daily bars + exact daily funding sums)."""
    bp_dir = PROJECT_ROOT / "data" / "phase13b" / "binance_perp"
    frames: dict[str, pd.DataFrame] = {}
    for sym in UNIVERSE_14_PERPS:
        p_ohlcv = bp_dir / f"{sym}_perp_1d.parquet"
        p_fund = bp_dir / f"{sym}_funding_8h.parquet"
        if not p_ohlcv.is_file():
            continue
        df = pd.read_parquet(p_ohlcv)[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        # Aggregate settled 8h funding cleanly into exact `(t, t+1d]` daily funding window:
        # subtracting 1s maps 08:00, 16:00 of day t AND 00:00 of day t+1 onto day t (excludes 00:00 of day t open!)
        if p_fund.is_file():
            fd = pd.read_parquet(p_fund)[["timestamp", "funding_rate"]].copy()
            fd["timestamp"] = pd.to_datetime(fd["timestamp"], utc=True)
            fd["day"] = (fd["timestamp"] - pd.Timedelta(seconds=1)).dt.floor("D")
            fd_day = fd.groupby("day", as_index=False)["funding_rate"].sum().rename(columns={"day": "timestamp", "funding_rate": "daily_funding"})
            df = df.merge(fd_day, on="timestamp", how="left")
            df["daily_funding"] = df["daily_funding"].fillna(0.0)
        else:
            df["daily_funding"] = 0.0
        # Strictly causal daily indicators
        c = df["close"].astype(float)
        df["ret_1d"] = c.pct_change(1)
        df["ret_7d"] = c.pct_change(7)
        df["ret_14d"] = c.pct_change(14)
        df["ret_21d"] = c.pct_change(21)
        df["ret_30d"] = c.pct_change(30)
        df["vol_20d"] = df["ret_1d"].rolling(20, min_periods=10).std() * math.sqrt(365.0)
        df["ema_20"] = c.ewm(span=20, adjust=False, min_periods=15).mean()
        df["ema_50"] = c.ewm(span=50, adjust=False, min_periods=30).mean()
        df["atr_14"] = _compute_atr(df, period=14)
        df["fund_7d"] = df["daily_funding"].rolling(7, min_periods=3).mean()
        frames[sym] = df

    common_ts = pd.DatetimeIndex(sorted(set.intersection(*(set(d["timestamp"]) for d in frames.values()))))
    for sym in list(frames.keys()):
        frames[sym] = frames[sym].set_index("timestamp").reindex(common_ts).reset_index().rename(columns={"index": "timestamp"})
    return frames, common_ts


def _compute_14asset_target_weights(
    frames: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    strategy_id: str,
    *,
    param_variant: int = 0,
) -> pd.DataFrame:
    """Compute strictly causal target signed asset weights `W[t, sym]` using ONLY data closed at `<= t`.
    Executed strictly at `open[t+1]` with realistic turnover friction & intrabar 10x isolated liquidation checks!"""
    syms = sorted(frames.keys())
    n = len(dates)
    close_m = pd.DataFrame({s: frames[s]["close"].to_numpy(dtype=float) for s in syms}, index=dates)
    vol_m = pd.DataFrame({s: frames[s]["vol_20d"].to_numpy(dtype=float) for s in syms}, index=dates).clip(lower=0.25)
    ema20_m = pd.DataFrame({s: frames[s]["ema_20"].to_numpy(dtype=float) for s in syms}, index=dates)
    ema50_m = pd.DataFrame({s: frames[s]["ema_50"].to_numpy(dtype=float) for s in syms}, index=dates)
    atr_m = pd.DataFrame({s: frames[s]["atr_14"].to_numpy(dtype=float) for s in syms}, index=dates)
    f7_m = pd.DataFrame({s: frames[s]["fund_7d"].to_numpy(dtype=float) for s in syms}, index=dates).fillna(0.0)
    ret_lb = {0: 21, 1: 14, 2: 30}[param_variant % 3]
    mom_m = close_m.pct_change(ret_lb)
    risk_adj_mom = mom_m / (vol_m / math.sqrt(365.0) * math.sqrt(ret_lb))

    w = pd.DataFrame(0.0, index=dates, columns=syms)

    if strategy_id == "P14B_14ASSET_XS_MOM_LS_1D":
        # Cross-sectional Top-K Long / Bottom-K Short, inverse-volatility weighted, rebalanced every 3 days (low turnover!)
        k_top = 3 if param_variant != 1 else 4
        rebal_step = 3
        cur = np.zeros(len(syms), dtype=float)
        for i in range(40, n):
            if i % rebal_step == 0:
                scores = risk_adj_mom.iloc[i].to_numpy(dtype=float)
                inv_v = 1.0 / vol_m.iloc[i].to_numpy(dtype=float)
                if np.all(np.isfinite(scores)):
                    order = np.argsort(scores)
                    new_w = np.zeros(len(syms), dtype=float)
                    bot_idx = order[:k_top]
                    top_idx = order[-k_top:]
                    new_w[top_idx] = 0.5 * (inv_v[top_idx] / np.sum(inv_v[top_idx]))
                    new_w[bot_idx] = -0.5 * (inv_v[bot_idx] / np.sum(inv_v[bot_idx]))
                    cur = new_w
            w.iloc[i] = cur

    elif strategy_id == "P14B_14ASSET_FUNDING_CARRY_TREND_1D":
        # Funding-carry + trend confirmation: Long positive trend with low/negative funding; Short negative trend with crowded high funding!
        rebal_step = 3
        cur = np.zeros(len(syms), dtype=float)
        for i in range(55, n):
            if i % rebal_step == 0:
                c_i = close_m.iloc[i].to_numpy()
                e20 = ema20_m.iloc[i].to_numpy()
                e50 = ema50_m.iloc[i].to_numpy()
                f7 = f7_m.iloc[i].to_numpy()
                inv_v = 1.0 / vol_m.iloc[i].to_numpy()
                # Score combines trend direction AND carry advantage (negative funding helps longs, positive funding helps shorts!)
                long_ok = (c_i > e20) & (e20 > e50) & (f7 < 0.00045)
                short_ok = (c_i < e20) & (e20 < e50) & (f7 > -0.00015)
                raw = np.where(long_ok, inv_v * (1.0 + np.clip(-f7 * 800.0, -0.3, 0.5)),
                      np.where(short_ok, -inv_v * (1.0 + np.clip(f7 * 800.0, -0.3, 0.5)), 0.0))
                gross = float(np.sum(np.abs(raw)))
                cur = (raw / gross) if gross > 1e-9 else np.zeros(len(syms))
            w.iloc[i] = cur

    elif strategy_id == "P14B_14ASSET_TSMOM_VOLTARGET_1D":
        # Bidirectional 14-asset Time-Series Momentum with portfolio volatility targeting!
        rebal_step = 2
        cur = np.zeros(len(syms), dtype=float)
        lb_f = 14 if param_variant == 1 else 21
        lb_s = 45 if param_variant == 2 else 35
        m_f = close_m.pct_change(lb_f)
        m_s = close_m.pct_change(lb_s)
        for i in range(55, n):
            if i % rebal_step == 0:
                sig_dir = np.where((m_f.iloc[i] > 0) & (m_s.iloc[i] > 0), 1.0,
                          np.where((m_f.iloc[i] < 0) & (m_s.iloc[i] < 0), -1.0, 0.0))
                inv_v = 1.0 / vol_m.iloc[i].to_numpy()
                raw = sig_dir * inv_v
                gross = float(np.sum(np.abs(raw)))
                if gross > 1e-9:
                    # Target 25% annualized unleveraged vol (scales down automatically in HIGH_VOLATILITY!)
                    avg_vol = float(np.mean(vol_m.iloc[i].to_numpy()[sig_dir != 0]))
                    vol_scalar = min(1.0, 0.30 / max(avg_vol, 0.30))
                    cur = (raw / gross) * vol_scalar
                else:
                    cur = np.zeros(len(syms))
            w.iloc[i] = cur

    elif strategy_id == "P14B_14ASSET_KELTNER_SQUEEZE_1D":
        # 14-asset daily volatility-compression Keltner breakout (stateful hold until EMA20 cross!)
        k_m = 1.5 if param_variant == 0 else (1.8 if param_variant == 1 else 1.2)
        atr_pct = atr_m / close_m.replace(0.0, np.nan)
        comp_q = atr_pct.rolling(90, min_periods=45).quantile(0.50).shift(1)
        was_c = (atr_pct.shift(1) <= comp_q).rolling(5, min_periods=1).max().fillna(0.0) > 0.5
        state = np.zeros(len(syms), dtype=float)
        for i in range(55, n):
            c_i = close_m.iloc[i].to_numpy()
            e20 = ema20_m.iloc[i].to_numpy()
            e50 = ema50_m.iloc[i].to_numpy()
            a_i = atr_m.iloc[i].to_numpy()
            wc_i = was_c.iloc[i].to_numpy()
            inv_v = 1.0 / vol_m.iloc[i].to_numpy()
            for j in range(len(syms)):
                if state[j] == 1.0 and c_i[j] < e20[j]:
                    state[j] = 0.0
                elif state[j] == -1.0 and c_i[j] > e20[j]:
                    state[j] = 0.0
                if state[j] == 0.0 and wc_i[j]:
                    if c_i[j] > e20[j] + k_m * a_i[j] and c_i[j] > e50[j]:
                        state[j] = 1.0
                    elif c_i[j] < e20[j] - k_m * a_i[j] and c_i[j] < e50[j]:
                        state[j] = -1.0
            raw = state * inv_v
            gross = float(np.sum(np.abs(raw)))
            w.iloc[i] = (raw / gross) if gross > 1e-9 else 0.0

    elif strategy_id == "P14B_14ASSET_ENSEMBLE_TSMOM_XSLS_1D":
        # 50% Bidirectional TSMOM + 50% Cross-Sectional Relative-Strength L/S (all-regime diversification!)
        w_ts = _compute_14asset_target_weights(frames, dates, "P14B_14ASSET_TSMOM_VOLTARGET_1D", param_variant=param_variant)
        w_xs = _compute_14asset_target_weights(frames, dates, "P14B_14ASSET_XS_MOM_LS_1D", param_variant=param_variant)
        w_raw = 0.50 * w_ts + 0.50 * w_xs
        # Normalize so gross exposure <= 1.0 before leverage multiplier!
        gross_s = w_raw.abs().sum(axis=1).clip(lower=1.0)
        w = w_raw.div(gross_s, axis=0)

    else:
        raise ValueError(f"Unknown 14-asset strategy: {strategy_id}")

    return w


def _simulate_14asset_leveraged_daily(
    *,
    frames: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    target_weights: pd.DataFrame,
    exchange_leverage: float,
    margin_allocation_fraction: float,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    cp: LeveragedCostProfile,
    hard_stop_pct: float = 0.070,
) -> dict[str, Any]:
    """Exact causal daily multi-asset isolated-margin simulator for the 14 perpetual universe.
    - Signals from day t-1 execute strictly at open[t] with realistic turnover fees (5 bps) + slippage (4 bps).
    - Every active asset slot runs in ISOLATED margin with conservative OKX Tier MMR (0.4% BTC/ETH, 0.8% SOL, 1.5% alts ->
      ~8.45% isolated liquidation distance on alts at 10x) and ALWAYS-ACTIVE intrabar hard catastrophe stop
      (`7.0%` for 10x isolated, `12.0%` for 1x unleveraged) + continuous multi-day entry price & cumulative
      isolated collateral tracking (detects multi-day adverse drifts breaching liquidation distance!).
    - Applies exact settled `(t, t+1d]` daily funding summed from 8h funding records!
    """
    syms = list(target_weights.columns)
    gross_mult = exchange_leverage * margin_allocation_fraction  # e.g. 10x * 0.20 = 2.0x max effective exposure!
    mask = (dates >= eval_start) & (dates <= eval_end)
    idx_list = np.where(mask)[0]
    if len(idx_list) < 5:
        return {"net_pnl_usdt": 0.0, "sharpe_ratio": 0.0, "max_drawdown_pct": 0.0, "liquidations": 0, "trades": 0, "daily_ret_series": pd.Series(dtype=float)}

    o_arr = {s: frames[s]["open"].to_numpy(dtype=float) for s in syms}
    h_arr = {s: frames[s]["high"].to_numpy(dtype=float) for s in syms}
    l_arr = {s: frames[s]["low"].to_numpy(dtype=float) for s in syms}
    c_arr = {s: frames[s]["close"].to_numpy(dtype=float) for s in syms}
    f_arr = {s: frames[s]["daily_funding"].to_numpy(dtype=float) for s in syms}
    w_arr = target_weights.to_numpy(dtype=float)

    mmr_map = {s: (0.004 if s in ("BTC", "ETH") else (0.008 if s == "SOL" else 0.015)) for s in syms}
    liq_dist_map = {s: max(0.02, (1.0 / exchange_leverage) - mmr_map[s] - cp.liq_fee_rate) for s in syms}

    equity = 10_000.0
    peak_eq = 10_000.0
    max_dd = 0.0
    prev_w = np.zeros(len(syms), dtype=float)
    pos_entry_px = np.full(len(syms), np.nan, dtype=float)  # continuous multi-day entry reference!
    daily_rets: dict[pd.Timestamp, float] = {}
    liq_count = 0
    trade_changes = 0
    win_days = 0
    gross_win = 0.0
    gross_loss = 0.0

    for pos_k, i in enumerate(idx_list):
        if i == 0:
            daily_rets[dates[i]] = 0.0
            continue
        # Strictly causal target weight decided at close[i-1], executed at open[i]!
        cur_w = w_arr[i - 1] * gross_mult
        day_pnl_frac = 0.0
        stopped_mask = np.zeros(len(syms), dtype=bool)
        gap_liqd_mask = np.zeros(len(syms), dtype=bool)

        # 1. Check overnight open-gap liquidation on HELD prior positions (`prev_w`) BEFORE charging new rebalance turnover!
        for j, s in enumerate(syms):
            pwj = float(prev_w[j])
            if abs(pwj) < 1e-6:
                continue
            o_px = o_arr[s][i]
            if not (np.isfinite(o_px) and o_px > 0 and np.isfinite(pos_entry_px[j])):
                continue
            pside = 1.0 if pwj > 0 else -1.0
            cum_open_adv = pside * (pos_entry_px[j] - o_px) / max(pos_entry_px[j], 1e-9)
            if exchange_leverage > 1.5 and cum_open_adv >= liq_dist_map[s]:
                liq_count += 1
                day_pnl_frac -= abs(pwj) / exchange_leverage
                gap_liqd_mask[j] = True
                stopped_mask[j] = True
                prev_w[j] = 0.0
                pos_entry_px[j] = np.nan

        # 2. Rebalance remaining active weights at open[i] with realistic turnover fees + slippage
        eff_cur_w = np.where(gap_liqd_mask, 0.0, cur_w)
        turnover = float(np.sum(np.abs(eff_cur_w - prev_w)))
        if turnover > 0.02:
            trade_changes += int(np.sum(np.abs(eff_cur_w - prev_w) > 0.01))
        day_pnl_frac -= turnover * (cp.fee_rate + cp.entry_slip_rate)

        for j, s in enumerate(syms):
            wj = float(eff_cur_w[j])
            if abs(wj) < 1e-6:
                pos_entry_px[j] = np.nan
                continue
            o_px, h_px, l_px, c_px = o_arr[s][i], h_arr[s][i], l_arr[s][i], c_arr[s][i]
            if not (np.isfinite(o_px) and o_px > 0 and np.isfinite(c_px)):
                continue
            side_s = 1.0 if wj > 0 else -1.0
            # Set entry price when newly opened or flipped direction; preserve continuous entry price across held days!
            if abs(prev_w[j]) < 1e-6 or np.sign(prev_w[j]) != side_s or not np.isfinite(pos_entry_px[j]):
                pos_entry_px[j] = o_px
            not_frac = abs(wj)
            margin_frac = not_frac / exchange_leverage
            # Check BOTH single-day intrabar hard stop AND multi-day cumulative isolated liquidation distance!
            day_adv = ((o_px - l_px) / o_px) if side_s > 0 else ((h_px - o_px) / o_px)
            cum_intrabar_adv = ((pos_entry_px[j] - l_px) / pos_entry_px[j]) if side_s > 0 else ((h_px - pos_entry_px[j]) / pos_entry_px[j])

            if day_adv >= hard_stop_pct:
                bar_rng = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                stop_slip = min(0.025, cp.stop_slip_rate + 0.08 * bar_rng * cp.cost_mult)
                eff_loss_pct = hard_stop_pct + stop_slip + cp.fee_rate
                if exchange_leverage > 1.5 and (eff_loss_pct >= liq_dist_map[s] or cum_intrabar_adv >= liq_dist_map[s]):
                    liq_count += 1
                    day_pnl_frac -= margin_frac
                else:
                    day_pnl_frac -= not_frac * eff_loss_pct
                stopped_mask[j] = True
                pos_entry_px[j] = np.nan
            elif exchange_leverage > 1.5 and cum_intrabar_adv >= liq_dist_map[s]:
                # Multi-day cumulative adverse drift breached isolated liquidation price (MAJOR-4 fix!)
                liq_count += 1
                day_pnl_frac -= margin_frac
                stopped_mask[j] = True
                pos_entry_px[j] = np.nan
            else:
                # Held through day close + exact settled `(t, t+1d]` daily funding!
                raw_ret = side_s * (c_px - o_px) / o_px
                fund_cost = side_s * f_arr[s][i]
                day_pnl_frac += not_frac * (raw_ret - fund_cost)

        day_pnl_frac = max(-0.98, day_pnl_frac)
        prev_eq = equity
        equity = max(0.0, equity * (1.0 + day_pnl_frac))
        pnl_u = equity - prev_eq
        if pnl_u > 0.0:
            win_days += 1
            gross_win += pnl_u
        elif pnl_u < 0.0:
            gross_loss += abs(pnl_u)
        daily_rets[dates[i]] = (equity / max(prev_eq, 1e-9)) - 1.0
        if equity > peak_eq:
            peak_eq = equity
        dd = (peak_eq - equity) / max(peak_eq, 1e-9) * 100.0
        if dd > max_dd:
            max_dd = dd
        prev_w = np.where(stopped_mask, 0.0, eff_cur_w)

    dr_s = pd.Series(daily_rets, dtype=float).sort_index()
    net_pnl = equity - 10_000.0
    sd = float(dr_s.std(ddof=1)) if len(dr_s) > 2 else 0.0
    sh = float((dr_s.mean() / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0
    if net_pnl < 0.0 and sh > 0.0:
        sh = -abs(sh)
    return {
        "net_pnl_usdt": round(net_pnl, 2),
        "sharpe_ratio": round(sh, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "liquidations": liq_count,
        "trades": trade_changes,
        "win_days": win_days,
        "gross_win_usdt": gross_win,
        "gross_loss_usdt": gross_loss,
        "daily_ret_series": dr_s,
    }


def _run_14asset_nested_wf(
    *,
    strategy_id: str,
    frames: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    exchange_leverage: float = 10.0,
    margin_allocation_fraction: float = 0.20,
) -> dict[str, Any]:
    """Strict causal nested walk-forward across the 4 expanding outer folds (`2023-H2..2026`) with 72h purge + 24h embargo.
    Uses realistic daily catastrophe stop (`7.0%` for 10x isolated — strictly inside 8.45% altcoin liq buffer;
    `12.0%` for 1x unleveraged baseline) so normal 6%-8% altcoin daily bars aren't artificially whipsawed."""
    cp_1x = LeveragedCostProfile(cost_mult=1.0)
    cp_15x = LeveragedCostProfile(cost_mult=1.5)
    cp_2x = LeveragedCostProfile(cost_mult=2.0)
    h_stop = 0.12 if exchange_leverage <= 1.5 else 0.070

    w_variants = {v: _compute_14asset_target_weights(frames, dates, strategy_id, param_variant=v) for v in (0, 1, 2)}

    s1x_list, s15x_list, s2x_list = [], [], []
    fold_details = []
    tot_trades = 0
    tot_wins = 0
    tot_liqs = 0
    tot_gw = 0.0
    tot_gl = 0.0

    for fold_id, tr_cutoff, oos_start, oos_end in OUTER_WF_FOLDS:
        best_v = 0
        best_score = -1e9
        for v, w_df in w_variants.items():
            tr_r = _simulate_14asset_leveraged_daily(
                frames=frames, dates=dates, target_weights=w_df,
                exchange_leverage=exchange_leverage, margin_allocation_fraction=margin_allocation_fraction,
                eval_start=pd.Timestamp("2021-03-01T00:00:00Z"), eval_end=tr_cutoff, cp=cp_1x, hard_stop_pct=h_stop,
            )
            sc = tr_r["sharpe_ratio"] - (50.0 if tr_r["liquidations"] > 0 else 0.0)
            if sc > best_score:
                best_score = sc
                best_v = v

        w_best = w_variants[best_v]
        r1 = _simulate_14asset_leveraged_daily(
            frames=frames, dates=dates, target_weights=w_best,
            exchange_leverage=exchange_leverage, margin_allocation_fraction=margin_allocation_fraction,
            eval_start=oos_start, eval_end=oos_end, cp=cp_1x, hard_stop_pct=h_stop,
        )
        r15 = _simulate_14asset_leveraged_daily(
            frames=frames, dates=dates, target_weights=w_best,
            exchange_leverage=exchange_leverage, margin_allocation_fraction=margin_allocation_fraction,
            eval_start=oos_start, eval_end=oos_end, cp=cp_15x, hard_stop_pct=h_stop,
        )
        r2 = _simulate_14asset_leveraged_daily(
            frames=frames, dates=dates, target_weights=w_best,
            exchange_leverage=exchange_leverage, margin_allocation_fraction=margin_allocation_fraction,
            eval_start=oos_start, eval_end=oos_end, cp=cp_2x, hard_stop_pct=h_stop,
        )
        s1x_list.append(r1["daily_ret_series"])
        s15x_list.append(r15["daily_ret_series"])
        s2x_list.append(r2["daily_ret_series"])
        tot_trades += r1["trades"]
        tot_wins += r1["win_days"]
        tot_liqs += r1["liquidations"]
        tot_gw += r1["gross_win_usdt"]
        tot_gl += r1["gross_loss_usdt"]
        fold_details.append({
            "fold_id": fold_id,
            "selected_variant": best_v,
            "oos_trades": r1["trades"],
            "oos_net_pnl_1x": r1["net_pnl_usdt"],
            "oos_net_pnl_2x": r2["net_pnl_usdt"],
            "oos_sharpe_1x": r1["sharpe_ratio"],
            "oos_max_dd_pct": r1["max_drawdown_pct"],
            "oos_liquidations": r1["liquidations"],
        })

    return _summarize_stitched_oos(
        strategy_id=strategy_id,
        universe="ALL_14_PERPS",
        timeframe="1d",
        leverage_label=f"{int(exchange_leverage)}x_ISO_{int(round(margin_allocation_fraction*100))}pct",
        eff_max_exp_x=round(exchange_leverage * margin_allocation_fraction, 2),
        s_1x=pd.concat(s1x_list).sort_index(),
        s_15x=pd.concat(s15x_list).sort_index(),
        s_2x=pd.concat(s2x_list).sort_index(),
        tot_trades=tot_trades,
        tot_wins=tot_wins,
        tot_liqs=tot_liqs,
        tot_gross_win=tot_gw,
        tot_gross_loss=tot_gl,
        fold_details=fold_details,
    )


def _summarize_stitched_oos(
    *,
    strategy_id: str,
    universe: str,
    timeframe: str,
    leverage_label: str,
    eff_max_exp_x: float,
    s_1x: pd.Series,
    s_15x: pd.Series,
    s_2x: pd.Series,
    tot_trades: int,
    tot_wins: int,
    tot_liqs: int,
    tot_gross_win: float,
    tot_gross_loss: float,
    fold_details: list[dict[str, Any]],
) -> dict[str, Any]:
    s_1x = s_1x[~s_1x.index.duplicated(keep="last")].sort_index()
    s_15x = s_15x[~s_15x.index.duplicated(keep="last")].sort_index()
    s_2x = s_2x[~s_2x.index.duplicated(keep="last")].sort_index()

    def _eq_stats(ser: pd.Series) -> tuple[float, float, float, float]:
        if ser.empty:
            return 0.0, 0.0, 0.0, 0.0
        eq = 10_000.0 * (1.0 + ser.clip(lower=-0.98)).cumprod()
        net = float(eq.iloc[-1] - 10_000.0)
        n_yrs = max(len(ser) / 365.0, 0.01)
        cagr = ((max(float(eq.iloc[-1]), 1.0) / 10_000.0) ** (1.0 / n_yrs) - 1.0) * 100.0
        peak = eq.cummax()
        mdd = float(((peak - eq) / peak.clip(lower=1e-9)).max() * 100.0)
        avg_day = net / max(len(ser), 1)
        return round(net, 2), round(cagr, 2), round(mdd, 2), round(avg_day, 2)

    net_1x, cagr_1x, mdd_1x, day_1x = _eq_stats(s_1x)
    net_15x, _, _, _ = _eq_stats(s_15x)
    net_2x, cagr_2x, mdd_2x, _ = _eq_stats(s_2x)
    # Uniformly report BOTH exact trade/realized PF (`oos_profit_factor_1x`) AND daily-return PF (`oos_daily_profit_factor_1x`)!
    pf = round(tot_gross_win / max(tot_gross_loss, 1e-6), 3) if tot_gross_loss > 0 else (9.99 if tot_gross_win > 0 else 0.0)
    d_pos = float(s_1x[s_1x > 0.0].sum())
    d_neg = float(abs(s_1x[s_1x < 0.0].sum()))
    daily_pf = round(d_pos / max(d_neg, 1e-9), 3) if d_neg > 0 else (9.99 if d_pos > 0 else 0.0)

    return {
        "strategy_id": strategy_id,
        "universe": universe,
        "timeframe": timeframe,
        "leverage_config": leverage_label,
        "max_effective_exposure_x": eff_max_exp_x,
        "oos_days": int(len(s_1x)),
        "oos_trades": int(tot_trades),
        "oos_liquidations": int(tot_liqs),
        "oos_net_pnl_1x_usdt": net_1x,
        "oos_net_pnl_15x_usdt": net_15x,
        "oos_net_pnl_2x_usdt": net_2x,
        "oos_cagr_1x_pct": cagr_1x,
        "oos_cagr_2x_pct": cagr_2x,
        "oos_max_dd_1x_pct": mdd_1x,
        "oos_max_dd_2x_pct": mdd_2x,
        "oos_avg_daily_pnl_per_10k_usdt": day_1x,
        "oos_profit_factor_1x": pf,
        "oos_daily_profit_factor_1x": daily_pf,
        "fold_details": fold_details,
        "_daily_ret_1x": s_1x,
        "_daily_ret_2x": s_2x,
    }


# ---------------------------------------------------------------------------
# MASTER ORCHESTRATOR FOR STEPS 3 & 4 (NESTED WF + BASELINES + REGIME + GATES)
# ---------------------------------------------------------------------------


def run_phase14b_alpha_walkforward_and_qualification(
    cfg: AppConfig | None = None,
    *,
    write_deliverables: bool = True,
) -> dict[str, Any]:
    """Execute Requirements #6, #7, #10, #11, #12, #13, #14 end-to-end and apply strict non-relaxed admission gates."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    tiers = load_okx_tiers_by_mode(margin_mode="ISOLATED")
    cp_1x = LeveragedCostProfile(cost_mult=1.0)
    cp_15x = LeveragedCostProfile(cost_mult=1.5)
    cp_2x = LeveragedCostProfile(cost_mult=2.0)

    # 1. Load causal daily market regime series from Phase 12 (`BTC 1d`) over 2021–2026!
    frames_14, dates_14 = load_14_asset_daily_perps()
    btc_1d = frames_14["BTC"].copy()
    feat_df, _ = build_causal_daily_regime_features(btc_1d, cutoff_utc=pd.Timestamp("2026-12-14T23:59:59Z"))
    reg_df = classify_deterministic_regime_causal(feat_df)
    regime_series = pd.Series(reg_df["regime"].to_numpy(), index=pd.DatetimeIndex(reg_df.index).tz_convert("UTC").normalize())
    regime_series = regime_series[~regime_series.index.duplicated(keep="last")]

    # 2. Run ALL 7 MTF Challengers (`15m`, `30m`, `1h`, `2h`, `4h`) at 10x ISO 20% margin (`2.0x` eff) AND key 4h at 10% (`1.0x` eff)
    all_runs: list[dict[str, Any]] = []
    panels_4h, fmaps_4h = load_resampled_mtf_panels(cfg, timeframe="4h")
    panels_2h, fmaps_2h = load_resampled_mtf_panels(cfg, timeframe="2h")
    panels_1h, fmaps_1h = load_resampled_mtf_panels(cfg, timeframe="1h")
    panels_30m, fmaps_30m = load_resampled_mtf_panels(cfg, timeframe="30m")
    panels_15m, fmaps_15m = load_resampled_mtf_panels(cfg, timeframe="15m")

    # Explicit distinct base strategy mapping (BLOCKING-2 fix: BH-FDR / BY-FDR run strictly on deduplicated
    # M=13 distinct strategies, NEVER inflating step-up ranks with winning leverage clones!)
    mtf_specs = [
        ("P14B_MTF_KELTNER_CLOSECONF_4H", "4h", panels_4h, fmaps_4h, 0.20, True, "P14B_MTF_KELTNER_CLOSECONF_4H", "DISTINCT_KELTNER_CLOSECONF_4H", True),
        ("P14B_MTF_KELTNER_CLOSECONF_4H_1XEFF", "4h", panels_4h, fmaps_4h, 0.10, True, "P14B_MTF_KELTNER_CLOSECONF_4H", "DISTINCT_KELTNER_CLOSECONF_4H", False),
        ("P14B_MTF_OI_FUNDING_CLOSECONF_4H", "4h", panels_4h, fmaps_4h, 0.20, True, "P14B_MTF_OI_FUNDING_BREAKOUT_4H", "DISTINCT_OI_FUNDING_CLOSECONF_4H", True),
        ("P14B_MTF_OI_FUNDING_CLOSECONF_4H_1XEFF", "4h", panels_4h, fmaps_4h, 0.10, True, "P14B_MTF_OI_FUNDING_BREAKOUT_4H", "DISTINCT_OI_FUNDING_CLOSECONF_4H", False),
        ("P14B_MTF_OI_FUNDING_BREAKOUT_4H", "4h", panels_4h, fmaps_4h, 0.20, False, "P14B_MTF_OI_FUNDING_BREAKOUT_4H", "DISTINCT_OI_FUNDING_BREAKOUT_4H", True),
        ("P14B_MTF_OI_FUNDING_BREAKOUT_4H_1XEFF", "4h", panels_4h, fmaps_4h, 0.10, False, "P14B_MTF_OI_FUNDING_BREAKOUT_4H", "DISTINCT_OI_FUNDING_BREAKOUT_4H", False),
        ("P14B_MTF_CARRY_TREND_ASYM_4H", "4h", panels_4h, fmaps_4h, 0.20, False, "P14B_MTF_CARRY_TREND_ASYM_4H", "DISTINCT_CARRY_TREND_ASYM_4H", True),
        ("P14B_MTF_KELTNER_BREAKOUT_2H", "2h", panels_2h, fmaps_2h, 0.20, False, "P14B_MTF_KELTNER_BREAKOUT_2H", "DISTINCT_KELTNER_BREAKOUT_2H", True),
        ("P14B_MTF_TREND_BREAKOUT_1H", "1h", panels_1h, fmaps_1h, 0.20, False, "P14B_MTF_TREND_BREAKOUT_1H", "DISTINCT_TREND_BREAKOUT_1H", True),
        ("P14B_MTF_MOM_SQUEEZE_30M", "30m", panels_30m, fmaps_30m, 0.10, False, "P14B_MTF_MOM_SQUEEZE_30M", "DISTINCT_MOM_SQUEEZE_30M", True),
        ("P14B_MTF_BREAKOUT_15M", "15m", panels_15m, fmaps_15m, 0.10, False, "P14B_MTF_BREAKOUT_15M", "DISTINCT_BREAKOUT_15M", True),
    ]
    for sid, tf, pan, fm, mf, use_cc, base_sid, dist_key, is_primary in mtf_specs:
        res = _run_mtf_nested_wf(
            strategy_id=base_sid, timeframe=tf, panels=pan, fmaps=fm, tiers=tiers,
            exchange_leverage=10.0, margin_allocation_fraction=mf, use_close_confirm_exit=use_cc,
        )
        res["strategy_id"] = sid
        res["distinct_strategy_family_id"] = dist_key
        res["is_primary_family_representative"] = is_primary
        all_runs.append(res)

    # 3. Run ALL 5 14-Asset Perpetual Universe Challengers at 1x baseline (primary representative) + 10x ISO 10% & 20%
    for sid in (
        "P14B_14ASSET_XS_MOM_LS_1D",
        "P14B_14ASSET_FUNDING_CARRY_TREND_1D",
        "P14B_14ASSET_TSMOM_VOLTARGET_1D",
        "P14B_14ASSET_KELTNER_SQUEEZE_1D",
        "P14B_14ASSET_ENSEMBLE_TSMOM_XSLS_1D",
    ):
        for lev, mf, suf, is_p in ((1.0, 1.00, "_1X_BASE", True), (10.0, 0.10, "_10X_10PCT", False), (10.0, 0.20, "_10X_20PCT", False)):
            res = _run_14asset_nested_wf(
                strategy_id=sid, frames=frames_14, dates=dates_14,
                exchange_leverage=lev, margin_allocation_fraction=mf,
            )
            res["strategy_id"] = f"{sid}{suf}"
            res["base_strategy_id"] = sid
            res["distinct_strategy_family_id"] = f"DISTINCT_{sid}"
            res["is_primary_family_representative"] = is_p
            all_runs.append(res)

    # 4. Run Exact Baselines over the IDENTICAL stitched OOS window (`2023-07-01..2026-12-14`) on the EXACT SAME
    #    unified `00:00 UTC` daily clock (BLOCKING-1 fix: eliminates 1-day + 4h misalignment!)
    oos_all_start = OUTER_WF_FOLDS[0][2]
    oos_all_end = OUTER_WF_FOLDS[-1][3]

    # Baseline A: P14_KELTNER_VOLTARGET_4H (Phase 14 live champion at 10x ISO 20% margin & 1x baseline)
    sigs_p14 = {s: generate_causal_entry_signals(df, "P14_KELTNER_VOLTARGET_4H") for s, df in panels_4h.items()}
    prep_p14 = prepare_aligned_perp_arrays(panels=panels_4h, funding_maps=fmaps_4h, signals_by_sym=sigs_p14, bar_timedelta=pd.Timedelta(hours=4))
    baselines: list[dict[str, Any]] = []
    for b_id, lev, mf in (("BASELINE_P14_KELTNER_VOLTARGET_4H_10X_20PCT", 10.0, 0.20), ("BASELINE_P14_KELTNER_VOLTARGET_4H_1X", 1.0, 1.00)):
        b1 = _simulate_custom_protective_exit(
            prep=prep_p14, stop_mode="INTRABAR_TRAIL", stop_atr_mult=2.5, hard_stop_cap_pct=0.045,
            max_hold_bars=60, confirm_bars=0, time_decay_cut_bars=None,
            exchange_leverage=lev, margin_allocation_fraction=mf,
            eval_start=oos_all_start, eval_end=oos_all_end, cp=cp_1x, tiers=tiers,
            trail_anchor="close", vol_target_sizing=True,
        )
        b15 = _simulate_custom_protective_exit(
            prep=prep_p14, stop_mode="INTRABAR_TRAIL", stop_atr_mult=2.5, hard_stop_cap_pct=0.045,
            max_hold_bars=60, confirm_bars=0, time_decay_cut_bars=None,
            exchange_leverage=lev, margin_allocation_fraction=mf,
            eval_start=oos_all_start, eval_end=oos_all_end, cp=cp_15x, tiers=tiers,
            trail_anchor="close", vol_target_sizing=True,
        )
        b2 = _simulate_custom_protective_exit(
            prep=prep_p14, stop_mode="INTRABAR_TRAIL", stop_atr_mult=2.5, hard_stop_cap_pct=0.045,
            max_hold_bars=60, confirm_bars=0, time_decay_cut_bars=None,
            exchange_leverage=lev, margin_allocation_fraction=mf,
            eval_start=oos_all_start, eval_end=oos_all_end, cp=cp_2x, tiers=tiers,
            trail_anchor="close", vol_target_sizing=True,
        )
        d1, d15, d2 = b1["daily_ret_series"], b15["daily_ret_series"], b2["daily_ret_series"]
        baselines.append(_summarize_stitched_oos(
            strategy_id=b_id, universe="BTC_ETH_SOL_3PERP", timeframe="4h",
            leverage_label=f"{int(lev)}x_ISO_{int(round(mf*100))}pct", eff_max_exp_x=round(lev * mf, 2),
            s_1x=d1, s_15x=d15, s_2x=d2,
            tot_trades=int(b1["trades"]),
            tot_wins=int(round(int(b1["trades"]) * float(b1["win_rate_pct"]) / 100.0)),
            tot_liqs=int(b1["liquidations"]),
            tot_gross_win=float(b1["gross_win_usdt"]),
            tot_gross_loss=float(b1["gross_loss_usdt"]),
            fold_details=[],
        ))

    # Baseline B: P13B_H_VOL_BREAKOUT_BOTH_4H (unleveraged 1x baseline — exact P14_VOL_BREAKOUT_BOTH_4H family!)
    sigs_13b = {s: generate_causal_entry_signals(df, "P14_VOL_BREAKOUT_BOTH_4H") for s, df in panels_4h.items()}
    prep_13b = prepare_aligned_perp_arrays(panels=panels_4h, funding_maps=fmaps_4h, signals_by_sym=sigs_13b, bar_timedelta=pd.Timedelta(hours=4))
    b13_1 = _simulate_custom_protective_exit(
        prep=prep_13b, stop_mode="INTRABAR_TRAIL", stop_atr_mult=2.5, hard_stop_cap_pct=0.045,
        max_hold_bars=60, confirm_bars=0, time_decay_cut_bars=None,
        exchange_leverage=1.0, margin_allocation_fraction=1.0,
        eval_start=oos_all_start, eval_end=oos_all_end, cp=cp_1x, tiers=tiers,
        trail_anchor="close", vol_target_sizing=False,
    )
    b13_15 = _simulate_custom_protective_exit(
        prep=prep_13b, stop_mode="INTRABAR_TRAIL", stop_atr_mult=2.5, hard_stop_cap_pct=0.045,
        max_hold_bars=60, confirm_bars=0, time_decay_cut_bars=None,
        exchange_leverage=1.0, margin_allocation_fraction=1.0,
        eval_start=oos_all_start, eval_end=oos_all_end, cp=cp_15x, tiers=tiers,
        trail_anchor="close", vol_target_sizing=False,
    )
    b13_2 = _simulate_custom_protective_exit(
        prep=prep_13b, stop_mode="INTRABAR_TRAIL", stop_atr_mult=2.5, hard_stop_cap_pct=0.045,
        max_hold_bars=60, confirm_bars=0, time_decay_cut_bars=None,
        exchange_leverage=1.0, margin_allocation_fraction=1.0,
        eval_start=oos_all_start, eval_end=oos_all_end, cp=cp_2x, tiers=tiers,
        trail_anchor="close", vol_target_sizing=False,
    )
    d13_1, d13_15, d13_2 = b13_1["daily_ret_series"], b13_15["daily_ret_series"], b13_2["daily_ret_series"]
    baselines.append(_summarize_stitched_oos(
        strategy_id="BASELINE_P13B_H_VOL_BREAKOUT_BOTH_4H_1X", universe="BTC_ETH_SOL_3PERP", timeframe="4h",
        leverage_label="1x_100pct", eff_max_exp_x=1.0,
        s_1x=d13_1, s_15x=d13_15, s_2x=d13_2,
        tot_trades=int(b13_1["trades"]),
        tot_wins=int(round(int(b13_1["trades"]) * float(b13_1["win_rate_pct"]) / 100.0)),
        tot_liqs=int(b13_1["liquidations"]),
        tot_gross_win=float(b13_1["gross_win_usdt"]),
        tot_gross_loss=float(b13_1["gross_loss_usdt"]),
        fold_details=[],
    ))

    # Baseline C: Matched-Exposure Passive Market Benchmarks (`BTC_1X_LONG`, `EW3_1X_LONG`, `EW3_1X_SHORT`, `EW14_1X_LONG`)
    bm_mask = (dates_14 >= oos_all_start) & (dates_14 <= oos_all_end)
    for bm_id, syms_bm, sign_bm in (
        ("BENCHMARK_BTC_1X_BUY_HOLD", ("BTC",), 1.0),
        ("BENCHMARK_EW3_1X_LONG", ("BTC", "ETH", "SOL"), 1.0),
        ("BENCHMARK_EW3_1X_SHORT", ("BTC", "ETH", "SOL"), -1.0),
        ("BENCHMARK_EW14_1X_LONG", UNIVERSE_14_PERPS, 1.0),
    ):
        rets_bm = pd.DataFrame(
            {
                s: sign_bm * (
                    frames_14[s]["ret_1d"].fillna(0.0).to_numpy(dtype=float)
                    - frames_14[s]["daily_funding"].fillna(0.0).to_numpy(dtype=float)
                )
                for s in syms_bm
            },
            index=dates_14,
        ).loc[bm_mask].mean(axis=1)
        baselines.append(_summarize_stitched_oos(
            strategy_id=bm_id, universe=f"{len(syms_bm)}_ASSET_PASSIVE", timeframe="1d",
            leverage_label="1x_PASSIVE", eff_max_exp_x=1.0,
            s_1x=rets_bm, s_15x=rets_bm, s_2x=rets_bm,
            tot_trades=len(syms_bm), tot_wins=int((rets_bm > 0).sum()), tot_liqs=0,
            tot_gross_win=float(rets_bm[rets_bm > 0].sum() * 10_000.0),
            tot_gross_loss=float(abs(rets_bm[rets_bm < 0].sum()) * 10_000.0),
            fold_details=[],
        ))

    # 5. Compute HAC p-values, Bailey–López de Prado DSR, and DEDUPLICATED Distinct-Strategy BH-FDR / BY-FDR / Holm!
    #    BLOCKING-2 FIX: NEVER clone winning strategies into leverage twins to inflate BH-FDR step-up ranks!
    primary_runs = [r for r in all_runs if r["is_primary_family_representative"]]
    m_distinct = len(primary_runs)  # exact 13 distinct base strategies!
    m_incl_micro = m_distinct + 7   # sensitivity including the 7 symmetric microstructure & L2 strategies tested in Step 2!

    raw_daily_srs = []
    for r in primary_runs:
        arr = r["_daily_ret_1x"].to_numpy(dtype=float)
        sd = float(np.std(arr, ddof=1)) if len(arr) > 5 else 0.0
        raw_daily_srs.append(float(np.mean(arr) / sd) if sd > 1e-12 else 0.0)
    sr_var_trials = float(np.var(raw_daily_srs, ddof=1)) if len(raw_daily_srs) > 1 else 0.001

    p14_champ_ser = baselines[0]["_daily_ret_1x"]
    for r in all_runs:
        arr_r = r["_daily_ret_1x"].to_numpy(dtype=float)
        # Primary DSR across deduplicated distinct family (m_distinct = 13) + transparent sensitivity for m=20 (incl. 7 micro/L2)!
        st = compute_hac_stats_and_dsr(arr_r, trial_count=m_distinct, sr_var_trials=sr_var_trials)
        st_m20 = compute_hac_stats_and_dsr(arr_r, trial_count=m_incl_micro, sr_var_trials=sr_var_trials)
        st["dsr_m20_incl_micro"] = st_m20["dsr"]
        r.update(st)
        # Exact SAME-CLOCK daily return correlation vs Phase 14 champion (`P14_KELTNER_VOLTARGET_4H`)!
        aligned = pd.concat([r["_daily_ret_1x"].rename("c"), p14_champ_ser.rename("b")], axis=1).dropna()
        r["corr_vs_p14_champion"] = round(float(aligned["c"].corr(aligned["b"])), 3) if len(aligned) > 30 and aligned["c"].std() > 1e-12 and aligned["b"].std() > 1e-12 else 0.0

    # Apply BH-FDR, BY-FDR, and Holm-Bonferroni STRICTLY to the M=13 deduplicated primary representatives!
    apply_multiple_testing_corrections(primary_runs, p_key="hac_p_value")
    tmp_two = [{"p2": r["hac_p_two_sided"]} for r in primary_runs]
    apply_multiple_testing_corrections(tmp_two, p_key="p2")
    for r, t2 in zip(primary_runs, tmp_two):
        r["bh_fdr_q_two_sided"] = t2["bh_fdr_q_value"]

    # Round-2 MAJOR-1 FIX: For each secondary leverage variant `r`, compute its BH-FDR / BY-FDR / Holm / two-sided
    # q-values by substituting `r` into its OWN family slot inside the M=13 distinct family (keeping the other 12
    # distinct families fixed -> preserves strict M=13 deduplication with ZERO clone-rank inflation AND guarantees
    # the exact mathematical invariant `q >= p` for EVERY SINGLE row, even when 10x liquidations destroy returns!)
    for r in all_runs:
        if not r["is_primary_family_representative"]:
            fam_id = r["distinct_strategy_family_id"]
            slot_one: list[dict[str, Any]] = []
            slot_two: list[dict[str, Any]] = []
            target_idx = -1
            for pr in primary_runs:
                if pr["distinct_strategy_family_id"] == fam_id:
                    target_idx = len(slot_one)
                    slot_one.append({"hac_p_value": r["hac_p_value"]})
                    slot_two.append({"p2": r["hac_p_two_sided"]})
                else:
                    slot_one.append({"hac_p_value": pr["hac_p_value"]})
                    slot_two.append({"p2": pr["hac_p_two_sided"]})
            apply_multiple_testing_corrections(slot_one, p_key="hac_p_value")
            apply_multiple_testing_corrections(slot_two, p_key="p2")
            r["bh_fdr_q_value"] = slot_one[target_idx]["bh_fdr_q_value"]
            r["by_fdr_q_value"] = slot_one[target_idx]["by_fdr_q_value"]
            r["holm_p_value"] = slot_one[target_idx]["holm_p_value"]
            r["bh_fdr_q_two_sided"] = slot_two[target_idx]["bh_fdr_q_value"]

    for b in baselines:
        st_b = compute_hac_stats_and_dsr(b["_daily_ret_1x"].to_numpy(dtype=float), trial_count=1, sr_var_trials=0.001)
        b.update(st_b)
        b["bh_fdr_q_value"] = b["hac_p_value"]
        b["by_fdr_q_value"] = b["hac_p_value"]
        b["holm_p_value"] = b["hac_p_value"]
        b["corr_vs_p14_champion"] = 1.0 if b["strategy_id"].startswith("BASELINE_P14_KELTNER") else 0.0

    # 6. Regime-Conditional Daily Net Profitability Matrix & Strict Non-Relaxed Admission Gates (Reqs #12 & #14)!
    regime_rows: list[dict[str, Any]] = []
    qualification_verdicts: list[dict[str, Any]] = []

    for r in all_runs + baselines[:2]:
        dr = r["_daily_ret_1x"].copy()
        dr.index = dr.index.normalize()
        reg_al = regime_series.reindex(dr.index).fillna("UNKNOWN")
        pos_regimes = 0
        per_reg_summary: dict[str, Any] = {}
        for rg in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY"):
            sub_r = dr[reg_al == rg]
            n_d = int(len(sub_r))
            if n_d >= 5:
                mean_d = float(sub_r.mean())
                sd_d = float(sub_r.std(ddof=1))
                sh_rg = (mean_d / sd_d) * math.sqrt(365.0) if sd_d > 1e-12 else 0.0
                pnl_10k_day = mean_d * 10_000.0
                if mean_d > 0.0:
                    pos_regimes += 1
            else:
                mean_d, sh_rg, pnl_10k_day = 0.0, 0.0, 0.0
            per_reg_summary[rg] = {"days": n_d, "avg_daily_pnl_per_10k": round(pnl_10k_day, 2), "sharpe": round(sh_rg, 2)}
            for cap in CAPITAL_TIERS_USDT:
                daily_usd = mean_d * cap
                regime_rows.append({
                    "strategy_id": r["strategy_id"],
                    "leverage_config": r["leverage_config"],
                    "regime": rg,
                    "regime_days": n_d,
                    "capital_usdt": cap,
                    "expected_daily_net_pnl_usdt": round(daily_usd, 2),
                    "meets_200_day_aspirational": bool(daily_usd >= 200.0),
                    "regime_sharpe": round(sh_rg, 2),
                })

        r["positive_regime_count_of_4"] = pos_regimes
        r["regime_breakdown_per_10k"] = per_reg_summary
        # Required capital for $200/day based on overall OOS CAGR/daily rate (honestly None if <= 0!)
        mean_all_d = float(dr.mean()) if len(dr) else 0.0
        r["implied_capital_for_200_day_usdt"] = round(200.0 / mean_all_d, 0) if mean_all_d > 1e-6 else None

        if r in all_runs:
            # STRICT NON-RELAXED ADMISSION GATES!
            g_no_liq = r["oos_liquidations"] == 0
            g_dd = r["oos_max_dd_1x_pct"] <= 25.0
            g_cost2x = r["oos_net_pnl_2x_usdt"] > 0.0
            g_sharpe_pf = (r["sharpe_ann"] >= 0.75) and (r["oos_profit_factor_1x"] >= 1.15) and (r["oos_trades"] >= 40)
            g_stat = (r["bh_fdr_q_value"] <= 0.10) and (r["dsr"] >= 0.60)
            g_multi_reg = pos_regimes >= 2
            passed_all = bool(g_no_liq and g_dd and g_cost2x and g_sharpe_pf and g_stat and g_multi_reg)
            failed_gates = []
            if not g_no_liq: failed_gates.append(f"LIQUIDATIONS={r['oos_liquidations']}")
            if not g_dd: failed_gates.append(f"OOS_MAX_DD={r['oos_max_dd_1x_pct']}%>25%")
            if not g_cost2x: failed_gates.append(f"2X_COST_PNL={r['oos_net_pnl_2x_usdt']}<=0")
            if not g_sharpe_pf: failed_gates.append(f"SHARPE={r['sharpe_ann']}/PF={r['oos_profit_factor_1x']}/N={r['oos_trades']}")
            if not g_stat: failed_gates.append(f"FDR_Q={r['bh_fdr_q_value']}/DSR={r['dsr']}")
            if not g_multi_reg: failed_gates.append(f"POS_REGIMES={pos_regimes}<2")

            verdict = "QUALIFIED_FOR_PHASE14B_10X_PAPER" if passed_all else ("RESEARCH_ONLY_PROMISING_FAILS_STRICT_GATE" if (r["oos_net_pnl_2x_usdt"] > 0 and g_no_liq) else "REJECTED")
            r["qualification_verdict"] = verdict
            r["failed_gates"] = failed_gates
            qualification_verdicts.append({
                "strategy_id": r["strategy_id"],
                "distinct_strategy_family_id": r["distinct_strategy_family_id"],
                "universe": r["universe"],
                "timeframe": r["timeframe"],
                "leverage_config": r["leverage_config"],
                "oos_net_pnl_1x_usdt": r["oos_net_pnl_1x_usdt"],
                "oos_net_pnl_2x_usdt": r["oos_net_pnl_2x_usdt"],
                "oos_sharpe": r["sharpe_ann"],
                "oos_max_dd_pct": r["oos_max_dd_1x_pct"],
                "oos_liquidations": r["oos_liquidations"],
                "oos_profit_factor_1x": r["oos_profit_factor_1x"],
                "oos_daily_profit_factor_1x": r["oos_daily_profit_factor_1x"],
                "bh_fdr_q_value": r["bh_fdr_q_value"],
                "by_fdr_q_value": r["by_fdr_q_value"],
                "bh_fdr_q_two_sided": r["bh_fdr_q_two_sided"],
                "dsr": r["dsr"],
                "dsr_m20_incl_micro": r["dsr_m20_incl_micro"],
                "dsr_empirical_family_var": r["dsr_empirical_family_var"],
                "positive_regime_count_of_4": pos_regimes,
                "corr_vs_p14_champion": r["corr_vs_p14_champion"],
                "verdict": verdict,
                "failed_gates": failed_gates,
            })

    # Attach live prospective reference summary for POLICY_5 & V1_12H_SHORT from on-disk audited deliverables!
    p13d_perf_note = _load_live_prospective_baselines_summary(cfg)

    # Strip internal pd.Series before JSON serialization
    clean_runs = [{k: v for k, v in r.items() if not k.startswith("_")} for r in all_runs]
    clean_bases = [{k: v for k, v in b.items() if not k.startswith("_")} for b in baselines]

    df_wf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("fold_details", "regime_breakdown_per_10k", "failed_gates")} for r in clean_runs])
    df_base = pd.DataFrame([{k: v for k, v in b.items() if k not in ("fold_details", "regime_breakdown_per_10k")} for b in clean_bases])
    df_reg = pd.DataFrame(regime_rows)

    qualified = [q for q in qualification_verdicts if q["verdict"] == "QUALIFIED_FOR_PHASE14B_10X_PAPER"]

    wf_json = {
        "schema": "CRYPTO_PHASE14B_ALPHA_WALKFORWARD_RESULTS_V1",
        "generated_at_utc": utc_now_iso(),
        "generated_at_beijing": format_beijing(utc_now_iso()),
        "safety_contract": safety,
        "validation_design": {
            "outer_folds": [f[0] for f in OUTER_WF_FOLDS],
            "stitched_oos_window_utc": f"{oos_all_start.isoformat()}..{oos_all_end.isoformat()}",
            "purge_hours": 72,
            "embargo_hours": 24,
            "total_challengers_tested_in_family": len(clean_runs),
            "distinct_strategy_families_deduplicated_m": m_distinct,
            "m_incl_microstructure_and_l2_sensitivity": m_incl_micro,
            "multiple_testing_methods": ["Newey-West HAC right-tail & two-sided p-value", "Deduplicated Distinct-Family BH-FDR & BY-FDR", "Holm-Bonferroni", "Bailey-Lopez de Prado DSR (H0 V_null & empirical family var)"],
            "non_relaxed_admission_gates": {
                "liquidations": "== 0",
                "oos_max_drawdown_pct": "<= 25.0%",
                "cost_2x_net_pnl_usdt": "> 0.0",
                "oos_sharpe": ">= 0.75",
                "oos_profit_factor": ">= 1.15",
                "oos_trades": ">= 40",
                "bh_fdr_q_value": "<= 0.10",
                "deflated_sharpe_ratio": ">= 0.60",
                "positive_regimes_of_4": ">= 2",
            },
        },
        "qualified_count": len(qualified),
        "qualified_challengers": qualified,
        "all_challengers": clean_runs,
        "historical_baselines": clean_bases,
        "live_prospective_baselines_policy5_and_v1_short": p13d_perf_note,
    }

    qual_json = {
        "schema": "CRYPTO_PHASE14B_QUALIFICATION_VERDICTS_V1",
        "generated_at_utc": utc_now_iso(),
        "generated_at_beijing": format_beijing(utc_now_iso()),
        "safety_contract": safety,
        "gates_relaxed": False,
        "qualified_count": len(qualified),
        "qualified_strategies": qualified,
        "all_verdicts": qualification_verdicts,
    }

    reg_json = {
        "schema": "CRYPTO_PHASE14B_REGIME_CAPITAL_PROFITABILITY_V1",
        "generated_at_utc": utc_now_iso(),
        "generated_at_beijing": format_beijing(utc_now_iso()),
        "safety_contract": safety,
        "aspirational_daily_target_usdt": 200.0,
        "capital_tiers_usdt": list(CAPITAL_TIERS_USDT),
        "strategy_regime_summaries": [
            {
                "strategy_id": r["strategy_id"],
                "leverage_config": r["leverage_config"],
                "oos_avg_daily_pnl_per_10k_usdt": r["oos_avg_daily_pnl_per_10k_usdt"],
                "implied_capital_for_200_day_usdt": r["implied_capital_for_200_day_usdt"],
                "positive_regime_count_of_4": r["positive_regime_count_of_4"],
                "regime_breakdown_per_10k": r["regime_breakdown_per_10k"],
            }
            for r in clean_runs + clean_bases[:2]
        ],
    }

    if write_deliverables:
        _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14B_ALPHA_WALKFORWARD_MATRIX.csv", df_wf)
        _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14B_BASELINE_COMPARISON.csv", df_base)
        _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14B_REGIME_CAPITAL_PROFITABILITY.csv", df_reg)
        _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14B_ALPHA_WALKFORWARD_RESULTS.json", wf_json)
        _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14B_QUALIFICATION_VERDICTS.json", qual_json)
        _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14B_REGIME_CAPITAL_PROFITABILITY.json", reg_json)

    return wf_json


def _load_live_prospective_baselines_summary(cfg: AppConfig) -> dict[str, Any]:
    """Read-only summary of live prospective `POLICY_5` and `V1_12H_SHORT` from audited Phase 14B/13D files."""
    out: dict[str, Any] = {}
    p_wx = PROJECT_ROOT / "CRYPTO_PHASE14B_WECHAT_FILL_AUDIT.json"
    if p_wx.is_file():
        d = json.loads(p_wx.read_text(encoding="utf-8"))
        out["POLICY_5_WECHAT_PROSPECTIVE"] = d.get("primary_unified_recommendations_summary", {})
    p_v1 = PROJECT_ROOT / "CRYPTO_PHASE14B_V1_SHORT_BENCHMARK.json"
    if p_v1.is_file():
        d = json.loads(p_v1.read_text(encoding="utf-8"))
        out["V1_12H_SHORT_PROSPECTIVE"] = {
            "window": d.get("evaluation_window_utc"),
            "prospective_10k_1x": d.get("v1_12h_short_prospective_10k_1x"),
            "alpha_vs_beta": d.get("alpha_vs_beta_decomposition"),
        }
    return out
