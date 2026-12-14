"""Strictly causal feature engineering across OHLCV, orderflow, derivatives, volatility, and lag-safe macro.

All bar-based auxiliary feeds (spot OHLCV, basis, open interest, taker buy/sell volume) carry
explicit `aux_bar_close_utc` timestamps and are merged via `merge_asof(..., direction="backward")`
strictly against `bar_close_utc`, eliminating any sub-hour or cross-timeframe look-ahead leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_assistant_v1.data.quality import TIMEFRAME_SECONDS

FEATURE_GROUPS: dict[str, list[str]] = {
    "momentum_trend": [
        "ret_1",
        "ret_3",
        "ret_6",
        "ret_12",
        "ret_24",
        "ret_72",
        "ret_168",
        "ema_12_48_diff",
        "ema_24_120_diff",
        "donch_pos_24",
        "donch_pos_72",
        "er_12",
        "er_24",
    ],
    "mean_reversion": [
        "rsi_14",
        "z_close_20",
        "z_close_48",
        "vwap_dev_24",
        "dist_median_48",
        "rev_1",
        "rev_3",
        "bb_width_20",
    ],
    "breakout_retest": [
        "breakout_up_24",
        "breakout_dn_24",
        "retest_up_score",
        "retest_dn_score",
        "range_compress_6_48",
        "vol_ratio_24",
        "body_to_range",
    ],
    "orderflow_liquidity": [
        "spot_taker_buy_ratio",
        "perp_taker_buy_ratio",
        "spot_cvd_z_24",
        "perp_cvd_z_24",
        "cvd_price_div_12",
        "signed_vol_pressure_12",
        "vol_z_24",
    ],
    "volatility_regime": [
        "rv_12",
        "rv_24",
        "rv_72",
        "rv_168",
        "gk_vol_24",
        "atr_pct_14",
        "vol_of_vol_48",
        "rv_rank_720",
    ],
    "funding_basis_oi": [
        "funding_rate",
        "funding_z_90",
        "funding_cum_24h",
        "perp_spot_basis_bps",
        "basis_z_168",
        "mark_index_div_bps",
        "oi_chg_6",
        "oi_chg_24",
        "oi_price_div_12",
    ],
    "macro_external": [
        "macro_ndx_ret_5d",
        "macro_sox_ret_5d",
        "macro_vix_close",
        "macro_dxy_ret_5d",
        "macro_tnx_ret_5d",
        "macro_ibit_ret_5d",
        "macro_etha_ret_5d",
        "macro_yield_slope_2s10s",
    ],
}


def all_feature_columns() -> list[str]:
    cols: list[str] = []
    for grp in FEATURE_GROUPS.values():
        cols.extend(grp)
    return cols


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))


def _rolling_zscore(s: pd.Series, window: int) -> pd.Series:
    min_p = max(5, window // 4)
    mu = s.rolling(window, min_periods=min_p).mean()
    sd = s.rolling(window, min_periods=min_p).std()
    return (s - mu) / (sd + 1e-12)


def _infer_bar_duration_seconds(df: pd.DataFrame, default_seconds: int) -> int:
    """Infer bar period in seconds from median timestamp spacing (strictly >= default if uncertain)."""
    if df is None or len(df) < 2 or "timestamp" not in df.columns:
        return default_seconds
    ts = pd.to_datetime(df["timestamp"], utc=True).sort_values().drop_duplicates()
    if len(ts) < 2:
        return default_seconds
    med_sec = float(ts.diff().dropna().dt.total_seconds().median())
    if not np.isfinite(med_sec) or med_sec <= 0:
        return default_seconds
    # Snap to canonical bar durations (5m, 15m, 1h, 4h, 8h, 1d)
    for cand in (60, 300, 900, 3600, 14400, 28800, 86400):
        if abs(med_sec - cand) <= max(30, cand * 0.1):
            return cand
    return int(round(med_sec))


def _prepare_bar_closed_aux(
    aux_df: pd.DataFrame | None,
    default_bar_seconds: int,
    target_bucket_seconds: int | None = None,
    sum_cols: list[str] | None = None,
) -> pd.DataFrame | None:
    """Attach strictly causal `aux_bar_close_utc` to bar-open stamped auxiliary feeds.

    If `target_bucket_seconds` is larger than the feed's native period (e.g., 5m taker -> 15m bars),
    aggregates closed sub-bars into `target_bucket_seconds` buckets and stamps close time as
    `bucket_open + target_bucket_seconds` so NO sub-bar flow is discarded and NO future bar leaks.
    """
    if aux_df is None or aux_df.empty or "timestamp" not in aux_df.columns:
        return None
    d = aux_df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    native_sec = _infer_bar_duration_seconds(d, default_bar_seconds)

    if target_bucket_seconds is not None and native_sec < target_bucket_seconds and sum_cols:
        present_sum = [c for c in sum_cols if c in d.columns]
        if present_sum:
            freq = f"{target_bucket_seconds}s"
            d["__bucket__"] = d["timestamp"].dt.floor(freq)
            expected_sub = target_bucket_seconds // native_sec
            grp = d.groupby("__bucket__", as_index=False)
            agg_df = grp[present_sum].sum()
            counts = grp.size().rename(columns={"size": "__cnt__"})
            agg_df = agg_df.merge(counts, on="__bucket__", how="left")
            # Keep buckets that have at least 1 sub-bar; stamp close time strictly at end of full target bucket
            agg_df["aux_bar_close_utc"] = agg_df["__bucket__"] + pd.Timedelta(seconds=target_bucket_seconds)
            # Recompute delta & cumulative CVD cleanly on aggregated buckets
            for pfx in ("spot", "perp"):
                b_col, s_col = f"{pfx}_taker_buy", f"{pfx}_taker_sell"
                if b_col in agg_df.columns and s_col in agg_df.columns:
                    agg_df[f"{pfx}_taker_delta"] = agg_df[b_col] - agg_df[s_col]
                    agg_df[f"{pfx}_cvd"] = agg_df[f"{pfx}_taker_delta"].cumsum()
            return agg_df.drop(columns=["__bucket__", "__cnt__"])

    d["aux_bar_close_utc"] = d["timestamp"] + pd.Timedelta(seconds=native_sec)
    return d


def _asof_merge_causal(
    base_df: pd.DataFrame,
    aux_df: pd.DataFrame | None,
    left_time_col: str,
    right_time_col: str,
    keep_cols: list[str],
    tolerance: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Strictly backward merge_asof so auxiliary info is never pulled from the future."""
    if aux_df is None or aux_df.empty or right_time_col not in aux_df.columns:
        out = base_df.copy()
        for c in keep_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out

    present = [c for c in keep_cols if c in aux_df.columns]
    if not present:
        out = base_df.copy()
        for c in keep_cols:
            if c not in out.columns:
                out[c] = np.nan
        return out

    right = aux_df[[right_time_col] + present].copy()
    right["__aux_merge_ts__"] = pd.to_datetime(right[right_time_col], utc=True)
    if right_time_col != "__aux_merge_ts__":
        right = right.drop(columns=[right_time_col])
    right = right.dropna(subset=["__aux_merge_ts__"]).sort_values("__aux_merge_ts__").drop_duplicates(
        subset=["__aux_merge_ts__"], keep="last"
    )
    left = base_df.sort_values(left_time_col).reset_index(drop=True)
    drop_existing = [c for c in present if c in left.columns]
    if drop_existing:
        left = left.drop(columns=drop_existing)
    merged = pd.merge_asof(
        left,
        right,
        left_on=left_time_col,
        right_on="__aux_merge_ts__",
        direction="backward",
        tolerance=tolerance,
    )
    if "__aux_merge_ts__" in merged.columns:
        merged = merged.drop(columns=["__aux_merge_ts__"])
    for c in keep_cols:
        if c not in merged.columns:
            merged[c] = np.nan
    return merged


def classify_volatility_regime_causal(rv_rank_720: pd.Series) -> pd.Series:
    """Assign strictly causal volatility regime labels from backward rolling percentile rank."""
    out = pd.Series("NORMAL_VOL", index=rv_rank_720.index, dtype="object")
    out = out.mask(rv_rank_720 < 0.25, "LOW_VOL")
    out = out.mask((rv_rank_720 >= 0.75) & (rv_rank_720 < 0.92), "HIGH_VOL")
    out = out.mask(rv_rank_720 >= 0.92, "STRESS_VOL")
    return out


def build_causal_feature_frame(
    ohlcv_perp: pd.DataFrame,
    ohlcv_spot: pd.DataFrame | None = None,
    basis_df: pd.DataFrame | None = None,
    funding_df: pd.DataFrame | None = None,
    oi_df: pd.DataFrame | None = None,
    spot_taker_df: pd.DataFrame | None = None,
    perp_taker_df: pd.DataFrame | None = None,
    macro_panel_df: pd.DataFrame | None = None,
    timeframe: str = "1h",
) -> pd.DataFrame:
    """Build strictly causal multi-family features indexed by bar open/close UTC timestamps."""
    df = ohlcv_perp.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)

    bar_sec = TIMEFRAME_SECONDS[timeframe]
    # Bar stamped at t covers [t, t + bar_sec); its close/high/low/vol are observable ONLY at bar_close_utc
    df["bar_close_utc"] = df["timestamp"] + pd.Timedelta(seconds=bar_sec)

    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    log_c = np.log(c.clip(lower=1e-12))
    log_ret_1 = log_c.diff(1)

    # 1. Momentum & Trend
    for lag in (1, 3, 6, 12, 24, 72, 168):
        df[f"ret_{lag}"] = c.pct_change(lag)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema24 = c.ewm(span=24, adjust=False).mean()
    ema48 = c.ewm(span=48, adjust=False).mean()
    ema120 = c.ewm(span=120, adjust=False).mean()
    df["ema_12_48_diff"] = (ema12 - ema48) / (c + 1e-12)
    df["ema_24_120_diff"] = (ema24 - ema120) / (c + 1e-12)

    for w in (24, 72):
        hi_w = h.rolling(w, min_periods=w // 2).max()
        lo_w = l.rolling(w, min_periods=w // 2).min()
        df[f"donch_pos_{w}"] = (c - lo_w) / (hi_w - lo_w + 1e-12)

    for w in (12, 24):
        net_move = (c - c.shift(w)).abs()
        path_len = c.diff(1).abs().rolling(w, min_periods=w // 2).sum()
        df[f"er_{w}"] = (net_move / (path_len + 1e-12)) * np.sign(c - c.shift(w))

    # 2. Mean Reversion
    df["rsi_14"] = (_compute_rsi(c, 14) - 50.0) / 50.0
    df["z_close_20"] = _rolling_zscore(c, 20)
    df["z_close_48"] = _rolling_zscore(c, 48)
    typ = (h + l + c) / 3.0
    vwap_24 = (typ * v).rolling(24, min_periods=6).sum() / (v.rolling(24, min_periods=6).sum() + 1e-12)
    df["vwap_dev_24"] = (c - vwap_24) / (vwap_24 + 1e-12)
    med_48 = c.rolling(48, min_periods=12).median()
    df["dist_median_48"] = (c - med_48) / (med_48 + 1e-12)
    df["rev_1"] = -df["ret_1"]
    df["rev_3"] = -df["ret_3"]
    bb_std_20 = c.rolling(20, min_periods=5).std()
    bb_ma_20 = c.rolling(20, min_periods=5).mean()
    df["bb_width_20"] = (4.0 * bb_std_20) / (bb_ma_20 + 1e-12)

    # 3. Volatility & ATR
    tr = pd.concat(
        [(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_6 = tr.rolling(6, min_periods=3).mean()
    atr_14 = tr.rolling(14, min_periods=5).mean()
    atr_48 = tr.rolling(48, min_periods=12).mean()
    df["atr_14"] = atr_14
    df["atr_pct_14"] = atr_14 / (c + 1e-12)

    ann = np.sqrt(8760.0 * (3600.0 / bar_sec))
    for w in (12, 24, 72, 168):
        df[f"rv_{w}"] = log_ret_1.rolling(w, min_periods=max(6, w // 3)).std() * ann

    hl_log = np.log((h / l.clip(lower=1e-12)).clip(lower=1e-12))
    co_log = np.log((c / o.clip(lower=1e-12)).clip(lower=1e-12))
    gk_var = (0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2)).clip(lower=0.0)
    df["gk_vol_24"] = np.sqrt(gk_var.rolling(24, min_periods=6).mean()) * ann
    df["vol_of_vol_48"] = df["rv_24"].rolling(48, min_periods=12).std()

    df["rv_rank_720"] = df["rv_24"].rolling(720, min_periods=72).apply(
        lambda arr: float(np.mean(arr <= arr[-1])), raw=True
    )
    df["vol_regime"] = classify_volatility_regime_causal(df["rv_rank_720"])

    # 4. Breakout & Retest Confirmation
    prior_hi_24 = h.shift(1).rolling(24, min_periods=12).max()
    prior_lo_24 = l.shift(1).rolling(24, min_periods=12).min()
    df["breakout_up_24"] = ((c > prior_hi_24).astype(float)) * ((c - prior_hi_24) / (atr_14 + 1e-12)).clip(0, 5)
    df["breakout_dn_24"] = ((c < prior_lo_24).astype(float)) * ((prior_lo_24 - c) / (atr_14 + 1e-12)).clip(0, 5)

    recent_up_bo = (df["breakout_up_24"].shift(1).rolling(5, min_periods=1).max() > 0).astype(float)
    near_prior_hi = ((l <= prior_hi_24 * 1.004) & (c >= prior_hi_24 * 0.998)).astype(float)
    recent_dn_bo = (df["breakout_dn_24"].shift(1).rolling(5, min_periods=1).max() > 0).astype(float)
    near_prior_lo = ((h >= prior_lo_24 * 0.996) & (c <= prior_lo_24 * 1.002)).astype(float)

    df["vol_ratio_24"] = v / (v.rolling(24, min_periods=6).mean() + 1e-12)
    df["vol_z_24"] = _rolling_zscore(np.log1p(v), 24)
    df["retest_up_score"] = recent_up_bo * near_prior_hi * np.log1p(df["vol_ratio_24"].clip(0, 10))
    df["retest_dn_score"] = recent_dn_bo * near_prior_lo * np.log1p(df["vol_ratio_24"].clip(0, 10))
    df["range_compress_6_48"] = atr_6 / (atr_48 + 1e-12)
    df["body_to_range"] = (c - o) / (h - l + 1e-12)

    # 5. Order-Flow & Liquidity Imbalance (STRICTLY bar-close aligned; aggregates 5m -> 15m without loss)
    st_closed = _prepare_bar_closed_aux(
        spot_taker_df,
        default_bar_seconds=300 if timeframe == "15m" else 3600,
        target_bucket_seconds=bar_sec if bar_sec <= 3600 else None,
        sum_cols=["spot_taker_buy", "spot_taker_sell"],
    )
    pt_closed = _prepare_bar_closed_aux(
        perp_taker_df,
        default_bar_seconds=300 if timeframe == "15m" else 3600,
        target_bucket_seconds=bar_sec if bar_sec <= 3600 else None,
        sum_cols=["perp_taker_buy", "perp_taker_sell"],
    )
    df = _asof_merge_causal(
        df,
        st_closed,
        "bar_close_utc",
        "aux_bar_close_utc",
        ["spot_taker_buy", "spot_taker_sell", "spot_taker_delta", "spot_cvd"],
        tolerance=pd.Timedelta(hours=2),
    )
    df = _asof_merge_causal(
        df,
        pt_closed,
        "bar_close_utc",
        "aux_bar_close_utc",
        ["perp_taker_buy", "perp_taker_sell", "perp_taker_delta", "perp_cvd"],
        tolerance=pd.Timedelta(hours=2),
    )
    df["spot_taker_buy_ratio"] = df["spot_taker_buy"] / (
        df["spot_taker_buy"] + df["spot_taker_sell"] + 1e-12
    ) - 0.5
    df["perp_taker_buy_ratio"] = df["perp_taker_buy"] / (
        df["perp_taker_buy"] + df["perp_taker_sell"] + 1e-12
    ) - 0.5
    df["spot_cvd_z_24"] = _rolling_zscore(df["spot_taker_delta"].fillna(0.0).rolling(6, min_periods=1).sum(), 24)
    df["perp_cvd_z_24"] = _rolling_zscore(df["perp_taker_delta"].fillna(0.0).rolling(6, min_periods=1).sum(), 24)
    signed_vol = df["body_to_range"] * df["vol_ratio_24"]
    df["signed_vol_pressure_12"] = signed_vol.rolling(12, min_periods=4).mean()
    ret_12_z = _rolling_zscore(df["ret_12"], 48)
    cvd_flow_z = df["perp_cvd_z_24"].fillna(df["signed_vol_pressure_12"])
    df["cvd_price_div_12"] = cvd_flow_z - ret_12_z

    # 6. Funding, Basis & Open-Interest Divergence (STRICTLY bar-close aligned — ZERO sub-hour leakage!)
    # Funding settled at fundingTime is known strictly at bar_close_utc >= fundingTime
    df = _asof_merge_causal(
        df,
        funding_df,
        "bar_close_utc",
        "timestamp",
        ["funding_rate"],
        tolerance=pd.Timedelta(hours=16),
    )
    df["funding_rate_observed"] = df["funding_rate"].notna().astype(int)
    df["funding_rate"] = df["funding_rate"].fillna(0.0)
    df["funding_z_90"] = _rolling_zscore(df["funding_rate"], 720)
    df["funding_cum_24h"] = df["funding_rate"].rolling(max(1, int(86400 / bar_sec)), min_periods=1).mean() * 3.0

    # Basis & Mark/Index divergence:
    # - When same-timeframe ohlcv_spot is supplied (e.g., 15m spot for 15m perp), compute exact contemporaneous
    #   perp-spot basis at `bar_close_utc`!
    # - Always merge `basis_df` (e.g., 1h mark/index divergence) strictly via `aux_bar_close_utc <= bar_close_utc`!
    basis_closed = _prepare_bar_closed_aux(basis_df, default_bar_seconds=3600)
    if ohlcv_spot is not None and not ohlcv_spot.empty:
        spot_closed = _prepare_bar_closed_aux(
            ohlcv_spot[["timestamp", "close"]].rename(columns={"close": "spot_close_ref"}),
            default_bar_seconds=bar_sec,
        )
        df = _asof_merge_causal(
            df,
            spot_closed,
            "bar_close_utc",
            "aux_bar_close_utc",
            ["spot_close_ref"],
            tolerance=pd.Timedelta(seconds=max(bar_sec * 2, 3600)),
        )
        df["perp_spot_basis_bps"] = (c - df["spot_close_ref"]) / (df["spot_close_ref"] + 1e-12) * 10000.0
        df = _asof_merge_causal(
            df,
            basis_closed,
            "bar_close_utc",
            "aux_bar_close_utc",
            ["mark_index_div_bps"],
            tolerance=pd.Timedelta(hours=2),
        )
    elif basis_closed is not None:
        df = _asof_merge_causal(
            df,
            basis_closed,
            "bar_close_utc",
            "aux_bar_close_utc",
            ["perp_spot_basis_bps", "mark_index_div_bps"],
            tolerance=pd.Timedelta(hours=2),
        )
    else:
        df["perp_spot_basis_bps"] = 0.0
        df["mark_index_div_bps"] = 0.0

    df["basis_z_168"] = _rolling_zscore(df["perp_spot_basis_bps"].fillna(0.0), 168)

    # Open Interest (STRICTLY merged on `aux_bar_close_utc <= bar_close_utc` — prevents 15-45m future leakage!)
    oi_closed = _prepare_bar_closed_aux(oi_df, default_bar_seconds=3600)
    df = _asof_merge_causal(
        df,
        oi_closed,
        "bar_close_utc",
        "aux_bar_close_utc",
        ["oi_usd", "oi_ccy"],
        tolerance=pd.Timedelta(hours=4),
    )
    oi_series = df["oi_usd"].where(df["oi_usd"].notna(), df["oi_ccy"])
    oi_lag_6 = max(1, int(round(6 * 3600 / bar_sec))) if bar_sec < 3600 else 6
    oi_lag_24 = max(1, int(round(24 * 3600 / bar_sec))) if bar_sec < 3600 else 24
    df["oi_chg_6"] = oi_series.pct_change(oi_lag_6, fill_method=None)
    df["oi_chg_24"] = oi_series.pct_change(oi_lag_24, fill_method=None)
    df["oi_price_div_12"] = _rolling_zscore(df["oi_chg_6"].fillna(0.0), 48) - ret_12_z

    # 7. External Lag-Safe Macro / Cross-Asset Features (strictly effective_available_utc <= bar_close_utc)
    if macro_panel_df is not None and not macro_panel_df.empty:
        mp = macro_panel_df.copy()
        mp["effective_available_utc"] = pd.to_datetime(mp["effective_available_utc"], utc=True)
        col_map = {
            "ndx_ret_5d": "macro_ndx_ret_5d",
            "sox_ret_5d": "macro_sox_ret_5d",
            "vix_close": "macro_vix_close",
            "dx_y_nyb_ret_5d": "macro_dxy_ret_5d",
            "tnx_ret_5d": "macro_tnx_ret_5d",
            "ibit_ret_5d": "macro_ibit_ret_5d",
            "etha_ret_5d": "macro_etha_ret_5d",
            "fred_dgs10": "_tmp_dgs10",
            "fred_dgs2": "_tmp_dgs2",
        }
        present = [k for k in col_map if k in mp.columns]
        if present:
            mp_sub = mp[["effective_available_utc"] + present].rename(columns=col_map)
            df = _asof_merge_causal(
                df,
                mp_sub,
                "bar_close_utc",
                "effective_available_utc",
                list(mp_sub.columns.drop("effective_available_utc")),
                tolerance=pd.Timedelta(days=14),
            )
            if "_tmp_dgs10" in df.columns and "_tmp_dgs2" in df.columns:
                df["macro_yield_slope_2s10s"] = df["_tmp_dgs10"] - df["_tmp_dgs2"]
                df = df.drop(columns=["_tmp_dgs10", "_tmp_dgs2"])

    for mc in FEATURE_GROUPS["macro_external"]:
        if mc not in df.columns:
            df[mc] = np.nan

    feat_cols = all_feature_columns()
    for col in feat_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    return df
