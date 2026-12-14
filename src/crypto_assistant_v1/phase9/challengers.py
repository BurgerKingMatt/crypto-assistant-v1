"""Phase 9 Sections 3 & 4: Market Microstructure Challengers (A–N), 5 Baselines,
Purged Walk-Forward Diagnostics, Multiple-Testing Controls (Bonferroni, BH-FDR, DSR, WRC),
Cost Sensitivity, Parameter Stability, and One-Shot Unseen 2025H2 OOT Validation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from crypto_assistant_v1.backtest.costs import CostParameters
from crypto_assistant_v1.backtest.engine import BacktestConfig, run_portfolio_backtest
from crypto_assistant_v1.backtest.margin import InstrumentTierSchedule, load_okx_mmr_tiers
from crypto_assistant_v1.backtest.metrics import evaluate_backtest_metrics
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.features.engineering import _prepare_bar_closed_aux, _rolling_zscore
from crypto_assistant_v1.phase9.preregistration import CHALLENGER_REGISTRY
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

EULER_GAMMA = 0.5772156649015329


def _load_parquet_opt(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    df = pd.read_parquet(path)
    if df.empty:
        return None
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)


def build_causal_market_panel(
    perp_1h: pd.DataFrame,
    spot_1h: pd.DataFrame | None = None,
    funding_8h: pd.DataFrame | None = None,
    oi_1h: pd.DataFrame | None = None,
    perp_taker_1h: pd.DataFrame | None = None,
    spot_taker_1h: pd.DataFrame | None = None,
    fed_event_times_utc: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Build strictly causal 1h panel aligned on `bar_close_utc` with ZERO look-ahead."""
    df = perp_1h.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    df["bar_close_utc"] = df["timestamp"] + pd.Timedelta(hours=1)

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)
    vol = df["volume"].astype(float)
    vol_quote = df["vol_quote"].astype(float) if "vol_quote" in df.columns else close * vol
    df["vol_quote"] = vol_quote

    # Causal returns, ATR, realized volatility, rolling VWAP, Donchian levels
    ret_1 = close.pct_change()
    df["ret_1"] = ret_1
    df["ret_4"] = close.pct_change(4)
    df["ret_12"] = close.pct_change(12)
    df["ret_24"] = close.pct_change(24)
    df["ret_72"] = close.pct_change(72)
    df["ret_168"] = close.pct_change(168)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = tr.rolling(14, min_periods=5).mean()
    df["atr_pct_14"] = (df["atr_14"] / close.replace(0.0, np.nan)).clip(lower=0.002, upper=0.15)
    df["rv_24"] = ret_1.rolling(24, min_periods=12).std() * np.sqrt(24.0 * 365.0)
    df["rv_168"] = ret_1.rolling(168, min_periods=48).std() * np.sqrt(24.0 * 365.0)
    # Causal rolling percentile rank of rv_24 over trailing 720h (30d)
    df["rv_pct_720"] = df["rv_24"].rolling(720, min_periods=72).rank(pct=True)

    # Candle anatomy
    bar_range = (high - low).replace(0.0, np.nan)
    df["upper_wick_frac"] = (high - np.maximum(open_, close)) / bar_range
    df["lower_wick_frac"] = (np.minimum(open_, close) - low) / bar_range

    # Multi-timeframe causal proxies (computed strictly on trailing 1h closes)
    df["ema_24"] = close.ewm(span=24, adjust=False).mean()
    df["ema_96"] = close.ewm(span=96, adjust=False).mean()
    df["ema_240"] = close.ewm(span=240, adjust=False).mean()
    df["trend_strength_48"] = (df["close"] - df["ema_96"]).abs() / (df["atr_14"] * np.sqrt(24.0) + 1e-12)
    df["vol_ratio_48"] = vol_quote / (vol_quote.rolling(48, min_periods=12).median() + 1e-12)
    df["is_weekend_utc"] = df["timestamp"].dt.dayofweek >= 5

    # Causal merge: spot_1h -> perp-spot basis
    df["basis_bps"] = np.nan
    sp_aux = _prepare_bar_closed_aux(spot_1h, default_bar_seconds=3600)
    if sp_aux is not None and "close" in sp_aux.columns:
        merged = pd.merge_asof(
            df[["bar_close_utc"]],
            sp_aux[["aux_bar_close_utc", "close"]].rename(columns={"close": "spot_close"}).sort_values("aux_bar_close_utc"),
            left_on="bar_close_utc",
            right_on="aux_bar_close_utc",
            direction="backward",
            tolerance=pd.Timedelta(hours=2),
        )
        df["spot_close"] = merged["spot_close"].to_numpy()
        df["basis_bps"] = ((close - df["spot_close"]) / df["spot_close"].replace(0.0, np.nan)) * 10_000.0

    # Causal merge: funding_8h (settled funding timestamp <= bar_close_utc)
    df["funding_rate"] = 0.0
    df["funding_observed"] = False
    if funding_8h is not None and not funding_8h.empty:
        f_col = "realized_rate" if "realized_rate" in funding_8h.columns else "funding_rate"
        fdf = funding_8h[["timestamp", f_col]].copy()
        fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], utc=True)
        fdf = fdf.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
        mf = pd.merge_asof(
            df[["bar_close_utc"]],
            fdf.rename(columns={"timestamp": "fund_ts", f_col: "fr"}),
            left_on="bar_close_utc",
            right_on="fund_ts",
            direction="backward",
            tolerance=pd.Timedelta(hours=12),
        )
        df["funding_observed"] = mf["fr"].notna().to_numpy()
        df["funding_rate"] = mf["fr"].fillna(0.0).to_numpy()

    # Causal merge: oi_1h
    df["oi"] = np.nan
    oi_aux = _prepare_bar_closed_aux(oi_1h, default_bar_seconds=3600)
    if oi_aux is not None:
        oi_col = "oi_ccy" if "oi_ccy" in oi_aux.columns else ("oi" if "oi" in oi_aux.columns else None)
        if oi_col is not None:
            moi = pd.merge_asof(
                df[["bar_close_utc"]],
                oi_aux[["aux_bar_close_utc", oi_col]].rename(columns={oi_col: "oi_val"}).sort_values("aux_bar_close_utc"),
                left_on="bar_close_utc",
                right_on="aux_bar_close_utc",
                direction="backward",
                tolerance=pd.Timedelta(hours=2),
            )
            df["oi"] = moi["oi_val"].astype(float).to_numpy()

    # Causal merge: perp_taker_1h
    df["perp_taker_buy_ratio"] = np.nan
    df["perp_taker_delta"] = np.nan
    pt_aux = _prepare_bar_closed_aux(perp_taker_1h, default_bar_seconds=3600)
    if pt_aux is not None and {"perp_taker_buy", "perp_taker_sell"}.issubset(pt_aux.columns):
        pt_aux = pt_aux.copy()
        tot = (pt_aux["perp_taker_buy"].astype(float) + pt_aux["perp_taker_sell"].astype(float)).replace(0.0, np.nan)
        pt_aux["pt_ratio"] = pt_aux["perp_taker_buy"].astype(float) / tot
        pt_aux["pt_delta"] = pt_aux["perp_taker_buy"].astype(float) - pt_aux["perp_taker_sell"].astype(float)
        mpt = pd.merge_asof(
            df[["bar_close_utc"]],
            pt_aux[["aux_bar_close_utc", "pt_ratio", "pt_delta"]].sort_values("aux_bar_close_utc"),
            left_on="bar_close_utc",
            right_on="aux_bar_close_utc",
            direction="backward",
            tolerance=pd.Timedelta(hours=2),
        )
        df["perp_taker_buy_ratio"] = mpt["pt_ratio"].to_numpy()
        df["perp_taker_delta"] = mpt["pt_delta"].to_numpy()

    # Causal merge: spot_taker_1h
    df["spot_taker_buy_ratio"] = np.nan
    df["spot_taker_delta"] = np.nan
    st_aux = _prepare_bar_closed_aux(spot_taker_1h, default_bar_seconds=3600)
    if st_aux is not None and {"spot_taker_buy", "spot_taker_sell"}.issubset(st_aux.columns):
        st_aux = st_aux.copy()
        tot = (st_aux["spot_taker_buy"].astype(float) + st_aux["spot_taker_sell"].astype(float)).replace(0.0, np.nan)
        st_aux["st_ratio"] = st_aux["spot_taker_buy"].astype(float) / tot
        st_aux["st_delta"] = st_aux["spot_taker_buy"].astype(float) - st_aux["spot_taker_sell"].astype(float)
        mst = pd.merge_asof(
            df[["bar_close_utc"]],
            st_aux[["aux_bar_close_utc", "st_ratio", "st_delta"]].sort_values("aux_bar_close_utc"),
            left_on="bar_close_utc",
            right_on="aux_bar_close_utc",
            direction="backward",
            tolerance=pd.Timedelta(hours=2),
        )
        df["spot_taker_buy_ratio"] = mst["st_ratio"].to_numpy()
        df["spot_taker_delta"] = mst["st_delta"].to_numpy()

    # Causal timestamped macro events: strictly published BEFORE bar_close_utc (`ev_pub_utc < bar_close_utc`)
    # and within the current 1h bar `(0 < dt_sec <= 3600]` so exact `:00:00` releases (e.g. 19:00:00Z)
    # NEVER trigger on the pre-event bar [18:00, 19:00) and ONLY trigger on the post-event bar [19:00, 20:00).
    df["fed_event_just_published"] = False
    if fed_event_times_utc:
        ev_sorted = sorted(
            pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t, tz="UTC")
            for t in fed_event_times_utc
        )
        ev_df = pd.DataFrame({"ev_pub_utc": ev_sorted})
        mev = pd.merge_asof(
            df[["bar_close_utc"]],
            ev_df,
            left_on="bar_close_utc",
            right_on="ev_pub_utc",
            direction="backward",
            allow_exact_matches=False,
            tolerance=pd.Timedelta(hours=1),
        )
        dt_sec = (df["bar_close_utc"] - mev["ev_pub_utc"]).dt.total_seconds()
        df["fed_event_just_published"] = (dt_sec > 0.0) & (dt_sec <= 3600.0)

    return df


def _apply_cooldown(actions: list[str], cooldown_bars: int) -> list[str]:
    if cooldown_bars <= 1:
        return actions
    out = list(actions)
    last_idx = -10**9
    for i, act in enumerate(out):
        if act != "NO_ACTION":
            if (i - last_idx) < cooldown_bars:
                out[i] = "NO_ACTION"
            else:
                last_idx = i
    return out


def _finalize_signal_frame(
    panel: pd.DataFrame,
    actions: list[str] | pd.Series,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.5,
    cooldown_bars: int = 4,
    valid_mask: pd.Series | None = None,
) -> pd.DataFrame:
    out = panel[
        ["timestamp", "open", "high", "low", "close", "volume", "vol_quote", "funding_rate", "rv_24"]
    ].copy()
    act_list = list(actions)
    if valid_mask is not None:
        vm = valid_mask.fillna(False).to_numpy(dtype=bool)
        act_list = [a if ok else "NO_ACTION" for a, ok in zip(act_list, vm)]
    act_list = _apply_cooldown(act_list, cooldown_bars)

    atr_pct = panel["atr_pct_14"].fillna(0.015).clip(lower=0.004, upper=0.10)
    out["action"] = act_list
    out["sl_dist"] = (atr_pct * sl_atr_mult).clip(lower=0.008, upper=0.12).to_numpy()
    out["tp_dist"] = (atr_pct * tp_atr_mult).clip(lower=0.012, upper=0.20).to_numpy()
    out["stop_loss_pct"] = out["sl_dist"]
    out["take_profit_pct"] = out["tp_dist"]
    out["decision_net_ev"] = np.where(out["action"] == "NO_ACTION", 0.0, 0.0025)
    out["decision_calibrated_prob"] = np.where(
        out["action"] == "LONG", 0.58, np.where(out["action"] == "SHORT", 0.42, 0.50)
    )
    out["vol_regime"] = np.where(
        panel["rv_pct_720"].fillna(0.5) > 0.80,
        "STRESS_VOL",
        np.where(panel["rv_pct_720"].fillna(0.5) < 0.25, "LOW_VOL", "NORMAL_VOL"),
    )
    if valid_mask is not None:
        out = out.loc[valid_mask.fillna(False)].reset_index(drop=True)
    return out


def generate_challenger_signals(
    code: str,
    panel: pd.DataFrame,
    params: dict[str, Any],
) -> pd.DataFrame:
    """Strictly causal signal generator for every testable challenger (A, B, D, E, F, I, J, K, L, M, N) & baselines."""
    close = panel["close"].astype(float)
    high = panel["high"].astype(float)
    low = panel["low"].astype(float)
    atr = panel["atr_14"].astype(float).replace(0.0, np.nan)
    atr_pct = panel["atr_pct_14"].astype(float)

    sl_m = float(params.get("sl_atr_mult", 1.5))
    tp_m = float(params.get("tp_atr_mult", 2.5))
    h_bars = int(params.get("horizon_bars", 12))

    if code == "CHAL_A_SHORT_SQUEEZE_CONT":
        valid = panel["oi"].notna() & panel["perp_taker_buy_ratio"].notna() & panel["funding_observed"]
        fz = _rolling_zscore(panel["funding_rate"], 96)
        oi_chg4 = panel["oi"].pct_change(4)
        ret4_atr = panel["ret_4"] / (atr_pct * np.sqrt(4.0) + 1e-12)
        cond_long = (
            (fz <= float(params["funding_z_max"]))
            & (ret4_atr >= float(params["ret_4h_min_atr"]))
            & (panel["perp_taker_buy_ratio"] >= float(params["taker_buy_ratio_min"]))
            & (oi_chg4 <= float(params["oi_change_4h_max"]))
        )
        actions = np.where(cond_long.fillna(False), "LONG", "NO_ACTION")
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars, valid_mask=valid)

    if code == "CHAL_B_SHORT_SQUEEZE_EXHAUST":
        valid = panel["oi"].notna() & panel["perp_taker_buy_ratio"].notna()
        oi_chg12 = panel["oi"].pct_change(12)
        ret12_atr = panel["ret_12"] / (atr_pct * np.sqrt(12.0) + 1e-12)
        cond_short = (
            (ret12_atr >= float(params["ret_12h_min_atr"]))
            & (oi_chg12 <= float(params["oi_change_12h_max"]))
            & (panel["perp_taker_buy_ratio"] <= float(params["taker_buy_ratio_max"]))
            & (panel["upper_wick_frac"] >= float(params["upper_wick_ratio_min"]))
        )
        actions = np.where(cond_short.fillna(False), "SHORT", "NO_ACTION")
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars, valid_mask=valid)

    if code == "CHAL_D_SPOT_PERP_CVD_DIV":
        valid = panel["spot_taker_delta"].notna() & panel["perp_taker_delta"].notna()
        win = int(params["cvd_window_bars"])
        sp_flow = panel["spot_taker_delta"].rolling(win, min_periods=max(3, win // 2)).sum()
        pp_flow = panel["perp_taker_delta"].rolling(win, min_periods=max(3, win // 2)).sum()
        sp_z = _rolling_zscore(sp_flow, 72)
        pp_z = _rolling_zscore(pp_flow, 72)
        div = sp_z - pp_z
        thr = float(params["div_z_threshold"])
        actions = np.where(div >= thr, "LONG", np.where(div <= -thr, "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars, valid_mask=valid)

    if code == "CHAL_E_PRICE_OI_DIVERGENCE":
        valid = panel["oi"].notna()
        rw = int(params["ret_window_bars"])
        ret_w = close.pct_change(rw)
        ret_atr = ret_w / (atr_pct * np.sqrt(rw) + 1e-12)
        oi_chg = panel["oi"].pct_change(rw)
        r_min = float(params["ret_atr_min"])
        oi_exp = float(params["oi_expand_min"])
        oi_shr = float(params["oi_shrink_max"])
        long_sig = ((ret_atr >= r_min) & (oi_chg >= oi_exp)) | ((ret_atr <= -r_min) & (oi_chg <= oi_shr))
        short_sig = ((ret_atr <= -r_min) & (oi_chg >= oi_exp)) | ((ret_atr >= r_min) & (oi_chg <= oi_shr))
        actions = np.where(long_sig.fillna(False), "LONG", np.where(short_sig.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars, valid_mask=valid)

    if code == "CHAL_F_FUNDING_BASIS_DISLOC":
        zw = int(params["z_window_bars"])
        fz = _rolling_zscore(panel["funding_rate"], zw)
        bz = _rolling_zscore(panel["basis_bps"], zw)
        ft = float(params["funding_z_thresh"])
        bt = float(params["basis_z_thresh"])
        # Crowded long unwind when funding & basis both extreme positive and 1h momentum softens
        short_sig = (fz >= ft) & (bz >= bt) & (panel["ret_1"] <= 0.0)
        long_sig = (fz <= -ft) & (bz <= -bt) & (panel["ret_1"] >= 0.0)
        actions = np.where(long_sig.fillna(False), "LONG", np.where(short_sig.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars)

    if code == "CHAL_I_BREAKOUT_RETEST":
        dw = int(params["donchian_window"])
        rlb = int(params["retest_lookback_bars"])
        tol = float(params["retest_tolerance_atr"])
        vmult = float(params["vol_confirm_mult"])
        # Prior Donchian range strictly shifted by 1
        prior_hi = high.rolling(dw, min_periods=dw // 2).max().shift(1)
        prior_lo = low.rolling(dw, min_periods=dw // 2).min().shift(1)
        brk_up = (close > prior_hi) & (panel["vol_ratio_48"] >= vmult)
        brk_dn = (close < prior_lo) & (panel["vol_ratio_48"] >= vmult)
        # Recent breakout occurred 1..rlb bars ago, and current bar retests the TRUE broken Donchian level & holds
        recent_brk_up = brk_up.shift(1).rolling(rlb, min_periods=1).max().fillna(0.0) > 0
        recent_brk_dn = brk_dn.shift(1).rolling(rlb, min_periods=1).max().fillna(0.0) > 0
        level_up = prior_hi.where(brk_up).ffill().shift(1)
        level_dn = prior_lo.where(brk_dn).ffill().shift(1)
        retest_long = recent_brk_up & (low <= level_up + tol * atr) & (close > level_up) & (panel["ret_1"] > 0)
        retest_short = recent_brk_dn & (high >= level_dn - tol * atr) & (close < level_dn) & (panel["ret_1"] < 0)
        actions = np.where(retest_long.fillna(False), "LONG", np.where(retest_short.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars)

    if code == "CHAL_J_FAILED_BREAKOUT_REJECT":
        rw = int(params["range_window"])
        mw = float(params["min_wick_fraction"])
        ms = float(params["min_sweep_atr"])
        prior_hi = high.rolling(rw, min_periods=rw // 2).max().shift(1)
        prior_lo = low.rolling(rw, min_periods=rw // 2).min().shift(1)
        failed_up = (high > prior_hi + ms * atr) & (close < prior_hi) & (panel["upper_wick_frac"] >= mw)
        failed_dn = (low < prior_lo - ms * atr) & (close > prior_lo) & (panel["lower_wick_frac"] >= mw)
        actions = np.where(failed_dn.fillna(False), "LONG", np.where(failed_up.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars)

    if code == "CHAL_K_VWAP_MEAN_REVERSION":
        vw = int(params["vwap_window"])
        ze = float(params["z_entry"])
        max_ts = float(params["max_trend_strength"])
        typ = (high + low + close) / 3.0
        pv = (typ * panel["vol_quote"]).rolling(vw, min_periods=vw // 2).sum()
        vv = panel["vol_quote"].rolling(vw, min_periods=vw // 2).sum().replace(0.0, np.nan)
        vwap = pv / vv
        dev = (close - vwap) / vwap.replace(0.0, np.nan)
        dev_z = _rolling_zscore(dev, vw * 2)
        in_range = (panel["trend_strength_48"] <= max_ts) & (panel["rv_pct_720"].fillna(0.5) <= 0.80)
        long_sig = in_range & (dev_z <= -ze) & (panel["ret_1"] > 0)
        short_sig = in_range & (dev_z >= ze) & (panel["ret_1"] < 0)
        actions = np.where(long_sig.fillna(False), "LONG", np.where(short_sig.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars)

    if code == "CHAL_L_WEEKEND_LIQ_VOL_REGIME":
        ze = float(params["weekend_z_entry"])
        vrm = float(params["vol_ratio_max"])
        r24_z = _rolling_zscore(panel["ret_24"], 168)
        wknd_thin = panel["is_weekend_utc"] & (panel["vol_ratio_48"] <= vrm)
        long_sig = wknd_thin & (r24_z <= -ze) & (panel["ret_1"] > 0)
        short_sig = wknd_thin & (r24_z >= ze) & (panel["ret_1"] < 0)
        actions = np.where(long_sig.fillna(False), "LONG", np.where(short_sig.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars)

    if code == "CHAL_M_MACRO_EVENT_REACTION":
        imp_min = float(params["impulse_atr_min"])
        mode = str(params.get("mode", "continuation"))
        delay = max(1, int(params.get("post_event_bar_delay", 1)))
        # `fed_event_just_published` marks the first bar closing strictly AFTER publication;
        # `post_event_bar_delay=1` acts at that bar's close (entering on the next bar open),
        # and `delay>1` waits additional confirmed bars after publication.
        ev_bar = panel["fed_event_just_published"].shift(delay - 1, fill_value=False)
        imp_atr = panel["ret_1"] / (atr_pct + 1e-12)
        if mode == "fade":
            long_sig = ev_bar & (imp_atr <= -imp_min)
            short_sig = ev_bar & (imp_atr >= imp_min)
        else:
            long_sig = ev_bar & (imp_atr >= imp_min)
            short_sig = ev_bar & (imp_atr <= -imp_min)
        # Valid mask spans from first Fed RSS release in dataset to end
        ev_idx = panel.index[panel["fed_event_just_published"]]
        if len(ev_idx) > 0:
            valid = panel.index >= int(ev_idx.min())
        else:
            valid = pd.Series(False, index=panel.index)
        actions = np.where(long_sig.fillna(False), "LONG", np.where(short_sig.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=h_bars, valid_mask=pd.Series(valid, index=panel.index))

    if code == "CHAL_N_MTF_REGIME_ENSEMBLE":
        # Combines causal 1d trend (ema_24 vs ema_240) + 4h vol cap + sub-votes from F, I, J, K
        cap = float(params["stress_vol_pct_cap"])
        min_sc = float(params["min_consensus_score"])
        cd = int(params["cooldown_bars"])

        f_sig = generate_challenger_signals("CHAL_F_FUNDING_BASIS_DISLOC", panel, CHALLENGER_REGISTRY[5]["frozen_params"])
        i_sig = generate_challenger_signals("CHAL_I_BREAKOUT_RETEST", panel, CHALLENGER_REGISTRY[8]["frozen_params"])
        j_sig = generate_challenger_signals("CHAL_J_FAILED_BREAKOUT_REJECT", panel, CHALLENGER_REGISTRY[9]["frozen_params"])
        k_sig = generate_challenger_signals("CHAL_K_VWAP_MEAN_REVERSION", panel, CHALLENGER_REGISTRY[10]["frozen_params"])

        def _num(s: pd.Series) -> np.ndarray:
            return np.where(s == "LONG", 1.0, np.where(s == "SHORT", -1.0, 0.0))

        # Causal 1d trend direction & moderate trend bias
        mtf_trend = np.where(panel["ema_24"] > panel["ema_240"], 0.6, np.where(panel["ema_24"] < panel["ema_240"], -0.6, 0.0))
        vote_sum = _num(f_sig["action"]) + _num(i_sig["action"]) + _num(j_sig["action"]) + _num(k_sig["action"]) + mtf_trend
        safe_vol = panel["rv_pct_720"].fillna(0.5).to_numpy() <= cap
        actions = np.where(
            safe_vol & (vote_sum >= min_sc),
            "LONG",
            np.where(safe_vol & (vote_sum <= -min_sc), "SHORT", "NO_ACTION"),
        )
        return _finalize_signal_frame(panel, actions, sl_m, tp_m, cooldown_bars=cd)

    # --- Baselines ---
    if code == "BL3_SIMPLE_MOMENTUM":
        r24_a = panel["ret_24"] / (atr_pct * np.sqrt(24.0) + 1e-12)
        r72_a = panel["ret_72"] / (atr_pct * np.sqrt(72.0) + 1e-12)
        actions = np.where((r24_a > 0.5) & (r72_a > 0.5), "LONG", np.where((r24_a < -0.5) & (r72_a < -0.5), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, 1.5, 2.5, cooldown_bars=24)

    if code == "BL4_SIMPLE_MEAN_REVERSION":
        r24_z = _rolling_zscore(panel["ret_24"], 168)
        actions = np.where(r24_z <= -1.75, "LONG", np.where(r24_z >= 1.75, "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, 1.5, 2.0, cooldown_bars=12)

    if code == "BL5_MARKET_IMPLIED_NAIVE_DRIFT":
        # Contrarian extreme funding carry (>1.5 bps/8h) OR trailing 168h vol-scaled drift
        fr = panel["funding_rate"]
        drift_z = panel["ret_168"] / (panel["rv_168"].replace(0.0, np.nan) * np.sqrt(7.0 / 365.0) + 1e-12)
        long_sig = (fr <= -0.00015) | ((fr <= 0.00010) & (drift_z >= 1.0))
        short_sig = (fr >= 0.00015) | ((fr >= -0.00010) & (drift_z <= -1.0))
        actions = np.where(long_sig.fillna(False), "LONG", np.where(short_sig.fillna(False), "SHORT", "NO_ACTION"))
        return _finalize_signal_frame(panel, actions, 1.75, 2.5, cooldown_bars=24)

    raise ValueError(f"Unsupported challenger/baseline code: {code}")


def _extract_daily_returns(bt_result: dict[str, Any], initial_capital: float = 50_000.0) -> pd.Series:
    deq = bt_result.get("daily_equity")
    if deq is None or deq.empty:
        return pd.Series(dtype=float)
    e = deq.copy()
    e["date_utc"] = pd.to_datetime(e["date_utc"], utc=True)
    e = e.set_index("date_utc").sort_index()
    return e["daily_return"].astype(float).fillna(0.0)


def compute_block_bootstrap_p_value(
    daily_returns: np.ndarray,
    n_boot: int = 2000,
    block_days: int = 5,
    seed: int = 42,
) -> float:
    """One-sided circular block bootstrap (Politis & Romano 1992) p-value testing H0: E[r] <= 0.

    Uses Phipson & Smyth (2010) finite-sample continuity correction `(1 + count) / (n_boot + 1)`.
    """
    r = np.asarray(daily_returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 5 or float(np.std(r)) <= 1e-12:
        return 1.0
    obs_mean = float(np.mean(r))
    centered = r - obs_mean
    rng = np.random.default_rng(seed)
    blk = max(1, min(block_days, n))
    n_blocks = int(math.ceil(n / blk))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(blk)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    boot_means = centered[idx].mean(axis=1)
    return float((1.0 + float(np.sum(boot_means >= obs_mean))) / float(n_boot + 1))


def compute_benjamini_hochberg_q(p_values: list[float]) -> list[float]:
    """Exact Benjamini-Hochberg step-up FDR q-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    ranked_p = np.asarray(p_values, dtype=float)[order]
    raw_q = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = min(1.0, ranked_p[i] * m / rank)
        running_min = min(running_min, val)
        raw_q[i] = running_min
    out = np.empty(m, dtype=float)
    out[order] = raw_q
    return [round(float(x), 6) for x in out]


def compute_deflated_sharpe_ratio(
    daily_returns: np.ndarray,
    n_trials: int,
    trial_sharpe_variance: float | None = None,
) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio (probability true SR > SR_0)."""
    r = np.asarray(daily_returns, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 10 or float(np.std(r, ddof=1)) <= 1e-12:
        return 0.0
    sr_daily = float(np.mean(r) / np.std(r, ddof=1))
    g3 = float(skew(r, bias=False)) if t >= 3 else 0.0
    # scipy kurtosis(fisher=False) is raw Pearson kurtosis K (Normal = 3.0)
    k_raw = float(kurtosis(r, fisher=False, bias=False)) if t >= 4 else 3.0
    v_sr = float(trial_sharpe_variance) if (trial_sharpe_variance is not None and trial_sharpe_variance > 0) else (1.0 / max(t - 1, 1))

    if n_trials <= 1:
        sr_0 = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr_0 = math.sqrt(v_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    denom_sq = max(1e-12, (1.0 - g3 * sr_daily + ((k_raw - 1.0) / 4.0) * (sr_daily**2)) / max(t - 1, 1))
    z_stat = (sr_daily - sr_0) / math.sqrt(denom_sq)
    return round(float(norm.cdf(z_stat)), 6)


def compute_whites_reality_check(
    aligned_daily_returns: dict[str, pd.Series],
    n_boot: int = 2000,
    block_days: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """White's Reality Check (2000) joint circular block-bootstrap test across aligned candidate strategies."""
    if not aligned_daily_returns:
        return {"p_value_wrc": 1.0, "n_strategies": 0, "n_days": 0, "best_strategy": None}
    mat_df = pd.DataFrame(aligned_daily_returns).fillna(0.0)
    if len(mat_df) < 10 or mat_df.shape[1] == 0:
        return {"p_value_wrc": 1.0, "n_strategies": int(mat_df.shape[1]), "n_days": int(len(mat_df)), "best_strategy": None}

    arr = mat_df.to_numpy(dtype=float)  # T x K
    t, k = arr.shape
    obs_means = arr.mean(axis=0)
    best_idx = int(np.argmax(obs_means))
    obs_max = float(obs_means[best_idx])
    centered = arr - obs_means[None, :]

    rng = np.random.default_rng(seed)
    blk = max(1, min(block_days, t))
    n_blocks = int(math.ceil(t / blk))
    starts = rng.integers(0, t, size=(n_boot, n_blocks))
    offsets = np.arange(blk)
    idx = (starts[:, :, None] + offsets[None, None, :]) % t
    idx = idx.reshape(n_boot, -1)[:, :t]  # n_boot x T

    boot_max = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        boot_max[b] = float(centered[idx[b], :].mean(axis=0).max())

    p_wrc = float((1.0 + float(np.sum(boot_max >= obs_max))) / float(n_boot + 1))
    return {
        "p_value_wrc": round(p_wrc, 6),
        "observed_best_strategy": str(mat_df.columns[best_idx]),
        "observed_best_mean_daily_return": round(obs_max, 8),
        "n_strategies_jointly_tested": int(k),
        "aligned_days": int(t),
        "bootstrap_iterations": int(n_boot),
        "block_days": int(blk),
    }


def _evaluate_buy_and_hold_ew(
    panels: dict[str, pd.DataFrame],
    spot_params: CostParameters,
    initial_capital: float = 50_000.0,
) -> tuple[dict[str, Any], pd.Series]:
    """Equal-weight BTC/ETH/SOL spot buy-and-hold after realistic spot taker fee + half-spread."""
    syms = sorted(panels.keys())
    alloc = initial_capital / max(len(syms), 1)
    one_way_cost = spot_params.taker_fee_rate + (spot_params.base_half_spread_bps / 10_000.0)

    eq_series_list = []
    for sym in syms:
        df = panels[sym].sort_values("timestamp").reset_index(drop=True)
        entry_px = float(df["open"].iloc[0]) * (1.0 + one_way_cost)
        qty = alloc / entry_px
        # Mark-to-market minus exit friction
        mtm = qty * df["close"].astype(float) * (1.0 - one_way_cost)
        eq_series_list.append(pd.Series(mtm.to_numpy(), index=df["timestamp"], name=sym))

    port_eq = pd.concat(eq_series_list, axis=1).ffill().sum(axis=1)
    eq_df = pd.DataFrame({"timestamp": port_eq.index, "equity_usdt": port_eq.to_numpy()})
    daily_eq = eq_df.set_index("timestamp")["equity_usdt"].resample("1D").last().dropna()
    prev = daily_eq.shift(1).fillna(initial_capital)
    daily_ret = ((daily_eq - prev) / prev.replace(0.0, np.nan)).fillna(0.0)

    net_pnl = float(port_eq.iloc[-1] - initial_capital)
    peak = port_eq.cummax()
    mdd = float(((peak - port_eq) / peak.replace(0.0, np.nan)).max())
    sd = float(daily_ret.std(ddof=1)) if len(daily_ret) > 1 else 0.0
    sharpe = float((daily_ret.mean() / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0
    return (
        {
            "code": "BL1_BUY_AND_HOLD_EW",
            "name": "Equal-Weight Spot Buy & Hold (BTC/ETH/SOL)",
            "trade_count": len(syms),
            "net_profit_usdt": round(net_pnl, 2),
            "roi_pct": round((net_pnl / initial_capital) * 100.0, 2),
            "sharpe_ratio": round(sharpe, 4),
            "max_drawdown_pct": round(mdd * 100.0, 2),
            "profit_factor": None,
            "avg_daily_profit_usdt": round(net_pnl / max(len(daily_ret), 1), 2),
        },
        daily_ret,
    )


def _run_strategy_eval(
    code: str,
    panels: dict[str, pd.DataFrame],
    params: dict[str, Any],
    cost_params: CostParameters,
    mmr_tiers: dict[str, InstrumentTierSchedule],
    initial_capital: float = 50_000.0,
) -> tuple[dict[str, Any], pd.Series, dict[str, Any]]:
    sig_map = {sym: generate_challenger_signals(code, p, params) for sym, p in panels.items()}
    h_bars = int(params.get("horizon_bars", 12))
    bt = run_portfolio_backtest(
        sig_map,
        BacktestConfig(
            initial_capital_usdt=initial_capital,
            market_type="perp",
            leverage=1.0,
            horizon_bars=h_bars,
            allow_short=True,
            cost_params=cost_params,
        ),
        mmr_tiers=mmr_tiers,
    )
    metrics = evaluate_backtest_metrics(bt, daily_profit_target_usdt=200.0, bootstrap_iterations=1000, bootstrap_block_days=5)
    daily_ret = _extract_daily_returns(bt, initial_capital=initial_capital)

    # Purged 4-fold chronological split stability (48h purge embargo between consecutive folds)
    fold_stats: list[dict[str, Any]] = []
    if not daily_ret.empty and len(daily_ret) >= 28:
        n_folds = 4
        fold_len = len(daily_ret) // n_folds
        purge_days = 2  # 48h embargo
        for fi in range(n_folds):
            s_idx = fi * fold_len + (purge_days if fi > 0 else 0)
            e_idx = (fi + 1) * fold_len if fi < n_folds - 1 else len(daily_ret)
            sub = daily_ret.iloc[s_idx:e_idx]
            if len(sub) < 5:
                continue
            sd = float(sub.std(ddof=1))
            f_sh = float((sub.mean() / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0
            f_ret = float((np.prod(1.0 + sub.to_numpy()) - 1.0) * 100.0)
            fold_stats.append(
                {
                    "fold": fi + 1,
                    "start_utc": sub.index[0].strftime("%Y-%m-%d"),
                    "end_utc": sub.index[-1].strftime("%Y-%m-%d"),
                    "days": int(len(sub)),
                    "return_pct": round(f_ret, 3),
                    "sharpe": round(f_sh, 3),
                }
            )
    positive_folds = sum(1 for f in fold_stats if f["return_pct"] > 0)

    trades_list = bt.get("trades", [])
    gross_pnl = float(sum(float(t.get("gross_pnl_raw_usdt", t.get("gross_pnl_usdt", 0.0))) for t in trades_list))
    closed_net_pnl = float(sum(float(t.get("net_pnl_usdt", 0.0)) for t in trades_list))
    raw_sum = bt.get("summary_raw", {})
    total_costs = (
        float(raw_sum.get("total_fees_usdt", 0.0))
        + float(raw_sum.get("total_slippage_usdt", 0.0))
        - float(raw_sum.get("total_funding_pnl_usdt", 0.0))
    )
    boot_ci = metrics.get("bootstrap_95_ci", {}).get("daily_pnl_ci95_usdt", [None, None])

    summary = {
        "code": code,
        "trade_count": int(metrics.get("trade_count", 0)),
        "covered_days": int(len(daily_ret)),
        "gross_pnl_usdt": round(gross_pnl, 2),
        "closed_trades_net_pnl_usdt": round(closed_net_pnl, 2),
        "total_costs_usdt": round(total_costs, 2),
        "net_profit_usdt": float(metrics.get("net_profit_usdt", 0.0)),
        "roi_pct": float(metrics.get("roi_pct", 0.0)),
        "sharpe_ratio": float(metrics.get("sharpe_ratio", 0.0)),
        "sortino_ratio": float(metrics.get("sortino_ratio", 0.0)),
        "profit_factor": float(metrics.get("profit_factor", 0.0)),
        "max_drawdown_pct": float(metrics.get("max_drawdown_pct", 0.0)),
        "win_rate": round(float(metrics.get("win_rate_pct", 0.0)) / 100.0, 4),
        "avg_daily_profit_usdt": float(metrics.get("avg_daily_pnl_usdt", 0.0)),
        "bootstrap_ci_95_daily_usdt": boot_ci,
        "purged_chronological_folds": fold_stats,
        "positive_folds_ratio": round(positive_folds / max(len(fold_stats), 1), 4) if fold_stats else None,
    }
    return summary, daily_ret, bt


def _load_dev_panels(cfg: AppConfig) -> dict[str, pd.DataFrame]:
    ev_path = cfg.data_dir / "intelligence" / "events_deduped.json"
    fed_times: list[pd.Timestamp] = []
    if ev_path.is_file():
        evs = json.loads(ev_path.read_text(encoding="utf-8"))
        for e in evs:
            if e.get("feed_id") in {"fed_all", "fed_monetary"} and e.get("timestamp_verified"):
                t = e.get("published_at_utc")
                if t:
                    fed_times.append(pd.to_datetime(t, utc=True))

    panels: dict[str, pd.DataFrame] = {}
    for sym in cfg.core_instruments:
        perp = _load_parquet_opt(cfg.data_dir / "core" / "ohlcv" / f"{sym}_swap_1h.parquet")
        spot = _load_parquet_opt(cfg.data_dir / "core" / "ohlcv" / f"{sym}_spot_1h.parquet")
        fund = _load_parquet_opt(cfg.data_dir / "core" / "derivatives" / f"{sym}_funding_8h_combined.parquet")
        if fund is None:
            fund = _load_parquet_opt(cfg.data_dir / "core" / "derivatives" / f"{sym}_funding_8h.parquet")
        oi = _load_parquet_opt(cfg.data_dir / "core" / "derivatives" / f"{sym}_oi_1h.parquet")
        pt = _load_parquet_opt(cfg.data_dir / "core" / "derivatives" / f"{sym}_perp_taker_1h.parquet")
        st = _load_parquet_opt(cfg.data_dir / "core" / "derivatives" / f"{sym}_spot_taker_1h.parquet")
        assert perp is not None, f"Missing dev swap_1h for {sym}"
        panels[sym] = build_causal_market_panel(perp, spot, fund, oi, pt, st, fed_event_times_utc=fed_times)
    return panels


def _load_oot_panels(cfg: AppConfig) -> dict[str, pd.DataFrame]:
    oot_dir = cfg.data_dir / "phase9" / "unseen_oot_2025h2"
    panels: dict[str, pd.DataFrame] = {}
    for sym in cfg.core_instruments:
        perp = _load_parquet_opt(oot_dir / f"{sym}_perp_1h.parquet")
        spot = _load_parquet_opt(oot_dir / f"{sym}_spot_1h.parquet")
        fund = _load_parquet_opt(oot_dir / f"{sym}_funding_8h.parquet")
        if perp is None:
            raise FileNotFoundError(f"Unseen OOT data missing: {oot_dir / f'{sym}_perp_1h.parquet'}")
        panels[sym] = build_causal_market_panel(perp, spot, fund)
    return panels


def run_phase9_challenger_research(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute complete Phase 9 Section 3 & Section 4 challenger research & statistical validation."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)

    prereg_path = out_dir / "preregistered_hypotheses.json"
    if not prereg_path.is_file():
        raise RuntimeError("Pre-registration artifact missing. Run preregistration before challenger research.")
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))

    p4 = json.loads((cfg.artifacts_dir / "backtest" / "phase4_backtest_report.json").read_text(encoding="utf-8"))
    perp_params = CostParameters(**p4["cost_assumptions"]["perp"])
    spot_params = CostParameters(**p4["cost_assumptions"]["spot"])
    mmr_tiers = load_okx_mmr_tiers(cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json")

    dev_panels = _load_dev_panels(cfg)
    oot_panels = _load_oot_panels(cfg)

    # 1. Baselines on BOTH Dev (365d) and Unseen OOT (183d)
    baselines_dev: dict[str, Any] = {}
    baselines_oot: dict[str, Any] = {}
    for split_name, panels, target_dict in (
        ("DEV_365D", dev_panels, baselines_dev),
        ("UNSEEN_OOT_2025H2", oot_panels, baselines_oot),
    ):
        bh_res, _ = _evaluate_buy_and_hold_ew(panels, spot_params)
        target_dict["BL1_BUY_AND_HOLD_EW"] = bh_res
        target_dict["BL2_CASH_NO_ACTION"] = {
            "code": "BL2_CASH_NO_ACTION",
            "name": "Cash / NO_ACTION",
            "trade_count": 0,
            "net_profit_usdt": 0.0,
            "roi_pct": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "profit_factor": 0.0,
            "avg_daily_profit_usdt": 0.0,
        }
        for bl_code, bl_h in (
            ("BL3_SIMPLE_MOMENTUM", 24),
            ("BL4_SIMPLE_MEAN_REVERSION", 12),
            ("BL5_MARKET_IMPLIED_NAIVE_DRIFT", 24),
        ):
            res, _, _ = _run_strategy_eval(bl_code, panels, {"horizon_bars": bl_h}, perp_params, mmr_tiers)
            target_dict[bl_code] = res

    # 2. Challengers A–N on Dev + Cost Sensitivity + Parameter Stability + One-Shot Unseen OOT
    challenger_results: dict[str, Any] = {}
    dev_daily_returns_full: dict[str, pd.Series] = {}
    dev_p_raw_list: list[tuple[str, float]] = []
    dev_daily_sharpes: list[float] = []

    oot_daily_returns_full: dict[str, pd.Series] = {}
    oot_p_raw_list: list[tuple[str, float]] = []
    oot_daily_sharpes: list[float] = []

    for spec in CHALLENGER_REGISTRY:
        cid = spec["id"]
        code = spec["code"]
        status = spec["historical_status"]

        if status == "BLOCKED_HISTORICAL_REQUIRES_PROSPECTIVE_COLLECTION":
            challenger_results[code] = {
                "id": cid,
                "code": code,
                "name": spec["name"],
                "name_zh": spec["name_zh"],
                "historical_status": status,
                "historical_backtest_attempted": False,
                "data_coverage_note": spec["data_coverage_note"],
                "dev_evaluation": None,
                "unseen_oot_2025h2_evaluation": None,
                "cost_sensitivity": None,
                "parameter_stability": None,
                "verdict": "BLOCKED_HISTORICAL_PROSPECTIVE_COLLECTION_ACTIVE",
            }
            continue

        fparams = dict(spec["frozen_params"])
        dev_res, dev_dr, _ = _run_strategy_eval(code, dev_panels, fparams, perp_params, mmr_tiers)
        p_raw_dev = compute_block_bootstrap_p_value(dev_dr.to_numpy())
        dev_res["bootstrap_p_value_raw"] = round(p_raw_dev, 6)
        dev_p_raw_list.append((code, p_raw_dev))
        if len(dev_dr) > 5 and float(dev_dr.std(ddof=1)) > 1e-12:
            dev_daily_sharpes.append(float(dev_dr.mean() / dev_dr.std(ddof=1)))
        if status == "TESTABLE_FULL_DEV_AND_UNSEEN_OOT":
            dev_daily_returns_full[code] = dev_dr

        # Cost sensitivity on Dev (0.5x, 1.0x, 1.5x, 2.0x + Maker-entry assumption)
        cost_sens: dict[str, Any] = {}
        for c_lbl, mult, use_maker in (
            ("0.5x_friction", 0.5, False),
            ("1.0x_base_taker", 1.0, False),
            ("1.5x_friction", 1.5, False),
            ("2.0x_friction", 2.0, False),
            ("maker_2bps_half_spread", 0.5, True),
        ):
            cp = CostParameters(
                market_type="perp",
                taker_fee_rate=perp_params.taker_fee_rate * (1.0 if use_maker else mult),
                maker_fee_rate=perp_params.maker_fee_rate * (1.0 if use_maker else mult),
                entry_is_maker=use_maker,
                exit_is_maker=use_maker,
                base_half_spread_bps=perp_params.base_half_spread_bps * mult,
                impact_coefficient_bps=perp_params.impact_coefficient_bps * mult,
                liquidation_fee_rate=perp_params.liquidation_fee_rate,
            )
            cs_res, _, _ = _run_strategy_eval(code, dev_panels, fparams, cp, mmr_tiers)
            cost_sens[c_lbl] = {
                "net_profit_usdt": cs_res["net_profit_usdt"],
                "sharpe_ratio": cs_res["sharpe_ratio"],
                "profit_factor": cs_res["profit_factor"],
                "trade_count": cs_res["trade_count"],
            }

        # Parameter stability grid on Dev
        stab_runs: list[dict[str, Any]] = []
        for delta_p in spec.get("stability_grid", []):
            p_var = dict(fparams)
            p_var.update(delta_p)
            st_res, _, _ = _run_strategy_eval(code, dev_panels, p_var, perp_params, mmr_tiers)
            stab_runs.append(
                {
                    "override": delta_p,
                    "trade_count": st_res["trade_count"],
                    "net_profit_usdt": st_res["net_profit_usdt"],
                    "sharpe_ratio": st_res["sharpe_ratio"],
                    "max_drawdown_pct": st_res["max_drawdown_pct"],
                }
            )
        pos_neighbors = sum(1 for r in stab_runs if r["net_profit_usdt"] > 0)
        stab_summary = {
            "neighbors_tested": len(stab_runs),
            "positive_net_neighbors": pos_neighbors,
            "positive_neighbor_ratio": round(pos_neighbors / max(len(stab_runs), 1), 4) if stab_runs else None,
            "median_neighbor_sharpe": round(float(np.median([r["sharpe_ratio"] for r in stab_runs])), 4) if stab_runs else None,
            "runs": stab_runs,
        }

        # One-shot Unseen OOT 2025H2 (ONLY for full-history challengers with actual unseen feeds!)
        oot_res: dict[str, Any] | None = None
        oot_cost_1_5x_net: float | None = None
        if status == "TESTABLE_FULL_DEV_AND_UNSEEN_OOT":
            oot_res, oot_dr, _ = _run_strategy_eval(code, oot_panels, fparams, perp_params, mmr_tiers)
            p_raw_oot = compute_block_bootstrap_p_value(oot_dr.to_numpy())
            oot_res["bootstrap_p_value_raw"] = round(p_raw_oot, 6)
            oot_p_raw_list.append((code, p_raw_oot))
            oot_daily_returns_full[code] = oot_dr
            if len(oot_dr) > 5 and float(oot_dr.std(ddof=1)) > 1e-12:
                oot_daily_sharpes.append(float(oot_dr.mean() / oot_dr.std(ddof=1)))
            cp_15 = CostParameters(
                taker_fee_rate=perp_params.taker_fee_rate * 1.5,
                maker_fee_rate=perp_params.maker_fee_rate * 1.5,
                base_half_spread_bps=perp_params.base_half_spread_bps * 1.5,
                impact_coefficient_bps=perp_params.impact_coefficient_bps * 1.5,
                liquidation_fee_rate=perp_params.liquidation_fee_rate,
            )
            oot_15, _, _ = _run_strategy_eval(code, oot_panels, fparams, cp_15, mmr_tiers)
            oot_cost_1_5x_net = oot_15["net_profit_usdt"]
            oot_res["net_profit_at_1_5x_cost_usdt"] = oot_cost_1_5x_net

        challenger_results[code] = {
            "id": cid,
            "code": code,
            "name": spec["name"],
            "name_zh": spec["name_zh"],
            "historical_status": status,
            "historical_backtest_attempted": True,
            "data_coverage_note": spec["data_coverage_note"],
            "frozen_params": fparams,
            "dev_evaluation": dev_res,
            "unseen_oot_2025h2_evaluation": oot_res,
            "cost_sensitivity_dev": cost_sens,
            "parameter_stability_dev": stab_summary,
            "_dev_daily_ret": dev_dr,  # stripped before JSON save
            "_oot_daily_ret": oot_daily_returns_full.get(code),
        }

    # 3. Multiple-Testing Controls (Bonferroni, BH-FDR, Deflated Sharpe Ratio, White's Reality Check)
    # Use homogeneous 366d cross-sectional V_SR for full-history Dev family (avoiding short-window noise distortion)
    # and theoretical 1/(T-1) variance for limited-history Dev challengers (explicitly including 0-trade CHAL_B in N_trials).
    m_dev = len(dev_p_raw_list)
    bh_dev = compute_benjamini_hochberg_q([p for _, p in dev_p_raw_list])
    full6_dev_sharpes = [
        float(dr.mean() / dr.std(ddof=1)) if (len(dr) > 5 and float(dr.std(ddof=1)) > 1e-12) else 0.0
        for dr in dev_daily_returns_full.values()
    ]
    var_sr_dev_full6 = float(np.var(full6_dev_sharpes, ddof=1)) if len(full6_dev_sharpes) > 1 else None
    for (code, p_raw), q_val in zip(dev_p_raw_list, bh_dev):
        dr = challenger_results[code]["_dev_daily_ret"]
        is_full6 = challenger_results[code]["historical_status"] == "TESTABLE_FULL_DEV_AND_UNSEEN_OOT"
        dsr = compute_deflated_sharpe_ratio(
            dr.to_numpy(),
            n_trials=(len(full6_dev_sharpes) if is_full6 else m_dev),
            trial_sharpe_variance=(var_sr_dev_full6 if is_full6 else None),
        )
        challenger_results[code]["dev_evaluation"]["bonferroni_p"] = round(min(1.0, p_raw * m_dev), 6)
        challenger_results[code]["dev_evaluation"]["bh_fdr_q"] = q_val
        challenger_results[code]["dev_evaluation"]["deflated_sharpe_ratio"] = dsr
        challenger_results[code]["dev_evaluation"]["dsr_variance_method"] = (
            "homogeneous_full6_366d_empirical_var" if is_full6 else "limited_window_theoretical_1_over_T_minus_1"
        )

    m_oot = len(oot_p_raw_list)
    bh_oot = compute_benjamini_hochberg_q([p for _, p in oot_p_raw_list])
    full6_oot_sharpes = [
        float(dr.mean() / dr.std(ddof=1)) if (len(dr) > 5 and float(dr.std(ddof=1)) > 1e-12) else 0.0
        for dr in oot_daily_returns_full.values()
    ]
    var_sr_oot = float(np.var(full6_oot_sharpes, ddof=1)) if len(full6_oot_sharpes) > 1 else None
    for (code, p_raw), q_val in zip(oot_p_raw_list, bh_oot):
        dr = challenger_results[code]["_oot_daily_ret"]
        dsr = compute_deflated_sharpe_ratio(dr.to_numpy(), n_trials=m_oot, trial_sharpe_variance=var_sr_oot)
        challenger_results[code]["unseen_oot_2025h2_evaluation"]["bonferroni_p"] = round(min(1.0, p_raw * m_oot), 6)
        challenger_results[code]["unseen_oot_2025h2_evaluation"]["bh_fdr_q"] = q_val
        challenger_results[code]["unseen_oot_2025h2_evaluation"]["deflated_sharpe_ratio"] = dsr

    wrc_dev = compute_whites_reality_check(dev_daily_returns_full)
    wrc_oot = compute_whites_reality_check(oot_daily_returns_full)

    # 4. Apply ALL pre-registered promotion/rejection gates to every challenger
    passed_any = 0
    for code, rec in challenger_results.items():
        rec.pop("_dev_daily_ret", None)
        rec.pop("_oot_daily_ret", None)
        if not rec["historical_backtest_attempted"]:
            continue

        dev_e = rec["dev_evaluation"]
        oot_e = rec["unseen_oot_2025h2_evaluation"]
        stab = rec["parameter_stability_dev"]
        c15_dev = rec["cost_sensitivity_dev"]["1.5x_friction"]["net_profit_usdt"]

        fail_reasons: list[str] = []
        if dev_e["net_profit_usdt"] <= 0:
            fail_reasons.append(f"dev_net_pnl_non_positive ({dev_e['net_profit_usdt']})")
        if c15_dev <= 0:
            fail_reasons.append(f"dev_1_5x_cost_non_positive ({c15_dev})")
        if dev_e["sharpe_ratio"] < 1.0:
            fail_reasons.append(f"dev_sharpe_below_1_0 ({dev_e['sharpe_ratio']})")
        if dev_e["profit_factor"] < 1.20:
            fail_reasons.append(f"dev_pf_below_1_20 ({dev_e['profit_factor']})")
        if dev_e["max_drawdown_pct"] > 15.0:
            fail_reasons.append(f"dev_mdd_above_15pct ({dev_e['max_drawdown_pct']}%)")
        if dev_e["bh_fdr_q"] > 0.05:
            fail_reasons.append(f"dev_bh_fdr_fail (q={dev_e['bh_fdr_q']})")
        if dev_e["deflated_sharpe_ratio"] < 0.95:
            fail_reasons.append(f"dev_dsr_below_0_95 ({dev_e['deflated_sharpe_ratio']})")
        if rec["historical_status"] == "TESTABLE_FULL_DEV_AND_UNSEEN_OOT" and wrc_dev["p_value_wrc"] > 0.05:
            fail_reasons.append(f"dev_whites_reality_check_fail (p={wrc_dev['p_value_wrc']})")
        if stab["positive_neighbor_ratio"] is not None and stab["positive_neighbor_ratio"] < 0.70:
            fail_reasons.append(f"param_stability_below_70pct ({stab['positive_neighbor_ratio']})")

        if oot_e is None:
            fail_reasons.append("limited_history_dev_only_no_unseen_oot_2025h2")
        else:
            if oot_e["trade_count"] < 15:
                fail_reasons.append(f"oot_trades_below_15 ({oot_e['trade_count']})")
            if oot_e["net_profit_usdt"] <= 0:
                fail_reasons.append(f"oot_net_pnl_non_positive ({oot_e['net_profit_usdt']})")
            if oot_e.get("net_profit_at_1_5x_cost_usdt", -1.0) <= 0:
                fail_reasons.append(f"oot_1_5x_cost_non_positive ({oot_e.get('net_profit_at_1_5x_cost_usdt')})")
            if oot_e["sharpe_ratio"] < 1.0:
                fail_reasons.append(f"oot_sharpe_below_1_0 ({oot_e['sharpe_ratio']})")
            if oot_e["profit_factor"] < 1.20:
                fail_reasons.append(f"oot_pf_below_1_20 ({oot_e['profit_factor']})")
            if oot_e["max_drawdown_pct"] > 15.0:
                fail_reasons.append(f"oot_mdd_above_15pct ({oot_e['max_drawdown_pct']}%)")
            if oot_e["bh_fdr_q"] > 0.05:
                fail_reasons.append(f"oot_bh_fdr_fail (q={oot_e['bh_fdr_q']})")
            if oot_e["deflated_sharpe_ratio"] < 0.95:
                fail_reasons.append(f"oot_dsr_below_0_95 ({oot_e['deflated_sharpe_ratio']})")
            if wrc_oot["p_value_wrc"] > 0.05:
                fail_reasons.append(f"oot_whites_reality_check_fail (p={wrc_oot['p_value_wrc']})")

        # Even if historical gates passed, prospective >=30 outcomes gate still blocks promotion!
        if not fail_reasons:
            passed_any += 1
            rec["verdict"] = "HISTORICAL_CANDIDATE_PENDING_PROSPECTIVE_30_OUTCOMES"
        else:
            rec["verdict"] = "REJECTED_PROFITABILITY_NOT_PROVEN"
        rec["gate_failure_reasons"] = fail_reasons

    now_utc = utc_now_iso()
    report = {
        "section": "PHASE_9_SECTIONS_3_AND_4_CHALLENGER_RESEARCH",
        "generated_at_utc": now_utc,
        "generated_at_beijing": format_beijing(now_utc),
        "safety_contract": safety,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "preregistered_at_utc": prereg["preregistered_at_utc"],
        "epistemic_classification": {
            "dev_window": "2025-12-13..2026-12-13 (DEVELOPMENT_DATA_ONLY — includes demoted Phase 4 holdout)",
            "unseen_oot_window": "2025-06-13..2025-12-12 (UNSEEN_PRE_PERIOD_OOT_2025H2 — one-shot backward OOT test, NOT prospective proof)",
        },
        "multiple_testing_family_summary": {
            "dev_tested_challengers": m_dev,
            "oot_tested_challengers": m_oot,
            "blocked_historical_challengers": 3,
            "whites_reality_check_dev_full6": wrc_dev,
            "whites_reality_check_oot_full6": wrc_oot,
            "challengers_passing_all_historical_gates": passed_any,
            "overall_profitability_verdict": "PROFITABILITY_NOT_PROVEN",
        },
        "baselines": {
            "dev_365d": baselines_dev,
            "unseen_oot_2025h2": baselines_oot,
        },
        "challengers": challenger_results,
    }
    (out_dir / "challenger_research_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
