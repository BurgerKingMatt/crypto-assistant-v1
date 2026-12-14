"""Phase 13B Sections 3, 5 & 7: Preregistered All-Regime Challengers (A through L).

Implements 14 preregistered isolated strategy challengers across ALL requested
categories (A-L) and native horizons (15m, 1h, 4h, 12h, 1d), using strictly
causal point-in-time exchange data, exact 8-hour perpetual funding accounting,
conservative short collateral/borrow buffer, isolated liquidation verification,
realistic OKX fee/spread/slippage profiles (scalable 1.0x-3.0x), and execution
stress hooks (delay, adverse gap, regime misclassification, missing data).

ZERO lookahead bias. ZERO fabricated historical L2/liquidation/OI observations.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from crypto_assistant_v1.backtest.margin import compute_isolated_liquidation_price, load_okx_mmr_tiers, lookup_mmr
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile, OKX_SPECS_PATH
from crypto_assistant_v1.phase12.adaptive_benchmark import _causal_intraday_regime
from crypto_assistant_v1.phase13b.data_layer import ALT_13_UNIVERSE, CORE_3_SYMBOLS, PERP_14_UNIVERSE
from crypto_assistant_v1.safety import assert_safety_contract

EVAL_START_2022 = pd.Timestamp("2022-01-01T00:00:00Z")
EVAL_END_2026 = pd.Timestamp("2026-12-14T00:00:00Z")


@dataclass(frozen=True)
class StressConfig:
    cost_mult: float = 1.0
    delay_bars: int = 0
    adverse_stop_gap_bps: float = 0.0
    regime_flip_prob: float = 0.0
    missing_data_prob: float = 0.0
    short_borrow_bps_per_day: float = 0.5  # Conservative perpetual short margin/funding-basis buffer
    seed: int = 1337


PREREGISTERED_PHASE13B_CHALLENGERS: list[dict[str, Any]] = [
    {
        "strategy_id": "P13B_A_BEAR_DONCHIAN_SHORT_4H",
        "letter": "A",
        "display_name_zh": "熊市唐奇安波动缩放做空（4H）",
        "display_name_en": "Vol-Scaled Bear Donchian Short (4H)",
        "category": "BEAR_TREND_SHORT",
        "target_regimes": ["BEAR_TREND", "HIGH_VOLATILITY", "SIDEWAYS"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "4h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "FULL_VERIFIED_OKX_4H_SWAP_AND_8H_FUNDING",
        "parameters": {
            "donchian_entry_low": 20,
            "donchian_exit_high": 10,
            "daily_ema_trend": 200,
            "hard_stop_pct": 0.04,
            "target_ann_vol_per_sleeve": 0.25,
            "max_gross_exposure": 1.0,
            "funding_crowding_floor_8h": -0.0005,
            "avoid_regime": "BULL_TREND",
        },
    },
    {
        "strategy_id": "P13B_A2_REGIME_BEAR_DONCHIAN_SHORT_4H",
        "letter": "A",
        "display_name_zh": "纯熊市门控唐奇安做空（4H）",
        "display_name_en": "Regime-Gated Bear Donchian Short (4H)",
        "category": "BEAR_TREND_SHORT",
        "target_regimes": ["BEAR_TREND"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "4h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "FULL_VERIFIED_OKX_4H_SWAP_AND_8H_FUNDING",
        "parameters": {
            "donchian_entry_low": 20,
            "donchian_exit_high": 10,
            "daily_ema_trend": 200,
            "hard_stop_pct": 0.04,
            "target_ann_vol_per_sleeve": 0.25,
            "max_gross_exposure": 1.0,
            "funding_crowding_floor_8h": -0.0005,
            "only_regime": "BEAR_TREND",
        },
    },
    {
        "strategy_id": "P13B_B_EMA_PULLBACK_SHORT_4H",
        "letter": "B",
        "display_name_zh": "下跌趋势均线回抽做空（4H）",
        "display_name_en": "EMA Trend Pullback Short (4H)",
        "category": "BEAR_TREND_SHORT",
        "target_regimes": ["BEAR_TREND", "HIGH_VOLATILITY"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "4h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "FULL_VERIFIED_OKX_4H_SWAP_AND_8H_FUNDING",
        "parameters": {
            "ema_fast": 20,
            "ema_slow": 50,
            "daily_ema_trend": 200,
            "adx_min": 20.0,
            "stop_atr_mult": 2.0,
            "tp_atr_mult": 3.5,
            "max_hold_bars": 18,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_C_XSEC_WEAKNESS_SHORT_1D",
        "letter": "C",
        "display_name_zh": "截面弱势山寨做空（日线）",
        "display_name_en": "Cross-Sectional Relative Weakness Short (1D)",
        "category": "BEAR_XSEC_SHORT",
        "target_regimes": ["BEAR_TREND", "HIGH_VOLATILITY"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "1d",
        "contract_type": "USDT_PERPETUAL_SWAP",
        "universe": list(PERP_14_UNIVERSE),
        "feature_completeness": "FULL_VERIFIED_14_PERP_1D_AND_8H_FUNDING_PLUS_DELISTED_AUDIT",
        "parameters": {
            "momentum_lookback_days": 28,
            "vol_lookback_days": 20,
            "short_bottom_n": 4,
            "rebalance_weekday": 0,
            "btc_sma_gate": 100,
            "active_regimes": ["BEAR_TREND", "HIGH_VOLATILITY"],
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_D_FUNDING_OI_DIV_4H",
        "letter": "D",
        "display_name_zh": "资金费率与持仓量背离（4H·含真实OI）",
        "display_name_en": "Funding Rate & Open Interest Divergence (4H, Verified OI)",
        "category": "DERIVATIVES_FLOW",
        "target_regimes": ["HIGH_VOLATILITY", "SIDEWAYS", "BEAR_TREND"],
        "exposure_direction": "LONG_SHORT",
        "native_timeframe": "4h",
        "contract_type": "OKX_PERPETUAL_SWAP_WITH_BYBIT_VERIFIED_OI",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "VERIFIED_BYBIT_4H_OI_WINDOW_2023_04_TO_2026_12_ZERO_FABRICATION",
        "parameters": {
            "funding_z_window_bars": 180,
            "funding_z_thresh": 1.5,
            "oi_change_bars": 6,
            "oi_expand_short_pct": 0.03,
            "oi_flush_long_pct": -0.04,
            "breakout_bars": 6,
            "stop_atr_mult": 2.5,
            "tp_atr_mult": 4.0,
            "max_hold_bars": 18,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_D_REDUCED_FUNDING_BASIS_4H",
        "letter": "D",
        "display_name_zh": "资金费率极端背离降维版（4H·无OI对照）",
        "display_name_en": "Reduced-Feature Funding Crowding Divergence (4H, No-OI Control)",
        "category": "DERIVATIVES_FLOW",
        "target_regimes": ["HIGH_VOLATILITY", "SIDEWAYS", "BEAR_TREND"],
        "exposure_direction": "LONG_SHORT",
        "native_timeframe": "4h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "REDUCED_FEATURE_NO_OI_FULL_2022_2026",
        "parameters": {
            "funding_z_window_bars": 180,
            "funding_z_thresh": 1.75,
            "breakout_bars": 6,
            "stop_atr_mult": 2.5,
            "tp_atr_mult": 4.0,
            "max_hold_bars": 18,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_E_LIQ_CASCADE_CONT_1H",
        "letter": "E",
        "display_name_zh": "强平级联波动延续（1H·降维代理）",
        "display_name_en": "Liquidation-Cascade Volatility Continuation (1H, Reduced-Feature Proxy)",
        "category": "HIGH_VOL_CONTINUATION",
        "target_regimes": ["HIGH_VOLATILITY", "BEAR_TREND"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "1h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "REDUCED_FEATURE_VOL_VOLUME_CASCADE_PROXY_TRUE_LIQ_ONLY_FROM_2026_12_12",
        "parameters": {
            "impulse_atr_mult": -2.5,
            "volume_mult_48h": 2.8,
            "ema_trend": 50,
            "stop_atr_mult": 2.0,
            "tp_atr_mult": 3.0,
            "max_hold_bars": 8,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_E2_IMPULSE_CONT_15M",
        "letter": "E",
        "display_name_zh": "15分钟极端波动延续测试（15M）",
        "display_name_en": "15m Extreme Impulse Continuation (15M)",
        "category": "HIGH_VOL_INTRADAY_15M",
        "target_regimes": ["HIGH_VOLATILITY", "BEAR_TREND"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "15m",
        "contract_type": "USDT_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "FULL_VERIFIED_BINANCE_15M_SWAP_2022_2026_REDUCED_NO_L2",
        "parameters": {
            "impulse_atr_mult": -3.0,
            "volume_mult_96b": 3.5,
            "ema_trend": 96,
            "stop_atr_mult": 2.0,
            "tp_atr_mult": 3.0,
            "max_hold_bars": 12,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_F_SHORT_SQUEEZE_EXHAUST_1H",
        "letter": "F",
        "display_name_zh": "逼空衰竭反转（1H）",
        "display_name_en": "Short Squeeze Exhaustion Reversal (1H)",
        "category": "SQUEEZE_REVERSAL",
        "target_regimes": ["HIGH_VOLATILITY", "BEAR_TREND", "SIDEWAYS"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "1h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "FULL_VERIFIED_OKX_1H_SWAP_AND_8H_FUNDING",
        "parameters": {
            "rally_4h_atr_mult": 2.8,
            "funding_neg_thresh_8h": -0.00015,
            "rsi_min": 72.0,
            "close_pos_max": 0.40,
            "stop_atr_mult": 2.0,
            "tp_atr_mult": 3.0,
            "max_hold_bars": 12,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_G_BTC_VS_ALT_RELSTR_1D",
        "letter": "G",
        "display_name_zh": "BTC相对弱势山寨多空对冲（日线）",
        "display_name_en": "BTC vs Altcoin Relative Strength Long-Short (1D)",
        "category": "RELATIVE_STRENGTH_LS",
        "target_regimes": ["BEAR_TREND", "HIGH_VOLATILITY", "SIDEWAYS"],
        "exposure_direction": "MARKET_NEUTRAL_LS",
        "native_timeframe": "1d",
        "contract_type": "USDT_PERPETUAL_SWAP",
        "universe": list(PERP_14_UNIVERSE),
        "feature_completeness": "FULL_VERIFIED_14_PERP_1D_AND_8H_FUNDING",
        "parameters": {
            "long_leg": "BTC",
            "short_weakest_alts_n": 5,
            "rel_strength_sma": 30,
            "alt_rank_lookback_days": 28,
            "rebalance_weekday": 0,
            "long_gross_weight": 0.5,
            "short_gross_weight": 0.5,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_H_VOL_BREAKOUT_BOTH_4H",
        "letter": "H",
        "display_name_zh": "波动率压缩双向突破（4H·多空）",
        "display_name_en": "Volatility Compression Breakout Long-Short (4H)",
        "category": "BIDIRECTIONAL_VOL_BREAKOUT",
        "target_regimes": ["BULL_TREND", "BEAR_TREND", "HIGH_VOLATILITY"],
        "exposure_direction": "LONG_SHORT",
        "native_timeframe": "4h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "FULL_VERIFIED_OKX_4H_SWAP_AND_8H_FUNDING",
        "parameters": {
            "compression_window_bars": 180,
            "compression_pct_thresh": 0.45,
            "ema_mid": 20,
            "ema_trend": 100,
            "keltner_atr_mult": 2.0,
            "trailing_stop_atr_mult": 2.5,
            "hard_stop_pct": 0.045,
            "target_ann_vol_per_sleeve": 0.25,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_I_SIDEWAYS_STAT_ARB_4H",
        "letter": "I",
        "display_name_zh": "震荡协整配对统计套利（4H）",
        "display_name_en": "Sideways Cointegration Stat-Arb Pairs (4H)",
        "category": "SIDEWAYS_STAT_ARB",
        "target_regimes": ["SIDEWAYS"],
        "exposure_direction": "MARKET_NEUTRAL_LS",
        "native_timeframe": "4h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC-ETH", "ETH-SOL", "BTC-SOL"],
        "feature_completeness": "FULL_VERIFIED_OKX_4H_SWAP_AND_8H_FUNDING",
        "parameters": {
            "ols_window_bars": 180,
            "ar1_rho_max": 0.96,
            "rv20_pct_max": 0.85,
            "entry_z": 2.0,
            "exit_z": 0.3,
            "stop_z": 3.5,
            "max_hold_bars": 42,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_J_MARKET_NEUTRAL_RV_1D",
        "letter": "J",
        "display_name_zh": "市场中性动量-资金费相对价值（日线）",
        "display_name_en": "Market-Neutral Momentum + Funding Carry RV (1D)",
        "category": "MARKET_NEUTRAL_RV",
        "target_regimes": ["SIDEWAYS", "BEAR_TREND", "BULL_TREND", "HIGH_VOLATILITY"],
        "exposure_direction": "MARKET_NEUTRAL_LS",
        "native_timeframe": "1d",
        "contract_type": "USDT_PERPETUAL_SWAP",
        "universe": list(PERP_14_UNIVERSE),
        "feature_completeness": "FULL_VERIFIED_14_PERP_1D_AND_8H_FUNDING",
        "parameters": {
            "momentum_lookback_days": 28,
            "funding_lookback_days": 14,
            "momentum_weight": 0.70,
            "carry_weight": 0.30,
            "long_top_n": 3,
            "short_bottom_n": 3,
            "rebalance_weekday": 0,
            "max_gross_exposure": 1.0,
        },
    },
    {
        "strategy_id": "P13B_L_V1_SHORT_IMPROVED_12H",
        "letter": "L",
        "display_name_zh": "改进型V1因果校准做空挑战者（12H）",
        "display_name_en": "Improved V1 Purged-WF Calibrated Short Challenger (12H)",
        "category": "CALIBRATED_ML_SHORT",
        "target_regimes": ["BEAR_TREND", "HIGH_VOLATILITY"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "12h",
        "contract_type": "OKX_PERPETUAL_SWAP",
        "universe": ["BTC", "ETH", "SOL"],
        "feature_completeness": "FULL_VERIFIED_OKX_12H_RESAMPLED_SWAP_AND_8H_FUNDING_PURGED_WF",
        "parameters": {
            "embargo_days": 7,
            "min_train_bars_per_symbol": 400,
            "tp_atr_mult": 2.5,
            "sl_atr_mult": 1.8,
            "p_down_min": 0.54,
            "p_tp_before_sl_min": 0.44,
            "max_gross_exposure": 1.0,
        },
    },
]


def preregistration_sha256() -> str:
    payload = json.dumps(PREREGISTERED_PHASE13B_CHALLENGERS, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _perturb_regime_series(reg: pd.Series, flip_prob: float, seed: int) -> pd.Series:
    if flip_prob <= 0.0 or reg.empty:
        return reg
    rng = np.random.default_rng(seed)
    states = ["BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY"]
    arr = reg.astype(str).to_numpy().copy()
    mask = rng.random(len(arr)) < flip_prob
    for i in np.where(mask)[0]:
        alts = [s for s in states if s != arr[i]]
        arr[i] = alts[int(rng.integers(0, len(alts)))]
    return pd.Series(arr, index=reg.index, name=reg.name)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    d = close.astype(float).diff()
    up = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = up / dn.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=df.index)
    atr = _compute_atr(df, period).replace(0.0, np.nan)
    pdi = 100.0 * plus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    mdi = 100.0 * minus_dm.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().fillna(0.0)


def _funding_lookup(funding_df: pd.DataFrame) -> dict[pd.Timestamp, float]:
    if funding_df is None or funding_df.empty:
        return {}
    ts = pd.to_datetime(funding_df["timestamp"], utc=True).dt.floor("h")
    fr = pd.to_numeric(funding_df["funding_rate"], errors="coerce").fillna(0.0)
    return {t: float(v) for t, v in zip(ts, fr)}


def _funding_sum_interval(fmap: dict[pd.Timestamp, float], start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> float:
    """Exact sum of ALL exchange-settled funding boundaries (1h, 2h, 4h, or 8h) strictly inside (start_ts, end_ts]."""
    if not fmap or end_ts <= start_ts:
        return 0.0
    t = start_ts.floor("h") + pd.Timedelta(hours=1)
    total = 0.0
    while t <= end_ts:
        if t > start_ts:
            v = fmap.get(t)
            if v is not None:
                total += float(v)
        t += pd.Timedelta(hours=1)
    return total


def _daily_funding_series(funding_df: pd.DataFrame, daily_index: pd.DatetimeIndex) -> pd.Series:
    """Sum ALL settled funding rates belonging to day D's holding window (D 00:00Z, D+1 00:00Z]."""
    if funding_df is None or funding_df.empty:
        return pd.Series(0.0, index=daily_index)
    f = funding_df.copy()
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True).dt.floor("h")
    f["hold_day"] = (f["timestamp"] - pd.Timedelta(seconds=1)).dt.normalize()
    s = f.groupby("hold_day")["funding_rate"].sum()
    return s.reindex(daily_index).fillna(0.0)


def _round_trip_one_side_rate(cp: ExecutionCostProfile, *, is_spot: bool = False) -> float:
    fee = cp.spot_taker_fee if is_spot else cp.perp_taker_fee
    hs = cp.spot_half_spread if is_spot else cp.perp_half_spread
    return float(fee + hs + cp.base_slippage)


def _simulate_daily_weight_portfolio(
    *,
    strategy_id: str,
    close_df: pd.DataFrame,
    funding_daily_df: pd.DataFrame,
    target_weights: pd.DataFrame,
    cp: ExecutionCostProfile,
    stress: StressConfig,
    initial_capital: float = 10_000.0,
    eval_start: pd.Timestamp = EVAL_START_2022,
    eval_end: pd.Timestamp = EVAL_END_2026,
    is_spot: bool = False,
    high_df: pd.DataFrame | None = None,
    low_df: pd.DataFrame | None = None,
    no_ffill_returns: bool = False,
) -> dict[str, Any]:
    """Strictly causal multi-asset daily portfolio simulator (<= 1.0x gross) with exact funding,
    intrabar isolated-margin liquidation checks on every active perp leg, & turnover costs.

    target_weights.loc[t] is decided at close of day t (using ONLY info <= t) and held across (t -> t+1).
    """
    mmr_tiers = load_okx_mmr_tiers(OKX_SPECS_PATH if OKX_SPECS_PATH.is_file() else None)
    idx = close_df.index
    idx = idx[(idx >= eval_start) & ((idx + pd.Timedelta(days=1)) <= eval_end)]
    if len(idx) < 10:
        return {"strategy_id": strategy_id, "available": False, "equity_df": pd.DataFrame(), "trades": []}

    cols = list(close_df.columns)
    w = target_weights.reindex(index=idx, columns=cols).fillna(0.0).copy()
    # Missing data stress: randomly drop target updates (hold prior weight)
    if stress.missing_data_prob > 0.0:
        rng = np.random.default_rng(stress.seed + abs(hash(strategy_id)) % 10000)
        drop_mask = rng.random(len(w)) < stress.missing_data_prob
        for i in range(len(w)):
            if drop_mask[i]:
                w.iloc[i] = w.iloc[i - 1] if i > 0 else 0.0

    # Strict causality: decision at close of day t applies to day t+1 return (delay_bars shifts further!)
    shift_n = 1 + max(0, int(stress.delay_bars))
    held_w = w.shift(shift_n).fillna(0.0)
    # Enforce hard 1.0x gross exposure ceiling at every timestamp
    gross = held_w.abs().sum(axis=1)
    scale = np.where(gross > 1.0, 1.0 / np.maximum(gross, 1e-12), 1.0)
    held_w = held_w.mul(scale, axis=0)

    if no_ffill_returns:
        c_sub = close_df.reindex(index=idx, columns=cols)
        ret_df = c_sub.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=-0.95, upper=3.0)
    else:
        c_sub = close_df.reindex(index=idx, columns=cols).ffill()
        ret_df = c_sub.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=-0.95, upper=3.0)
    h_sub = high_df.reindex(index=idx, columns=cols) if high_df is not None else None
    l_sub = low_df.reindex(index=idx, columns=cols) if low_df is not None else None
    f_sub = funding_daily_df.reindex(index=idx, columns=cols).fillna(0.0)

    one_side = _round_trip_one_side_rate(cp, is_spot=is_spot) * float(stress.cost_mult)
    fee_share = (cp.spot_taker_fee if is_spot else cp.perp_taker_fee) / max(_round_trip_one_side_rate(cp, is_spot=is_spot), 1e-12)
    borrow_daily = (float(stress.short_borrow_bps_per_day) / 10_000.0) * float(stress.cost_mult)

    equity = float(initial_capital)
    prev_w = np.zeros(len(cols), dtype=np.float64)
    leg_entry_px = np.full(len(cols), np.nan, dtype=np.float64)
    eq_rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []

    tot_fees = 0.0
    tot_slip = 0.0
    tot_fund = 0.0
    tot_borrow = 0.0
    tot_traded_notional = 0.0
    liquidations = 0

    ep_active = False
    ep_entry_ts: pd.Timestamp | None = None
    ep_gross_pnl = 0.0
    ep_fees = 0.0
    ep_slip = 0.0
    ep_fund = 0.0
    ep_borrow = 0.0
    ep_notional = 0.0

    for i, ts in enumerate(idx):
        cur_w = held_w.iloc[i].to_numpy(dtype=np.float64).copy()
        r_vec = ret_df.iloc[i].to_numpy(dtype=np.float64).copy()
        f_vec = f_sub.iloc[i].to_numpy(dtype=np.float64)
        c_vec = c_sub.iloc[i].to_numpy(dtype=np.float64)
        prev_c_vec = c_sub.iloc[i - 1].to_numpy(dtype=np.float64) if i > 0 else c_vec

        # Update per-leg entry price when leg opens, flips side, or resets weight
        for j in range(len(cols)):
            if abs(cur_w[j]) < 1e-9:
                leg_entry_px[j] = np.nan
            elif abs(prev_w[j]) < 1e-9 or (np.sign(cur_w[j]) != np.sign(prev_w[j])) or not np.isfinite(leg_entry_px[j]):
                leg_entry_px[j] = prev_c_vec[j] if np.isfinite(prev_c_vec[j]) and prev_c_vec[j] > 0 else c_vec[j]

        # Intrabar isolated 1x liquidation check on every active perp leg (incremental day-i move to liq_j, NEVER double-counting prior MTM!)
        liq_loss_day = 0.0
        liq_fees_day = 0.0
        liq_notional_day = 0.0
        liq_mask = np.zeros(len(cols), dtype=bool)
        if not is_spot and h_sub is not None and l_sub is not None and equity > 0.0:
            h_vec = h_sub.iloc[i].to_numpy(dtype=np.float64)
            l_vec = l_sub.iloc[i].to_numpy(dtype=np.float64)
            for j in range(len(cols)):
                wj = cur_w[j]
                epj = leg_entry_px[j]
                if abs(wj) < 1e-9 or not np.isfinite(epj) or epj <= 0:
                    continue
                notj = abs(wj) * equity
                mmr_j = lookup_mmr(cols[j], notj, epj, mmr_tiers)
                liq_j = compute_isolated_liquidation_price(
                    side="LONG" if wj > 0 else "SHORT",
                    entry_price=epj,
                    leverage=1.0,
                    mmr=mmr_j,
                    liquidation_fee_rate=cp.perp_taker_fee * stress.cost_mult,
                )
                breached = (wj < 0 and np.isfinite(h_vec[j]) and h_vec[j] >= liq_j) or (
                    wj > 0 and np.isfinite(l_vec[j]) and l_vec[j] <= liq_j
                )
                if breached:
                    liquidations += 1
                    liq_mask[j] = True
                    # Prior days' MTM losses are already reflected in `equity`; charge ONLY the incremental day-i
                    # move from prev_c_vec[j] to liq_j (clamped so isolated leg cannot lose > 100% of its remaining notional)
                    if np.isfinite(prev_c_vec[j]) and prev_c_vec[j] > 0.0:
                        inc_ret = (liq_j / prev_c_vec[j]) - 1.0
                        inc_pnl = max(-notj, min(0.0, wj * inc_ret * equity))
                    else:
                        inc_pnl = -notj
                    liq_fee_j = min(notj * float(cp.perp_taker_fee) * float(stress.cost_mult), max(0.0, notj + inc_pnl))
                    liq_loss_day += inc_pnl
                    liq_fees_day += liq_fee_j
                    liq_notional_day += notj
                    r_vec[j] = 0.0
                    cur_w[j] = 0.0
                    leg_entry_px[j] = np.nan

        # Exclude liquidated legs from regular rebalancing dw so we never double-charge normal exit fee + slippage
        dw = np.abs(cur_w - prev_w)
        dw[liq_mask] = 0.0
        turnover = float(np.sum(dw))
        notional_traded = turnover * equity + liq_notional_day
        tx_cost = (turnover * equity) * one_side
        fee_c = tx_cost * fee_share + liq_fees_day
        slip_c = tx_cost * (1.0 - fee_share)

        # Price PnL + Exact Funding PnL (long pays +funding, short receives +funding!) + Short Borrow/Margin buffer
        gross_day = float(np.dot(cur_w, r_vec)) * equity + liq_loss_day
        fund_day = float(-np.dot(cur_w, f_vec)) * equity if not is_spot else 0.0
        short_gross = float(np.sum(np.maximum(-cur_w, 0.0)))
        borrow_day = short_gross * equity * borrow_daily if not is_spot else 0.0

        net_day = gross_day + fund_day - fee_c - slip_c - borrow_day
        equity_next = equity + net_day
        if equity_next <= 0.0:
            liquidations += 1
            equity_next = 0.0

        tot_fees += fee_c
        tot_slip += slip_c
        tot_fund += fund_day
        tot_borrow += borrow_day
        tot_traded_notional += notional_traded

        cur_gross = float(np.sum(np.abs(cur_w)))
        rebal_changed = turnover > 0.15

        if ep_active and (cur_gross < 1e-6 or rebal_changed):
            ep_net = ep_gross_pnl + ep_fund - ep_fees - ep_slip - ep_borrow
            trades.append(
                {
                    "strategy_id": strategy_id,
                    "entry_utc": str(ep_entry_ts),
                    "exit_utc": str(ts),
                    "gross_pnl_usdt": round(ep_gross_pnl, 4),
                    "fees_usdt": round(ep_fees, 4),
                    "spread_slippage_usdt": round(ep_slip, 4),
                    "funding_pnl_usdt": round(ep_fund, 4),
                    "borrow_cost_usdt": round(ep_borrow, 4),
                    "net_pnl_usdt": round(ep_net, 4),
                    "notional_usdt": round(ep_notional, 4),
                    "exit_reason": "flat_exit" if cur_gross < 1e-6 else "weekly_rebalance",
                }
            )
            ep_active = False

        if cur_gross >= 1e-6:
            if not ep_active:
                ep_active = True
                ep_entry_ts = ts
                ep_gross_pnl = 0.0
                ep_fees = 0.0
                ep_slip = 0.0
                ep_fund = 0.0
                ep_borrow = 0.0
                ep_notional = cur_gross * equity
            ep_gross_pnl += gross_day
            ep_fees += fee_c
            ep_slip += slip_c
            ep_fund += fund_day
            ep_borrow += borrow_day
        elif ep_active is False and tx_cost > 0.0 and trades:
            # Attribute closing exit friction to the just-closed episode
            trades[-1]["fees_usdt"] = round(trades[-1]["fees_usdt"] + fee_c, 4)
            trades[-1]["spread_slippage_usdt"] = round(trades[-1]["spread_slippage_usdt"] + slip_c, 4)
            trades[-1]["net_pnl_usdt"] = round(trades[-1]["net_pnl_usdt"] - fee_c - slip_c, 4)

        equity = equity_next
        prev_w = cur_w
        eq_rows.append({"timestamp": ts, "equity": equity, "gross_exposure": cur_gross})

    if ep_active and ep_entry_ts is not None:
        ep_net = ep_gross_pnl + ep_fund - ep_fees - ep_slip - ep_borrow
        trades.append(
            {
                "strategy_id": strategy_id,
                "entry_utc": str(ep_entry_ts),
                "exit_utc": str(idx[-1]),
                "gross_pnl_usdt": round(ep_gross_pnl, 4),
                "fees_usdt": round(ep_fees, 4),
                "spread_slippage_usdt": round(ep_slip, 4),
                "funding_pnl_usdt": round(ep_fund, 4),
                "borrow_cost_usdt": round(ep_borrow, 4),
                "net_pnl_usdt": round(ep_net, 4),
                "notional_usdt": round(ep_notional, 4),
                "exit_reason": "end_of_window_mtm",
            }
        )

    eq_df = pd.DataFrame(eq_rows)
    exp_s = pd.Series([r["gross_exposure"] for r in eq_rows], index=pd.DatetimeIndex([r["timestamp"] for r in eq_rows]))
    return {
        "strategy_id": strategy_id,
        "available": True,
        "equity_df": eq_df,
        "exposure_series": exp_s,
        "trades": trades,
        "traded_notional_usdt": round(tot_traded_notional, 2),
        "total_fees_usdt": round(tot_fees, 4),
        "total_slippage_usdt": round(tot_slip, 4),
        "total_funding_pnl_usdt": round(tot_fund, 4),
        "total_borrow_cost_usdt": round(tot_borrow, 4),
        "liquidations": liquidations,
    }


def _simulate_multi_sleeve_bar_strategy(
    *,
    strategy_id: str,
    bars_by_symbol: dict[str, pd.DataFrame],
    funding_by_symbol: dict[str, pd.DataFrame],
    bar_delta: pd.Timedelta,
    signal_builder: Any,
    cp: ExecutionCostProfile,
    stress: StressConfig,
    initial_capital: float = 10_000.0,
    eval_start: pd.Timestamp = EVAL_START_2022,
    eval_end: pd.Timestamp = EVAL_END_2026,
    enable_trailing_stop: bool = False,
) -> dict[str, Any]:
    """Generic strictly causal multi-sleeve perpetual bar simulator (<= 1.0x gross) for 15m/1h/4h/12h strategies."""
    mmr_tiers = load_okx_mmr_tiers(OKX_SPECS_PATH if OKX_SPECS_PATH.is_file() else None)
    syms = sorted(bars_by_symbol.keys())
    n_syms = len(syms)
    if n_syms == 0:
        return {"strategy_id": strategy_id, "available": False, "equity_df": pd.DataFrame(), "trades": []}

    one_side = _round_trip_one_side_rate(cp, is_spot=False) * float(stress.cost_mult)
    fee_share = cp.perp_taker_fee / max(_round_trip_one_side_rate(cp, is_spot=False), 1e-12)
    borrow_per_bar = (float(stress.short_borrow_bps_per_day) / 10_000.0) * (bar_delta.total_seconds() / 86400.0) * float(stress.cost_mult)
    gap_shock = float(stress.adverse_stop_gap_bps) / 10_000.0

    sleeve_cap_init = float(initial_capital) / float(n_syms)
    all_trades: list[dict[str, Any]] = []
    sleeve_daily_eq: dict[str, pd.Series] = {}
    sleeve_daily_exp: dict[str, pd.Series] = {}
    tot_fees = 0.0
    tot_slip = 0.0
    tot_fund = 0.0
    tot_borrow = 0.0
    tot_notional = 0.0
    liquidations = 0
    calibration_records: list[dict[str, Any]] = []

    all_oos_calibration_records: list[dict[str, Any]] = []
    for sym in syms:
        df_raw = bars_by_symbol[sym]
        if df_raw is None or df_raw.empty:
            continue
        sig_df = signal_builder(sym, df_raw)
        if sig_df is None or sig_df.empty:
            continue
        sig_df = sig_df[(sig_df["timestamp"] >= eval_start) & ((sig_df["timestamp"] + bar_delta) <= eval_end)].reset_index(drop=True)
        if len(sig_df) < 10:
            continue
        if "p_down" in sig_df.columns and "y_down_realized" in sig_df.columns and "y_tp_realized" in sig_df.columns:
            valid_c = sig_df[
                sig_df["p_down"].notna()
                & sig_df["p_tp_before_sl"].notna()
                & sig_df["y_down_realized"].notna()
                & sig_df["y_tp_realized"].notna()
            ]
            for _, cr in valid_c.iterrows():
                all_oos_calibration_records.append(
                    {
                        "symbol": sym,
                        "timestamp_utc": str(cr["timestamp"]),
                        "p_down": float(cr["p_down"]),
                        "p_tp_before_sl": float(cr["p_tp_before_sl"]),
                        "realized_down": int(cr["y_down_realized"]),
                        "realized_tp_hit": int(cr["y_tp_realized"]),
                    }
                )

        if stress.missing_data_prob > 0.0:
            rng = np.random.default_rng(stress.seed + abs(hash(f"{strategy_id}:{sym}")) % 10000)
            drop_mask = rng.random(len(sig_df)) < stress.missing_data_prob
            sig_df = sig_df.copy()
            sig_df.loc[drop_mask, "entry_side"] = 0
            sig_df.loc[drop_mask, "exit_signal"] = False

        if stress.delay_bars > 0:
            sig_df = sig_df.copy()
            sig_df["entry_side"] = sig_df["entry_side"].shift(stress.delay_bars).fillna(0).astype(int)
            sig_df["exit_signal"] = sig_df["exit_signal"].astype(int).shift(stress.delay_bars).fillna(0).astype(bool)

        fmap = _funding_lookup(funding_by_symbol.get(sym, pd.DataFrame()))
        eq = sleeve_cap_init
        pos_side = 0  # +1 long, -1 short, 0 flat
        entry_px = 0.0
        entry_ts: pd.Timestamp | None = None
        entry_idx = -1
        qty = 0.0
        notional = 0.0
        stop_px = 0.0
        tp_px = 0.0
        max_hold = 999999
        trail_dist = 0.0
        pos_fee_in = 0.0
        pos_slip_in = 0.0
        pos_fund = 0.0
        pos_borrow = 0.0
        liq_px = 0.0

        ts_arr = pd.to_datetime(sig_df["timestamp"], utc=True).to_list()
        o_arr = sig_df["open"].to_numpy(dtype=np.float64)
        h_arr = sig_df["high"].to_numpy(dtype=np.float64)
        l_arr = sig_df["low"].to_numpy(dtype=np.float64)
        c_arr = sig_df["close"].to_numpy(dtype=np.float64)
        ent_arr = sig_df["entry_side"].to_numpy(dtype=np.int64)
        ext_arr = sig_df["exit_signal"].to_numpy(dtype=bool)
        sz_arr = sig_df["size_frac"].to_numpy(dtype=np.float64)
        sl_arr = sig_df["stop_px"].to_numpy(dtype=np.float64)
        tp_arr = sig_df["tp_px"].to_numpy(dtype=np.float64)
        mh_arr = sig_df["max_hold"].to_numpy(dtype=np.int64)
        tr_arr = sig_df["trail_dist"].to_numpy(dtype=np.float64) if "trail_dist" in sig_df.columns else np.zeros(len(sig_df))
        has_cal = "p_down" in sig_df.columns

        daily_eq_map: dict[pd.Timestamp, float] = {}
        daily_exp_map: dict[pd.Timestamp, float] = {}

        for i in range(len(sig_df)):
            bar_open = ts_arr[i]
            bar_close = bar_open + bar_delta
            o, h, l, c = o_arr[i], h_arr[i], l_arr[i], c_arr[i]
            closed_this_bar = False

            if pos_side != 0 and i > entry_idx:
                # 1. Accrue 8h funding & short margin buffer over (bar_open, bar_close]
                fr_sum = _funding_sum_interval(fmap, bar_open, bar_close)
                f_pnl = (-pos_side) * fr_sum * (qty * c)
                pos_fund += f_pnl
                tot_fund += f_pnl
                eq += f_pnl
                if pos_side == -1:
                    b_cost = borrow_per_bar * (qty * c)
                    pos_borrow += b_cost
                    tot_borrow += b_cost
                    eq -= b_cost

                # 2. Check liquidation -> hard/trailing stop -> take profit -> signal/time exit (conservative stop-first!)
                exit_px = 0.0
                exit_reason = ""
                if pos_side == 1:
                    if liq_px > 0 and l <= liq_px:
                        exit_px = liq_px
                        exit_reason = "liquidation"
                        liquidations += 1
                    elif stop_px > 0 and o <= stop_px:
                        exit_px = o * (1.0 - gap_shock)
                        exit_reason = "stop_loss_gap"
                    elif stop_px > 0 and l <= stop_px:
                        exit_px = stop_px * (1.0 - gap_shock)
                        exit_reason = "stop_loss"
                    elif tp_px > 0 and h >= tp_px:
                        exit_px = tp_px
                        exit_reason = "take_profit"
                else:
                    if liq_px > 0 and h >= liq_px:
                        exit_px = liq_px
                        exit_reason = "liquidation"
                        liquidations += 1
                    elif stop_px > 0 and o >= stop_px:
                        exit_px = o * (1.0 + gap_shock)
                        exit_reason = "stop_loss_gap"
                    elif stop_px > 0 and h >= stop_px:
                        exit_px = stop_px * (1.0 + gap_shock)
                        exit_reason = "stop_loss"
                    elif tp_px > 0 and l <= tp_px:
                        exit_px = tp_px
                        exit_reason = "take_profit"

                if not exit_reason:
                    if ext_arr[i]:
                        exit_px = c
                        exit_reason = "signal_or_regime_exit"
                    elif (i - entry_idx) >= max_hold:
                        exit_px = c
                        exit_reason = "time_exit"

                if exit_reason:
                    gross_pnl = pos_side * qty * (exit_px - entry_px)
                    exit_notional = qty * exit_px
                    tx_out = exit_notional * one_side
                    fee_out = tx_out * fee_share
                    slip_out = tx_out - fee_out
                    eq += gross_pnl - fee_out - slip_out
                    if eq < 0.0:
                        eq = 0.0
                    tot_fees += fee_out
                    tot_slip += slip_out
                    tot_notional += exit_notional
                    net_trade = gross_pnl + pos_fund - (pos_fee_in + fee_out) - (pos_slip_in + slip_out) - pos_borrow
                    all_trades.append(
                        {
                            "strategy_id": strategy_id,
                            "symbol": sym,
                            "side": "LONG" if pos_side == 1 else "SHORT",
                            "entry_utc": str(entry_ts),
                            "exit_utc": str(bar_close),
                            "entry_price": round(entry_px, 6),
                            "exit_price": round(exit_px, 6),
                            "gross_pnl_usdt": round(gross_pnl, 4),
                            "fees_usdt": round(pos_fee_in + fee_out, 4),
                            "spread_slippage_usdt": round(pos_slip_in + slip_out, 4),
                            "funding_pnl_usdt": round(pos_fund, 4),
                            "borrow_cost_usdt": round(pos_borrow, 4),
                            "net_pnl_usdt": round(net_trade, 4),
                            "notional_usdt": round(notional, 4),
                            "exit_reason": exit_reason,
                        }
                    )
                    if has_cal:
                        calibration_records.append(
                            {
                                "symbol": sym,
                                "entry_utc": str(entry_ts),
                                "p_down": float(sig_df.at[entry_idx, "p_down"]),
                                "p_tp_before_sl": float(sig_df.at[entry_idx, "p_tp_before_sl"]),
                                "realized_down": 1 if exit_px < entry_px else 0,
                                "realized_tp_hit": 1 if exit_reason == "take_profit" else 0,
                                "net_pnl_usdt": round(net_trade, 4),
                            }
                        )
                    pos_side = 0
                    qty = 0.0
                    notional = 0.0
                    closed_this_bar = True
                elif enable_trailing_stop and trail_dist > 0:
                    if pos_side == 1:
                        stop_px = max(stop_px, c - trail_dist)
                    else:
                        stop_px = min(stop_px, c + trail_dist) if stop_px > 0 else (c + trail_dist)

            if pos_side == 0 and not closed_this_bar and ent_arr[i] != 0 and eq > 10.0:
                side = int(ent_arr[i])
                sfrac = float(np.clip(sz_arr[i], 0.0, 1.0))
                if sfrac > 0.01 and c > 0:
                    notional = eq * sfrac
                    qty = notional / c
                    tx_in = notional * one_side
                    pos_fee_in = tx_in * fee_share
                    pos_slip_in = tx_in - pos_fee_in
                    eq -= (pos_fee_in + pos_slip_in)
                    tot_fees += pos_fee_in
                    tot_slip += pos_slip_in
                    tot_notional += notional
                    pos_side = side
                    entry_px = c
                    entry_ts = bar_close
                    entry_idx = i
                    stop_px = float(sl_arr[i]) if np.isfinite(sl_arr[i]) else 0.0
                    tp_px = float(tp_arr[i]) if np.isfinite(tp_arr[i]) else 0.0
                    max_hold = int(mh_arr[i]) if mh_arr[i] > 0 else 999999
                    trail_dist = float(tr_arr[i]) if np.isfinite(tr_arr[i]) else 0.0
                    pos_fund = 0.0
                    pos_borrow = 0.0
                    mmr_val = lookup_mmr(sym, notional, c, mmr_tiers)
                    liq_px = compute_isolated_liquidation_price(
                        side="LONG" if side == 1 else "SHORT",
                        entry_price=entry_px,
                        leverage=1.0,
                        mmr=mmr_val,
                        liquidation_fee_rate=cp.perp_taker_fee * stress.cost_mult,
                    )

            mtm_unreal = pos_side * qty * (c - entry_px) if pos_side != 0 else 0.0
            # Strict UTC EOD alignment: 20:00Z..24:00Z bar belongs to day D (NOT D+1!), eliminating 4h lookahead!
            day_key = (bar_close - pd.Timedelta(seconds=1)).normalize()
            daily_eq_map[day_key] = max(0.0, eq + mtm_unreal)
            daily_exp_map[day_key] = (abs(qty * c) / max(eq + mtm_unreal, 1e-6)) / float(n_syms) if pos_side != 0 else 0.0

        if daily_eq_map:
            sleeve_daily_eq[sym] = pd.Series(daily_eq_map).sort_index()
            sleeve_daily_exp[sym] = pd.Series(daily_exp_map).sort_index()

    if not sleeve_daily_eq:
        return {"strategy_id": strategy_id, "available": False, "equity_df": pd.DataFrame(), "trades": []}

    all_days = sorted(set().union(*[s.index for s in sleeve_daily_eq.values()]))
    day_idx = pd.DatetimeIndex(all_days)
    eq_total = pd.Series(0.0, index=day_idx)
    exp_total = pd.Series(0.0, index=day_idx)
    for sym in sleeve_daily_eq:
        eq_total = eq_total.add(sleeve_daily_eq[sym].reindex(day_idx).ffill().fillna(sleeve_cap_init))
        exp_total = exp_total.add(sleeve_daily_exp[sym].reindex(day_idx).fillna(0.0))

    eq_df = pd.DataFrame({"timestamp": day_idx, "equity": eq_total.to_numpy(dtype=np.float64)})
    return {
        "strategy_id": strategy_id,
        "available": True,
        "equity_df": eq_df,
        "exposure_series": exp_total.clip(upper=1.0),
        "trades": all_trades,
        "traded_notional_usdt": round(tot_notional, 2),
        "total_fees_usdt": round(tot_fees, 4),
        "total_slippage_usdt": round(tot_slip, 4),
        "total_funding_pnl_usdt": round(tot_fund, 4),
        "total_borrow_cost_usdt": round(tot_borrow, 4),
        "liquidations": liquidations,
        "calibration_records": calibration_records,
        "all_oos_calibration_records": all_oos_calibration_records,
    }


def _resample_4h_to_12h(df_4h: pd.DataFrame) -> pd.DataFrame:
    if df_4h is None or df_4h.empty:
        return pd.DataFrame()
    d = df_4h.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d.set_index("timestamp").sort_index()
    agg = d.resample("12h", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["open", "high", "low", "close"])
    return agg.reset_index()


def run_all_phase13b_challengers(
    universe: dict[str, Any],
    *,
    cp: ExecutionCostProfile,
    stress: StressConfig = StressConfig(),
    initial_capital: float = 10_000.0,
    include_survivorship_delisted_check: bool = False,
    eval_end: pd.Timestamp = EVAL_END_2026,
    only_strategy_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Execute ALL 14 preregistered Phase 13B challengers (A through L) cleanly and causally."""
    assert_safety_contract()
    results: dict[str, dict[str, Any]] = {}
    want = (lambda sid: (only_strategy_ids is None) or (sid in only_strategy_ids))

    det_reg = _perturb_regime_series(universe["det_regime"], stress.regime_flip_prob, stress.seed + 11)
    perp_1d = universe["perp_1d"]
    funding_8h = universe["funding_8h"]
    okx_4h = universe["okx_swap_4h"]
    okx_1h = universe.get("okx_swap_1h") or {}
    okx_1d = universe["okx_swap_1d"]
    bn_15m = universe.get("binance_swap_15m") or {}
    bybit_oi_4h = universe.get("bybit_oi_4h") or {}

    # Build aligned 14-coin perp 1D close, high, low & daily funding tables (2021-2026 confirmed closed)
    close_cols: dict[str, pd.Series] = {}
    high_cols: dict[str, pd.Series] = {}
    low_cols: dict[str, pd.Series] = {}
    for sym in PERP_14_UNIVERSE:
        df = perp_1d.get(sym)
        if df is not None and not df.empty:
            idx_n = pd.to_datetime(df["timestamp"], utc=True).dt.normalize()
            s = df.set_index(idx_n)["close"].astype(float)
            h = df.set_index(idx_n)["high"].astype(float)
            l = df.set_index(idx_n)["low"].astype(float)
            close_cols[sym] = s[~s.index.duplicated(keep="last")]
            high_cols[sym] = h[~h.index.duplicated(keep="last")]
            low_cols[sym] = l[~l.index.duplicated(keep="last")]
    close_14_df = pd.DataFrame(close_cols).sort_index().ffill()
    high_14_df = pd.DataFrame(high_cols).reindex(close_14_df.index).ffill()
    low_14_df = pd.DataFrame(low_cols).reindex(close_14_df.index).ffill()
    fund_14_df = pd.DataFrame({sym: _daily_funding_series(funding_8h.get(sym), close_14_df.index) for sym in close_14_df.columns})

    # Helper for causal daily EMA200 mapped onto intraday bars (strictly previous closed day!)
    def _daily_ema200_causal(sym: str, bar_index: pd.DatetimeIndex) -> pd.Series:
        d1 = okx_1d.get(sym)
        if d1 is None or d1.empty:
            d1 = perp_1d.get(sym)
        s = d1.set_index(pd.to_datetime(d1["timestamp"], utc=True).dt.normalize())["close"].astype(float)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        ema = s.ewm(span=200, adjust=False, min_periods=200).mean()
        # Closed day D's EMA200 is available starting D+1 00:00Z!
        ema.index = ema.index + pd.Timedelta(days=1)
        return ema.reindex(bar_index, method="ffill")

    # =========================================================================
    # A1 & A2: Bearish Donchian Breakout Short (4H, Vol-Scaled, Funding Guard)
    # =========================================================================
    for sid, only_bear in (
        ("P13B_A_BEAR_DONCHIAN_SHORT_4H", False),
        ("P13B_A2_REGIME_BEAR_DONCHIAN_SHORT_4H", True),
    ):
        if not want(sid):
            continue
        def _build_a(sym: str, df: pd.DataFrame, _only_bear: bool = only_bear) -> pd.DataFrame:
            d = df.copy()
            d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
            d = d.sort_values("timestamp").reset_index(drop=True)
            bclose = pd.DatetimeIndex(d["timestamp"]) + pd.Timedelta(hours=4)
            reg_b = _causal_intraday_regime(bclose, det_reg).to_numpy()
            ema200 = _daily_ema200_causal(sym, bclose).to_numpy(dtype=np.float64)
            low20 = d["low"].rolling(20, min_periods=20).min().shift(1).to_numpy(dtype=np.float64)
            high10 = d["high"].rolling(10, min_periods=10).max().shift(1).to_numpy(dtype=np.float64)
            c = d["close"].to_numpy(dtype=np.float64)
            rv = d["close"].pct_change().rolling(42, min_periods=20).std().to_numpy(dtype=np.float64) * np.sqrt(6.0 * 365.0)
            sz = np.clip(0.25 / np.maximum(rv, 0.25), 0.20, 1.0)
            # Funding crowding guard (causal latest funding <= bar_close)
            f_df = funding_8h.get(sym)
            if f_df is not None and not f_df.empty:
                fs = f_df.set_index(pd.to_datetime(f_df["timestamp"], utc=True))["funding_rate"].sort_index()
                f_aligned = fs.reindex(bclose, method="ffill").fillna(0.0).to_numpy(dtype=np.float64)
            else:
                f_aligned = np.zeros(len(d))

            if _only_bear:
                reg_ok = (reg_b == "BEAR_TREND")
            else:
                reg_ok = (reg_b != "BULL_TREND") & (reg_b != "UNKNOWN")
            ent = np.where(reg_ok & np.isfinite(ema200) & (c < ema200) & (c < low20) & (f_aligned > -0.0005), -1, 0)
            ext = (~reg_ok) | (c > high10) | (c > ema200)
            d["entry_side"] = ent
            d["exit_signal"] = ext
            d["size_frac"] = sz
            d["stop_px"] = c * 1.04
            d["tp_px"] = np.nan
            d["max_hold"] = 999999
            return d

        results[sid] = _simulate_multi_sleeve_bar_strategy(
            strategy_id=sid,
            bars_by_symbol=okx_4h,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(hours=4),
            signal_builder=_build_a,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    # =========================================================================
    # B: EMA Trend Pullback Short (4H)
    # =========================================================================
    def _build_b(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        bclose = pd.DatetimeIndex(d["timestamp"]) + pd.Timedelta(hours=4)
        ema200 = _daily_ema200_causal(sym, bclose).to_numpy(dtype=np.float64)
        ema20 = d["close"].ewm(span=20, adjust=False, min_periods=20).mean().to_numpy(dtype=np.float64)
        ema50 = d["close"].ewm(span=50, adjust=False, min_periods=50).mean().to_numpy(dtype=np.float64)
        adx = _compute_adx(d, 14).to_numpy(dtype=np.float64)
        atr = _compute_atr(d, 14).to_numpy(dtype=np.float64)
        o = d["open"].to_numpy(dtype=np.float64)
        h = d["high"].to_numpy(dtype=np.float64)
        c = d["close"].to_numpy(dtype=np.float64)
        downtrend = np.isfinite(ema200) & (ema20 < ema50) & (ema50 < ema200) & (adx > 20.0)
        pullback_reject = (h >= ema20 * 0.998) & (c < ema20) & (c < o)
        d["entry_side"] = np.where(downtrend & pullback_reject & np.isfinite(atr), -1, 0)
        d["exit_signal"] = c > ema50
        d["size_frac"] = 0.80
        d["stop_px"] = c + 2.0 * atr
        d["tp_px"] = np.maximum(c - 3.5 * atr, 1e-6)
        d["max_hold"] = 18
        return d

    if want("P13B_B_EMA_PULLBACK_SHORT_4H"):
        results["P13B_B_EMA_PULLBACK_SHORT_4H"] = _simulate_multi_sleeve_bar_strategy(
            strategy_id="P13B_B_EMA_PULLBACK_SHORT_4H",
            bars_by_symbol=okx_4h,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(hours=4),
            signal_builder=_build_b,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    # =========================================================================
    # C: Cross-Sectional Relative Weakness Short (1D, 14 Perps + Delisted Audit)
    # =========================================================================
    ret28 = close_14_df.pct_change(28)
    vol20 = close_14_df.pct_change().rolling(20, min_periods=15).std().replace(0.0, np.nan)
    score_c = ret28 / (vol20 * np.sqrt(28.0))
    btc_c = close_14_df["BTC"]
    btc_sma100 = btc_c.rolling(100, min_periods=100).mean()
    reg_d = det_reg.reindex(close_14_df.index).ffill().fillna("UNKNOWN")
    w_c = pd.DataFrame(0.0, index=close_14_df.index, columns=close_14_df.columns)
    cur_wc = pd.Series(0.0, index=close_14_df.columns)
    for dt in close_14_df.index:
        gate_on = (reg_d.loc[dt] in ("BEAR_TREND", "HIGH_VOLATILITY")) or (
            np.isfinite(btc_sma100.loc[dt]) and btc_c.loc[dt] < btc_sma100.loc[dt]
        )
        if not gate_on:
            cur_wc = pd.Series(0.0, index=close_14_df.columns)
        elif dt.weekday() == 0 or cur_wc.abs().sum() < 1e-6:
            row_sc = score_c.loc[dt].dropna()
            row_v = vol20.loc[dt].dropna()
            valid = row_sc.index.intersection(row_v.index)
            if len(valid) >= 6:
                weakest = row_sc.loc[valid].nsmallest(4).index
                inv_v = (1.0 / row_v.loc[weakest].clip(lower=0.015)).to_numpy(dtype=np.float64)
                inv_v = inv_v / np.sum(inv_v)
                cur_wc = pd.Series(0.0, index=close_14_df.columns)
                for sym_w, wt in zip(weakest, inv_v):
                    cur_wc.loc[sym_w] = -float(wt)
        w_c.loc[dt] = cur_wc

    if want("P13B_C_XSEC_WEAKNESS_SHORT_1D"):
        results["P13B_C_XSEC_WEAKNESS_SHORT_1D"] = _simulate_daily_weight_portfolio(
            strategy_id="P13B_C_XSEC_WEAKNESS_SHORT_1D",
            close_df=close_14_df,
            high_df=high_14_df,
            low_df=low_14_df,
            funding_daily_df=fund_14_df,
            target_weights=w_c,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    if include_survivorship_delisted_check and universe.get("delisted_spot_1d"):
        # Point-in-time survivorship check (active-only returns; NEVER convert NaN delisted prices to 0.0!)
        surv_cols = dict(close_cols)
        surv_h_cols = dict(high_cols)
        surv_l_cols = dict(low_cols)
        for dsym, ddf in universe["delisted_spot_1d"].items():
            d_idx_n = pd.to_datetime(ddf["timestamp"], utc=True).dt.normalize()
            s_c = ddf.set_index(d_idx_n)["close"].astype(float)
            s_h = ddf.set_index(d_idx_n)["high"].astype(float)
            s_l = ddf.set_index(d_idx_n)["low"].astype(float)
            surv_cols[dsym] = s_c[~s_c.index.duplicated(keep="last")]
            surv_h_cols[dsym] = s_h[~s_h.index.duplicated(keep="last")]
            surv_l_cols[dsym] = s_l[~s_l.index.duplicated(keep="last")]
        surv_close = pd.DataFrame(surv_cols).sort_index()
        surv_high = pd.DataFrame(surv_h_cols).reindex(surv_close.index)
        surv_low = pd.DataFrame(surv_l_cols).reindex(surv_close.index)
        surv_ret28 = surv_close.pct_change(28, fill_method=None)
        surv_vol20 = surv_close.pct_change(fill_method=None).rolling(20, min_periods=15).std().replace(0.0, np.nan)
        surv_sc = surv_ret28 / (surv_vol20 * np.sqrt(28.0))
        surv_fund = pd.DataFrame({s: fund_14_df[s] if s in fund_14_df.columns else pd.Series(0.0, index=surv_close.index) for s in surv_close.columns})
        w_surv = pd.DataFrame(0.0, index=surv_close.index, columns=surv_close.columns)
        cur_ws = pd.Series(0.0, index=surv_close.columns)
        for dt in surv_close.index:
            gate_on = (reg_d.reindex([dt]).iloc[0] in ("BEAR_TREND", "HIGH_VOLATILITY")) or (
                dt in btc_sma100.index and np.isfinite(btc_sma100.loc[dt]) and btc_c.loc[dt] < btc_sma100.loc[dt]
            )
            if not gate_on:
                cur_ws = pd.Series(0.0, index=surv_close.columns)
            elif dt.weekday() == 0 or cur_ws.abs().sum() < 1e-6:
                alive = surv_close.loc[dt].dropna().index
                row_sc = surv_sc.loc[dt].reindex(alive).dropna()
                row_v = surv_vol20.loc[dt].reindex(alive).dropna()
                valid = row_sc.index.intersection(row_v.index)
                if len(valid) >= 6:
                    weakest = row_sc.loc[valid].nsmallest(4).index
                    inv_v = (1.0 / row_v.loc[weakest].clip(lower=0.015)).to_numpy(dtype=np.float64)
                    inv_v = inv_v / np.sum(inv_v)
                    cur_ws = pd.Series(0.0, index=surv_close.columns)
                    for sym_w, wt in zip(weakest, inv_v):
                        cur_ws.loc[sym_w] = -float(wt)
            w_surv.loc[dt] = cur_ws.where(surv_close.loc[dt].notna(), 0.0)
        surv_sim = _simulate_daily_weight_portfolio(
            strategy_id="P13B_C_SURVIVORSHIP_WITH_DELISTED",
            close_df=surv_close,
            high_df=surv_high,
            low_df=surv_low,
            funding_daily_df=surv_fund,
            target_weights=w_surv,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            no_ffill_returns=True,
        )
        results["P13B_C_XSEC_WEAKNESS_SHORT_1D"]["survivorship_with_delisted_final_equity"] = (
            round(float(surv_sim["equity_df"]["equity"].iloc[-1]), 2) if surv_sim.get("available") else None
        )
        results["P13B_C_XSEC_WEAKNESS_SHORT_1D"]["survivorship_spot_caveat"] = (
            "Delisted spot archives (LUNA/FTT/MATIC/WAVES/EOS) lack historical perp funding & delisting settlement rules; "
            "active-only returns exclude halted bars and MUST NOT be cited as proof of improved short profitability."
        )

    # =========================================================================
    # D1 (Full Verified Bybit 4H OI) & D2 (Reduced Funding-Only 2022-2026)
    # =========================================================================
    oi_starts = [
        pd.to_datetime(bybit_oi_4h[s]["timestamp"], utc=True).min()
        for s in CORE_3_SYMBOLS
        if s in bybit_oi_4h and not bybit_oi_4h[s].empty
    ]
    oi_eval_start = max(oi_starts) + pd.Timedelta(days=30) if oi_starts else pd.Timestamp("2023-06-01T00:00:00Z")

    def _build_d_oi(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        bclose = pd.DatetimeIndex(d["timestamp"]) + pd.Timedelta(hours=4)
        f_df = funding_8h.get(sym)
        fs = f_df.set_index(pd.to_datetime(f_df["timestamp"], utc=True))["funding_rate"].sort_index()
        f_al = fs.reindex(bclose, method="ffill").fillna(0.0)
        f_mean = f_al.rolling(180, min_periods=60).mean()
        f_std = f_al.rolling(180, min_periods=60).std().replace(0.0, np.nan)
        fz = ((f_al - f_mean) / f_std).fillna(0.0).to_numpy(dtype=np.float64)

        oi_df = bybit_oi_4h.get(sym)
        if oi_df is not None and not oi_df.empty:
            os_s = oi_df.set_index(pd.to_datetime(oi_df["timestamp"], utc=True))["open_interest_ccy"].sort_index()
            oi_al = os_s.reindex(bclose, method="ffill")
            oi_chg = oi_al.pct_change(6).to_numpy(dtype=np.float64)
        else:
            oi_chg = np.full(len(d), np.nan)

        atr = _compute_atr(d, 14).to_numpy(dtype=np.float64)
        c = d["close"].to_numpy(dtype=np.float64)
        lo6 = d["low"].rolling(6, min_periods=6).min().shift(1).to_numpy(dtype=np.float64)
        hi6 = d["high"].rolling(6, min_periods=6).max().shift(1).to_numpy(dtype=np.float64)
        short_sig = np.isfinite(oi_chg) & (fz > 1.5) & (oi_chg > 0.03) & (c < lo6)
        long_sig = np.isfinite(oi_chg) & (fz < -1.5) & (oi_chg < -0.04) & (c > hi6)
        ent = np.where(short_sig, -1, np.where(long_sig, 1, 0))
        d["entry_side"] = ent
        d["exit_signal"] = False
        d["size_frac"] = 0.75
        d["stop_px"] = np.where(ent == 1, np.maximum(c - 2.5 * atr, 1e-6), c + 2.5 * atr)
        d["tp_px"] = np.where(ent == 1, c + 4.0 * atr, np.maximum(c - 4.0 * atr, 1e-6))
        d["max_hold"] = 18
        return d

    if want("P13B_D_FUNDING_OI_DIV_4H"):
        results["P13B_D_FUNDING_OI_DIV_4H"] = _simulate_multi_sleeve_bar_strategy(
            strategy_id="P13B_D_FUNDING_OI_DIV_4H",
            bars_by_symbol=okx_4h,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(hours=4),
            signal_builder=_build_d_oi,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_start=oi_eval_start,
            eval_end=eval_end,
        )
        results["P13B_D_FUNDING_OI_DIV_4H"]["eval_window_override"] = f"{str(oi_eval_start)[:10]}..2026-12-13"

    def _build_d_reduced(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        bclose = pd.DatetimeIndex(d["timestamp"]) + pd.Timedelta(hours=4)
        f_df = funding_8h.get(sym)
        fs = f_df.set_index(pd.to_datetime(f_df["timestamp"], utc=True))["funding_rate"].sort_index()
        f_al = fs.reindex(bclose, method="ffill").fillna(0.0)
        fz = ((f_al - f_al.rolling(180, min_periods=60).mean()) / f_al.rolling(180, min_periods=60).std().replace(0.0, np.nan)).fillna(0.0).to_numpy(dtype=np.float64)
        atr = _compute_atr(d, 14).to_numpy(dtype=np.float64)
        c = d["close"].to_numpy(dtype=np.float64)
        lo6 = d["low"].rolling(6, min_periods=6).min().shift(1).to_numpy(dtype=np.float64)
        hi6 = d["high"].rolling(6, min_periods=6).max().shift(1).to_numpy(dtype=np.float64)
        ent = np.where((fz > 1.75) & (c < lo6), -1, np.where((fz < -1.75) & (c > hi6), 1, 0))
        d["entry_side"] = ent
        d["exit_signal"] = False
        d["size_frac"] = 0.75
        d["stop_px"] = np.where(ent == 1, np.maximum(c - 2.5 * atr, 1e-6), c + 2.5 * atr)
        d["tp_px"] = np.where(ent == 1, c + 4.0 * atr, np.maximum(c - 4.0 * atr, 1e-6))
        d["max_hold"] = 18
        return d

    if want("P13B_D_REDUCED_FUNDING_BASIS_4H"):
        results["P13B_D_REDUCED_FUNDING_BASIS_4H"] = _simulate_multi_sleeve_bar_strategy(
            strategy_id="P13B_D_REDUCED_FUNDING_BASIS_4H",
            bars_by_symbol=okx_4h,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(hours=4),
            signal_builder=_build_d_reduced,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    # =========================================================================
    # E1 (1H Reduced-Feature Liquidation-Cascade Proxy) & E2 (15M Impulse Cont)
    # =========================================================================
    def _build_e1(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        atr = _compute_atr(d, 14).to_numpy(dtype=np.float64)
        c = d["close"].to_numpy(dtype=np.float64)
        o = d["open"].to_numpy(dtype=np.float64)
        ema50 = d["close"].ewm(span=50, adjust=False, min_periods=50).mean().to_numpy(dtype=np.float64)
        vol_med = d["volume"].rolling(48, min_periods=24).median().shift(1).to_numpy(dtype=np.float64)
        vol = d["volume"].to_numpy(dtype=np.float64)
        bar_imp = (c - o) / np.maximum(atr, 1e-9)
        ent = np.where((bar_imp < -2.5) & (vol > 2.8 * np.maximum(vol_med, 1e-9)) & (c < ema50), -1, 0)
        d["entry_side"] = ent
        d["exit_signal"] = False
        d["size_frac"] = 0.70
        d["stop_px"] = c + 2.0 * atr
        d["tp_px"] = np.maximum(c - 3.0 * atr, 1e-6)
        d["max_hold"] = 8
        return d

    if want("P13B_E_LIQ_CASCADE_CONT_1H"):
        results["P13B_E_LIQ_CASCADE_CONT_1H"] = _simulate_multi_sleeve_bar_strategy(
            strategy_id="P13B_E_LIQ_CASCADE_CONT_1H",
            bars_by_symbol=okx_1h,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(hours=1),
            signal_builder=_build_e1,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    def _build_e2_15m(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        atr = _compute_atr(d, 14).to_numpy(dtype=np.float64)
        c = d["close"].to_numpy(dtype=np.float64)
        o = d["open"].to_numpy(dtype=np.float64)
        ema96 = d["close"].ewm(span=96, adjust=False, min_periods=96).mean().to_numpy(dtype=np.float64)
        vol_med = d["volume"].rolling(96, min_periods=48).median().shift(1).to_numpy(dtype=np.float64)
        vol = d["volume"].to_numpy(dtype=np.float64)
        bar_imp = (c - o) / np.maximum(atr, 1e-9)
        ent = np.where((bar_imp < -3.0) & (vol > 3.5 * np.maximum(vol_med, 1e-9)) & (c < ema96), -1, 0)
        d["entry_side"] = ent
        d["exit_signal"] = False
        d["size_frac"] = 0.60
        d["stop_px"] = c + 2.0 * atr
        d["tp_px"] = np.maximum(c - 3.0 * atr, 1e-6)
        d["max_hold"] = 12
        return d

    if want("P13B_E2_IMPULSE_CONT_15M"):
        results["P13B_E2_IMPULSE_CONT_15M"] = _simulate_multi_sleeve_bar_strategy(
            strategy_id="P13B_E2_IMPULSE_CONT_15M",
            bars_by_symbol=bn_15m,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(minutes=15),
            signal_builder=_build_e2_15m,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    # =========================================================================
    # F: Short Squeeze Exhaustion & Reversal (1H)
    # =========================================================================
    def _build_f(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        bclose = pd.DatetimeIndex(d["timestamp"]) + pd.Timedelta(hours=1)
        f_df = funding_8h.get(sym)
        fs = f_df.set_index(pd.to_datetime(f_df["timestamp"], utc=True))["funding_rate"].sort_index()
        f_al = fs.reindex(bclose, method="ffill").fillna(0.0).to_numpy(dtype=np.float64)
        atr = _compute_atr(d, 14).to_numpy(dtype=np.float64)
        rsi = _compute_rsi(d["close"], 14).to_numpy(dtype=np.float64)
        h = d["high"].to_numpy(dtype=np.float64)
        l = d["low"].to_numpy(dtype=np.float64)
        c = d["close"].to_numpy(dtype=np.float64)
        rally_4h = (c - pd.Series(c).shift(4).to_numpy(dtype=np.float64)) / np.maximum(atr, 1e-9)
        close_pos = (c - l) / np.maximum(h - l, 1e-9)
        ent = np.where((rally_4h > 2.8) & (f_al < -0.00015) & (rsi > 72.0) & (close_pos < 0.40), -1, 0)
        d["entry_side"] = ent
        d["exit_signal"] = False
        d["size_frac"] = 0.70
        d["stop_px"] = c + 2.0 * atr
        d["tp_px"] = np.maximum(c - 3.0 * atr, 1e-6)
        d["max_hold"] = 12
        return d

    if want("P13B_F_SHORT_SQUEEZE_EXHAUST_1H"):
        results["P13B_F_SHORT_SQUEEZE_EXHAUST_1H"] = _simulate_multi_sleeve_bar_strategy(
            strategy_id="P13B_F_SHORT_SQUEEZE_EXHAUST_1H",
            bars_by_symbol=okx_1h,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(hours=1),
            signal_builder=_build_f,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    # =========================================================================
    # G: BTC vs Altcoin Relative Strength Long-Short (1D, Dollar-Neutral 1x Gross)
    # =========================================================================
    alt_cols = [s for s in ALT_13_UNIVERSE if s in close_14_df.columns]
    alt_idx = (close_14_df[alt_cols] / close_14_df[alt_cols].iloc[0]).mean(axis=1)
    btc_alt_ratio = close_14_df["BTC"] / alt_idx.replace(0.0, np.nan)
    btc_alt_sma30 = btc_alt_ratio.rolling(30, min_periods=20).mean()
    alt_ret28 = close_14_df[alt_cols].pct_change(28)
    w_g = pd.DataFrame(0.0, index=close_14_df.index, columns=close_14_df.columns)
    cur_wg = pd.Series(0.0, index=close_14_df.columns)
    for dt in close_14_df.index:
        rel_strong = np.isfinite(btc_alt_sma30.loc[dt]) and (btc_alt_ratio.loc[dt] > btc_alt_sma30.loc[dt])
        gate_g = rel_strong or (reg_d.loc[dt] in ("BEAR_TREND", "HIGH_VOLATILITY"))
        if not gate_g:
            cur_wg = pd.Series(0.0, index=close_14_df.columns)
        elif dt.weekday() == 0 or cur_wg.abs().sum() < 1e-6:
            ar = alt_ret28.loc[dt].dropna()
            if len(ar) >= 5:
                weak_alts = ar.nsmallest(5).index
                cur_wg = pd.Series(0.0, index=close_14_df.columns)
                cur_wg.loc["BTC"] = 0.50
                for a in weak_alts:
                    cur_wg.loc[a] = -0.10
        w_g.loc[dt] = cur_wg

    if want("P13B_G_BTC_VS_ALT_RELSTR_1D"):
        results["P13B_G_BTC_VS_ALT_RELSTR_1D"] = _simulate_daily_weight_portfolio(
            strategy_id="P13B_G_BTC_VS_ALT_RELSTR_1D",
            close_df=close_14_df,
            high_df=high_14_df,
            low_df=low_14_df,
            funding_daily_df=fund_14_df,
            target_weights=w_g,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    # =========================================================================
    # H: Bidirectional Volatility Compression Breakout (4H, LONG & SHORT)
    # =========================================================================
    def _build_h(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        atr = _compute_atr(d, 14)
        atr_pct = atr / d["close"].replace(0.0, np.nan)
        comp_thresh = atr_pct.rolling(180, min_periods=60).quantile(0.45).shift(1)
        # Recent volatility compression within last 6 bars followed by expansion breakout
        was_compressed = (atr_pct.shift(1) <= comp_thresh).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        ema20 = d["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        ema100 = d["close"].ewm(span=100, adjust=False, min_periods=100).mean()
        upper = ema20 + 2.0 * atr
        lower = ema20 - 2.0 * atr
        c = d["close"].to_numpy(dtype=np.float64)
        atr_v = atr.to_numpy(dtype=np.float64)
        rv = d["close"].pct_change().rolling(42, min_periods=20).std().to_numpy(dtype=np.float64) * np.sqrt(6.0 * 365.0)
        sz = np.clip(0.25 / np.maximum(rv, 0.25), 0.25, 1.0)
        long_b = was_compressed.to_numpy() & (c > upper.to_numpy()) & (c > ema100.to_numpy())
        short_b = was_compressed.to_numpy() & (c < lower.to_numpy()) & (c < ema100.to_numpy())
        ent = np.where(long_b, 1, np.where(short_b, -1, 0))
        d["entry_side"] = ent
        d["exit_signal"] = False
        d["size_frac"] = sz
        d["stop_px"] = np.where(ent == 1, np.maximum(c * 0.955, c - 2.5 * atr_v), np.minimum(c * 1.045, c + 2.5 * atr_v))
        d["tp_px"] = np.nan
        d["trail_dist"] = 2.5 * atr_v
        d["max_hold"] = 60
        return d

    if want("P13B_H_VOL_BREAKOUT_BOTH_4H"):
        results["P13B_H_VOL_BREAKOUT_BOTH_4H"] = _simulate_multi_sleeve_bar_strategy(
            strategy_id="P13B_H_VOL_BREAKOUT_BOTH_4H",
            bars_by_symbol=okx_4h,
            funding_by_symbol=funding_8h,
            bar_delta=pd.Timedelta(hours=4),
            signal_builder=_build_h,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
            enable_trailing_stop=True,
        )

    # =========================================================================
    # I: Sideways Statistical Arbitrage Pairs (4H, Causal Rolling OLS + Stationarity + Jump Pause)
    # =========================================================================
    pairs = (("BTC", "ETH"), ("ETH", "SOL"), ("BTC", "SOL")) if want("P13B_I_SIDEWAYS_STAT_ARB_4H") else ()
    p4_close = pd.DataFrame(
        {
            s: okx_4h[s].set_index(pd.to_datetime(okx_4h[s]["timestamp"], utc=True))["close"].astype(float)
            for s in CORE_3_SYMBOLS
        }
    ).sort_index().ffill()
    p4_high = pd.DataFrame(
        {
            s: okx_4h[s].set_index(pd.to_datetime(okx_4h[s]["timestamp"], utc=True))["high"].astype(float)
            for s in CORE_3_SYMBOLS
        }
    ).reindex(p4_close.index).ffill()
    p4_low = pd.DataFrame(
        {
            s: okx_4h[s].set_index(pd.to_datetime(okx_4h[s]["timestamp"], utc=True))["low"].astype(float)
            for s in CORE_3_SYMBOLS
        }
    ).reindex(p4_close.index).ffill()
    p4_close = p4_close[(p4_close.index >= pd.Timestamp("2021-10-01T00:00:00Z")) & (p4_close.index <= eval_end)]
    p4_high = p4_high.reindex(p4_close.index)
    p4_low = p4_low.reindex(p4_close.index)
    mmr_tiers_i = load_okx_mmr_tiers(OKX_SPECS_PATH if OKX_SPECS_PATH.is_file() else None)
    btc_rv20 = close_14_df["BTC"].pct_change().rolling(20, min_periods=15).std() * np.sqrt(365.0)
    btc_rv20_pct = btc_rv20.rolling(252, min_periods=60).rank(pct=True).fillna(0.5)
    rv20_pct_d = btc_rv20_pct.reindex(p4_close.index.normalize(), method="ffill").fillna(0.5)
    rv20_pct_4h = pd.Series(rv20_pct_d.to_numpy(), index=p4_close.index)
    # Shift by 1 day for strict causality
    rv20_pct_4h = rv20_pct_4h.shift(6).fillna(0.5)
    f4_maps = {s: _funding_lookup(funding_8h.get(s, pd.DataFrame())) for s in CORE_3_SYMBOLS}

    pair_cap = float(initial_capital) / float(max(len(pairs), 1))
    one_side_i = _round_trip_one_side_rate(cp, is_spot=False) * float(stress.cost_mult)
    fee_share_i = cp.perp_taker_fee / max(_round_trip_one_side_rate(cp, is_spot=False), 1e-12)
    borrow_4h = (float(stress.short_borrow_bps_per_day) / 10_000.0) * (4.0 / 24.0) * float(stress.cost_mult)
    i_trades: list[dict[str, Any]] = []
    i_eq_series: dict[str, pd.Series] = {}
    i_exp_series: dict[str, pd.Series] = {}
    i_tot_fees = i_tot_slip = i_tot_fund = i_tot_borrow = i_tot_notional = 0.0
    i_liquidations = 0

    log_p = np.log(p4_close.clip(lower=1e-9))
    for sym_a, sym_b in pairs:
        pname = f"{sym_a}-{sym_b}"
        ya = log_p[sym_a].to_numpy(dtype=np.float64)
        xb = log_p[sym_b].to_numpy(dtype=np.float64)
        pa = p4_close[sym_a].to_numpy(dtype=np.float64)
        pb = p4_close[sym_b].to_numpy(dtype=np.float64)
        ha = p4_high[sym_a].to_numpy(dtype=np.float64)
        la = p4_low[sym_a].to_numpy(dtype=np.float64)
        hb = p4_high[sym_b].to_numpy(dtype=np.float64)
        lb = p4_low[sym_b].to_numpy(dtype=np.float64)
        ts_list = list(p4_close.index)
        rv_arr = rv20_pct_4h.to_numpy(dtype=np.float64)

        eq = pair_cap
        pos = 0  # +1 = long A / short B; -1 = short A / long B
        qa = qb = ea = eb = liq_a = liq_b = 0.0
        e_idx = -1
        e_ts: pd.Timestamp | None = None
        p_fee_in = p_slip_in = p_fund = p_borrow = p_notional = 0.0
        deq: dict[pd.Timestamp, float] = {}
        dexp: dict[pd.Timestamp, float] = {}
        win = 180
        rng_i = np.random.default_rng(stress.seed + abs(hash(f"STATARB:{pname}")) % 10000)
        drop_i = rng_i.random(len(ts_list)) < stress.missing_data_prob if stress.missing_data_prob > 0.0 else np.zeros(len(ts_list), dtype=bool)
        gap_i = float(stress.adverse_stop_gap_bps) / 10_000.0
        sig_lag = max(0, int(stress.delay_bars))

        for idx_i in range(win + sig_lag, len(ts_list)):
            bar_open = ts_list[idx_i]
            bar_close = bar_open + pd.Timedelta(hours=4)
            if bar_open < EVAL_START_2022:
                continue
            obs_i = idx_i - sig_lag
            # Strictly causal rolling OLS on [obs_i - win, obs_i]
            xw = xb[obs_i - win : obs_i + 1]
            yw = ya[obs_i - win : obs_i + 1]
            vx = float(np.var(xw))
            if vx < 1e-12:
                continue
            beta = float(np.cov(xw, yw)[0, 1] / vx)
            alpha = float(np.mean(yw) - beta * np.mean(xw))
            resid = yw - (alpha + beta * xw)
            r_std = float(np.std(resid))
            if r_std < 1e-9:
                continue
            z = float((resid[-1] - np.mean(resid)) / r_std)
            # Causal AR(1) stationarity proxy
            r_prev = resid[:-1]
            r_curr = resid[1:]
            rho = float(np.dot(r_prev, r_curr) / max(np.dot(r_prev, r_prev), 1e-12))

            if pos != 0 and idx_i > e_idx:
                fa_s = _funding_sum_interval(f4_maps[sym_a], bar_open, bar_close)
                fb_s = _funding_sum_interval(f4_maps[sym_b], bar_open, bar_close)
                fp = (-pos * fa_s * qa * pa[idx_i]) + (pos * fb_s * qb * pb[idx_i])
                p_fund += fp
                i_tot_fund += fp
                eq += fp
                short_leg_not = (qb * pb[idx_i]) if pos == 1 else (qa * pa[idx_i])
                bc = borrow_4h * short_leg_not
                p_borrow += bc
                i_tot_borrow += bc
                eq -= bc

                close_rsn = ""
                a_liq_hit = (pos == 1 and la[idx_i] <= liq_a) or (pos == -1 and ha[idx_i] >= liq_a)
                b_liq_hit = (pos == 1 and hb[idx_i] >= liq_b) or (pos == -1 and lb[idx_i] <= liq_b)
                if a_liq_hit or b_liq_hit:
                    close_rsn = "liquidation"
                    i_liquidations += 1
                elif not drop_i[idx_i]:
                    if (pos == 1 and z >= -0.3) or (pos == -1 and z <= 0.3):
                        close_rsn = "z_mean_revert"
                    elif abs(z) > 3.5:
                        close_rsn = "z_stop_loss"
                    elif (idx_i - e_idx) >= 42:
                        close_rsn = "max_hold_exit"
                    elif rv_arr[obs_i] >= 0.90:
                        close_rsn = "jump_vol_pause_exit"

                if close_rsn:
                    pa_ex = liq_a if (close_rsn == "liquidation" and a_liq_hit) else (pa[idx_i] * (1.0 - pos * gap_i) if close_rsn == "z_stop_loss" else pa[idx_i])
                    pb_ex = liq_b if (close_rsn == "liquidation" and b_liq_hit) else (pb[idx_i] * (1.0 + pos * gap_i) if close_rsn == "z_stop_loss" else pb[idx_i])
                    gp = pos * qa * (pa_ex - ea) - pos * qb * (pb_ex - eb)
                    out_not = qa * pa_ex + qb * pb_ex
                    tx_o = out_not * one_side_i
                    fo = tx_o * fee_share_i
                    so = tx_o - fo
                    eq = max(0.0, eq + gp - fo - so)
                    i_tot_fees += fo
                    i_tot_slip += so
                    i_tot_notional += out_not
                    i_trades.append(
                        {
                            "strategy_id": "P13B_I_SIDEWAYS_STAT_ARB_4H",
                            "symbol": pname,
                            "side": "LONG_SPREAD" if pos == 1 else "SHORT_SPREAD",
                            "entry_utc": str(e_ts),
                            "exit_utc": str(bar_close),
                            "gross_pnl_usdt": round(gp, 4),
                            "fees_usdt": round(p_fee_in + fo, 4),
                            "spread_slippage_usdt": round(p_slip_in + so, 4),
                            "funding_pnl_usdt": round(p_fund, 4),
                            "borrow_cost_usdt": round(p_borrow, 4),
                            "net_pnl_usdt": round(gp + p_fund - p_fee_in - fo - p_slip_in - so - p_borrow, 4),
                            "notional_usdt": round(p_notional, 4),
                            "exit_reason": close_rsn,
                        }
                    )
                    pos = 0
                    qa = qb = 0.0

            if pos == 0 and (not drop_i[idx_i]) and rho < 0.96 and rv_arr[obs_i] < 0.85 and eq > 10.0:
                if z < -2.0 or z > 2.0:
                    pos = 1 if z < -2.0 else -1
                    # 50% leg A + 50% leg B = 1.0x gross exposure on sleeve!
                    leg_not = 0.50 * eq
                    qa = leg_not / pa[idx_i]
                    qb = leg_not / pb[idx_i]
                    ea = pa[idx_i]
                    eb = pb[idx_i]
                    e_idx = idx_i
                    e_ts = bar_close
                    p_notional = 2.0 * leg_not
                    tx_in = p_notional * one_side_i
                    p_fee_in = tx_in * fee_share_i
                    p_slip_in = tx_in - p_fee_in
                    eq -= (p_fee_in + p_slip_in)
                    i_tot_fees += p_fee_in
                    i_tot_slip += p_slip_in
                    i_tot_notional += p_notional
                    p_fund = p_borrow = 0.0
                    mmr_a = lookup_mmr(sym_a, leg_not, ea, mmr_tiers_i)
                    mmr_b = lookup_mmr(sym_b, leg_not, eb, mmr_tiers_i)
                    liq_a = compute_isolated_liquidation_price(
                        side="LONG" if pos == 1 else "SHORT", entry_price=ea, leverage=1.0, mmr=mmr_a, liquidation_fee_rate=cp.perp_taker_fee * stress.cost_mult
                    )
                    liq_b = compute_isolated_liquidation_price(
                        side="SHORT" if pos == 1 else "LONG", entry_price=eb, leverage=1.0, mmr=mmr_b, liquidation_fee_rate=cp.perp_taker_fee * stress.cost_mult
                    )

            unr = (pos * qa * (pa[idx_i] - ea) - pos * qb * (pb[idx_i] - eb)) if pos != 0 else 0.0
            dk = (bar_close - pd.Timedelta(seconds=1)).normalize()
            deq[dk] = max(0.0, eq + unr)
            dexp[dk] = (1.0 / len(pairs)) if pos != 0 else 0.0

        if deq:
            i_eq_series[pname] = pd.Series(deq).sort_index()
            i_exp_series[pname] = pd.Series(dexp).sort_index()

    if pairs:
        i_days = pd.DatetimeIndex(sorted(set().union(*[s.index for s in i_eq_series.values()])))
        i_eq_tot = sum(s.reindex(i_days).ffill().fillna(pair_cap) for s in i_eq_series.values())
        i_exp_tot = sum(s.reindex(i_days).fillna(0.0) for s in i_exp_series.values())
        results["P13B_I_SIDEWAYS_STAT_ARB_4H"] = {
            "strategy_id": "P13B_I_SIDEWAYS_STAT_ARB_4H",
            "available": True,
            "equity_df": pd.DataFrame({"timestamp": i_days, "equity": i_eq_tot.to_numpy(dtype=np.float64)}),
            "exposure_series": i_exp_tot.clip(upper=1.0),
            "trades": i_trades,
            "traded_notional_usdt": round(i_tot_notional, 2),
            "total_fees_usdt": round(i_tot_fees, 4),
            "total_slippage_usdt": round(i_tot_slip, 4),
            "total_funding_pnl_usdt": round(i_tot_fund, 4),
            "total_borrow_cost_usdt": round(i_tot_borrow, 4),
            "liquidations": i_liquidations,
        }

    # =========================================================================
    # J: Market-Neutral Cross-Sectional Momentum + Funding Carry RV (1D, 1x Gross)
    # =========================================================================
    fund14 = fund_14_df.rolling(14, min_periods=7).mean()
    # Cross-sectional z-score at each day t
    mom_z = score_c.sub(score_c.mean(axis=1), axis=0).div(score_c.std(axis=1).replace(0.0, np.nan), axis=0)
    carry_z = (-fund14).sub((-fund14).mean(axis=1), axis=0).div((-fund14).std(axis=1).replace(0.0, np.nan), axis=0)
    comp_j = 0.70 * mom_z + 0.30 * carry_z.fillna(0.0)

    w_j = pd.DataFrame(0.0, index=close_14_df.index, columns=close_14_df.columns)
    cur_wj = pd.Series(0.0, index=close_14_df.columns)
    for dt in close_14_df.index:
        if dt.weekday() == 0 or cur_wj.abs().sum() < 1e-6:
            row_j = comp_j.loc[dt].dropna()
            if len(row_j) >= 6:
                longs = row_j.nlargest(3).index
                shorts = row_j.nsmallest(3).index
                cur_wj = pd.Series(0.0, index=close_14_df.columns)
                for s in longs:
                    cur_wj.loc[s] = 0.50 / 3.0
                for s in shorts:
                    cur_wj.loc[s] = -0.50 / 3.0
        w_j.loc[dt] = cur_wj

    if want("P13B_J_MARKET_NEUTRAL_RV_1D"):
        results["P13B_J_MARKET_NEUTRAL_RV_1D"] = _simulate_daily_weight_portfolio(
            strategy_id="P13B_J_MARKET_NEUTRAL_RV_1D",
            close_df=close_14_df,
            high_df=high_14_df,
            low_df=low_14_df,
            funding_daily_df=fund_14_df,
            target_weights=w_j,
            cp=cp,
            stress=stress,
            initial_capital=initial_capital,
            eval_end=eval_end,
        )

    # =========================================================================
    # L: Improved V1 Purged-WF Calibrated Short Challenger (12H, Dual Probability Models!)
    # =========================================================================
    if not want("P13B_L_V1_SHORT_IMPROVED_12H"):
        return results
    bars_12h = {s: _resample_4h_to_12h(okx_4h[s]) for s in CORE_3_SYMBOLS}

    def _build_l_12h(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        bclose = pd.DatetimeIndex(d["timestamp"]) + pd.Timedelta(hours=12)
        c = d["close"].astype(float)
        atr = _compute_atr(d, 14)
        ema200_d = _daily_ema200_causal(sym, bclose)
        f_df = funding_8h.get(sym)
        fs = f_df.set_index(pd.to_datetime(f_df["timestamp"], utc=True))["funding_rate"].sort_index()
        f_al = fs.reindex(bclose, method="ffill").fillna(0.0)
        reg_b = _causal_intraday_regime(bclose, det_reg)

        feat = pd.DataFrame(
            {
                "ret_1": c.pct_change(1),
                "ret_2": c.pct_change(2),
                "ret_6": c.pct_change(6),
                "ret_14": c.pct_change(14),
                "ema200_dist": (c / ema200_d.to_numpy(dtype=np.float64) - 1.0),
                "atr_pct": atr / c.replace(0.0, np.nan),
                "rsi14": (_compute_rsi(c, 14) - 50.0) / 50.0,
                "funding_3d": f_al.rolling(6, min_periods=1).mean().to_numpy(dtype=np.float64) * 1000.0,
                "is_bear_or_hv": np.isin(reg_b.to_numpy(), ["BEAR_TREND", "HIGH_VOLATILITY"]).astype(float),
            },
            index=d.index,
        ).replace([np.inf, -np.inf], np.nan)

        # Target 1: Directional down over next 12h bar (strictly aligned with bar t+1 close!)
        y_down = (c.shift(-1) < c).astype(int).to_numpy()
        # Target 2: Separately labeled TP-before-SL over next 6 bars (72h) for short (TP = c - 2.5*ATR, SL = c + 1.8*ATR)
        h_a = d["high"].to_numpy(dtype=np.float64)
        l_a = d["low"].to_numpy(dtype=np.float64)
        c_a = c.to_numpy(dtype=np.float64)
        atr_a = atr.to_numpy(dtype=np.float64)
        y_tp = np.zeros(len(d), dtype=int)
        for ii in range(len(d) - 7):
            if not np.isfinite(atr_a[ii]) or atr_a[ii] <= 0:
                continue
            tp_lvl = c_a[ii] - 2.5 * atr_a[ii]
            sl_lvl = c_a[ii] + 1.8 * atr_a[ii]
            for jj in range(ii + 1, min(len(d), ii + 7)):
                # Conservative stop-first tie break
                if h_a[jj] >= sl_lvl:
                    y_tp[ii] = 0
                    break
                if l_a[jj] <= tp_lvl:
                    y_tp[ii] = 1
                    break

        p_down_oos = np.full(len(d), np.nan)
        p_tp_oos = np.full(len(d), np.nan)
        years = sorted(set(bclose.year))
        embargo = pd.Timedelta(days=7)

        for yr in years:
            if yr < 2023:
                continue
            yr_start = pd.Timestamp(f"{yr}-01-01T00:00:00Z")
            yr_end = pd.Timestamp(f"{yr + 1}-01-01T00:00:00Z")
            train_end = yr_start - embargo
            tr_mask = (bclose < train_end) & feat.notna().all(axis=1).to_numpy()
            te_mask = (bclose >= yr_start) & (bclose < yr_end) & feat.notna().all(axis=1).to_numpy()
            if int(np.sum(tr_mask)) < 350 or int(np.sum(te_mask)) == 0:
                continue
            X_tr = feat.loc[tr_mask].to_numpy(dtype=np.float64)
            X_te = feat.loc[te_mask].to_numpy(dtype=np.float64)
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            # Separate directional model & TP-before-SL model (strictly trained on purged past fold!)
            yd_tr = y_down[tr_mask]
            yt_tr = y_tp[tr_mask]
            if len(np.unique(yd_tr)) >= 2:
                clf_d = LogisticRegression(C=0.25, max_iter=300)
                clf_d.fit(X_tr_s, yd_tr)
                p_down_oos[te_mask] = clf_d.predict_proba(X_te_s)[:, 1]
            if len(np.unique(yt_tr)) >= 2:
                clf_t = LogisticRegression(C=0.25, max_iter=300)
                clf_t.fit(X_tr_s, yt_tr)
                p_tp_oos[te_mask] = clf_t.predict_proba(X_te_s)[:, 1]

        # Admit SHORT strictly when calibrated directional prob + separately calibrated TP-before-SL prob exceed net EV hurdle!
        # Expected R after costs: p_tp * 2.5 - (1 - p_tp) * 1.8 - cost_in_atr > 0 -> p_tp > ~0.44
        reg_ok = np.isin(reg_b.to_numpy(), ["BEAR_TREND", "HIGH_VOLATILITY"])
        admit = (
            reg_ok
            & np.isfinite(p_down_oos)
            & np.isfinite(p_tp_oos)
            & (p_down_oos >= 0.54)
            & (p_tp_oos >= 0.44)
            & np.isfinite(atr_a)
        )
        d["entry_side"] = np.where(admit, -1, 0)
        d["exit_signal"] = ~reg_ok
        d["size_frac"] = 0.75
        d["stop_px"] = c_a + 1.8 * atr_a
        d["tp_px"] = np.maximum(c_a - 2.5 * atr_a, 1e-6)
        d["max_hold"] = 6
        d["p_down"] = p_down_oos
        d["p_tp_before_sl"] = p_tp_oos
        y_down_s = pd.Series(y_down, dtype=float)
        y_down_s.iloc[-1] = np.nan
        y_tp_s = pd.Series(y_tp, dtype=float)
        y_tp_s.iloc[-7:] = np.nan
        d["y_down_realized"] = y_down_s.to_numpy()
        d["y_tp_realized"] = y_tp_s.to_numpy()
        return d

    results["P13B_L_V1_SHORT_IMPROVED_12H"] = _simulate_multi_sleeve_bar_strategy(
        strategy_id="P13B_L_V1_SHORT_IMPROVED_12H",
        bars_by_symbol=bars_12h,
        funding_by_symbol=funding_8h,
        bar_delta=pd.Timedelta(hours=12),
        signal_builder=_build_l_12h,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
        eval_start=pd.Timestamp("2023-01-01T00:00:00Z"),
    )
    results["P13B_L_V1_SHORT_IMPROVED_12H"]["eval_window_override"] = "2023-01-01..2026-12-13 (Purged OOS)"

    return results
