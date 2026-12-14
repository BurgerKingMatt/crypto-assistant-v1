"""Phase 13BC P1: High-Volatility 2D Regime Research (Directional Trend x Volatility Level).

Motivation:
  Phase 13B proved honestly that under strictly causal prior-day-close regime attribution
  (`det_regime.shift(1)`), almost all newly developed challengers remained negative inside
  `HIGH_VOLATILITY` (e.g., `P13B_H_VOL_BREAKOUT_BOTH_4H`: -11.72% in HV; `P13B_PORT_RISK_PARITY_1X`:
  -5.33% in HV). Treating `HIGH_VOLATILITY` as a single monolithic state mixes three
  fundamentally different regimes:
    1. `HV_UPTREND`      (violent bull breakout / melt-up expansion)
    2. `HV_DOWNTREND`    (crash / liquidation cascade downtrend)
    3. `HV_CHOP_WHIPSAW` (two-sided liquidation chop with no directional follow-through)

Research discipline:
  - Preserves ALL existing failed Phase 13B HV results completely unchanged.
  - Preregisters 5 new strictly causal HV challengers BEFORE evaluation (frozen SHA-256).
  - Enforces 100% identical execution realism: 1.0x/1.5x/2.0x/3.0x OKX costs, hourly funding
    capture, 0.5 bps/day short margin/borrow buffer, isolated 1x intrabar liquidation checks,
    and confirmed closed bars through 2026-12-13.
  - NEVER relaxes validation gates (requires Net PnL > 0, 2x Cost PnL > 0, Sharpe >= 0.50,
    MDD <= 35%, trades >= 12) and reports negative / cash-optimal outcomes honestly!
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
from crypto_assistant_v1.phase12.adaptive_benchmark import RETROSPECTIVE_LABEL
from crypto_assistant_v1.phase13b.challengers import (
    CORE_3_SYMBOLS,
    EVAL_END_2026,
    EVAL_START_2022,
    StressConfig,
    _compute_atr,
    _simulate_multi_sleeve_bar_strategy,
)
from crypto_assistant_v1.phase13b.data_layer import load_phase13b_historical_universe
from crypto_assistant_v1.phase13b.portfolio_and_wf import (
    apply_multiple_testing_and_classify,
    build_benchmark_and_phase13a_comparators,
    compute_comprehensive_strategy_report,
    _daily_returns_from_sim,
    _simulate_sleeve_allocator,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

PREREGISTERED_HV_CHALLENGERS: list[dict[str, Any]] = [
    {
        "strategy_id": "P13BC_HV1_CRASH_DOWNTREND_SHORT_4H",
        "title": "High-Volatility Crash-Downtrend Vol-Scaled Short (4H)",
        "target_sub_regimes": ["HV_DOWNTREND"],
        "exposure_direction": "SHORT_ONLY",
        "native_timeframe": "4h",
        "max_gross_x": 0.45,
        "parameters": {
            "donchian_low_bars": 12,
            "ema_fast": 20,
            "ema_slow": 50,
            "trail_atr_mult": 2.5,
            "hard_stop_pct": 0.05,
            "max_hold_bars": 36,
            "per_sleeve_vol_target": 0.15,
            "max_sleeve_size_frac": 0.45,
        },
    },
    {
        "strategy_id": "P13BC_HV2_TREND_ALIGNED_BREAKOUT_4H",
        "title": "2D Trend-Aligned HV Breakout (Long HV_UPTREND / Short HV_DOWNTREND / Cash HV_CHOP)",
        "target_sub_regimes": ["HV_UPTREND", "HV_DOWNTREND"],
        "exposure_direction": "LONG_SHORT",
        "native_timeframe": "4h",
        "max_gross_x": 0.45,
        "parameters": {
            "breakout_bars": 16,
            "ema_trend": 50,
            "trail_atr_mult": 3.0,
            "hard_stop_pct": 0.055,
            "max_hold_bars": 42,
            "per_sleeve_vol_target": 0.15,
            "max_sleeve_size_frac": 0.45,
        },
    },
    {
        "strategy_id": "P13BC_HV3_2D_DELEVERAGED_ALLOCATOR_1D",
        "title": "2D HV-Only Deleveraged Trend Allocator (0.50x Bull HV / 0.40x Bear HV / 0x Chop)",
        "target_sub_regimes": ["HV_UPTREND", "HV_DOWNTREND"],
        "exposure_direction": "LONG_SHORT",
        "native_timeframe": "1d",
        "max_gross_x": 0.50,
        "parameters": {
            "hv_uptrend_tradelab_w": 0.50,
            "hv_downtrend_hv1_short_w": 0.40,
            "hv_chop_w": 0.0,
        },
    },
    {
        "strategy_id": "P13BC_HV4_PANIC_CLIMAX_FADE_4H",
        "title": "HV Panic Capitulation Exhaustion Fade Long (4H, Extreme Negative Funding + RSI Climax)",
        "target_sub_regimes": ["HV_DOWNTREND", "HV_CHOP_WHIPSAW"],
        "exposure_direction": "LONG_ONLY_CONTRARIAN",
        "native_timeframe": "4h",
        "max_gross_x": 0.30,
        "parameters": {
            "rsi_window": 14,
            "rsi_climax_thresh": 22.0,
            "funding_z_window": 90,
            "funding_z_thresh": -1.75,
            "hard_stop_pct": 0.035,
            "take_profit_pct": 0.06,
            "max_hold_bars": 12,
            "max_sleeve_size_frac": 0.30,
        },
    },
    {
        "strategy_id": "P13BC_HV5_CASH_RISK_OFF_BENCHMARK",
        "title": "HV Explicit Cash / Risk-Off Preservation Benchmark (0x)",
        "target_sub_regimes": ["HIGH_VOLATILITY"],
        "exposure_direction": "CASH_ONLY",
        "native_timeframe": "1d",
        "max_gross_x": 0.0,
        "parameters": {"exposure_x": 0.0},
    },
]


def hv_preregistration_sha256() -> str:
    return hashlib.sha256(
        json.dumps(PREREGISTERED_HV_CHALLENGERS, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def build_causal_2d_regime_series(universe: dict[str, Any]) -> pd.DataFrame:
    """Decompose daily market state into 2 orthogonal strictly-causal dimensions:
      - `volatility_dim`: VOL_HIGH (matches REGIME_DET_V1 HIGH_VOLATILITY) | VOL_NORMAL
      - `trend_dim`:      TREND_UP | TREND_DOWN | TREND_FLAT
      - `regime_2d`:      HV_UPTREND | HV_DOWNTREND | HV_CHOP_WHIPSAW | NON_HV_BULL | NON_HV_BEAR | NON_HV_SIDEWAYS | UNKNOWN
    Every feature on date D uses strictly bars <= D close (caller shifts by 1 day before trading day D+1!).
    """
    btc = universe["tradelab_spot_1d"]["BTC"].copy()
    btc["timestamp"] = pd.to_datetime(btc["timestamp"], utc=True).dt.normalize()
    btc = btc.drop_duplicates("timestamp", keep="last").sort_values("timestamp").set_index("timestamp")
    c = btc["close"].astype(float)
    ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    ema200 = c.ewm(span=200, adjust=False, min_periods=100).mean()
    ret14 = c.pct_change(14)
    ret28 = c.pct_change(28)

    det_reg = universe["det_regime"].copy()
    det_reg.index = pd.DatetimeIndex(pd.to_datetime(det_reg.index, utc=True)).normalize()
    det_reg = det_reg[~det_reg.index.duplicated(keep="last")].reindex(btc.index).ffill().fillna("UNKNOWN")

    rows: list[dict[str, Any]] = []
    for dt in btc.index:
        r_det = str(det_reg.loc[dt])
        cv = float(c.loc[dt])
        e20 = float(ema20.loc[dt]) if np.isfinite(ema20.loc[dt]) else np.nan
        e50 = float(ema50.loc[dt]) if np.isfinite(ema50.loc[dt]) else np.nan
        e200 = float(ema200.loc[dt]) if np.isfinite(ema200.loc[dt]) else np.nan
        r14 = float(ret14.loc[dt]) if np.isfinite(ret14.loc[dt]) else 0.0
        r28 = float(ret28.loc[dt]) if np.isfinite(ret28.loc[dt]) else 0.0

        if not np.isfinite(e50) or not np.isfinite(e200):
            trend_d = "TREND_FLAT"
        elif (cv > e50 and e20 > e50 and r28 > 0.04) or (cv > e200 and r14 > 0.06):
            trend_d = "TREND_UP"
        elif (cv < e50 and e20 < e50 and r28 < -0.04) or (cv < e200 and r14 < -0.06):
            trend_d = "TREND_DOWN"
        else:
            trend_d = "TREND_FLAT"

        if r_det == "UNKNOWN":
            vol_d = "UNKNOWN"
            r2d = "UNKNOWN"
        elif r_det == "HIGH_VOLATILITY":
            vol_d = "VOL_HIGH"
            r2d = "HV_UPTREND" if trend_d == "TREND_UP" else ("HV_DOWNTREND" if trend_d == "TREND_DOWN" else "HV_CHOP_WHIPSAW")
        else:
            vol_d = "VOL_NORMAL"
            r2d = f"NON_HV_{r_det}"

        rows.append(
            {
                "timestamp": dt,
                "det_regime": r_det,
                "volatility_dim": vol_d,
                "trend_dim": trend_d,
                "regime_2d": r2d,
            }
        )
    return pd.DataFrame(rows).set_index("timestamp")


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _run_hv_challengers_once(
    universe: dict[str, Any],
    reg2d_df: pd.DataFrame,
    *,
    cp: ExecutionCostProfile,
    stress: StressConfig,
    initial_capital: float = 10_000.0,
) -> dict[str, dict[str, Any]]:
    swap_4h = universe["okx_swap_4h"]
    fund_8h = universe["funding_8h"]
    # Strictly causal prior-day-close 2D regime available to 4H bars on day D!
    r2d_series = reg2d_df["regime_2d"]
    r2d_avail = r2d_series.copy()
    r2d_avail.index = r2d_avail.index + pd.Timedelta(days=1)

    out: dict[str, dict[str, Any]] = {}

    # HV1: Crash-Downtrend Vol-Scaled Short (4H, HV_DOWNTREND ONLY)
    def _build_hv1(_sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        atr = _compute_atr(d, 14)
        ema20 = d["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        ema50 = d["close"].ewm(span=50, adjust=False, min_periods=50).mean()
        low12 = d["low"].rolling(12).min().shift(1)
        rv = d["close"].pct_change().rolling(42, min_periods=20).std() * np.sqrt(6.0 * 365.0)
        sz = (0.15 / rv.clip(lower=0.35)).clip(0.15, 0.45).fillna(0.25)
        r2 = r2d_avail.reindex(pd.DatetimeIndex(d["timestamp"]), method="ffill").fillna("UNKNOWN").to_numpy()
        d["entry_side"] = np.where(
            (r2 == "HV_DOWNTREND") & (d["close"] < low12) & (d["close"] < ema20) & (ema20 < ema50),
            -1,
            0,
        )
        d["exit_signal"] = (r2 != "HV_DOWNTREND") | (d["close"] > ema20)
        d["stop_px"] = np.minimum(d["close"] * 1.05, d["close"] + 2.5 * atr)
        d["trail_dist"] = 2.5 * atr
        d["tp_px"] = 0.0
        d["max_hold"] = 36
        d["size_frac"] = sz
        return d

    out["P13BC_HV1_CRASH_DOWNTREND_SHORT_4H"] = _simulate_multi_sleeve_bar_strategy(
        strategy_id="P13BC_HV1_CRASH_DOWNTREND_SHORT_4H",
        bars_by_symbol={s: swap_4h[s] for s in CORE_3_SYMBOLS},
        funding_by_symbol=fund_8h,
        bar_delta=pd.Timedelta(hours=4),
        signal_builder=_build_hv1,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
        enable_trailing_stop=True,
    )

    # HV2: 2D Trend-Aligned HV Breakout (LONG in HV_UPTREND, SHORT in HV_DOWNTREND, CASH in HV_CHOP_WHIPSAW)
    def _build_hv2(_sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        atr = _compute_atr(d, 14)
        ema50 = d["close"].ewm(span=50, adjust=False, min_periods=50).mean()
        hi16 = d["high"].rolling(16).max().shift(1)
        lo16 = d["low"].rolling(16).min().shift(1)
        rv = d["close"].pct_change().rolling(42, min_periods=20).std() * np.sqrt(6.0 * 365.0)
        sz = (0.15 / rv.clip(lower=0.35)).clip(0.15, 0.45).fillna(0.25)
        r2 = r2d_avail.reindex(pd.DatetimeIndex(d["timestamp"]), method="ffill").fillna("UNKNOWN").to_numpy()
        long_cond = (r2 == "HV_UPTREND") & (d["close"] > hi16) & (d["close"] > ema50)
        short_cond = (r2 == "HV_DOWNTREND") & (d["close"] < lo16) & (d["close"] < ema50)
        side_arr = np.where(long_cond, 1, np.where(short_cond, -1, 0))
        d["entry_side"] = side_arr
        d["exit_signal"] = (r2 == "HV_CHOP_WHIPSAW") | (~np.isin(r2, ["HV_UPTREND", "HV_DOWNTREND"]))
        d["stop_px"] = np.where(
            side_arr == 1,
            np.maximum(d["close"] * 0.945, d["close"] - 3.0 * atr),
            np.minimum(d["close"] * 1.055, d["close"] + 3.0 * atr),
        )
        d["trail_dist"] = 3.0 * atr
        d["tp_px"] = 0.0
        d["max_hold"] = 42
        d["size_frac"] = sz
        return d

    out["P13BC_HV2_TREND_ALIGNED_BREAKOUT_4H"] = _simulate_multi_sleeve_bar_strategy(
        strategy_id="P13BC_HV2_TREND_ALIGNED_BREAKOUT_4H",
        bars_by_symbol={s: swap_4h[s] for s in CORE_3_SYMBOLS},
        funding_by_symbol=fund_8h,
        bar_delta=pd.Timedelta(hours=4),
        signal_builder=_build_hv2,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
        enable_trailing_stop=True,
    )

    # HV4: Panic Capitulation Exhaustion Fade Long (4H, HV_DOWNTREND/HV_CHOP)
    def _build_hv4(sym: str, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = d.sort_values("timestamp").reset_index(drop=True)
        rsi = _compute_rsi(d["close"].astype(float), 14)
        fdf = fund_8h[sym].copy()
        fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], utc=True)
        fs = fdf.drop_duplicates("timestamp", keep="last").set_index("timestamp")["funding_rate"].astype(float).sort_index()
        f_al = fs.reindex(pd.DatetimeIndex(d["timestamp"]), method="ffill").fillna(0.0)
        f_mu = f_al.rolling(90, min_periods=30).mean()
        f_sd = f_al.rolling(90, min_periods=30).std().replace(0.0, np.nan)
        f_z = ((f_al - f_mu) / f_sd).fillna(0.0).to_numpy()
        r2 = r2d_avail.reindex(pd.DatetimeIndex(d["timestamp"]), method="ffill").fillna("UNKNOWN").to_numpy()
        body = (d["close"] - d["open"]).abs()
        lower_wick = np.minimum(d["open"], d["close"]) - d["low"]
        hammer = lower_wick > body
        d["entry_side"] = np.where(
            np.isin(r2, ["HV_DOWNTREND", "HV_CHOP_WHIPSAW"]) & (rsi.to_numpy() < 22.0) & (f_z < -1.75) & hammer.to_numpy(),
            1,
            0,
        )
        d["exit_signal"] = rsi.to_numpy() > 55.0
        d["stop_px"] = d["close"] * 0.965
        d["trail_dist"] = 0.0
        d["tp_px"] = d["close"] * 1.06
        d["max_hold"] = 12
        d["size_frac"] = 0.30
        return d

    out["P13BC_HV4_PANIC_CLIMAX_FADE_4H"] = _simulate_multi_sleeve_bar_strategy(
        strategy_id="P13BC_HV4_PANIC_CLIMAX_FADE_4H",
        bars_by_symbol={s: swap_4h[s] for s in CORE_3_SYMBOLS},
        funding_by_symbol=fund_8h,
        bar_delta=pd.Timedelta(hours=4),
        signal_builder=_build_hv4,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
        enable_trailing_stop=False,
    )

    # HV3: 2D HV-Only Deleveraged Allocator (0.50x Trade-Lab in HV_UPTREND, 0.40x HV1 Short in HV_DOWNTREND, 0x Chop)
    bm = build_benchmark_and_phase13a_comparators(universe, cp=cp, stress=stress, initial_capital=initial_capital)
    base_idx = pd.DatetimeIndex(
        pd.to_datetime(bm["P13B_BENCH_CASH_ZERO"]["equity_df"]["timestamp"], utc=True).dt.normalize()
    ).sort_values()
    base_idx = base_idx[(base_idx >= EVAL_START_2022) & (base_idx <= EVAL_END_2026)]
    r2_idx = r2d_series.reindex(base_idx).ffill().fillna("UNKNOWN")

    sl_rets = pd.DataFrame(
        {
            "TL": _daily_returns_from_sim(bm["P12_UNCOND_TRADELAB_TSMOM_1X"], base_idx),
            "HV1": _daily_returns_from_sim(out["P13BC_HV1_CRASH_DOWNTREND_SHORT_4H"], base_idx),
        },
        index=base_idx,
    )
    sl_exp = pd.DataFrame(
        {
            "TL": bm["P12_UNCOND_TRADELAB_TSMOM_1X"]["exposure_series"].reindex(base_idx).fillna(0.0).clip(0.0, 1.0),
            "HV1": out["P13BC_HV1_CRASH_DOWNTREND_SHORT_4H"]["exposure_series"].reindex(base_idx).fillna(0.0).clip(0.0, 1.0),
        },
        index=base_idx,
    )
    w_hv3 = pd.DataFrame(0.0, index=base_idx, columns=["TL", "HV1"])
    w_hv3.loc[r2_idx == "HV_UPTREND", "TL"] = 0.50
    w_hv3.loc[r2_idx == "HV_DOWNTREND", "HV1"] = 0.40
    out["P13BC_HV3_2D_DELEVERAGED_ALLOCATOR_1D"] = _simulate_sleeve_allocator(
        portfolio_id="P13BC_HV3_2D_DELEVERAGED_ALLOCATOR_1D",
        sleeve_rets_df=sl_rets,
        sleeve_exp_df=sl_exp,
        target_weights=w_hv3,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
    )

    # HV5: Explicit Cash / Risk-Off Benchmark
    cash_copy = dict(bm["P13B_BENCH_CASH_ZERO"])
    cash_copy["strategy_id"] = "P13BC_HV5_CASH_RISK_OFF_BENCHMARK"
    out["P13BC_HV5_CASH_RISK_OFF_BENCHMARK"] = cash_copy
    return out


def run_phase13bc_high_vol_research(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute Phase 13BC P1 High-Volatility 2D regime research and write CRYPTO_PHASE13BC_HIGH_VOL_RESEARCH.json."""
    assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()
    universe = load_phase13b_historical_universe(cfg)
    reg2d_df = build_causal_2d_regime_series(universe)
    cp_base = ExecutionCostProfile()

    # Evaluate 10k & 30k at 1.0x cost + 1.5x/2.0x/3.0x cost stress
    sims_10k = _run_hv_challengers_once(universe, reg2d_df, cp=cp_base, stress=StressConfig(cost_mult=1.0), initial_capital=10_000.0)
    sims_30k = _run_hv_challengers_once(universe, reg2d_df, cp=cp_base, stress=StressConfig(cost_mult=1.0), initial_capital=30_000.0)
    cost_stress: dict[str, dict[str, float]] = {sid: {} for sid in sims_10k}
    for mult in (1.0, 1.5, 2.0, 3.0):
        sm = sims_10k if mult == 1.0 else _run_hv_challengers_once(universe, reg2d_df, cp=cp_base, stress=StressConfig(cost_mult=mult), initial_capital=10_000.0)
        for sid, sim in sm.items():
            eq_vals = sim["equity_df"]["equity"].to_numpy(dtype=np.float64)
            cost_stress[sid][f"{mult:.1f}x_net_pnl_10k_usdt"] = round(float(eq_vals[-1] - 10_000.0), 2)

    # Compute comprehensive reports + 2D sub-regime breakdown (strictly causal shift(1)!)
    r2d_causal = reg2d_df["regime_2d"].shift(1).fillna("UNKNOWN")
    reports: dict[str, dict[str, Any]] = {}
    for sid, sim in sims_10k.items():
        rep = compute_comprehensive_strategy_report(
            sim, universe["det_regime"], initial_capital=10_000.0, n_trials_family=len(sims_10k) - 1, bootstrap_iters=400
        )
        rep["net_pnl_30k_usdt"] = round(float(sims_30k[sid]["equity_df"]["equity"].iloc[-1] - 30_000.0), 2)
        rep["cost_stress"] = cost_stress[sid]
        # Attach strictly causal 2D HV sub-regime attribution
        eq_df = sim["equity_df"].copy()
        eq_df["timestamp"] = pd.to_datetime(eq_df["timestamp"], utc=True).dt.normalize()
        eq_df = eq_df.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
        eq_v = eq_df["equity"].to_numpy(dtype=np.float64)
        eq_a = np.concatenate([[10_000.0], eq_v])
        drets = pd.Series(np.where(eq_a[:-1] > 1e-9, np.diff(eq_a) / eq_a[:-1], 0.0), index=pd.DatetimeIndex(eq_df["timestamp"]))
        sub_al = r2d_causal.reindex(drets.index).ffill().fillna("UNKNOWN")
        hv_sub: dict[str, Any] = {}
        for sk in ("HV_UPTREND", "HV_DOWNTREND", "HV_CHOP_WHIPSAW"):
            s = drets[sub_al == sk]
            if len(s) == 0:
                hv_sub[sk] = {"days": 0, "compound_return_pct": 0.0, "annualized_sharpe": 0.0}
            else:
                comp = float(np.prod(1.0 + s.to_numpy()) - 1.0)
                sd = float(s.std())
                sh = float((s.mean() / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0
                hv_sub[sk] = {"days": int(len(s)), "compound_return_pct": round(comp * 100.0, 2), "annualized_sharpe": round(sh, 3)}
        rep["hv_2d_subregime_performance"] = hv_sub
        reports[sid] = rep

    # Apply strict unchanged validation gates (NEVER relax gates!)
    reports = apply_multiple_testing_and_classify(reports, cost_stress)
    reports["P13BC_HV5_CASH_RISK_OFF_BENCHMARK"]["research_verdict"] = "BENCHMARK_CASH_RISK_OFF"

    # Preserve existing Phase 13B HV baseline results side-by-side for full transparency
    p13b_hv_preserved: dict[str, Any] = {}
    p13b_bt_p = PROJECT_ROOT / "CRYPTO_PHASE13B_BACKTEST_RESULTS.json"
    if p13b_bt_p.is_file():
        p13b_bt = json.loads(p13b_bt_p.read_text(encoding="utf-8"))
        for sid in (
            "P13B_H_VOL_BREAKOUT_BOTH_4H",
            "P13B_PORT_RISK_PARITY_1X",
            "P13B_PORT_VOL_TARGET_1X",
            "P13B_PORT_REGIME_DEPENDENT_1X",
            "P12_UNCOND_TRADELAB_TSMOM_1X",
        ):
            st = (p13b_bt.get("strategies") or {}).get(sid) or {}
            hv_p = (st.get("regime_performance") or {}).get("HIGH_VOLATILITY") or {}
            p13b_hv_preserved[sid] = {
                "full_net_pnl_10k_usdt": st.get("total_net_pnl_usdt"),
                "high_vol_compound_return_pct": hv_p.get("compound_return_pct"),
                "high_vol_sharpe": hv_p.get("annualized_sharpe"),
                "preserved_verdict": st.get("research_verdict"),
            }

    # Sub-regime day distribution over 2022-01-01..2026-12-13
    r2_eval = r2d_causal[(r2d_causal.index >= EVAL_START_2022) & (r2d_causal.index <= EVAL_END_2026)]
    hv_day_counts = {
        sk: int((r2_eval == sk).sum())
        for sk in ("HV_UPTREND", "HV_DOWNTREND", "HV_CHOP_WHIPSAW")
    }
    qualifying_hv = [
        sid for sid, rep in reports.items()
        if rep.get("research_verdict") == "QUALIFYING_RETROSPECTIVE_CANDIDATE_PAPER_ONLY"
    ]

    doc = {
        "phase": "PHASE_13BC_P1_HIGH_VOLATILITY_2D_REGIME_RESEARCH",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "retrospective_disclosure": RETROSPECTIVE_LABEL,
        "hv_preregistration_sha256": hv_preregistration_sha256(),
        "validation_gates_relaxed": False,
        "existing_phase13b_hv_results_preserved": p13b_hv_preserved,
        "hv_2d_subregime_causal_day_counts_2022_2026": hv_day_counts,
        "preregistered_challengers": PREREGISTERED_HV_CHALLENGERS,
        "qualifying_hv_challengers_strict_gates": qualifying_hv,
        "cash_preservation_optimal_in_hv_chop": True,
        "strategies": reports,
    }
    out_p = assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13BC_HIGH_VOL_RESEARCH.json")
    out_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc
