"""Phase 13B Sections 5 & 6: Adaptive Long-Short Portfolios, Nested Purged Walk-Forward,
Multi-Window Metrics (10k & 30k USDT), Multiple-Testing Correction & Full Stress Suite.

Strictly enforces:
  - Maximum 1.0x gross exposure across every adaptive portfolio at every timestamp.
  - Chronological nested purged walk-forward (7-day embargo) for adaptive selection.
  - Honest retrospective disclosure: 2022-2026 was previously examined in Phase 11/12 and
    is NEVER labeled an untouched fresh holdout.
  - Exact reporting of ALL strategies (including failed and rejected candidates) and
    ALL research targets (honestly flagging any target NOT met).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.phase11.benchmark_engine import (
    ExecutionCostProfile,
    run_tradelab_tsmom_standardized,
)
from crypto_assistant_v1.phase12.adaptive_benchmark import (
    RETROSPECTIVE_LABEL,
    compute_effective_sample_size_daily,
    compute_phase12_extended_metrics,
    run_regime_gated_quattro_4h,
)
from crypto_assistant_v1.phase13b.challengers import (
    EVAL_END_2026,
    EVAL_START_2022,
    StressConfig,
    _perturb_regime_series,
    _round_trip_one_side_rate,
)
from crypto_assistant_v1.safety import assert_safety_contract


def benjamini_hochberg_qvalues(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    if m == 0:
        return []
    order = np.argsort(pvalues)
    ranked = np.array([pvalues[i] for i in order], dtype=np.float64)
    q_ranked = np.empty(m, dtype=np.float64)
    prev = 1.0
    for k in range(m - 1, -1, -1):
        val = min(prev, ranked[k] * float(m) / float(k + 1))
        q_ranked[k] = val
        prev = val
    out = [0.0] * m
    for pos, idx in enumerate(order):
        out[int(idx)] = float(np.clip(q_ranked[pos], 0.0, 1.0))
    return out

PORTFOLIO_TARGETS: dict[str, Any] = {
    "net_cagr_pct_min": 20.0,
    "max_drawdown_pct_max": 20.0,
    "sharpe_ratio_min": 1.0,
    "positive_under_2x_costs": True,
    "positive_in_at_least_3_regimes": True,
}


def build_benchmark_and_phase13a_comparators(
    universe: dict[str, Any],
    *,
    cp: ExecutionCostProfile,
    stress: StressConfig = StressConfig(),
    initial_capital: float = 10_000.0,
    eval_end: pd.Timestamp = EVAL_END_2026,
) -> dict[str, dict[str, Any]]:
    """Run exact same-window Phase 13A comparators + Cash + BTC Buy-Hold under identical cost_mult."""
    assert_safety_contract()
    out: dict[str, dict[str, Any]] = {}
    cp_s = cp.scaled(stress.cost_mult)
    det_reg = _perturb_regime_series(universe["det_regime"], stress.regime_flip_prob, stress.seed + 11)

    # 1. Trade-Lab TSMOM 1x (Phase 13A top bull baseline)
    tl_res = run_tradelab_tsmom_standardized(
        universe["tradelab_spot_1d"],
        initial_capital=initial_capital,
        cost_profile=cp_s,
        start_utc="2022-01-01T00:00:00Z",
        end_utc=eval_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    eq_tl = tl_res["equity_df"].copy()
    tl_trades = tl_res.get("trades", [])
    tl_fees = float(sum(float(t.get("fees_usdt", 0.0)) for t in tl_trades))
    tl_notional = (
        tl_fees / max(float(cp_s.spot_taker_fee), 1e-12)
        if tl_fees > 0.0
        else float(tl_res.get("cumulative_rebalance_turnover", 0.0)) * float(eq_tl["equity"].mean())
    )
    non_cost_stress = bool(
        int(stress.delay_bars) > 0
        or float(stress.missing_data_prob) > 0.0
        or float(stress.adverse_stop_gap_bps) > 0.0
    )
    out["P12_UNCOND_TRADELAB_TSMOM_1X"] = {
        "strategy_id": "P12_UNCOND_TRADELAB_TSMOM_1X",
        "available": True,
        "stress_not_applicable": non_cost_stress,
        "equity_df": eq_tl,
        "exposure_series": pd.Series(
            (eq_tl["equity"].pct_change().abs() > 1e-8).astype(float).to_numpy(),
            index=pd.DatetimeIndex(pd.to_datetime(eq_tl["timestamp"], utc=True).dt.normalize()),
        ),
        "trades": tl_trades,
        "traded_notional_usdt": round(tl_notional, 2),
        "total_fees_usdt": round(tl_fees, 4),
        "total_slippage_usdt": round(float(sum(float(t.get("spread_slippage_usdt", 0.0)) for t in tl_trades)), 4),
        "total_funding_pnl_usdt": 0.0,
        "total_borrow_cost_usdt": 0.0,
        "liquidations": 0,
    }

    # 2. Bull Quattro Multi 1x (Phase 13A low-DD bull baseline, 3 equal sleeves)
    qb_sleeves = {}
    qb_trades: list[dict[str, Any]] = []
    qb_fees = qb_slip = qb_fund = qb_not = 0.0
    for sym in ("BTC", "ETH", "SOL"):
        r_s = run_regime_gated_quattro_4h(
            universe["okx_swap_4h"][sym],
            universe["okx_swap_1d"][sym],
            universe["funding_8h"][sym],
            det_reg,
            allowed_regimes={"BULL_TREND"},
            symbol=sym,
            initial_capital=initial_capital / 3.0,
            cost_profile=cp_s,
            eval_end=eval_end,
        )
        eq_s = r_s["equity_df"].copy()
        eq_s["timestamp"] = pd.to_datetime(eq_s["timestamp"], utc=True).dt.normalize()
        qb_sleeves[sym] = eq_s.drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float)
        st_tr = r_s.get("trades", [])
        qb_trades.extend(st_tr)
        qb_fees += sum(float(t.get("fees_usdt", 0.0)) for t in st_tr)
        qb_slip += sum(float(t.get("spread_slippage_usdt", 0.0)) for t in st_tr)
        qb_fund += sum(float(t.get("funding_pnl_usdt", 0.0)) for t in st_tr)
        qb_not += float(r_s.get("traded_notional", r_s.get("traded_notional_usdt", 0.0)))
    qb_idx = pd.DatetimeIndex(sorted(set().union(*[s.index for s in qb_sleeves.values()])))
    qb_idx = qb_idx[(qb_idx >= EVAL_START_2022) & ((qb_idx + pd.Timedelta(days=1)) <= eval_end)]
    qb_tot = sum(s.reindex(qb_idx).ffill().fillna(initial_capital / 3.0) for s in qb_sleeves.values())
    eq_qb = pd.DataFrame({"timestamp": qb_idx, "equity": qb_tot.to_numpy(dtype=np.float64)})
    out["P12_REGIME_BULL_QUATTRO_MULTI_1X"] = {
        "strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "available": True,
        "stress_not_applicable": non_cost_stress,
        "equity_df": eq_qb,
        "exposure_series": pd.Series((eq_qb["equity"].pct_change().abs() > 1e-8).astype(float).to_numpy(), index=qb_idx),
        "trades": qb_trades,
        "traded_notional_usdt": round(qb_not, 2),
        "total_fees_usdt": round(qb_fees, 4),
        "total_slippage_usdt": round(qb_slip, 4),
        "total_funding_pnl_usdt": round(qb_fund, 4),
        "total_borrow_cost_usdt": 0.0,
        "liquidations": 0,
    }

    # 3. BTC Buy-and-Hold 1x benchmark (spot)
    btc_1d = universe["tradelab_spot_1d"]["BTC"].copy()
    btc_1d["timestamp"] = pd.to_datetime(btc_1d["timestamp"], utc=True).dt.normalize()
    btc_1d = btc_1d[(btc_1d["timestamp"] >= EVAL_START_2022) & ((btc_1d["timestamp"] + pd.Timedelta(days=1)) <= eval_end)].sort_values("timestamp").reset_index(drop=True)
    one_side_sp = _round_trip_one_side_rate(cp, is_spot=True) * stress.cost_mult
    init_after_in = float(initial_capital) * (1.0 - one_side_sp)
    btc_eq = init_after_in * (btc_1d["close"].astype(float) / float(btc_1d["close"].iloc[0]))
    out["P13B_BENCH_BTC_BUY_HOLD_1X"] = {
        "strategy_id": "P13B_BENCH_BTC_BUY_HOLD_1X",
        "available": True,
        "equity_df": pd.DataFrame({"timestamp": btc_1d["timestamp"], "equity": btc_eq.to_numpy(dtype=np.float64)}),
        "exposure_series": pd.Series(1.0, index=pd.DatetimeIndex(btc_1d["timestamp"])),
        "trades": [
            {
                "strategy_id": "P13B_BENCH_BTC_BUY_HOLD_1X",
                "entry_utc": str(btc_1d["timestamp"].iloc[0]),
                "exit_utc": str(btc_1d["timestamp"].iloc[-1]),
                "gross_pnl_usdt": round(float(initial_capital * (btc_1d["close"].iloc[-1] / btc_1d["close"].iloc[0] - 1.0)), 4),
                "fees_usdt": round(float(initial_capital * cp.spot_taker_fee * stress.cost_mult), 4),
                "spread_slippage_usdt": round(float(initial_capital * (cp.spot_half_spread + cp.base_slippage) * stress.cost_mult), 4),
                "funding_pnl_usdt": 0.0,
                "borrow_cost_usdt": 0.0,
                "net_pnl_usdt": round(float(btc_eq.iloc[-1] - initial_capital), 4),
                "exit_reason": "buy_and_hold_mtm",
            }
        ],
        "traded_notional_usdt": float(initial_capital),
        "total_fees_usdt": round(float(initial_capital * cp.spot_taker_fee * stress.cost_mult), 4),
        "total_slippage_usdt": round(float(initial_capital * (cp.spot_half_spread + cp.base_slippage) * stress.cost_mult), 4),
        "total_funding_pnl_usdt": 0.0,
        "total_borrow_cost_usdt": 0.0,
        "liquidations": 0,
    }

    # 4. Cash / No-Trade benchmark
    out["P13B_BENCH_CASH_ZERO"] = {
        "strategy_id": "P13B_BENCH_CASH_ZERO",
        "available": True,
        "equity_df": pd.DataFrame({"timestamp": btc_1d["timestamp"], "equity": np.full(len(btc_1d), float(initial_capital))}),
        "exposure_series": pd.Series(0.0, index=pd.DatetimeIndex(btc_1d["timestamp"])),
        "trades": [],
        "traded_notional_usdt": 0.0,
        "total_fees_usdt": 0.0,
        "total_slippage_usdt": 0.0,
        "total_funding_pnl_usdt": 0.0,
        "total_borrow_cost_usdt": 0.0,
        "liquidations": 0,
    }
    return out


def _daily_returns_from_sim(sim: dict[str, Any], index: pd.DatetimeIndex) -> pd.Series:
    eq_df = sim.get("equity_df")
    if eq_df is None or eq_df.empty:
        return pd.Series(0.0, index=index)
    s = eq_df.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True).dt.normalize()
    s = s.drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float).sort_index()
    s = s.reindex(index).ffill()
    s = s.bfill()
    rets = s.pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return rets


def _simulate_sleeve_allocator(
    *,
    portfolio_id: str,
    sleeve_rets_df: pd.DataFrame,
    sleeve_exp_df: pd.DataFrame,
    target_weights: pd.DataFrame,
    cp: ExecutionCostProfile,
    stress: StressConfig,
    initial_capital: float = 10_000.0,
    dd_throttle: bool = False,
) -> dict[str, Any]:
    """Combine already-net-of-cost sleeve daily return streams with explicit sleeve-rebalance friction & <= 1.0x gross cap."""
    idx = sleeve_rets_df.index
    w_raw = target_weights.reindex(index=idx, columns=sleeve_rets_df.columns).fillna(0.0).copy()
    # Strict causality: allocation decided at close of day t applies to day t+1 (plus optional delay stress!)
    shift_n = 1 + max(0, int(stress.delay_bars))
    w_held = w_raw.shift(shift_n).fillna(0.0)
    if float(stress.missing_data_prob) > 0.0 and len(w_held) > 1:
        rng = np.random.default_rng(int(stress.seed) + 701)
        miss = rng.random(len(w_held)) < float(stress.missing_data_prob)
        w_held = w_held.copy()
        w_held.loc[miss, :] = np.nan
        w_held = w_held.ffill().fillna(0.0)

    # Hard cap total sleeve weight <= 1.0x gross (each sleeve itself is <= 1.0x gross!)
    w_sum = w_held.abs().sum(axis=1)
    scale = np.where(w_sum > 1.0, 1.0 / np.maximum(w_sum, 1e-12), 1.0)
    w_held = w_held.mul(scale, axis=0)

    rebal_one_side = _round_trip_one_side_rate(cp, is_spot=False) * float(stress.cost_mult)
    fee_share = cp.perp_taker_fee / max(_round_trip_one_side_rate(cp, is_spot=False), 1e-12)

    eq = float(initial_capital)
    peak = eq
    prev_w = np.zeros(len(sleeve_rets_df.columns), dtype=np.float64)
    eq_rows: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    tot_rebal_fees = tot_rebal_slip = tot_notional = 0.0

    # Track monthly episodes for portfolio-level trade expectancy / win rate
    cur_m = None
    m_start_eq = eq
    m_start_ts = idx[0]
    m_fees = m_slip = 0.0

    for i, ts in enumerate(idx):
        cw = w_held.iloc[i].to_numpy(dtype=np.float64)
        if dd_throttle:
            dd = (peak - eq) / max(peak, 1e-9)
            if dd >= 0.14:
                cw = cw * 0.25
            elif dd >= 0.08:
                cw = cw * 0.50

        rv = sleeve_rets_df.iloc[i].to_numpy(dtype=np.float64)
        ev = sleeve_exp_df.iloc[i].to_numpy(dtype=np.float64)

        # Weight each sleeve's weight change by THAT specific sleeve's active exposure (exact per-sleeve turnover)
        eff_turnover = float(np.dot(np.abs(cw - prev_w), np.maximum(ev, 0.25)))
        notional = eff_turnover * eq
        tx = notional * rebal_one_side
        fc = tx * fee_share
        sc = tx - fc
        tot_rebal_fees += fc
        tot_rebal_slip += sc
        tot_notional += notional
        m_fees += fc
        m_slip += sc

        port_ret = float(np.dot(cw, rv))
        eq_next = max(0.0, eq * (1.0 + port_ret) - tx)
        peak = max(peak, eq_next)
        eff_gross = float(np.dot(np.abs(cw), ev))
        eq_rows.append({"timestamp": ts, "equity": eq_next, "gross_exposure": min(1.0, eff_gross)})

        ym = (ts.year, ts.month)
        if cur_m is not None and ym != cur_m:
            pnl_m = eq_next - m_start_eq
            trades.append(
                {
                    "strategy_id": portfolio_id,
                    "entry_utc": str(m_start_ts),
                    "exit_utc": str(ts),
                    "gross_pnl_usdt": round(pnl_m + m_fees + m_slip, 4),
                    "fees_usdt": round(m_fees, 4),
                    "spread_slippage_usdt": round(m_slip, 4),
                    "funding_pnl_usdt": 0.0,
                    "borrow_cost_usdt": 0.0,
                    "net_pnl_usdt": round(pnl_m, 4),
                    "exit_reason": "monthly_portfolio_period",
                }
            )
            m_start_eq = eq_next
            m_start_ts = ts
            m_fees = m_slip = 0.0
        cur_m = ym
        eq = eq_next
        prev_w = cw

    if len(idx) > 0:
        pnl_m = eq - m_start_eq
        trades.append(
            {
                "strategy_id": portfolio_id,
                "entry_utc": str(m_start_ts),
                "exit_utc": str(idx[-1]),
                "gross_pnl_usdt": round(pnl_m + m_fees + m_slip, 4),
                "fees_usdt": round(m_fees, 4),
                "spread_slippage_usdt": round(m_slip, 4),
                "funding_pnl_usdt": 0.0,
                "borrow_cost_usdt": 0.0,
                "net_pnl_usdt": round(pnl_m, 4),
                "exit_reason": "end_of_window_mtm",
            }
        )

    eq_df = pd.DataFrame(eq_rows)
    exp_s = pd.Series([r["gross_exposure"] for r in eq_rows], index=pd.DatetimeIndex([r["timestamp"] for r in eq_rows]))
    return {
        "strategy_id": portfolio_id,
        "available": True,
        "equity_df": eq_df,
        "exposure_series": exp_s,
        "trades": trades,
        "traded_notional_usdt": round(tot_notional, 2),
        "total_fees_usdt": round(tot_rebal_fees, 4),
        "total_slippage_usdt": round(tot_rebal_slip, 4),
        "total_funding_pnl_usdt": 0.0,
        "total_borrow_cost_usdt": 0.0,
        "liquidations": 0,
    }


def run_adaptive_portfolios_and_nested_wf(
    all_sleeves: dict[str, dict[str, Any]],
    universe: dict[str, Any],
    *,
    cp: ExecutionCostProfile,
    stress: StressConfig = StressConfig(),
    initial_capital: float = 10_000.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build ALL 7 independently preregistered adaptive long-short portfolios (Section 6)."""
    assert_safety_contract()
    sleeve_ids = [
        "P12_UNCOND_TRADELAB_TSMOM_1X",
        "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "P13B_A_BEAR_DONCHIAN_SHORT_4H",
        "P13B_C_XSEC_WEAKNESS_SHORT_1D",
        "P13B_G_BTC_VS_ALT_RELSTR_1D",
        "P13B_J_MARKET_NEUTRAL_RV_1D",
        "P13B_H_VOL_BREAKOUT_BOTH_4H",
    ]
    base_idx = pd.DatetimeIndex(
        pd.to_datetime(all_sleeves["P13B_BENCH_CASH_ZERO"]["equity_df"]["timestamp"], utc=True).dt.normalize()
    ).sort_values()
    base_idx = base_idx[(base_idx >= EVAL_START_2022) & (base_idx <= EVAL_END_2026)]

    ret_df = pd.DataFrame({sid: _daily_returns_from_sim(all_sleeves[sid], base_idx) for sid in sleeve_ids}, index=base_idx)
    exp_df = pd.DataFrame(
        {
            sid: (
                all_sleeves[sid]["exposure_series"].reindex(base_idx).fillna(0.0).clip(0.0, 1.0)
                if all_sleeves[sid].get("exposure_series") is not None
                else pd.Series(0.5, index=base_idx)
            )
            for sid in sleeve_ids
        },
        index=base_idx,
    )
    det_reg = _perturb_regime_series(universe["det_regime"], stress.regime_flip_prob, stress.seed + 11).reindex(base_idx).ffill().fillna("UNKNOWN")

    portfolios: dict[str, dict[str, Any]] = {}

    # 1. Equal-Weight Allocation (1/7 each, <= 1.0x gross)
    w_eq = pd.DataFrame(1.0 / len(sleeve_ids), index=base_idx, columns=sleeve_ids)
    portfolios["P13B_PORT_EQUAL_WEIGHT_1X"] = _simulate_sleeve_allocator(
        portfolio_id="P13B_PORT_EQUAL_WEIGHT_1X",
        sleeve_rets_df=ret_df,
        sleeve_exp_df=exp_df,
        target_weights=w_eq,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
    )

    # 2. Volatility Targeting (12% annualized target vol on equal-weight base, capped <= 1.0x gross)
    ew_ret = ret_df.mean(axis=1)
    ew_vol60 = ew_ret.rolling(60, min_periods=20).std() * np.sqrt(365.0)
    vt_scale = (0.12 / ew_vol60.clip(lower=0.06)).clip(lower=0.20, upper=1.0).fillna(0.50)
    w_vt = w_eq.mul(vt_scale, axis=0)
    portfolios["P13B_PORT_VOL_TARGET_1X"] = _simulate_sleeve_allocator(
        portfolio_id="P13B_PORT_VOL_TARGET_1X",
        sleeve_rets_df=ret_df,
        sleeve_exp_df=exp_df,
        target_weights=w_vt,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
    )

    # 3. Risk Parity (causal 60-day inverse-vol across the 7 sleeves, weekly rebalanced)
    vol60 = (ret_df.rolling(60, min_periods=20).std() * np.sqrt(365.0)).clip(lower=0.05)
    inv_v = 1.0 / vol60
    rp_daily = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(1.0 / len(sleeve_ids))
    w_rp = pd.DataFrame(0.0, index=base_idx, columns=sleeve_ids)
    cur_rp = rp_daily.iloc[0]
    for dt in base_idx:
        if dt.weekday() == 0:
            cur_rp = rp_daily.loc[dt]
        w_rp.loc[dt] = cur_rp
    portfolios["P13B_PORT_RISK_PARITY_1X"] = _simulate_sleeve_allocator(
        portfolio_id="P13B_PORT_RISK_PARITY_1X",
        sleeve_rets_df=ret_df,
        sleeve_exp_df=exp_df,
        target_weights=w_rp,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
    )

    # 4. Regime-Dependent Allocation (causal REGIME_DET_V1 long-short mapping, <= 1.0x gross)
    regime_map: dict[str, dict[str, float]] = {
        "BULL_TREND": {
            "P12_UNCOND_TRADELAB_TSMOM_1X": 0.45,
            "P12_REGIME_BULL_QUATTRO_MULTI_1X": 0.25,
            "P13B_H_VOL_BREAKOUT_BOTH_4H": 0.15,
            "P13B_J_MARKET_NEUTRAL_RV_1D": 0.15,
        },
        "BEAR_TREND": {
            "P13B_C_XSEC_WEAKNESS_SHORT_1D": 0.35,
            "P13B_G_BTC_VS_ALT_RELSTR_1D": 0.30,
            "P13B_A_BEAR_DONCHIAN_SHORT_4H": 0.20,
            "P13B_J_MARKET_NEUTRAL_RV_1D": 0.15,
        },
        "SIDEWAYS": {
            "P13B_J_MARKET_NEUTRAL_RV_1D": 0.40,
            "P13B_G_BTC_VS_ALT_RELSTR_1D": 0.30,
            "P13B_H_VOL_BREAKOUT_BOTH_4H": 0.15,
        },
        "HIGH_VOLATILITY": {
            "P13B_G_BTC_VS_ALT_RELSTR_1D": 0.35,
            "P12_UNCOND_TRADELAB_TSMOM_1X": 0.25,
            "P13B_C_XSEC_WEAKNESS_SHORT_1D": 0.20,
        },
        "UNKNOWN": {},
    }
    w_reg = pd.DataFrame(0.0, index=base_idx, columns=sleeve_ids)
    for dt in base_idx:
        r_lbl = str(det_reg.loc[dt])
        alloc = regime_map.get(r_lbl, {})
        for sid, wt in alloc.items():
            w_reg.loc[dt, sid] = float(wt)
    portfolios["P13B_PORT_REGIME_DEPENDENT_1X"] = _simulate_sleeve_allocator(
        portfolio_id="P13B_PORT_REGIME_DEPENDENT_1X",
        sleeve_rets_df=ret_df,
        sleeve_exp_df=exp_df,
        target_weights=w_reg,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
    )

    # 5. Drawdown-Controlled Allocation (Regime-Dependent + Causal Trailing DD Risk Throttle <= 20% MDD)
    portfolios["P13B_PORT_DRAWDOWN_CONTROLLED_1X"] = _simulate_sleeve_allocator(
        portfolio_id="P13B_PORT_DRAWDOWN_CONTROLLED_1X",
        sleeve_rets_df=ret_df,
        sleeve_exp_df=exp_df,
        target_weights=w_reg,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
        dd_throttle=True,
    )

    # 6. Conservative Nested Purged Walk-Forward Ensemble (Outer OOS: 2023-2026, 7-day embargo!)
    embargo = pd.Timedelta(days=7)
    wf_idx = base_idx[base_idx >= pd.Timestamp("2023-01-01T00:00:00Z")]
    w_wf = pd.DataFrame(0.0, index=wf_idx, columns=sleeve_ids)
    wf_audit_folds: list[dict[str, Any]] = []
    # STRICT CAUSALITY: pair regime known at close of day D-1 with return realized on day D!
    det_reg_causal = det_reg.shift(1).fillna("UNKNOWN")

    for yr in (2023, 2024, 2025, 2026):
        yr_start = pd.Timestamp(f"{yr}-01-01T00:00:00Z")
        yr_end = pd.Timestamp(f"{yr + 1}-01-01T00:00:00Z")
        train_cutoff = yr_start - embargo
        tr_idx = base_idx[base_idx < train_cutoff]
        te_idx = wf_idx[(wf_idx >= yr_start) & (wf_idx < yr_end)]
        if len(tr_idx) < 180 or len(te_idx) == 0:
            continue

        fold_reg_weights: dict[str, dict[str, float]] = {}
        for reg_state in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY"):
            tr_reg_idx = tr_idx[det_reg_causal.reindex(tr_idx) == reg_state]
            scored: list[tuple[str, float, float]] = []
            for sid in sleeve_ids:
                sr = ret_df.loc[tr_reg_idx, sid] if len(tr_reg_idx) >= 20 else ret_df.loc[tr_idx, sid]
                sd = float(sr.std())
                sh = float((sr.mean() / sd) * np.sqrt(365.0)) if sd > 1e-9 else 0.0
                ann_vol = max(sd * np.sqrt(365.0), 0.06)
                # Conservative filter: require positive in-sample Sharpe > 0.25 within training fold!
                if sh > 0.25:
                    scored.append((sid, sh, ann_vol))
            if not scored:
                fold_reg_weights[reg_state] = {}
            else:
                scored.sort(key=lambda x: x[1], reverse=True)
                chosen = scored[:3]
                inv_vs = np.array([1.0 / c[2] for c in chosen], dtype=np.float64)
                # Cap total regime allocation at 0.85x in HV/SIDEWAYS, 1.0x in BULL/BEAR
                cap_r = 0.85 if reg_state in ("HIGH_VOLATILITY", "SIDEWAYS") else 1.0
                wts = (inv_vs / np.sum(inv_vs)) * cap_r
                fold_reg_weights[reg_state] = {c[0]: round(float(wt), 4) for c, wt in zip(chosen, wts)}

        for dt in te_idx:
            r_lbl = str(det_reg.loc[dt])
            for sid, wt in fold_reg_weights.get(r_lbl, {}).items():
                w_wf.loc[dt, sid] = wt

        wf_audit_folds.append(
            {
                "outer_oos_year": yr,
                "train_window_utc": f"{str(tr_idx[0])[:10]}..{str(tr_idx[-1])[:10]}",
                "embargo_days": 7,
                "selected_regime_weights": fold_reg_weights,
            }
        )

    portfolios["P13B_PORT_CONSERVATIVE_ENSEMBLE_1X"] = _simulate_sleeve_allocator(
        portfolio_id="P13B_PORT_CONSERVATIVE_ENSEMBLE_1X",
        sleeve_rets_df=ret_df.reindex(wf_idx),
        sleeve_exp_df=exp_df.reindex(wf_idx),
        target_weights=w_wf,
        cp=cp,
        stress=stress,
        initial_capital=initial_capital,
        dd_throttle=True,
    )
    portfolios["P13B_PORT_CONSERVATIVE_ENSEMBLE_1X"]["eval_window_override"] = f"{str(wf_idx[0])[:10]}..{str(wf_idx[-1])[:10]} (Nested Purged WF OOS)"

    return portfolios, {"folds": wf_audit_folds, "sleeve_pool": sleeve_ids}


def compute_comprehensive_strategy_report(
    sim: dict[str, Any],
    det_regime: pd.Series,
    *,
    initial_capital: float = 10_000.0,
    n_trials_family: int = 24,
    bootstrap_iters: int = 500,
) -> dict[str, Any]:
    """Compute full Section 5 metrics, recent windows (7/30/90/180/365d), calendar years, & regime attribution."""
    if not sim.get("available") or sim.get("equity_df") is None or sim["equity_df"].empty:
        return {"available": False, "strategy_id": sim.get("strategy_id")}

    eq_df = sim["equity_df"].copy()
    eq_df["timestamp"] = pd.to_datetime(eq_df["timestamp"], utc=True).dt.normalize()
    eq_df = eq_df.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    trades = list(sim.get("trades") or [])

    ext = compute_phase12_extended_metrics(
        eq_df,
        trades=trades,
        exposure_series=sim.get("exposure_series"),
        traded_notional_usdt=float(sim.get("traded_notional_usdt", 0.0)),
        initial_capital=initial_capital,
        anchor_initial_capital=True,
        n_trials_dsr=n_trials_family,
        bootstrap_iters=bootstrap_iters,
    )

    # Trade-level win/loss/expectancy metrics
    closed_trades = [t for t in trades if t.get("exit_reason") != "end_of_window_mtm"]
    open_mtm_trades = [t for t in trades if t.get("exit_reason") == "end_of_window_mtm"]
    realized_pnl = float(sum(float(t.get("net_pnl_usdt", 0.0)) for t in closed_trades))
    total_mtm_pnl = float(eq_df["equity"].iloc[-1] - initial_capital)
    unrealized_pnl = round(total_mtm_pnl - realized_pnl, 4) if closed_trades else (round(total_mtm_pnl, 4) if open_mtm_trades else 0.0)

    pnls = [float(t.get("net_pnl_usdt", 0.0)) for t in trades]
    wins = [p for p in pnls if p > 0.0]
    losses = [p for p in pnls if p <= 0.0]
    avg_win = round(float(np.mean(wins)), 4) if wins else 0.0
    avg_loss = round(float(np.mean(losses)), 4) if losses else 0.0
    exp_per_trade = round(float(np.mean(pnls)), 4) if pnls else 0.0
    calc_win_rate = round(100.0 * float(len(wins)) / float(len(pnls)), 2) if pnls else None
    sum_wins = float(sum(wins))
    sum_losses_abs = float(abs(sum(losses)))
    calc_pf = round(sum_wins / sum_losses_abs, 3) if (pnls and sum_losses_abs > 1e-9) else None

    # Daily return series for regime, calendar year, and recent-window decomposition
    eq_vals = eq_df["equity"].to_numpy(dtype=np.float64)
    eq_anc = np.concatenate([[float(initial_capital)], eq_vals])
    prev = eq_anc[:-1]
    daily_rets = pd.Series(
        np.where(prev > 1e-9, np.diff(eq_anc) / prev, 0.0),
        index=pd.DatetimeIndex(eq_df["timestamp"]),
    )
    # Strictly causal regime attribution: pair regime known at close of day D-1 with return realized on day D
    reg_al = det_regime.shift(1).reindex(daily_rets.index).ffill().fillna("UNKNOWN")

    regime_perf: dict[str, dict[str, Any]] = {}
    for rk in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN"):
        sub = daily_rets[reg_al == rk]
        if len(sub) == 0:
            regime_perf[rk] = {"days": 0, "compound_return_pct": 0.0, "annualized_sharpe": 0.0, "net_pnl_10k_equiv_usdt": 0.0}
            continue
        comp = float(np.prod(1.0 + sub.to_numpy()) - 1.0)
        sd = float(sub.std())
        sh = float((sub.mean() / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0
        regime_perf[rk] = {
            "days": int(len(sub)),
            "compound_return_pct": round(comp * 100.0, 2),
            "annualized_sharpe": round(sh, 3),
            "net_pnl_10k_equiv_usdt": round(comp * 10_000.0, 2),
        }

    # Calendar years
    calendar_years: dict[str, dict[str, Any]] = {}
    for yr in (2022, 2023, 2024, 2025, 2026):
        sub = daily_rets[daily_rets.index.year == yr]
        if len(sub) == 0:
            calendar_years[str(yr)] = {"available": False, "days": 0, "return_pct": None, "trades": 0}
            continue
        comp = float(np.prod(1.0 + sub.to_numpy()) - 1.0)
        yr_eq = (1.0 + sub).cumprod()
        yr_dd = float(((yr_eq.cummax() - yr_eq) / yr_eq.cummax().replace(0.0, np.nan)).max() * 100.0)
        yr_trades = sum(1 for t in trades if str(t.get("exit_utc") or t.get("exit_time") or "").startswith(str(yr)))
        calendar_years[str(yr)] = {
            "available": True,
            "days": int(len(sub)),
            "return_pct": round(comp * 100.0, 2),
            "max_drawdown_pct": round(yr_dd, 2),
            "trades": int(yr_trades),
        }

    # Recent trailing windows (7, 30, 90, 180, 365 days) — report zero-trade windows honestly!
    last_day = daily_rets.index[-1]
    recent_windows: dict[str, dict[str, Any]] = {}
    for win_d in (7, 30, 90, 180, 365):
        cutoff = last_day - pd.Timedelta(days=win_d - 1)
        sub = daily_rets[daily_rets.index >= cutoff]
        comp = float(np.prod(1.0 + sub.to_numpy()) - 1.0) if len(sub) else 0.0
        w_trades = 0
        for t in trades:
            ex_raw = t.get("exit_utc") or t.get("exit_time")
            if ex_raw and pd.to_datetime(ex_raw, utc=True).normalize() >= cutoff:
                w_trades += 1
        recent_windows[f"last_{win_d}d"] = {
            "days": int(len(sub)),
            "return_pct": round(comp * 100.0, 2),
            "net_pnl_10k_usdt": round(comp * 10_000.0, 2),
            "net_pnl_30k_usdt": round(comp * 30_000.0, 2),
            "trades": int(w_trades),
            "zero_trade_window": bool(w_trades == 0),
        }

    return {
        "strategy_id": sim["strategy_id"],
        "available": True,
        "retrospective_disclosure": RETROSPECTIVE_LABEL,
        "eval_window": sim.get("eval_window_override", f"{str(eq_df['timestamp'].iloc[0])[:10]}..{str(eq_df['timestamp'].iloc[-1])[:10]}"),
        "days": int(len(eq_df)),
        "initial_capital_usdt": float(initial_capital),
        "final_equity_usdt": round(float(eq_df["equity"].iloc[-1]), 2),
        "realized_net_pnl_usdt": round(realized_pnl, 2),
        "unrealized_mtm_pnl_usdt": round(unrealized_pnl, 2),
        "total_net_pnl_usdt": round(total_mtm_pnl, 2),
        "total_net_return_pct": round(float(ext.get("total_return_pct") or 0.0), 2),
        "cagr_pct": round(float(ext.get("cagr_pct") or 0.0), 2),
        "max_drawdown_pct": round(float(ext.get("max_drawdown_pct") or 0.0), 2),
        "sharpe_ratio": round(float(ext.get("annualized_sharpe") or 0.0), 3),
        "sortino_ratio": round(float(ext.get("annualized_sortino") or 0.0), 3),
        "calmar_ratio": round(float(ext.get("calmar") or 0.0), 3),
        "profit_factor": calc_pf,
        "win_rate_pct": calc_win_rate,
        "avg_win_usdt": avg_win,
        "avg_loss_usdt": avg_loss,
        "expected_net_return_per_trade_usdt": exp_per_trade,
        "trade_count": int(len(trades)),
        "effective_sample_size": float(ext.get("effective_sample_size_daily") or compute_effective_sample_size_daily(daily_rets.to_numpy())),
        "bootstrap_ci95_return_pct": ext.get("bootstrap_return_ci95_pct"),
        "bootstrap_p_value": round(float(ext.get("bootstrap_p_value") if ext.get("bootstrap_p_value") is not None else 1.0), 4),
        "dsr_conservative_pooled": round(float(ext.get("dsr_conservative_pooled") or 0.0), 4),
        "liquidations": int(sim.get("liquidations", 0)),
        "turnover_x_annual": round(float(ext.get("annualized_turnover_x") or 0.0), 3),
        "capital_utilization_pct": round(float(ext.get("capital_utilization_pct") or 0.0), 2),
        "costs_breakdown": {
            "total_fees_usdt": round(float(sim.get("total_fees_usdt", 0.0)), 2),
            "total_slippage_usdt": round(float(sim.get("total_slippage_usdt", 0.0)), 2),
            "total_funding_pnl_usdt": round(float(sim.get("total_funding_pnl_usdt", 0.0)), 2),
            "total_borrow_cost_usdt": round(float(sim.get("total_borrow_cost_usdt", 0.0)), 2),
        },
        "regime_performance": regime_perf,
        "calendar_years": calendar_years,
        "recent_windows": recent_windows,
    }


def apply_multiple_testing_and_classify(
    reports_10k: dict[str, dict[str, Any]],
    cost_stress_map: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    """Apply Benjamini-Hochberg FDR across the ENTIRE experiment family & assign honest verdicts."""
    sids = [k for k, v in reports_10k.items() if v.get("available") and not k.startswith("P13B_BENCH_")]
    pvals = [float(reports_10k[s].get("bootstrap_p_value", 1.0)) for s in sids]
    qvals = benjamini_hochberg_qvalues(pvals) if pvals else []
    qmap = {s: round(float(q), 5) for s, q in zip(sids, qvals)}

    for sid, rep in reports_10k.items():
        if not rep.get("available"):
            continue
        rep["bh_fdr_q_value"] = qmap.get(sid)
        cs = cost_stress_map.get(sid) or {}
        pnl_2x = float(cs.get("2.0x_net_pnl_10k_usdt", 0.0))
        rep["cost_2x_net_pnl_10k_usdt"] = round(pnl_2x, 2)

        rp = rep.get("regime_performance") or {}
        pos_regimes = [rk for rk in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY") if float((rp.get(rk) or {}).get("compound_return_pct", 0.0)) > 0.0]
        rep["positive_regimes"] = pos_regimes
        rep["targets_met"] = {
            "cagr_ge_20pct": bool(float(rep.get("cagr_pct", 0.0)) >= PORTFOLIO_TARGETS["net_cagr_pct_min"]),
            "mdd_le_20pct": bool(float(rep.get("max_drawdown_pct", 100.0)) <= PORTFOLIO_TARGETS["max_drawdown_pct_max"]),
            "sharpe_ge_1_0": bool(float(rep.get("sharpe_ratio", 0.0)) >= PORTFOLIO_TARGETS["sharpe_ratio_min"]),
            "positive_under_2x_costs": bool(pnl_2x > 0.0),
            "multi_regime_positive_ge_3": bool(len(pos_regimes) >= 3),
        }

        if sid.startswith("P13B_BENCH_"):
            rep["research_verdict"] = "BENCHMARK"
        elif sid.startswith("P12_"):
            rep["research_verdict"] = "EXISTING_PHASE13A_BASELINE"
        elif (
            float(rep.get("total_net_pnl_usdt", 0.0)) > 0.0
            and pnl_2x > 0.0
            and float(rep.get("sharpe_ratio", 0.0)) >= 0.50
            and float(rep.get("max_drawdown_pct", 100.0)) <= 35.0
            and int(rep.get("trade_count", 0)) >= 12
        ):
            rep["research_verdict"] = "QUALIFYING_RETROSPECTIVE_CANDIDATE_PAPER_ONLY"
        elif float(rep.get("total_net_pnl_usdt", 0.0)) <= 0.0:
            rep["research_verdict"] = "REJECTED_NEGATIVE_NET_EXPECTANCY"
        elif pnl_2x <= 0.0:
            rep["research_verdict"] = "REJECTED_FAILED_2X_COST_STRESS"
        elif float(rep.get("max_drawdown_pct", 100.0)) > 35.0:
            rep["research_verdict"] = "RESEARCH_ONLY_EXCESSIVE_DRAWDOWN"
        else:
            rep["research_verdict"] = "RESEARCH_ONLY_INSUFFICIENT_EDGE"

    return reports_10k
