"""Phase 12 Sections 3, 4 & 5: Causal Regime-Filtered Strategies, True Disjoint-Gated Adaptive Portfolios,
Nested Chronological Walk-Forward Validation, Exact Transition-Friction Accounting & Error Stress Testing.

CRITICAL METHODOLOGICAL DISCLOSURE:
Because Phase 11 already inspected 2025-2026 historical performance, ALL 2022-2026 regime experiments
here are explicitly labeled `RETROSPECTIVE_RESEARCH_NESTED_WALK_FORWARD_NOT_FRESH_HOLDOUT` — NEVER as
an untouched fresh holdout. Genuine prospective confirmation requires unseen post-2026-12-14 paper execution.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.margin import compute_isolated_liquidation_price, load_okx_mmr_tiers, lookup_mmr
from crypto_assistant_v1.phase11.benchmark_engine import (
    CUTOFF_TS,
    INITIAL_CAPITAL_USDT,
    OKX_SPECS_PATH,
    ExecutionCostProfile,
    compute_equity_metrics,
)
from crypto_assistant_v1.safety import assert_safety_contract

RETROSPECTIVE_LABEL = "RETROSPECTIVE_RESEARCH_NESTED_WALK_FORWARD_NOT_FRESH_HOLDOUT"


def _load_mmr_tiers() -> Any:
    return load_okx_mmr_tiers(OKX_SPECS_PATH if OKX_SPECS_PATH.is_file() else None)


def _causal_intraday_regime(bar_index: pd.DatetimeIndex, daily_regime: pd.Series) -> pd.Series:
    """Shift daily UTC close regime by +1 day so intraday bars at day D see ONLY day D-1 closed regime."""
    avail = daily_regime.copy()
    avail.index = pd.to_datetime(avail.index, utc=True).normalize() + pd.Timedelta(days=1)
    avail = avail[~avail.index.duplicated(keep="last")].sort_index()
    return avail.reindex(bar_index, method="ffill").fillna("UNKNOWN")


def compute_effective_sample_size_daily(returns: np.ndarray, max_lag: int = 10) -> float:
    """Bartlett-weighted autocorrelation-adjusted effective sample size n_eff for daily return series."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 5:
        return float(n)
    r_c = r - np.mean(r)
    var = float(np.dot(r_c, r_c))
    if var <= 1e-18:
        return float(n)
    k_max = min(max_lag, n // 4)
    denom_add = 0.0
    for k in range(1, k_max + 1):
        rho_k = float(np.dot(r_c[:-k], r_c[k:]) / var)
        weight = 1.0 - float(k) / float(k_max + 1)
        denom_add += 2.0 * weight * rho_k
    n_eff = float(n) / max(1.0 + denom_add, 1.0)
    return round(float(np.clip(n_eff, 1.0, float(n))), 2)


def compute_phase12_extended_metrics(
    eq_df: pd.DataFrame,
    *,
    trades: list[dict[str, Any]],
    exposure_series: pd.Series | None = None,
    traded_notional_usdt: float = 0.0,
    extra_regime_derisk_friction_usdt: float = 0.0,
    extra_regime_derisk_count: int = 0,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    anchor_initial_capital: bool = True,
    n_trials_dsr: int = 19,
    bootstrap_iters: int = 800,
) -> dict[str, Any]:
    """Extend Phase 11 core equity metrics with ALL Phase 12 Section 5 risk/cost/transition metrics."""
    base = compute_equity_metrics(
        eq_df,
        trades=trades,
        initial_capital=initial_capital,
        anchor_initial_capital=anchor_initial_capital,
        n_trials_dsr=n_trials_dsr,
        bootstrap_iters=bootstrap_iters,
    )
    if not base.get("available"):
        return base

    df = eq_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.normalize()
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    eq = df["equity"].astype(float).to_numpy()
    eq_anc = np.concatenate([[float(initial_capital)], eq]) if anchor_initial_capital else eq
    prev_eq = eq_anc[:-1]
    rets = np.where(prev_eq > 1e-9, np.diff(eq_anc) / prev_eq, 0.0)
    rets = rets[np.isfinite(rets)]

    # Standard Sortino (downside semi-deviation below 0, annualized)
    neg = np.minimum(rets, 0.0)
    downside_dev = float(np.sqrt(np.mean(neg**2))) if len(neg) else 0.0
    ann_sortino = float((np.mean(rets) / downside_dev) * np.sqrt(365.0)) if downside_dev > 1e-12 else 0.0

    # Replace 99.0 PF sentinel with None when there are zero losing trades (honest N/A!)
    if trades:
        losing_count = sum(1 for t in trades if float(t.get("net_pnl_usdt", 0.0)) <= 0.0)
        if losing_count == 0:
            base["profit_factor"] = None

    # Exact gross vs net PnL & realized vs MTM ROI
    realized_net = float(sum(float(t.get("net_pnl_usdt", 0.0)) for t in trades))
    gross_pnl = float(sum(float(t.get("gross_pnl_usdt", 0.0)) for t in trades)) if trades else float(base["net_pnl_usdt"])
    tot_fees = float(base.get("total_fees_usdt", 0.0))
    tot_slip = float(base.get("total_slippage_usdt", 0.0))
    tot_fund = float(base.get("total_funding_pnl_usdt", 0.0))
    tot_tx_cost = tot_fees + tot_slip - tot_fund

    # Clearly separated Regime Forced-Exit Friction vs Lifecycle Realized PnL of Regime-Exited Trades
    trans_trades = [t for t in trades if "regime" in str(t.get("exit_reason", "")).lower()]
    trans_realized_pnl = float(sum(float(t.get("net_pnl_usdt", 0.0)) for t in trans_trades))
    trans_exit_friction = float(
        sum(
            float(
                t.get(
                    "exit_friction_usdt",
                    0.5 * (float(t.get("fees_usdt", 0.0)) + float(t.get("spread_slippage_usdt", 0.0))),
                )
            )
            for t in trans_trades
        )
    ) + float(extra_regime_derisk_friction_usdt)

    # Capital utilization & turnover
    years = max(float(base.get("days", 1.0)) / 365.25, 0.1)
    if exposure_series is not None and not exposure_series.empty:
        ex_n = exposure_series.copy()
        ex_n.index = pd.to_datetime(ex_n.index, utc=True).normalize()
        ex_n = ex_n[~ex_n.index.duplicated(keep="last")]
        exp_a = ex_n.reindex(df["timestamp"]).fillna(0.0).abs().to_numpy(dtype=np.float64)
        cap_util_pct = float(np.mean(exp_a) * 100.0)
        days_inv_pct = float(np.mean(exp_a > 1e-6) * 100.0)
    else:
        cap_util_pct = 0.0
        days_inv_pct = 0.0
    ann_turnover_x = float(traded_notional_usdt / max(initial_capital, 1.0) / years)

    n_eff_daily = compute_effective_sample_size_daily(rets)

    base.update(
        {
            "gross_pnl_usdt": round(gross_pnl, 2),
            "realized_net_pnl_usdt": round(realized_net, 2),
            "realized_roi_pct": round(100.0 * realized_net / initial_capital, 2),
            "mtm_roi_pct": base["total_return_pct"],
            "annualized_sortino": round(ann_sortino, 3),
            "n_eff_daily": n_eff_daily,
            "capital_utilization_pct": round(cap_util_pct, 2),
            "days_invested_pct": round(days_inv_pct, 2),
            "annualized_turnover_x": round(ann_turnover_x, 3),
            "total_transaction_costs_usdt": round(tot_tx_cost, 2),
            "regime_forced_exits_count": len(trans_trades) + int(extra_regime_derisk_count),
            "regime_forced_exit_friction_usdt": round(trans_exit_friction, 2),
            "regime_exit_trade_realized_pnl_usdt": round(trans_realized_pnl, 2),
        }
    )
    return base


# ---------------------------------------------------------------------------
# Strategy Simulators (Strictly Causal, Open-of-Bar Exits BEFORE Intrabar Stops)
# ---------------------------------------------------------------------------

def run_btc_buy_and_hold_benchmark(
    btc_1d: pd.DataFrame,
    *,
    start_utc: str = "2022-01-01T00:00:00Z",
    end_utc: str = "2026-12-14T00:00:00Z",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """1x Spot BTC Buy-and-Hold benchmark with realistic entry & EOD MTM exit friction."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    df = btc_1d.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.normalize()
    df = df[(df["timestamp"] >= pd.Timestamp(start_utc)) & ((df["timestamp"] + pd.Timedelta(days=1)) <= pd.Timestamp(end_utc))]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if df.empty:
        return {"equity_df": pd.DataFrame(columns=["timestamp", "equity"]), "trades": [], "exposure": pd.Series(dtype=float), "traded_notional": 0.0}

    entry_px = float(df["open"].iloc[0])
    fee_r = cp.spot_taker_fee
    slip_r = cp.spot_half_spread + cp.base_slippage
    entry_fee = initial_capital * fee_r
    entry_slip = initial_capital * slip_r
    qty = (initial_capital - entry_fee - entry_slip) / entry_px
    eq_vals = qty * df["close"].astype(float).to_numpy() * (1.0 - fee_r - slip_r)
    eq_df = pd.DataFrame({"timestamp": df["timestamp"], "equity": eq_vals})
    exit_px = float(df["close"].iloc[-1])
    exit_not = qty * exit_px
    exit_fee = exit_not * fee_r
    exit_slip = exit_not * slip_r
    net = float(eq_vals[-1] - initial_capital)
    trades = [
        {
            "symbol": "BTC",
            "side": "LONG",
            "entry_time": df["timestamp"].iloc[0].isoformat(),
            "exit_time": df["timestamp"].iloc[-1].isoformat(),
            "exit_reason": "end_of_window_mtm",
            "liquidated": False,
            "gross_pnl_usdt": round(float(qty * (exit_px - entry_px)), 4),
            "fees_usdt": round(float(entry_fee + exit_fee), 4),
            "spread_slippage_usdt": round(float(entry_slip + exit_slip), 4),
            "exit_friction_usdt": round(float(exit_fee + exit_slip), 4),
            "funding_pnl_usdt": 0.0,
            "net_pnl_usdt": round(net, 4),
        }
    ]
    exp = pd.Series(1.0, index=df["timestamp"])
    return {"equity_df": eq_df, "trades": trades, "exposure": exp, "traded_notional": float(initial_capital + exit_not)}


def run_cash_benchmark(
    dates: pd.DatetimeIndex,
    *,
    initial_capital: float = INITIAL_CAPITAL_USDT,
) -> dict[str, Any]:
    """Zero-risk cash/no-trade baseline (0% return, 0% drawdown, 0 costs)."""
    eq_df = pd.DataFrame({"timestamp": dates, "equity": np.full(len(dates), float(initial_capital))})
    exp = pd.Series(0.0, index=dates)
    return {"equity_df": eq_df, "trades": [], "exposure": exp, "traded_notional": 0.0}


def run_regime_gated_tradelab_tsmom(
    asset_1d_frames: dict[str, pd.DataFrame],
    daily_regime: pd.Series,
    *,
    regime_exposure_map: dict[str, float],
    initial_capital: float = INITIAL_CAPITAL_USDT,
    start_utc: str = "2022-01-01T00:00:00Z",
    end_utc: str = "2026-12-14T00:00:00Z",
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """Trade-Lab TSMOM(28,60)+SMA(200) with true daily weight drift, gated causally by `regime_exposure_map`.

    Strictly causal: bar `t`'s return uses `target_exposure[t-1] = raw_tsmom[t-1] * regime_exposure_map[regime[t-1]]`.
    Computes `idx_s.pct_change()` BEFORE slicing `eval_mask` so day-0 return is never dropped on later `start_utc`.
    """
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    fee_side = cp.spot_taker_fee
    slip_side = cp.spot_half_spread + cp.base_slippage
    one_way = fee_side + slip_side
    cutoff_end = pd.Timestamp(end_utc)

    close_cols = {}
    for sym, df in asset_1d_frames.items():
        if df.empty:
            continue
        t = df.copy()
        t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True).dt.normalize()
        t = t[(t["timestamp"] + pd.Timedelta(days=1)) <= cutoff_end]
        t = t.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
        if not t.empty:
            close_cols[sym] = t["close"].astype(float)
    prices = pd.DataFrame(close_cols).sort_index()
    dates = prices.index.to_list()
    syms = list(prices.columns)

    idx_vals = np.full(len(dates), np.nan, dtype=np.float64)
    val = 100.0
    weights: dict[str, float] = {}
    prev_active: set[str] = set()
    prev_ym: tuple[int, int] | None = None
    for i, dt in enumerate(dates):
        row = prices.iloc[i]
        active = {s for s in syms if np.isfinite(row[s]) and row[s] > 0}
        if i > 0 and weights:
            prev_row = prices.iloc[i - 1]
            grown: dict[str, float] = {}
            day_ret = 0.0
            for s, w in weights.items():
                p0, p1 = prev_row[s], row[s]
                if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0:
                    rs = (p1 / p0) - 1.0
                    day_ret += w * rs
                    grown[s] = max(0.0, w * (1.0 + rs))
            val *= max(0.01, 1.0 + day_ret)
            tg = sum(grown.values())
            if tg > 1e-12:
                weights = {s: v / tg for s, v in grown.items() if v > 0.0}
        cur_ym = (dt.year, dt.month)
        if active and ((not weights) or (cur_ym != prev_ym) or (active != prev_active)):
            target_w = {s: 1.0 / len(active) for s in active}
            if weights:
                all_s = set(weights.keys()) | active
                turn = 0.5 * sum(abs(target_w.get(s, 0.0) - weights.get(s, 0.0)) for s in all_s)
                val *= max(0.01, 1.0 - turn * one_way * 2.0)
            weights = target_w
            prev_active = active
            prev_ym = cur_ym
        idx_vals[i] = val

    idx_s = pd.Series(idx_vals, index=prices.index)
    full_ret_s = idx_s.pct_change(fill_method=None).fillna(0.0)
    sma = idx_s.rolling(200).mean()
    parts = [(idx_s.pct_change(L, fill_method=None) > 0).astype(float) for L in (28, 60)]
    raw_sig = (sum(parts) / 2.0).where(idx_s > sma, 0.0).fillna(0.0)

    reg_norm = daily_regime.copy()
    reg_norm.index = pd.to_datetime(reg_norm.index, utc=True).normalize()
    reg_norm = reg_norm[~reg_norm.index.duplicated(keep="last")]
    reg_aligned = reg_norm.reindex(idx_s.index).fillna("UNKNOWN")
    reg_mult = reg_aligned.map(lambda r: float(regime_exposure_map.get(str(r), 0.0))).astype(float)
    desired_pos = (raw_sig * reg_mult).clip(0.0, 1.0)
    pos = desired_pos.shift(1).fillna(0.0)
    prev_reg_s = reg_aligned.shift(1).fillna("UNKNOWN")
    prev_rmult_s = reg_mult.shift(1).fillna(0.0)
    raw_prev_s = raw_sig.shift(1).fillna(0.0)

    eval_mask = idx_s.index >= pd.Timestamp(start_utc)
    idx_eval = idx_s.loc[eval_mask]
    pos_eval = pos.loc[eval_mask]
    ret_eval = full_ret_s.loc[eval_mask]
    reg_eval = prev_reg_s.loc[eval_mask]
    rmult_eval = prev_rmult_s.loc[eval_mask]
    raw_eval = raw_prev_s.loc[eval_mask]

    eq = float(initial_capital)
    prev_p = 0.0
    prev_rmult = 0.0
    traded_not = 0.0
    partial_derisk_friction = 0.0
    partial_derisk_count = 0
    partial_derisk_events: list[tuple[pd.Timestamp, float]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    exp_rows: list[tuple[pd.Timestamp, float]] = []
    trades: list[dict[str, Any]] = []
    in_tr = False
    tr_t = None
    tr_eq = eq
    tr_fees = tr_slip = tr_not = 0.0

    for dt, p_cur, r_bar, r_lab, rm_cur, raw_p in zip(
        idx_eval.index,
        pos_eval.to_numpy(),
        ret_eval.to_numpy(),
        reg_eval.to_numpy(),
        rmult_eval.to_numpy(),
        raw_eval.to_numpy(),
    ):
        dp = abs(p_cur - prev_p)
        bar_not = eq * dp
        traded_not += bar_not
        bf = bar_not * fee_side
        bs = bar_not * slip_side
        # Track partial regime de-risking (e.g. 1.0x -> 0.5x on HIGH_VOLATILITY) explicitly with exact date!
        if in_tr and p_cur > 0.0 and p_cur < prev_p and rm_cur < prev_rmult:
            partial_derisk_friction += bf + bs
            partial_derisk_count += 1
            partial_derisk_events.append((dt, float(bf + bs)))
        eq_next = max(0.0, eq + eq * p_cur * r_bar - bf - bs)

        if prev_p == 0.0 and p_cur > 0.0:
            in_tr = True
            tr_t = dt
            tr_eq = eq
            tr_fees = bf
            tr_slip = bs
            tr_not = bar_not
        elif in_tr:
            tr_fees += bf
            tr_slip += bs
            tr_not += bar_not
            if p_cur == 0.0:
                net_t = eq_next - tr_eq
                exit_rsn = "regime_exit" if (raw_p > 0.0 and float(regime_exposure_map.get(str(r_lab), 0.0)) == 0.0) else "tsmom_flat"
                trades.append(
                    {
                        "symbol": "BASKET",
                        "side": "LONG",
                        "entry_time": tr_t.isoformat() if tr_t is not None else dt.isoformat(),
                        "exit_time": dt.isoformat(),
                        "exit_reason": exit_rsn,
                        "liquidated": False,
                        "gross_pnl_usdt": round(float(net_t + tr_fees + tr_slip), 4),
                        "fees_usdt": round(float(tr_fees), 4),
                        "spread_slippage_usdt": round(float(tr_slip), 4),
                        "exit_friction_usdt": round(float(bf + bs), 4),
                        "funding_pnl_usdt": 0.0,
                        "net_pnl_usdt": round(float(net_t), 4),
                        "traded_notional_usdt": round(float(tr_not), 4),
                    }
                )
                in_tr = False
                tr_not = 0.0

        eq = eq_next
        prev_p = float(p_cur)
        prev_rmult = float(rm_cur)
        eq_rows.append((dt, eq))
        exp_rows.append((dt, prev_p))

    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity"])
    exp_s = pd.Series([v for _, v in exp_rows], index=[t for t, _ in exp_rows])
    return {
        "equity_df": eq_df,
        "trades": trades,
        "exposure": exp_s,
        "traded_notional": traded_not,
        "partial_derisk_friction_usdt": round(partial_derisk_friction, 4),
        "partial_derisk_count": int(partial_derisk_count),
        "partial_derisk_events": partial_derisk_events,
    }


def run_regime_gated_quattro_4h(
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    funding_8h: pd.DataFrame | None,
    daily_regime: pd.Series | None,
    *,
    allowed_regimes: set[str] | None,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    cost_profile: ExecutionCostProfile | None = None,
    eval_end: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Quattro Donchian 4H Long (1x isolated) with strict open-of-bar exit ordering & bar-open funding."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    eff_cutoff = pd.Timestamp(eval_end) if eval_end is not None else CUTOFF_TS
    if eff_cutoff.tzinfo is None:
        eff_cutoff = eff_cutoff.tz_localize("UTC")

    df = df_4h.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] + pd.Timedelta(hours=4)) <= eff_cutoff]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    d1 = df_1d.copy()
    d1["timestamp"] = pd.to_datetime(d1["timestamp"], utc=True).dt.normalize()
    d1 = d1[(d1["timestamp"] + pd.Timedelta(days=1)) <= eff_cutoff]
    d1 = d1.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    d1["ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d_avail = d1[["ema200"]].copy()
    d_avail.index = d_avail.index + pd.Timedelta(days=1)
    df["d_ema200"] = d_avail.reindex(df.index, method="ffill")["ema200"]

    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    df["dhigh"] = df["high"].rolling(20).max().shift(1)
    df["dlow"] = df["low"].rolling(10).min().shift(1)

    reg_4h = _causal_intraday_regime(df.index, daily_regime) if (daily_regime is not None and allowed_regimes is not None) else pd.Series("ALL", index=df.index)

    f_map = pd.Series(0.0, index=df.index)
    if funding_8h is not None and not funding_8h.empty:
        fdf = funding_8h.copy()
        fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], utc=True).dt.floor("4h")
        f_map = fdf.groupby("timestamp")["funding_rate"].sum().reindex(df.index).fillna(0.0)

    opens = df["open"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    dema = df["d_ema200"].to_numpy(dtype=np.float64)
    atrs = df["atr"].to_numpy(dtype=np.float64)
    dhighs = df["dhigh"].to_numpy(dtype=np.float64)
    dlows = df["dlow"].to_numpy(dtype=np.float64)
    fvals = f_map.to_numpy(dtype=np.float64)
    rvals = reg_4h.to_numpy()
    idxs = df.index

    fee_r = cp.perp_taker_fee
    slip_r = cp.perp_half_spread + cp.base_slippage
    eq = float(initial_capital)
    in_pos = False
    qty = 0.0
    avg_ent = 0.0
    stop_px = 0.0
    ent_ts = None
    tr_fees = tr_slip = tr_fund = tr_not = 0.0
    traded_not = 0.0
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    exp_rows: list[tuple[pd.Timestamp, float]] = []

    def _close_pos(i_bar: int, px_raw: float, reason: str, liq: bool = False) -> None:
        nonlocal eq, in_pos, qty, avg_ent, stop_px, tr_fees, tr_slip, tr_fund, tr_not, traded_not
        fill = px_raw * (1.0 - slip_r)
        notional = qty * fill
        traded_not += notional
        ef = notional * fee_r
        es = qty * px_raw * slip_r
        gross = qty * (px_raw - avg_ent)
        net = gross - (tr_fees + ef) - (tr_slip + es) + tr_fund
        eq = max(0.0, eq + gross - ef - es)
        if liq:
            eq = 0.0
        trades.append(
            {
                "symbol": symbol,
                "side": "LONG",
                "entry_time": ent_ts.isoformat() if ent_ts is not None else idxs[i_bar].isoformat(),
                "exit_time": idxs[i_bar].isoformat(),
                "exit_reason": reason,
                "liquidated": liq,
                "gross_pnl_usdt": round(float(gross), 4),
                "fees_usdt": round(float(tr_fees + ef), 4),
                "spread_slippage_usdt": round(float(tr_slip + es), 4),
                "exit_friction_usdt": round(float(ef + es), 4),
                "funding_pnl_usdt": round(float(tr_fund), 4),
                "net_pnl_usdt": round(float(net), 4),
                "traded_notional_usdt": round(float(tr_not + notional), 4),
            }
        )
        in_pos = False
        qty = 0.0
        avg_ent = 0.0
        stop_px = 0.0
        tr_fees = tr_slip = tr_fund = tr_not = 0.0

    for i in range(25, len(df)):
        ts = idxs[i]
        reg_ok = True if allowed_regimes is None else (str(rvals[i]) in allowed_regimes)

        if in_pos:
            # 1. Bar-open funding settlement priced strictly at opens[i] (causal!)
            if fvals[i] != 0.0:
                fp = -(qty * opens[i]) * fvals[i]
                eq += fp
                tr_fund += fp

            # 2. Strictly chronological exit precedence:
            #    (a) Open-of-bar gap stop -> (b) Open-of-bar regime_exit -> (c) Open-of-bar bar-(i-1) Donchian exit -> (d) Intrabar low stop!
            if opens[i] <= stop_px:
                _close_pos(i, opens[i], "hard_stop_open_gap")
            elif not reg_ok:
                _close_pos(i, opens[i], "regime_exit")
            elif np.isfinite(dlows[i - 1]) and closes[i - 1] < dlows[i - 1]:
                _close_pos(i, opens[i], "donchian_exit")
            elif lows[i] <= stop_px:
                _close_pos(i, stop_px, "hard_stop")

        if (not in_pos) and reg_ok and eq > 50.0:
            if np.isfinite(dhighs[i - 1]) and np.isfinite(dema[i - 1]) and np.isfinite(atrs[i - 1]):
                if closes[i - 1] > dhighs[i - 1] and closes[i - 1] > dema[i - 1]:
                    fill_e = opens[i] * (1.0 + slip_r)
                    # Clean 1.0x unleveraged single-unit position with 5% hard stop
                    notional = eq * 1.0
                    ef = notional * fee_r
                    es = notional * slip_r
                    qty = notional / fill_e
                    avg_ent = opens[i]
                    stop_px = avg_ent * 0.95
                    eq -= ef + es
                    traded_not += notional
                    tr_fees = ef
                    tr_slip = es
                    tr_fund = 0.0
                    tr_not = notional
                    in_pos = True
                    ent_ts = ts
                    if lows[i] <= stop_px:
                        _close_pos(i, min(opens[i], stop_px), "hard_stop_same_bar")

        if ts.hour == 20:
            mtm = eq
            cur_exp = 0.0
            if in_pos:
                mtm += qty * (closes[i] - avg_ent) - qty * closes[i] * (fee_r + slip_r)
                cur_exp = (qty * closes[i]) / max(mtm, 1.0)
            eq_rows.append((ts.normalize(), max(0.0, mtm)))
            exp_rows.append((ts.normalize(), float(np.clip(cur_exp, 0.0, 1.0))))

    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity"])
    exp_s = pd.Series([v for _, v in exp_rows], index=[t for t, _ in exp_rows])
    return {"equity_df": eq_df, "trades": trades, "exposure": exp_s, "traded_notional": traded_not}


def run_donchian_short_4h_challenger(
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    funding_8h: pd.DataFrame | None,
    daily_regime: pd.Series | None,
    *,
    allowed_regimes: set[str] | None,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """Preregistered Phase 12 Bear-Trend 4H SHORT Breakdown Challenger (1x isolated, chronological open-first exits)."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    mmr_tiers = _load_mmr_tiers()

    df = df_4h.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] + pd.Timedelta(hours=4)) <= CUTOFF_TS]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    d1 = df_1d.copy()
    d1["timestamp"] = pd.to_datetime(d1["timestamp"], utc=True).dt.normalize()
    d1 = d1[(d1["timestamp"] + pd.Timedelta(days=1)) <= CUTOFF_TS]
    d1 = d1.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    d1["ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
    d_avail = d1[["ema200"]].copy()
    d_avail.index = d_avail.index + pd.Timedelta(days=1)
    df["d_ema200"] = d_avail.reindex(df.index, method="ffill")["ema200"]

    df["dlow20"] = df["low"].rolling(20).min().shift(1)
    df["dhigh10"] = df["high"].rolling(10).max().shift(1)

    reg_4h = _causal_intraday_regime(df.index, daily_regime) if (daily_regime is not None and allowed_regimes is not None) else pd.Series("ALL", index=df.index)

    f_map = pd.Series(0.0, index=df.index)
    if funding_8h is not None and not funding_8h.empty:
        fdf = funding_8h.copy()
        fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], utc=True).dt.floor("4h")
        f_map = fdf.groupby("timestamp")["funding_rate"].sum().reindex(df.index).fillna(0.0)

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    dema = df["d_ema200"].to_numpy(dtype=np.float64)
    dlow20 = df["dlow20"].to_numpy(dtype=np.float64)
    dhigh10 = df["dhigh10"].to_numpy(dtype=np.float64)
    fvals = f_map.to_numpy(dtype=np.float64)
    rvals = reg_4h.to_numpy()
    idxs = df.index

    fee_r = cp.perp_taker_fee
    slip_r = cp.perp_half_spread + cp.base_slippage
    eq = float(initial_capital)
    in_pos = False
    qty = 0.0
    avg_ent = 0.0
    stop_px = 0.0
    liq_px = 0.0
    ent_ts = None
    tr_fees = tr_slip = tr_fund = tr_not = 0.0
    traded_not = 0.0
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    exp_rows: list[tuple[pd.Timestamp, float]] = []

    def _close_short(i_bar: int, px_raw: float, reason: str, liq: bool = False) -> None:
        nonlocal eq, in_pos, qty, avg_ent, stop_px, liq_px, tr_fees, tr_slip, tr_fund, tr_not, traded_not
        fill = px_raw * (1.0 + slip_r)
        notional = qty * fill
        traded_not += notional
        ef = notional * fee_r
        es = qty * px_raw * slip_r
        gross = qty * (avg_ent - px_raw)
        net = gross - (tr_fees + ef) - (tr_slip + es) + tr_fund
        eq = max(0.0, eq + gross - ef - es)
        if liq:
            eq = 0.0
        trades.append(
            {
                "symbol": symbol,
                "side": "SHORT",
                "entry_time": ent_ts.isoformat() if ent_ts is not None else idxs[i_bar].isoformat(),
                "exit_time": idxs[i_bar].isoformat(),
                "exit_reason": reason,
                "liquidated": liq,
                "gross_pnl_usdt": round(float(gross), 4),
                "fees_usdt": round(float(tr_fees + ef), 4),
                "spread_slippage_usdt": round(float(tr_slip + es), 4),
                "exit_friction_usdt": round(float(ef + es), 4),
                "funding_pnl_usdt": round(float(tr_fund), 4),
                "net_pnl_usdt": round(float(net), 4),
                "traded_notional_usdt": round(float(tr_not + notional), 4),
            }
        )
        in_pos = False
        qty = 0.0
        avg_ent = 0.0
        stop_px = 0.0
        liq_px = 0.0
        tr_fees = tr_slip = tr_fund = tr_not = 0.0

    for i in range(25, len(df)):
        ts = idxs[i]
        reg_ok = True if allowed_regimes is None else (str(rvals[i]) in allowed_regimes)

        if in_pos:
            # 1. Bar-open funding settlement priced strictly at opens[i]
            if fvals[i] != 0.0:
                fp = +(qty * opens[i]) * fvals[i]
                eq += fp
                tr_fund += fp

            # 2. Strictly chronological exit precedence (open-of-bar exits BEFORE intrabar high stops!)
            if opens[i] >= liq_px:
                _close_short(i, opens[i], "isolated_short_liquidation", liq=True)
            elif opens[i] >= stop_px:
                _close_short(i, opens[i], "hard_stop_open_gap")
            elif not reg_ok:
                _close_short(i, opens[i], "regime_exit")
            elif np.isfinite(dhigh10[i - 1]) and closes[i - 1] > dhigh10[i - 1]:
                _close_short(i, opens[i], "donchian_cover")
            elif highs[i] >= liq_px:
                _close_short(i, liq_px, "isolated_short_liquidation", liq=True)
            elif highs[i] >= stop_px:
                _close_short(i, stop_px, "hard_stop")

        if (not in_pos) and reg_ok and eq > 50.0:
            if np.isfinite(dlow20[i - 1]) and np.isfinite(dema[i - 1]):
                if closes[i - 1] < dlow20[i - 1] and closes[i - 1] < dema[i - 1]:
                    notional = eq * 1.0
                    ef = notional * fee_r
                    es = notional * slip_r
                    fill_e = opens[i] * (1.0 - slip_r)
                    qty = notional / fill_e
                    avg_ent = opens[i]
                    stop_px = avg_ent * 1.05
                    mmr_v = lookup_mmr(symbol, notional, avg_ent, mmr_tiers)
                    liq_px = compute_isolated_liquidation_price("SHORT", avg_ent, 1.0, mmr_v)
                    eq -= ef + es
                    traded_not += notional
                    tr_fees = ef
                    tr_slip = es
                    tr_fund = 0.0
                    tr_not = notional
                    in_pos = True
                    ent_ts = ts
                    if highs[i] >= liq_px:
                        _close_short(i, max(opens[i], liq_px), "isolated_short_liquidation", liq=True)
                    elif highs[i] >= stop_px:
                        _close_short(i, max(opens[i], stop_px), "hard_stop_same_bar")

        if ts.hour == 20:
            mtm = eq
            cur_exp = 0.0
            if in_pos:
                mtm += qty * (avg_ent - closes[i]) - qty * closes[i] * (fee_r + slip_r)
                cur_exp = (qty * closes[i]) / max(mtm, 1.0)
            eq_rows.append((ts.normalize(), max(0.0, mtm)))
            exp_rows.append((ts.normalize(), float(np.clip(cur_exp, 0.0, 1.0))))

    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity"])
    exp_s = pd.Series([v for _, v in exp_rows], index=[t for t, _ in exp_rows])
    return {"equity_df": eq_df, "trades": trades, "exposure": exp_s, "traded_notional": traded_not}


def run_sideways_divergence_meanrev_4h(
    df_swap_4h: pd.DataFrame,
    df_spot_4h: pd.DataFrame,
    funding_8h: pd.DataFrame | None,
    daily_regime: pd.Series | None,
    *,
    allowed_regimes: set[str] | None,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """Preregistered Phase 12 Low-Frequency Sideways Price + Spot-Perp Divergence Mean-Reversion (0.75x, open-first exits)."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    mmr_tiers = _load_mmr_tiers()

    sw = df_swap_4h.copy()
    sw["timestamp"] = pd.to_datetime(sw["timestamp"], utc=True)
    sw = sw[(sw["timestamp"] + pd.Timedelta(hours=4)) <= CUTOFF_TS]
    sw = sw.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    sp = df_spot_4h.copy()
    sp["timestamp"] = pd.to_datetime(sp["timestamp"], utc=True)
    sp = sp[(sp["timestamp"] + pd.Timedelta(hours=4)) <= CUTOFF_TS]
    sp = sp.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    df = sw[["open", "high", "low", "close"]].copy()
    df["spot_close"] = sp["close"].reindex(df.index)
    df["basis_bps"] = (df["close"] / df["spot_close"] - 1.0) * 10_000.0
    ma20 = df["close"].rolling(20).mean()
    sd20 = df["close"].rolling(20).std(ddof=1).replace(0.0, np.nan)
    df["z20"] = (df["close"] - ma20) / sd20

    reg_4h = _causal_intraday_regime(df.index, daily_regime) if (daily_regime is not None and allowed_regimes is not None) else pd.Series("ALL", index=df.index)

    f_map = pd.Series(0.0, index=df.index)
    if funding_8h is not None and not funding_8h.empty:
        fdf = funding_8h.copy()
        fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], utc=True).dt.floor("4h")
        f_map = fdf.groupby("timestamp")["funding_rate"].sum().reindex(df.index).fillna(0.0)

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    zvals = df["z20"].to_numpy(dtype=np.float64)
    bvals = df["basis_bps"].to_numpy(dtype=np.float64)
    fvals = f_map.to_numpy(dtype=np.float64)
    rvals = reg_4h.to_numpy()
    idxs = df.index

    fee_r = cp.perp_taker_fee
    slip_r = cp.perp_half_spread + cp.base_slippage
    eq = float(initial_capital)
    side = 0
    qty = 0.0
    avg_ent = 0.0
    stop_px = 0.0
    liq_px = 0.0
    hold_bars = 0
    ent_ts = None
    tr_fees = tr_slip = tr_fund = tr_not = 0.0
    traded_not = 0.0
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    exp_rows: list[tuple[pd.Timestamp, float]] = []

    def _close(i_bar: int, px_raw: float, reason: str, liq: bool = False) -> None:
        nonlocal eq, side, qty, avg_ent, stop_px, liq_px, hold_bars, tr_fees, tr_slip, tr_fund, tr_not, traded_not
        fill = px_raw * (1.0 - slip_r) if side > 0 else px_raw * (1.0 + slip_r)
        notional = qty * fill
        traded_not += notional
        ef = notional * fee_r
        es = qty * px_raw * slip_r
        gross = qty * (px_raw - avg_ent) if side > 0 else qty * (avg_ent - px_raw)
        net = gross - (tr_fees + ef) - (tr_slip + es) + tr_fund
        eq = max(0.0, eq + gross - ef - es)
        if liq:
            eq = 0.0
        trades.append(
            {
                "symbol": symbol,
                "side": "LONG" if side > 0 else "SHORT",
                "entry_time": ent_ts.isoformat() if ent_ts is not None else idxs[i_bar].isoformat(),
                "exit_time": idxs[i_bar].isoformat(),
                "exit_reason": reason,
                "liquidated": liq,
                "gross_pnl_usdt": round(float(gross), 4),
                "fees_usdt": round(float(tr_fees + ef), 4),
                "spread_slippage_usdt": round(float(tr_slip + es), 4),
                "exit_friction_usdt": round(float(ef + es), 4),
                "funding_pnl_usdt": round(float(tr_fund), 4),
                "net_pnl_usdt": round(float(net), 4),
                "traded_notional_usdt": round(float(tr_not + notional), 4),
            }
        )
        side = 0
        qty = 0.0
        avg_ent = 0.0
        stop_px = 0.0
        liq_px = 0.0
        hold_bars = 0
        tr_fees = tr_slip = tr_fund = tr_not = 0.0

    for i in range(25, len(df)):
        ts = idxs[i]
        reg_ok = True if allowed_regimes is None else (str(rvals[i]) in allowed_regimes)

        if side != 0:
            hold_bars += 1
            if fvals[i] != 0.0:
                fp = (-side) * (qty * opens[i]) * fvals[i]
                eq += fp
                tr_fund += fp

            if side > 0:
                if opens[i] <= stop_px:
                    _close(i, opens[i], "hard_stop_open_gap")
                elif not reg_ok:
                    _close(i, opens[i], "regime_exit")
                elif (np.isfinite(zvals[i - 1]) and zvals[i - 1] >= 0.0) or hold_bars >= 18:
                    _close(i, opens[i], "meanrev_target_or_time")
                elif lows[i] <= stop_px:
                    _close(i, stop_px, "hard_stop")
            else:
                if opens[i] >= liq_px:
                    _close(i, opens[i], "isolated_short_liquidation", liq=True)
                elif opens[i] >= stop_px:
                    _close(i, opens[i], "hard_stop_open_gap")
                elif not reg_ok:
                    _close(i, opens[i], "regime_exit")
                elif (np.isfinite(zvals[i - 1]) and zvals[i - 1] <= 0.0) or hold_bars >= 18:
                    _close(i, opens[i], "meanrev_target_or_time")
                elif highs[i] >= liq_px:
                    _close(i, liq_px, "isolated_short_liquidation", liq=True)
                elif highs[i] >= stop_px:
                    _close(i, stop_px, "hard_stop")

        if side == 0 and reg_ok and eq > 50.0:
            z_p = zvals[i - 1]
            b_p = bvals[i - 1]
            if np.isfinite(z_p):
                if z_p <= -2.0 and ((not np.isfinite(b_p)) or b_p <= 5.0):
                    notional = eq * 0.75
                    ef = notional * fee_r
                    es = notional * slip_r
                    qty = notional / (opens[i] * (1.0 + slip_r))
                    avg_ent = opens[i]
                    stop_px = avg_ent * 0.965
                    eq -= ef + es
                    traded_not += notional
                    side = 1
                    hold_bars = 0
                    tr_fees = ef
                    tr_slip = es
                    tr_fund = 0.0
                    tr_not = notional
                    ent_ts = ts
                    if lows[i] <= stop_px:
                        _close(i, min(opens[i], stop_px), "hard_stop_same_bar")
                elif z_p >= 2.0 and (np.isfinite(b_p) and b_p >= 5.0):
                    notional = eq * 0.75
                    ef = notional * fee_r
                    es = notional * slip_r
                    qty = notional / (opens[i] * (1.0 - slip_r))
                    avg_ent = opens[i]
                    stop_px = avg_ent * 1.035
                    mmr_v = lookup_mmr(symbol, notional, avg_ent, mmr_tiers)
                    liq_px = compute_isolated_liquidation_price("SHORT", avg_ent, 1.0, mmr_v)
                    eq -= ef + es
                    traded_not += notional
                    side = -1
                    hold_bars = 0
                    tr_fees = ef
                    tr_slip = es
                    tr_fund = 0.0
                    tr_not = notional
                    ent_ts = ts
                    if highs[i] >= liq_px:
                        _close(i, max(opens[i], liq_px), "isolated_short_liquidation", liq=True)
                    elif highs[i] >= stop_px:
                        _close(i, max(opens[i], stop_px), "hard_stop_same_bar")

        if ts.hour == 20:
            mtm = eq
            cur_exp = 0.0
            if side != 0:
                u = qty * (closes[i] - avg_ent) if side > 0 else qty * (avg_ent - closes[i])
                mtm += u - qty * closes[i] * (fee_r + slip_r)
                cur_exp = (qty * closes[i]) / max(mtm, 1.0)
            eq_rows.append((ts.normalize(), max(0.0, mtm)))
            exp_rows.append((ts.normalize(), float(np.clip(cur_exp, 0.0, 1.0))))

    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity"])
    exp_s = pd.Series([v for _, v in exp_rows], index=[t for t, _ in exp_rows])
    return {"equity_df": eq_df, "trades": trades, "exposure": exp_s, "traded_notional": traded_not}


def run_regime_gated_spot_perp_basis_1h(
    spot_1h: pd.DataFrame,
    perp_1h: pd.DataFrame,
    funding_8h: pd.DataFrame,
    daily_regime: pd.Series | None,
    *,
    allowed_regimes: set[str] | None,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    enter_basis_bps: float = 35.0,
    exit_basis_bps: float = 5.0,
    max_hold_hours: int = 168,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """True causal 1H dual-leg OKX spot-perp basis arb with native `allowed_regimes`, `regime_exit`,
    1x short-perp isolated liquidation (conservative `min(sp_c, liq_px)` unwind), and daily EOD MTM."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    mmr_tiers = _load_mmr_tiers()

    sp = spot_1h.copy()
    sp["timestamp"] = pd.to_datetime(sp["timestamp"], utc=True)
    sp = sp[(sp["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    sp = sp.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    pp = perp_1h.copy()
    pp["timestamp"] = pd.to_datetime(pp["timestamp"], utc=True)
    pp = pp[(pp["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    pp = pp.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    df = pd.DataFrame(
        {
            "sp_o": sp["open"].astype(float),
            "sp_c": sp["close"].astype(float),
            "pp_o": pp["open"].astype(float),
            "pp_h": pp["high"].astype(float),
            "pp_c": pp["close"].astype(float),
        }
    ).dropna()
    if df.empty:
        return {"equity_df": pd.DataFrame(columns=["timestamp", "equity"]), "trades": [], "exposure": pd.Series(dtype=float), "traded_notional": 0.0}

    df["basis_sig"] = (((df["pp_c"] / df["sp_c"]) - 1.0) * 10_000.0).shift(1)
    reg_1h = _causal_intraday_regime(df.index, daily_regime) if (daily_regime is not None and allowed_regimes is not None) else pd.Series("ALL", index=df.index)

    f_map = pd.Series(0.0, index=df.index)
    if funding_8h is not None and not funding_8h.empty:
        fdf = funding_8h.copy()
        fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], utc=True).dt.floor("h")
        f_map = fdf.groupby("timestamp")["funding_rate"].sum().reindex(df.index).fillna(0.0)

    sp_o = df["sp_o"].to_numpy(dtype=np.float64)
    sp_c = df["sp_c"].to_numpy(dtype=np.float64)
    pp_o = df["pp_o"].to_numpy(dtype=np.float64)
    pp_h = df["pp_h"].to_numpy(dtype=np.float64)
    pp_c = df["pp_c"].to_numpy(dtype=np.float64)
    bsig = df["basis_sig"].to_numpy(dtype=np.float64)
    fvals = f_map.to_numpy(dtype=np.float64)
    rvals = reg_1h.to_numpy()
    idxs = df.index

    sp_fee, pp_fee = cp.spot_taker_fee, cp.perp_taker_fee
    sp_slip = cp.spot_half_spread + cp.base_slippage
    pp_slip = cp.perp_half_spread + cp.base_slippage

    eq = float(initial_capital)
    in_pos = False
    qty = 0.0
    ent_sp = ent_pp = liq_px = 0.0
    hold_h = 0
    ent_ts = None
    tr_fees = tr_slip = tr_fund = tr_not = 0.0
    traded_not = 0.0
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    exp_rows: list[tuple[pd.Timestamp, float]] = []

    def _close_basis(i_bar: int, px_sp: float, px_pp: float, reason: str, liq: bool = False) -> None:
        nonlocal eq, in_pos, qty, ent_sp, ent_pp, liq_px, hold_h, tr_fees, tr_slip, tr_fund, tr_not, traded_not
        n_sp = qty * px_sp
        n_pp = qty * px_pp
        traded_not += n_sp + n_pp
        ef = n_sp * sp_fee + n_pp * pp_fee
        es = n_sp * sp_slip + n_pp * pp_slip
        gross = qty * (px_sp - ent_sp) + qty * (ent_pp - px_pp)
        net = gross - (tr_fees + ef) - (tr_slip + es) + tr_fund
        eq = max(0.0, eq + gross - ef - es)
        trades.append(
            {
                "symbol": symbol,
                "side": "LONG_SPOT_SHORT_PERP",
                "entry_time": ent_ts.isoformat() if ent_ts is not None else idxs[i_bar].isoformat(),
                "exit_time": idxs[i_bar].isoformat(),
                "exit_reason": reason,
                "liquidated": liq,
                "gross_pnl_usdt": round(float(gross), 4),
                "fees_usdt": round(float(tr_fees + ef), 4),
                "spread_slippage_usdt": round(float(tr_slip + es), 4),
                "exit_friction_usdt": round(float(ef + es), 4),
                "funding_pnl_usdt": round(float(tr_fund), 4),
                "net_pnl_usdt": round(float(net), 4),
                "traded_notional_usdt": round(float(tr_not + n_sp + n_pp), 4),
            }
        )
        in_pos = False
        qty = 0.0
        ent_sp = ent_pp = liq_px = 0.0
        hold_h = 0
        tr_fees = tr_slip = tr_fund = tr_not = 0.0

    for i in range(1, len(df)):
        ts = idxs[i]
        reg_ok = True if allowed_regimes is None else (str(rvals[i]) in allowed_regimes)

        if in_pos:
            hold_h += 1
            if fvals[i] != 0.0:
                fp = +(qty * pp_o[i]) * fvals[i]
                eq += fp
                tr_fund += fp

            if pp_o[i] >= liq_px:
                _close_basis(i, min(sp_o[i], liq_px), pp_o[i], "isolated_short_perp_liquidation", liq=True)
            elif not reg_ok:
                _close_basis(i, sp_o[i], pp_o[i], "regime_exit")
            elif (np.isfinite(bsig[i]) and bsig[i] <= exit_basis_bps) or hold_h >= max_hold_hours:
                _close_basis(i, sp_o[i], pp_o[i], "basis_converged_or_time")
            elif pp_h[i] >= liq_px:
                _close_basis(i, min(sp_c[i], liq_px), liq_px, "isolated_short_perp_liquidation", liq=True)

        if (not in_pos) and reg_ok and eq > 100.0 and np.isfinite(bsig[i]) and bsig[i] >= enter_basis_bps:
            # 50/50 dual-leg capital allocation at 1x margin
            leg_notional = eq * 0.5
            qty = leg_notional / sp_o[i]
            ent_sp = sp_o[i]
            ent_pp = pp_o[i]
            ef = leg_notional * sp_fee + (qty * ent_pp) * pp_fee
            es = leg_notional * sp_slip + (qty * ent_pp) * pp_slip
            mmr_v = lookup_mmr(symbol, qty * ent_pp, ent_pp, mmr_tiers)
            liq_px = compute_isolated_liquidation_price("SHORT", ent_pp, 1.0, mmr_v)
            eq -= ef + es
            traded_not += leg_notional + qty * ent_pp
            tr_fees = ef
            tr_slip = es
            tr_fund = 0.0
            tr_not = leg_notional + qty * ent_pp
            in_pos = True
            hold_h = 0
            ent_ts = ts
            if pp_h[i] >= liq_px:
                _close_basis(i, min(sp_c[i], liq_px), max(pp_o[i], liq_px), "isolated_short_perp_liquidation", liq=True)

        if ts.hour == 23:
            mtm = eq
            cur_exp = 0.0
            if in_pos:
                u = qty * (sp_c[i] - ent_sp) + qty * (ent_pp - pp_c[i])
                ex_c = qty * sp_c[i] * (sp_fee + sp_slip) + qty * pp_c[i] * (pp_fee + pp_slip)
                mtm += u - ex_c
                cur_exp = (qty * sp_c[i] + qty * pp_c[i]) / max(mtm, 1.0)
            eq_rows.append((ts.normalize(), max(0.0, mtm)))
            exp_rows.append((ts.normalize(), float(np.clip(cur_exp, 0.0, 1.0))))

    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity"])
    exp_s = pd.Series([v for _, v in exp_rows], index=[t for t, _ in exp_rows])
    return {"equity_df": eq_df, "trades": trades, "exposure": exp_s, "traded_notional": traded_not}


def combine_equal_sleeves(
    results: list[dict[str, Any]],
    *,
    initial_capital: float = INITIAL_CAPITAL_USDT,
) -> dict[str, Any]:
    """Combine N independent equal-weight sleeves into a single 10,000 USDT / 1x capital-constrained portfolio.

    Never uses `.bfill()` (fills pre-listing dates neutrally with 1.0 = initial capital so future equity cannot leak backward).
    """
    valid = [r for r in results if not r["equity_df"].empty]
    if not valid:
        return {"equity_df": pd.DataFrame(columns=["timestamp", "equity"]), "trades": [], "exposure": pd.Series(dtype=float), "traded_notional": 0.0}
    n = len(valid)
    eq_cols = []
    exp_cols = []
    for r in valid:
        ed = r["equity_df"].copy()
        ed["timestamp"] = pd.to_datetime(ed["timestamp"], utc=True).dt.normalize()
        s = ed.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float)
        eq_cols.append(s / float(initial_capital))
        ex = r.get("exposure")
        if ex is not None and not ex.empty:
            ex_n = ex.copy()
            ex_n.index = pd.to_datetime(ex_n.index, utc=True).normalize()
            ex_n = ex_n[~ex_n.index.duplicated(keep="last")]
            exp_cols.append(ex_n.reindex(s.index).fillna(0.0))
    comb_eq = pd.concat(eq_cols, axis=1).sort_index().ffill().fillna(1.0).mean(axis=1) * float(initial_capital)
    comb_exp = pd.concat(exp_cols, axis=1).sort_index().fillna(0.0).mean(axis=1).reindex(comb_eq.index).fillna(0.0) if exp_cols else pd.Series(0.0, index=comb_eq.index)
    comb_trades: list[dict[str, Any]] = []
    for r in valid:
        for tr in r.get("trades", []):
            scaled = dict(tr)
            for k in ("gross_pnl_usdt", "fees_usdt", "spread_slippage_usdt", "exit_friction_usdt", "funding_pnl_usdt", "net_pnl_usdt", "traded_notional_usdt"):
                if k in scaled and scaled[k] is not None:
                    scaled[k] = round(float(scaled[k]) / float(n), 4)
            comb_trades.append(scaled)
    comb_trades.sort(key=lambda t: str(t.get("exit_time", "")))
    tot_not = sum(float(r.get("traded_notional", 0.0)) for r in valid) / float(n)
    return {
        "equity_df": pd.DataFrame({"timestamp": comb_eq.index, "equity": comb_eq.to_numpy()}),
        "trades": comb_trades,
        "exposure": comb_exp,
        "traded_notional": tot_not,
    }


def combine_disjoint_regime_sleeves(
    disjoint_sleeve_results: list[tuple[str, dict[str, Any], float]],
    dates: pd.DatetimeIndex,
    *,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    start_utc: str | None = None,
) -> dict[str, Any]:
    """Compound strictly disjoint, genuinely regime-gated sleeves on ONE 10,000 USDT / 1x capital pool.

    Because every constituent sleeve was simulated natively with its own mutually exclusive `allowed_regimes`
    (entering flat inside its regime and exiting flat via `regime_exit` upon leaving), ZERO carry-over bias
    and ZERO double-counted synthetic switch fees exist, while 100% of real underlying trades, fees, slippage,
    funding, exit friction, and turnover are faithfully preserved and capital-scaled!
    """
    dates_norm = pd.DatetimeIndex(pd.to_datetime(dates, utc=True).normalize()).unique().sort_values()
    if start_utc is not None:
        dates_norm = dates_norm[dates_norm >= pd.Timestamp(start_utc)]
    if len(dates_norm) == 0:
        return {"equity_df": pd.DataFrame(columns=["timestamp", "equity"]), "trades": [], "exposure": pd.Series(dtype=float), "traded_notional": 0.0}

    # Build aligned daily returns and exposures per disjoint sleeve
    total_day_ret = np.zeros(len(dates_norm), dtype=np.float64)
    total_day_exp = np.zeros(len(dates_norm), dtype=np.float64)
    sleeve_meta: list[tuple[str, dict[str, Any], float, pd.Series]] = []

    for sl_name, res, scale in disjoint_sleeve_results:
        sc = float(np.clip(scale, 0.0, 1.0))
        if sc <= 0.0 or res["equity_df"].empty:
            continue
        ed = res["equity_df"].copy()
        ed["timestamp"] = pd.to_datetime(ed["timestamp"], utc=True).dt.normalize()
        s = ed.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float)
        prev = s.shift(1).fillna(float(initial_capital))
        r_s = ((s - prev) / prev.replace(0.0, np.nan)).fillna(0.0).reindex(dates_norm).fillna(0.0)
        ex = res.get("exposure")
        if ex is not None and not ex.empty:
            ex_n = ex.copy()
            ex_n.index = pd.to_datetime(ex_n.index, utc=True).normalize()
            ex_n = ex_n[~ex_n.index.duplicated(keep="last")]
            ex_a = ex_n.reindex(dates_norm).fillna(0.0)
        else:
            ex_a = pd.Series(0.0, index=dates_norm)
        total_day_ret += r_s.to_numpy(dtype=np.float64) * sc
        total_day_exp += ex_a.to_numpy(dtype=np.float64) * sc
        sleeve_meta.append((sl_name, res, sc, prev))

    # Compound single 10,000 USDT equity curve strictly sequentially
    eq = float(initial_capital)
    eq_vals = np.zeros(len(dates_norm), dtype=np.float64)
    eq_before_day: dict[pd.Timestamp, float] = {}
    for i, dt in enumerate(dates_norm):
        eq_before_day[dt] = eq
        eq = max(0.0, eq * (1.0 + total_day_ret[i]))
        eq_vals[i] = eq

    # Scale ALL real underlying sleeve trades cleanly by START-of-day portfolio/sleeve equity ratio at entry!
    t0_ts = dates_norm[0]
    t1_ts = dates_norm[-1] + pd.Timedelta(days=1)
    comb_trades: list[dict[str, Any]] = []
    tot_traded_not = 0.0
    extra_derisk_fric = 0.0
    extra_derisk_cnt = 0

    for sl_name, res, sc, s_prev_eq in sleeve_meta:
        # Scale partial de-risking friction by exact portfolio/sleeve equity ratio at each event date!
        pd_events = res.get("partial_derisk_events") or []
        if pd_events:
            for ev_dt_raw, ev_fric in pd_events:
                ev_ts = pd.Timestamp(ev_dt_raw)
                if ev_ts.tzinfo is None:
                    ev_ts = ev_ts.tz_localize("UTC")
                ev_day = ev_ts.normalize()
                if not (t0_ts <= ev_day < t1_ts):
                    continue
                pe_ev = eq_before_day.get(ev_day, float(initial_capital))
                se_ev = float(s_prev_eq.asof(ev_day)) if (not s_prev_eq.empty and ev_day >= s_prev_eq.index[0]) else float(initial_capital)
                extra_derisk_fric += float(ev_fric) * sc * (pe_ev / max(se_ev, 1.0))
                extra_derisk_cnt += 1
        else:
            extra_derisk_fric += float(res.get("partial_derisk_friction_usdt", 0.0)) * sc
            extra_derisk_cnt += int(res.get("partial_derisk_count", 0))

        sl_trades_in_win = 0
        sl_has_tr_notional = False
        sl_scaled_notional = 0.0
        for tr in res.get("trades", []):
            ex_ts = pd.Timestamp(str(tr.get("exit_time", "")))
            if ex_ts.tzinfo is None:
                ex_ts = ex_ts.tz_localize("UTC")
            if not (t0_ts <= ex_ts < t1_ts):
                continue
            sl_trades_in_win += 1
            ent_ts = pd.Timestamp(str(tr.get("entry_time", tr.get("exit_time", ""))))
            if ent_ts.tzinfo is None:
                ent_ts = ent_ts.tz_localize("UTC")
            ent_day = ent_ts.normalize()
            port_eq_e = eq_before_day.get(ent_day, float(initial_capital))
            sl_eq_e = float(s_prev_eq.asof(ent_day)) if (not s_prev_eq.empty and ent_day >= s_prev_eq.index[0]) else float(initial_capital)
            mult = sc * (port_eq_e / max(sl_eq_e, 1.0))
            t_new = dict(tr)
            t_new["sleeve"] = sl_name
            for k in ("gross_pnl_usdt", "fees_usdt", "spread_slippage_usdt", "exit_friction_usdt", "funding_pnl_usdt", "net_pnl_usdt", "traded_notional_usdt"):
                if k in t_new and t_new[k] is not None:
                    t_new[k] = round(float(t_new[k]) * mult, 4)
            if t_new.get("traded_notional_usdt") is not None:
                sl_has_tr_notional = True
                sl_scaled_notional += float(t_new["traded_notional_usdt"])
            comb_trades.append(t_new)

        if sl_has_tr_notional:
            tot_traded_not += sl_scaled_notional
        elif sl_trades_in_win > 0 or float(res.get("traded_notional", 0.0)) > 0.0:
            tot_traded_not += float(res.get("traded_notional", 0.0)) * sc

    comb_trades.sort(key=lambda t: str(t.get("exit_time", "")))
    return {
        "equity_df": pd.DataFrame({"timestamp": dates_norm, "equity": eq_vals}),
        "trades": comb_trades,
        "exposure": pd.Series(np.clip(total_day_exp, 0.0, 1.0), index=dates_norm),
        "traded_notional": tot_traded_not,
        "partial_derisk_friction_usdt": round(extra_derisk_fric, 4),
        "partial_derisk_count": extra_derisk_cnt,
    }


def run_regime_adaptive_portfolio(
    daily_regime: pd.Series,
    sleeve_results_by_name: dict[str, dict[str, Any]],
    regime_to_sleeve_map: dict[str, tuple[str, float]],
    *,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    cost_profile: ExecutionCostProfile | None = None,
    yearly_dynamic_map: dict[int, dict[str, tuple[str, float]]] | None = None,
) -> dict[str, Any]:
    """Causal daily adaptive router (uses strictly causal `exp_df.shift(1)` & single-counted switch accounting).

    Primarily retained for synthetic unit tests & causal routing checks; production Phase 12 adaptive
    portfolios use `combine_disjoint_regime_sleeves()` over genuinely state-gated sleeve simulations!
    """
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()

    ret_cols: dict[str, pd.Series] = {}
    exp_cols: dict[str, pd.Series] = {}
    for name, res in sleeve_results_by_name.items():
        ed = res["equity_df"]
        if ed.empty:
            continue
        ed_n = ed.copy()
        ed_n["timestamp"] = pd.to_datetime(ed_n["timestamp"], utc=True).dt.normalize()
        s = ed_n.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float)
        prev = s.shift(1).fillna(float(initial_capital))
        ret_cols[name] = ((s - prev) / prev.replace(0.0, np.nan)).fillna(0.0)
        ex = res.get("exposure")
        if ex is not None and not ex.empty:
            ex_n = ex.copy()
            ex_n.index = pd.to_datetime(ex_n.index, utc=True).normalize()
            ex_n = ex_n[~ex_n.index.duplicated(keep="last")]
            exp_cols[name] = ex_n.reindex(s.index).fillna(0.0)
        else:
            exp_cols[name] = pd.Series(0.0, index=s.index)

    ret_df = pd.DataFrame(ret_cols).sort_index().fillna(0.0)
    exp_df = pd.DataFrame(exp_cols).reindex(ret_df.index).fillna(0.0)
    # Strictly causal previous-day exposure (ZERO day-t look-ahead!)
    exp_prev_df = exp_df.shift(1).fillna(0.0)
    dates = ret_df.index

    reg_norm = daily_regime.copy()
    reg_norm.index = pd.to_datetime(reg_norm.index, utc=True).normalize()
    reg_norm = reg_norm[~reg_norm.index.duplicated(keep="last")]
    eff_reg = reg_norm.reindex(dates).shift(1).fillna("UNKNOWN")

    eq = float(initial_capital)
    prev_sleeve = "CASH"
    prev_scale = 0.0
    traded_not = 0.0
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    exp_rows: list[tuple[pd.Timestamp, float]] = []
    switch_trades: list[dict[str, Any]] = []

    seg_start_t = dates[0] if len(dates) else None
    seg_start_eq = eq
    seg_sleeve = "CASH"
    seg_ent_fee = 0.0
    seg_ent_slip = 0.0

    for dt, reg_val in zip(dates, eff_reg.to_numpy()):
        rmap = (yearly_dynamic_map.get(int(dt.year), regime_to_sleeve_map) if yearly_dynamic_map else regime_to_sleeve_map)
        target_sleeve, target_scale = rmap.get(str(reg_val), ("CASH", 0.0))
        target_scale = float(np.clip(target_scale, 0.0, 1.0))
        if target_sleeve not in ret_df.columns:
            target_sleeve = "CASH"
            target_scale = 0.0

        exit_fee = exit_slip = ent_fee = ent_slip = 0.0
        switched = (target_sleeve != prev_sleeve) or (abs(target_scale - prev_scale) > 1e-6)
        if switched:
            if target_sleeve != prev_sleeve:
                old_exp = float(exp_prev_df.at[dt, prev_sleeve]) * prev_scale if prev_sleeve in exp_prev_df.columns else 0.0
                new_exp = float(exp_prev_df.at[dt, target_sleeve]) * target_scale if target_sleeve in exp_prev_df.columns else 0.0
                exit_not = eq * old_exp
                ent_not = max(0.0, eq - exit_not * (cp.perp_taker_fee + cp.perp_half_spread + cp.base_slippage)) * new_exp
                traded_not += exit_not + ent_not
                exit_fee = exit_not * cp.perp_taker_fee
                exit_slip = exit_not * (cp.perp_half_spread + cp.base_slippage)
                ent_fee = ent_not * cp.perp_taker_fee
                ent_slip = ent_not * (cp.perp_half_spread + cp.base_slippage)
            else:
                d_not = eq * abs(target_scale - prev_scale)
                traded_not += d_not
                exit_fee = d_not * cp.perp_taker_fee
                exit_slip = d_not * (cp.perp_half_spread + cp.base_slippage)

            if seg_sleeve != "CASH" and seg_start_t is not None:
                eq_after_exit = max(0.0, eq - exit_fee - exit_slip)
                net_seg = eq_after_exit - seg_start_eq
                tot_f = seg_ent_fee + exit_fee
                tot_s = seg_ent_slip + exit_slip
                switch_trades.append(
                    {
                        "symbol": seg_sleeve,
                        "side": "ADAPTIVE_SLEEVE",
                        "entry_time": seg_start_t.isoformat(),
                        "exit_time": dt.isoformat(),
                        "exit_reason": f"regime_switch_to_{str(reg_val)}",
                        "liquidated": False,
                        "gross_pnl_usdt": round(float(net_seg + tot_f + tot_s), 4),
                        "fees_usdt": round(float(tot_f), 4),
                        "spread_slippage_usdt": round(float(tot_s), 4),
                        "exit_friction_usdt": round(float(exit_fee + exit_slip), 4),
                        "funding_pnl_usdt": 0.0,
                        "net_pnl_usdt": round(float(net_seg), 4),
                    }
                )
            # Track next segment starting from pre-entry-fee equity so `net_seg` includes BOTH entry & exit fees ONCE!
            eq_post_exit = max(0.0, eq - exit_fee - exit_slip)
            seg_start_t = dt
            seg_start_eq = eq_post_exit
            seg_sleeve = target_sleeve
            seg_ent_fee = ent_fee if target_sleeve != "CASH" else 0.0
            seg_ent_slip = ent_slip if target_sleeve != "CASH" else 0.0
            eq = max(0.0, eq_post_exit - ent_fee - ent_slip)

        day_r = float(ret_df.at[dt, target_sleeve]) * target_scale if target_sleeve in ret_df.columns else 0.0
        cur_exp = float(exp_df.at[dt, target_sleeve]) * target_scale if target_sleeve in exp_df.columns else 0.0
        eq = max(0.0, eq * (1.0 + day_r))

        prev_sleeve = target_sleeve
        prev_scale = target_scale
        eq_rows.append((dt, eq))
        exp_rows.append((dt, float(np.clip(cur_exp, 0.0, 1.0))))

    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity"])
    exp_s = pd.Series([v for _, v in exp_rows], index=[t for t, _ in exp_rows])
    return {"equity_df": eq_df, "trades": switch_trades, "exposure": exp_s, "traded_notional": traded_not}


def build_nested_walk_forward_regime_map(
    daily_regime: pd.Series,
    gated_sleeves_by_regime: dict[str, dict[str, tuple[dict[str, Any], float]]],
    *,
    outer_years: tuple[int, ...] = (2023, 2024, 2025, 2026),
    initial_capital: float = INITIAL_CAPITAL_USDT,
    min_ann_return_pct: float = 0.0,
) -> tuple[dict[int, dict[str, tuple[str, float]]], list[dict[str, Any]]]:
    """Nested chronological walk-forward sleeve selector over genuinely regime-gated sleeves.

    For each outer test year `Y`, evaluates candidate **truly regime-gated** sleeves STRICTLY on prior
    years `< Y` (`2022 .. Y-1`) with ZERO knowledge of year `>= Y`, selecting the candidate with positive
    cumulative net return (exceeding `min_ann_return_pct` annualized hurdle) & highest Sharpe, or `CASH`.
    """
    reg_norm = daily_regime.copy()
    reg_norm.index = pd.to_datetime(reg_norm.index, utc=True).normalize()
    reg_norm = reg_norm[~reg_norm.index.duplicated(keep="last")]

    # Bound regime-day counting strictly to the candidate sleeves' actual training start (ZERO phantom 2021 warmup days!)
    sleeve_first_dates: list[pd.Timestamp] = []
    for cand_map in gated_sleeves_by_regime.values():
        for res_obj, _ in cand_map.values():
            ed = res_obj.get("equity_df")
            if ed is not None and not ed.empty:
                ts0 = pd.to_datetime(ed["timestamp"], utc=True).dt.normalize().min()
                if pd.notna(ts0):
                    sleeve_first_dates.append(ts0)
    eval_start = min(sleeve_first_dates) if sleeve_first_dates else reg_norm.index.min()
    reg_eff = reg_norm.shift(1)

    yearly_map: dict[int, dict[str, tuple[str, float]]] = {}
    fold_audit: list[dict[str, Any]] = []
    yearly_map[2022] = {r: ("CASH", 0.0) for r in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN")}

    for yr in outer_years:
        t_cut = pd.Timestamp(f"{yr}-01-01T00:00:00Z")
        chosen: dict[str, tuple[str, float]] = {"UNKNOWN": ("CASH", 0.0)}
        rationale: dict[str, Any] = {}
        train_reg_slice = reg_eff.loc[(reg_eff.index >= eval_start) & (reg_eff.index < t_cut)]
        for reg_name, cand_map in gated_sleeves_by_regime.items():
            best_choice: tuple[str, float] = ("CASH", 0.0)
            best_score = 0.0
            cand_scores: dict[str, Any] = {"CASH": {"train_cum_pct": 0.0, "train_sharpe": 0.0}}
            n_days_reg = int((train_reg_slice == reg_name).sum())
            if n_days_reg >= 15:
                for sl_name, (res_obj, sl_scale) in cand_map.items():
                    ed = res_obj["equity_df"]
                    if ed.empty:
                        continue
                    ed_n = ed.copy()
                    ed_n["timestamp"] = pd.to_datetime(ed_n["timestamp"], utc=True).dt.normalize()
                    s = ed_n.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float)
                    prev = s.shift(1).fillna(float(initial_capital))
                    r_full = ((s - prev) / prev.replace(0.0, np.nan)).fillna(0.0)
                    r_tr = r_full.loc[r_full.index < t_cut].to_numpy(dtype=np.float64) * float(sl_scale)
                    if len(r_tr) < 15:
                        continue
                    cum_pct = float((np.prod(1.0 + r_tr) - 1.0) * 100.0)
                    yrs_tr = max(len(r_tr) / 365.25, 0.25)
                    ann_pct = float(((1.0 + cum_pct / 100.0) ** (1.0 / yrs_tr) - 1.0) * 100.0) if cum_pct > -99.0 else -100.0
                    sd = float(np.std(r_tr, ddof=1)) if len(r_tr) > 2 else 0.0
                    sr = float((np.mean(r_tr) / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0
                    cand_scores[f"{sl_name}@{sl_scale}x"] = {
                        "train_cum_pct": round(cum_pct, 2),
                        "train_ann_pct": round(ann_pct, 2),
                        "train_sharpe": round(sr, 3),
                    }
                    if cum_pct > 0.0 and ann_pct >= min_ann_return_pct and sr > best_score:
                        best_score = sr
                        best_choice = (sl_name, float(sl_scale))
            chosen[reg_name] = best_choice
            rationale[reg_name] = {"train_regime_days": n_days_reg, "selected": f"{best_choice[0]}@{best_choice[1]}x", "candidates": cand_scores}
        yearly_map[yr] = chosen
        fold_audit.append({"outer_test_year": yr, "inner_train_end_exclusive": f"{yr}-01-01", "selections": rationale})

    return yearly_map, fold_audit


def perturb_regime_series_for_error_stress(
    daily_regime: pd.Series,
    *,
    delay_days: int = 0,
    flip_prob: float = 0.0,
    seed: int = 42,
) -> pd.Series:
    """Inject causal classification delay or random label misclassification flips for robustness stress testing."""
    s = daily_regime.copy()
    if delay_days > 0:
        s = s.shift(delay_days).fillna("UNKNOWN")
    if flip_prob > 0.0:
        rng = np.random.default_rng(seed)
        alts = ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY")
        vals = s.to_list()
        for i in range(len(vals)):
            if rng.random() < flip_prob:
                choices = [a for a in alts if a != vals[i]]
                vals[i] = str(rng.choice(choices))
        s = pd.Series(vals, index=s.index)
    return s
