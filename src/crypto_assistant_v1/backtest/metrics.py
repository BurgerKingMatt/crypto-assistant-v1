"""Comprehensive Phase 4 profitability, risk, bootstrap CI, regime breakdown, and 200 USDT/day evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def block_bootstrap_stats(
    daily_pnl: np.ndarray,
    daily_ret: np.ndarray,
    n_iter: int = 2000,
    block_size: int = 5,
    ruin_dd_threshold: float = 0.30,
    horizon_days: int = 180,
    seed: int = 42,
) -> dict[str, Any]:
    """Stationary/circular block bootstrap for 95% CIs and Monte Carlo risk-of-ruin."""
    n = len(daily_pnl)
    if n < 10:
        return {
            "valid": False,
            "daily_pnl_ci95_usdt": [None, None],
            "daily_return_bps_ci95": [None, None],
            "sharpe_ci95": [None, None],
            "mc_ruin_prob_180d_dd30": None,
        }

    rng = np.random.default_rng(seed)
    blk = max(1, min(block_size, n // 2))
    n_blocks = int(np.ceil(n / blk))
    n_blocks_ruin = int(np.ceil(horizon_days / blk))

    boot_mean_pnl = np.empty(n_iter, dtype=np.float64)
    boot_mean_ret = np.empty(n_iter, dtype=np.float64)
    boot_sharpe = np.empty(n_iter, dtype=np.float64)
    ruin_hits = 0

    for i in range(n_iter):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(blk)) % n for s in starts])[:n]
        p_samp = daily_pnl[idx]
        r_samp = daily_ret[idx]
        boot_mean_pnl[i] = float(np.mean(p_samp))
        mu_r = float(np.mean(r_samp))
        sd_r = float(np.std(r_samp, ddof=1))
        boot_mean_ret[i] = mu_r
        boot_sharpe[i] = (mu_r / sd_r) * np.sqrt(365.0) if sd_r > 1e-12 else 0.0

        # 180-day Monte Carlo ruin check (drawdown >= ruin_dd_threshold)
        r_starts = rng.integers(0, n, size=n_blocks_ruin)
        r_idx = np.concatenate([(s + np.arange(blk)) % n for s in r_starts])[:horizon_days]
        path = np.cumprod(1.0 + np.clip(daily_ret[r_idx], -0.95, 2.0))
        peak = np.maximum.accumulate(np.insert(path, 0, 1.0))[1:]
        dd = 1.0 - (path / np.maximum(peak, 1e-9))
        if float(np.max(dd)) >= ruin_dd_threshold:
            ruin_hits += 1

    return {
        "valid": True,
        "iterations": n_iter,
        "block_days": blk,
        "daily_pnl_ci95_usdt": [
            round(float(np.percentile(boot_mean_pnl, 2.5)), 2),
            round(float(np.percentile(boot_mean_pnl, 97.5)), 2),
        ],
        "daily_return_bps_ci95": [
            round(float(np.percentile(boot_mean_ret, 2.5) * 10000.0), 3),
            round(float(np.percentile(boot_mean_ret, 97.5) * 10000.0), 3),
        ],
        "sharpe_ci95": [
            round(float(np.percentile(boot_sharpe, 2.5)), 3),
            round(float(np.percentile(boot_sharpe, 97.5)), 3),
        ],
        "mc_ruin_prob_180d_dd30": round(ruin_hits / n_iter, 4),
    }


def evaluate_backtest_metrics(
    bt_result: dict[str, Any],
    daily_profit_target_usdt: float = 200.0,
    bootstrap_iterations: int = 2000,
    bootstrap_block_days: int = 5,
    ruin_dd_threshold: float = 0.30,
) -> dict[str, Any]:
    """Compute full Phase 4 profitability, risk, regime, tail-loss, and 200 USDT/day metrics."""
    raw = bt_result["summary_raw"]
    init_cap = float(raw["initial_capital_usdt"])
    daily_eq: pd.DataFrame = bt_result["daily_equity"]
    trades: list[dict[str, Any]] = bt_result["trades"]

    if daily_eq.empty:
        return {"valid": False, "raw": raw}

    eq = daily_eq["equity_usdt"].to_numpy(dtype=np.float64)
    daily_pnl = daily_eq["daily_pnl_usdt"].to_numpy(dtype=np.float64)
    daily_ret = daily_eq["daily_return"].to_numpy(dtype=np.float64)
    n_days = int(len(daily_eq))

    net_profit = float(eq[-1] - init_cap)
    roi_pct = (net_profit / init_cap) * 100.0
    avg_daily_pnl = float(np.mean(daily_pnl))
    median_daily_pnl = float(np.median(daily_pnl))
    profitable_day_pct = float(np.mean(daily_pnl > 0.0) * 100.0)

    # Maximum drawdown in % and USDT
    running_peak = np.maximum.accumulate(np.insert(eq, 0, init_cap))[1:]
    dd_usdt_series = running_peak - eq
    dd_pct_series = dd_usdt_series / np.maximum(running_peak, 1e-9)
    max_dd_pct = float(np.max(dd_pct_series) * 100.0)
    max_dd_usdt = float(np.max(dd_usdt_series))

    # Annualized Sharpe & standard Sortino (downside deviation over ALL N days, 365-day crypto calendar)
    mu_r = float(np.mean(daily_ret))
    sd_r = float(np.std(daily_ret, ddof=1)) if n_days > 1 else 0.0
    sharpe = (mu_r / sd_r) * np.sqrt(365.0) if sd_r > 1e-12 else 0.0
    down_sq = np.minimum(daily_ret, 0.0) ** 2
    down_sd = float(np.sqrt(np.mean(down_sq))) if n_days > 0 else 0.0
    sortino = (mu_r / down_sd) * np.sqrt(365.0) if down_sd > 1e-12 else 0.0

    # Trade-level statistics & profit factor
    trade_pnls = np.array([t["net_pnl_usdt"] for t in trades], dtype=np.float64) if trades else np.array([], dtype=np.float64)
    gross_wins = float(np.sum(trade_pnls[trade_pnls > 0])) if len(trade_pnls) else 0.0
    gross_losses = float(np.abs(np.sum(trade_pnls[trade_pnls < 0]))) if len(trade_pnls) else 0.0
    profit_factor = (gross_wins / gross_losses) if gross_losses > 1e-9 else (float("inf") if gross_wins > 0 else 0.0)
    if not np.isfinite(profit_factor):
        profit_factor = 999.0
    win_rate = float(np.mean(trade_pnls > 0) * 100.0) if len(trade_pnls) else 0.0

    # Tail losses
    worst_day_usdt = float(np.min(daily_pnl))
    worst_day_pct = float(np.min(daily_ret) * 100.0)
    var_95_usdt = float(np.percentile(daily_pnl, 5.0))
    cvar_mask = daily_pnl <= var_95_usdt
    cvar_95_usdt = float(np.mean(daily_pnl[cvar_mask])) if np.any(cvar_mask) else var_95_usdt
    worst_trade_usdt = float(np.min(trade_pnls)) if len(trade_pnls) else 0.0

    # Bootstrap 95% CI & Monte Carlo risk of ruin
    boot = block_bootstrap_stats(
        daily_pnl=daily_pnl,
        daily_ret=daily_ret,
        n_iter=bootstrap_iterations,
        block_size=bootstrap_block_days,
        ruin_dd_threshold=ruin_dd_threshold,
    )

    # Regime breakdown (volatility & trend regimes)
    regime_vol: dict[str, Any] = {}
    regime_trend: dict[str, Any] = {}
    if trades:
        tdf = pd.DataFrame(trades)
        for col, target_dict in (("entry_vol_regime", regime_vol), ("entry_trend_regime", regime_trend)):
            for rg, grp in tdf.groupby(col):
                p_arr = grp["net_pnl_usdt"].to_numpy(dtype=np.float64)
                w_sum = float(np.sum(p_arr[p_arr > 0]))
                l_sum = float(np.abs(np.sum(p_arr[p_arr < 0])))
                pf_rg = (w_sum / l_sum) if l_sum > 1e-9 else (999.0 if w_sum > 0 else 0.0)
                target_dict[str(rg)] = {
                    "trades": int(len(grp)),
                    "net_pnl_usdt": round(float(np.sum(p_arr)), 2),
                    "avg_trade_pnl_usdt": round(float(np.mean(p_arr)), 2),
                    "win_rate_pct": round(float(np.mean(p_arr > 0) * 100.0), 2),
                    "profit_factor": round(pf_rg, 3),
                }

    # Evaluate 200 USDT/day hypothesis honestly using true compounded/arithmetic daily returns
    # (never inflating returns by dividing compounded PnL by initial capital!)
    arith_daily_ret_rate = mu_r
    geom_daily_ret_rate = (
        float((max(eq[-1], 1e-6) / init_cap) ** (1.0 / n_days) - 1.0) if n_days > 0 and init_cap > 0 else 0.0
    )
    ci_lo_pnl = boot["daily_pnl_ci95_usdt"][0] if boot.get("valid") else None
    ci_lo_ret_bps = boot["daily_return_bps_ci95"][0] if boot.get("valid") else None

    if geom_daily_ret_rate > 1e-7:
        implied_min_cap_point = daily_profit_target_usdt / geom_daily_ret_rate
    else:
        implied_min_cap_point = None

    if ci_lo_ret_bps is not None and ci_lo_ret_bps > 0.0:
        implied_min_cap_conservative_ci = daily_profit_target_usdt / (ci_lo_ret_bps / 10000.0)
    else:
        implied_min_cap_conservative_ci = None

    # Strategy OOS robustness gate
    oos_robust_pass = bool(
        (net_profit > 0.0)
        and (len(trades) >= 20)
        and (profit_factor >= 1.15)
        and (sharpe >= 0.75)
        and (max_dd_pct <= 25.0)
        and (raw.get("liquidation_count", 0) == 0)
        and (ci_lo_pnl is not None and ci_lo_pnl > 0.0)
        and (not raw.get("is_stress_test_unauthorized", False))
    )

    rejection_reasons: list[str] = []
    if raw.get("is_stress_test_unauthorized"):
        rejection_reasons.append("unauthorized_high_leverage_stress_test_only")
    if net_profit <= 0.0:
        rejection_reasons.append("negative_or_zero_net_oos_profit_after_costs")
    if len(trades) < 20:
        rejection_reasons.append(f"insufficient_oos_trade_sample ({len(trades)} < 20)")
    if profit_factor < 1.15:
        rejection_reasons.append(f"weak_profit_factor ({profit_factor:.3f} < 1.15)")
    if sharpe < 0.75:
        rejection_reasons.append(f"insufficient_oos_sharpe ({sharpe:.3f} < 0.75)")
    if max_dd_pct > 25.0:
        rejection_reasons.append(f"excessive_drawdown ({max_dd_pct:.2f}% > 25%)")
    if raw.get("liquidation_count", 0) > 0:
        rejection_reasons.append(f"liquidation_events_occurred ({raw.get('liquidation_count')})")
    if ci_lo_pnl is None or ci_lo_pnl <= 0.0:
        rejection_reasons.append(f"bootstrap_95ci_lower_bound_not_positive ({ci_lo_pnl})")

    return {
        "valid": True,
        "market_type": raw["market_type"],
        "leverage": raw["leverage"],
        "is_stress_test_unauthorized": raw["is_stress_test_unauthorized"],
        "initial_capital_usdt": init_cap,
        "final_equity_usdt": raw["final_equity_usdt"],
        "trading_days": n_days,
        "net_profit_usdt": round(net_profit, 2),
        "roi_pct": round(roi_pct, 3),
        "avg_daily_pnl_usdt": round(avg_daily_pnl, 2),
        "median_daily_pnl_usdt": round(median_daily_pnl, 2),
        "avg_daily_return_bps": round(arith_daily_ret_rate * 10000.0, 3),
        "geom_daily_return_bps": round(geom_daily_ret_rate * 10000.0, 3),
        "profitable_day_pct": round(profitable_day_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 3),
        "max_drawdown_usdt": round(max_dd_usdt, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "profit_factor": round(profit_factor, 3),
        "trade_count": len(trades),
        "win_rate_pct": round(win_rate, 2),
        "liquidation_count": raw["liquidation_count"],
        "liquidity_capped_entries": raw["liquidity_capped_entries"],
        "costs_breakdown": {
            "total_fees_usdt": raw["total_fees_usdt"],
            "total_slippage_usdt": raw["total_slippage_usdt"],
            "total_funding_pnl_usdt": raw["total_funding_pnl_usdt"],
        },
        "tail_losses": {
            "worst_day_usdt": round(worst_day_usdt, 2),
            "worst_day_pct": round(worst_day_pct, 3),
            "var_95_daily_usdt": round(var_95_usdt, 2),
            "cvar_95_daily_usdt": round(cvar_95_usdt, 2),
            "worst_trade_usdt": round(worst_trade_usdt, 2),
        },
        "bootstrap_95_ci": boot,
        "regime_breakdown": {
            "by_volatility_regime": regime_vol,
            "by_trend_regime": regime_trend,
        },
        "target_200_usdt_daily_evaluation": {
            "target_usdt": daily_profit_target_usdt,
            "achieved_at_this_capital": bool(avg_daily_pnl >= daily_profit_target_usdt and oos_robust_pass),
            "point_estimate_daily_usdt": round(avg_daily_pnl, 2),
            "implied_min_capital_point_estimate_usdt": (
                round(implied_min_cap_point, 2) if implied_min_cap_point is not None else None
            ),
            "implied_min_capital_ci95_lower_usdt": (
                round(implied_min_cap_conservative_ci, 2) if implied_min_cap_conservative_ci is not None else None
            ),
            "statistically_defensible_200_usdt_day": bool(
                oos_robust_pass and implied_min_cap_conservative_ci is not None
            ),
        },
        "oos_strategy_verdict": "PASS_BACKTEST_GATE_PAPER_ONLY" if oos_robust_pass else "REJECTED_OOS",
        "rejection_reasons": rejection_reasons,
    }
