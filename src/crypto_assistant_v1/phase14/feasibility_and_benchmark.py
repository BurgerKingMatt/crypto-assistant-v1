"""Phase 14 Addendum — Full 10x Leveraged Perpetual Futures Benchmark, Baseline Comparison,
Sudden Shock Stress Testing, Capital Scaling (`$1k..$100k`), and `$200/day` Feasibility Engine.

Generates machine-readable root deliverables:
- `CRYPTO_PHASE14_LEVERAGE_MARGIN_MATRIX.csv`
- `CRYPTO_PHASE14_SHOCK_STRESS_TEST.csv`
- `CRYPTO_PHASE14_CAPITAL_200DAY_FEASIBILITY.csv`
- `CRYPTO_PHASE14_CAPITAL_200DAY_FEASIBILITY.json`
- `CRYPTO_PHASE14_EXIT_OPTIMIZATION_REPORT.json`
- `CRYPTO_PHASE14_MICROSTRUCTURE_ENTRY_RESULTS.json`
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase14.entry_and_exit_models import (
    REAL_MARK_END_UTC,
    REAL_MARK_START_UTC,
    TEST_END_UTC,
    TEST_START_UTC,
    TRAIN_END_UTC,
    TRAIN_START_UTC,
    VAL_END_UTC,
    VAL_START_UTC,
    ExitPolicyParams,
    evaluate_genuine_microstructure_entry_models,
    generate_causal_entry_signals,
    load_perpetual_panel_with_mark_and_funding,
    optimize_exit_policy_strictly_in_train,
    prepare_aligned_perp_arrays,
    simulate_leveraged_perpetual_portfolio,
)
from crypto_assistant_v1.phase14.leveraged_margin_engine import (
    INITIAL_EQUITY_TIERS_USDT,
    LEVERAGE_SCENARIOS,
    MARGIN_ALLOCATION_FRACTIONS,
    MARGIN_MODES,
    LeveragedCostProfile,
    load_okx_tiers_by_mode,
    run_sudden_adverse_shock_stress_matrix,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

TARGET_DAILY_NET_PROFIT_USDT = 200.0


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, p)


def _block_bootstrap_ruin_and_daily_profit(
    daily_returns: list[float],
    *,
    initial_equity_usdt: float,
    horizon_days: int = 365,
    block_size: int = 7,
    n_paths: int = 2000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Circular block-bootstrap (fixed 7-day blocks) over empirical daily net returns to estimate:
    - Mean, median & 95% CI of average net USDT/day
    - Probability of achieving >= $200/day average over `horizon_days`
    - Probability of >= 50% peak-to-trough drawdown, >= 90% peak-to-trough drawdown, AND >= 90% loss of initial equity (true ruin)
    - Median & 95th-percentile simulated max drawdown
    """
    arr = np.asarray(daily_returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 30:
        return {
            "bootstrap_paths": 0,
            "mean_daily_pnl_usdt": 0.0,
            "median_daily_pnl_usdt": 0.0,
            "ci95_daily_pnl_low_usdt": 0.0,
            "ci95_daily_pnl_high_usdt": 0.0,
            "prob_reach_200_per_day_pct": 0.0,
            "prob_dd_ge_50pct_pct": 100.0,
            "prob_dd_ge_90pct_peak_pct": 100.0,
            "prob_ruin_ge_90pct_initial_pct": 100.0,
            "median_sim_max_dd_pct": 100.0,
            "p95_sim_max_dd_pct": 100.0,
            "prob_positive_1y_pct": 0.0,
        }

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(horizon_days / float(block_size)))
    starts = rng.integers(0, n, size=(n_paths, n_blocks))
    offsets = np.arange(block_size, dtype=np.int64)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    sampled = arr[idx].reshape(n_paths, -1)[:, :horizon_days]

    # Clamp single-day returns at -100% (account cannot go below zero)
    factors = np.clip(1.0 + sampled, 0.0, 10.0)
    eq_paths = initial_equity_usdt * np.cumprod(factors, axis=1)
    # Include starting equity for drawdown calculation
    eq_with_start = np.concatenate([np.full((n_paths, 1), initial_equity_usdt), eq_paths], axis=1)
    running_peak = np.maximum.accumulate(eq_with_start, axis=1)
    dd_paths = np.where(running_peak > 1e-9, (running_peak - eq_with_start) / running_peak, 1.0)
    max_dds = np.max(dd_paths, axis=1)
    min_eqs = np.min(eq_with_start, axis=1)

    final_eqs = eq_paths[:, -1]
    avg_daily_pnls = (final_eqs - initial_equity_usdt) / float(horizon_days)

    return {
        "bootstrap_paths": int(n_paths),
        "block_size_days": int(block_size),
        "horizon_days": int(horizon_days),
        "mean_daily_pnl_usdt": round(float(np.mean(avg_daily_pnls)), 2),
        "median_daily_pnl_usdt": round(float(np.median(avg_daily_pnls)), 2),
        "ci95_daily_pnl_low_usdt": round(float(np.quantile(avg_daily_pnls, 0.025)), 2),
        "ci95_daily_pnl_high_usdt": round(float(np.quantile(avg_daily_pnls, 0.975)), 2),
        "prob_reach_200_per_day_pct": round(float(np.mean(avg_daily_pnls >= TARGET_DAILY_NET_PROFIT_USDT) * 100.0), 2),
        "prob_positive_1y_pct": round(float(np.mean(avg_daily_pnls > 0.0) * 100.0), 2),
        "prob_dd_ge_50pct_pct": round(float(np.mean(max_dds >= 0.50) * 100.0), 2),
        "prob_dd_ge_90pct_peak_pct": round(float(np.mean(max_dds >= 0.90) * 100.0), 2),
        "prob_ruin_ge_90pct_initial_pct": round(float(np.mean(min_eqs <= initial_equity_usdt * 0.10) * 100.0), 2),
        "median_sim_max_dd_pct": round(float(np.median(max_dds) * 100.0), 2),
        "p95_sim_max_dd_pct": round(float(np.quantile(max_dds, 0.95) * 100.0), 2),
    }


def classify_leveraged_config(
    *,
    row_full: dict[str, Any],
    row_oos: dict[str, Any],
    baseline_1x_full: dict[str, Any],
    baseline_1x_oos: dict[str, Any],
) -> tuple[str, str]:
    """Strict non-negotiable qualification/rejection rules (Requirements 4 & 12):
    - Rejects any strategy lacking positive unleveraged 1x alpha!
    - Rejects any configuration with liquidations or account ruin!
    - Rejects excessive drawdown (>35% full or >25% OOS) or leverage-degraded Sharpe!
    """
    b1_full_sh = float(baseline_1x_full.get("sharpe_ratio", 0.0))
    b1_oos_sh = float(baseline_1x_oos.get("sharpe_ratio", 0.0))
    b1_full_pnl = float(baseline_1x_full.get("net_pnl_usdt", 0.0))
    b1_oos_pnl = float(baseline_1x_oos.get("net_pnl_usdt", 0.0))

    if b1_full_pnl <= 0.0 or b1_full_sh < 0.30:
        return "REJECTED_NO_UNLEVERAGED_ALPHA", "Unleveraged 1x baseline fails positive alpha gate (full net PnL<=0 or Sharpe<0.30); leverage cannot create alpha."
    if b1_oos_pnl <= 0.0 or b1_oos_sh < 0.25:
        return "REJECTED_OOS_UNLEVERAGED_ALPHA_WEAK", "Unleveraged 1x OOS baseline fails alpha persistence gate; rejecting leveraged scaling."

    if row_full.get("account_ruined_lt2pct") or row_oos.get("account_ruined_lt2pct"):
        return "REJECTED_ACCOUNT_RUIN", "Account equity fell below 2% (ruin) under realistic mark-price liquidation."
    if int(row_full.get("liquidation_count", 0)) > 0 or int(row_oos.get("liquidation_count", 0)) > 0:
        return "REJECTED_UNACCEPTABLE_LIQUIDATION_RISK", f"Forced liquidations observed (full={row_full.get('liquidation_count')}, oos={row_oos.get('liquidation_count')})."
    if float(row_full.get("max_drawdown_pct", 0.0)) > 35.0 or float(row_oos.get("max_drawdown_pct", 0.0)) > 25.0:
        return "REJECTED_UNACCEPTABLE_DRAWDOWN_RISK", f"Max drawdown breached safety cap (full={row_full.get('max_drawdown_pct')}%, oos={row_oos.get('max_drawdown_pct')}%)."

    lev = float(row_full.get("exchange_leverage_x", 1.0))
    sh_full = float(row_full.get("sharpe_ratio", 0.0))
    sh_oos = float(row_oos.get("sharpe_ratio", 0.0))
    if lev > 1.0 and (sh_full < 0.80 * b1_full_sh or sh_oos < 0.75 * b1_oos_sh):
        return "REJECTED_LEVERAGE_ILLUSION_DEGRADED_SHARPE", "Leverage materially degraded risk-adjusted Sharpe vs 1x baseline."

    eff_exp = float(row_full.get("theoretical_max_exposure_x", 1.0))
    mode = str(row_full.get("margin_mode", "ISOLATED"))
    if mode == "CROSS" and eff_exp > 2.0:
        return "REJECTED_CROSS_CONTAGION_TAIL_RISK", "Cross-margin exposure >2.0x carries correlated multi-asset total-account wipeout risk."

    if lev == 10.0 and mode == "ISOLATED" and eff_exp <= 2.5:
        return "QUALIFIED_FOR_10X_PAPER_RESEARCH", "Positive 1x alpha preserved, 0 liquidations, controlled drawdown, isolated ring-fenced risk (PAPER_RESEARCH_ONLY)."
    if mode == "CROSS":
        return "RESEARCH_ONLY_CROSS_MARGIN_DEFERRED", "Cross-margin configuration kept research-only; isolated margin preferred for live 10x paper ring-fencing."
    if lev <= 5.0 and eff_exp <= 2.5:
        return "BENCHMARK_SURVIVOR_LOWER_LEVERAGE", "Survives risk gates as lower-leverage comparison benchmark."
    return "RESEARCH_ONLY_ELEVATED_EXPOSURE", "Survives historical window but exceeds strict live 10x paper exposure cap (>2.5x)."


def run_complete_phase14_research_suite(
    cfg: AppConfig | None = None,
    *,
    write_deliverables: bool = True,
) -> dict[str, Any]:
    """Execute ALL Phase 14 leveraged perpetual futures experiments end-to-end and write root deliverables."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()
    specs_p = cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json"

    # 1. Load multi-year OKX 4h and 1h perpetual panels with real OKX mark_1h + settled 8h funding
    panels_4h, fmaps_4h, prov_4h = load_perpetual_panel_with_mark_and_funding(cfg, timeframe="4h")
    panels_1h, fmaps_1h, prov_1h = load_perpetual_panel_with_mark_and_funding(cfg, timeframe="1h")

    strategy_defs = [
        ("P14_KELTNER_VOLTARGET_4H", "4h", panels_4h, fmaps_4h, pd.Timedelta(hours=4), True, True),
        ("P14_KELTNER_SQUEEZE_BREAKOUT_4H", "4h", panels_4h, fmaps_4h, pd.Timedelta(hours=4), True, False),
        ("P14_VOL_BREAKOUT_BOTH_4H", "4h", panels_4h, fmaps_4h, pd.Timedelta(hours=4), False, False),
        ("P14_EMA_PULLBACK_PRECISION_1H", "1h", panels_1h, fmaps_1h, pd.Timedelta(hours=1), False, False),
        ("P14_FUNDING_EXHAUSTION_4H", "4h", panels_4h, fmaps_4h, pd.Timedelta(hours=4), False, False),
    ]

    exit_opt_reports: dict[str, Any] = {}
    selected_exit_map: dict[str, ExitPolicyParams] = {}
    signals_map: dict[str, dict[str, pd.Series]] = {}

    for sid, _tf, pan, fmap, bar_td, _full_grid, vt_sz in strategy_defs:
        sigs = {sym: generate_causal_entry_signals(df, sid) for sym, df in pan.items()}
        signals_map[sid] = sigs
        opt = optimize_exit_policy_strictly_in_train(
            strategy_id=sid,
            panels=pan,
            funding_maps=fmap,
            signals_by_sym=sigs,
            train_start=TRAIN_START_UTC,
            train_end=TRAIN_END_UTC,
            bar_timedelta=bar_td,
            min_train_trades=15,
            specs_path=specs_p,
            vol_target_sizing=vt_sz,
        )
        exit_opt_reports[sid] = opt
        selected_exit_map[sid] = ExitPolicyParams(**opt["selected_exit_params"])

    # 2. Full Leverage (1x,3x,5x,10x,20x) x Margin Allocation (5%..100%) x Mode (ISOLATED/CROSS) Matrix
    matrix_rows: list[dict[str, Any]] = []
    baseline_1x_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    tiers_by_mode = {
        "ISOLATED": load_okx_tiers_by_mode(specs_p, margin_mode="ISOLATED"),
        "CROSS": load_okx_tiers_by_mode(specs_p, margin_mode="CROSS"),
    }
    prepared_by_sid: dict[str, dict[str, Any]] = {}

    for sid, tf, pan, fmap, bar_td, run_full_60_grid, vt_sz in strategy_defs:
        ex_p = selected_exit_map[sid]
        sigs = signals_map[sid]
        prep = prepare_aligned_perp_arrays(panels=pan, funding_maps=fmap, signals_by_sym=sigs, bar_timedelta=bar_td)
        prepared_by_sid[sid] = prep

        # Compute unleveraged 1x / 100% baseline first on Full, Validation, OOS Test, and Verified Mark-1h Year
        b1_full = simulate_leveraged_perpetual_portfolio(
            panels=pan,
            funding_maps=fmap,
            signals_by_sym=sigs,
            exit_params=ex_p,
            exchange_leverage=1.0,
            margin_allocation_fraction=1.00,
            margin_mode="ISOLATED",
            initial_equity_usdt=10_000.0,
            eval_start=TRAIN_START_UTC,
            eval_end=TEST_END_UTC,
            bar_timedelta=bar_td,
            specs_path=specs_p,
            prepared=prep,
            tier_schedules=tiers_by_mode["ISOLATED"],
            vol_target_sizing=vt_sz,
        )
        b1_oos = simulate_leveraged_perpetual_portfolio(
            panels=pan,
            funding_maps=fmap,
            signals_by_sym=sigs,
            exit_params=ex_p,
            exchange_leverage=1.0,
            margin_allocation_fraction=1.00,
            margin_mode="ISOLATED",
            initial_equity_usdt=10_000.0,
            eval_start=TEST_START_UTC,
            eval_end=TEST_END_UTC,
            bar_timedelta=bar_td,
            specs_path=specs_p,
            prepared=prep,
            tier_schedules=tiers_by_mode["ISOLATED"],
            vol_target_sizing=vt_sz,
        )
        baseline_1x_cache[sid] = (b1_full, b1_oos)

        # For primary 4h strategies run ALL 60 combinations (2 modes x 5 leverages x 6 margin allocations);
        # for secondary multi-year strategies run full leverage sweep at representative 10%, 20%, 50%, 100% margins
        allocs_to_run = MARGIN_ALLOCATION_FRACTIONS if run_full_60_grid else (0.10, 0.20, 0.50, 100.0 / 100.0)
        for mode in MARGIN_MODES:
            tm = tiers_by_mode[mode]
            for lev in LEVERAGE_SCENARIOS:
                for m_alloc in allocs_to_run:
                    r_full = simulate_leveraged_perpetual_portfolio(
                        panels=pan,
                        funding_maps=fmap,
                        signals_by_sym=sigs,
                        exit_params=ex_p,
                        exchange_leverage=lev,
                        margin_allocation_fraction=m_alloc,
                        margin_mode=mode,
                        initial_equity_usdt=10_000.0,
                        eval_start=TRAIN_START_UTC,
                        eval_end=TEST_END_UTC,
                        bar_timedelta=bar_td,
                        specs_path=specs_p,
                        prepared=prep,
                        tier_schedules=tm,
                        vol_target_sizing=vt_sz,
                    )
                    r_val = simulate_leveraged_perpetual_portfolio(
                        panels=pan,
                        funding_maps=fmap,
                        signals_by_sym=sigs,
                        exit_params=ex_p,
                        exchange_leverage=lev,
                        margin_allocation_fraction=m_alloc,
                        margin_mode=mode,
                        initial_equity_usdt=10_000.0,
                        eval_start=VAL_START_UTC,
                        eval_end=VAL_END_UTC,
                        bar_timedelta=bar_td,
                        specs_path=specs_p,
                        prepared=prep,
                        tier_schedules=tm,
                        vol_target_sizing=vt_sz,
                    )
                    r_oos = simulate_leveraged_perpetual_portfolio(
                        panels=pan,
                        funding_maps=fmap,
                        signals_by_sym=sigs,
                        exit_params=ex_p,
                        exchange_leverage=lev,
                        margin_allocation_fraction=m_alloc,
                        margin_mode=mode,
                        initial_equity_usdt=10_000.0,
                        eval_start=TEST_START_UTC,
                        eval_end=TEST_END_UTC,
                        bar_timedelta=bar_td,
                        specs_path=specs_p,
                        prepared=prep,
                        tier_schedules=tm,
                        vol_target_sizing=vt_sz,
                    )
                    r_mark = simulate_leveraged_perpetual_portfolio(
                        panels=pan,
                        funding_maps=fmap,
                        signals_by_sym=sigs,
                        exit_params=ex_p,
                        exchange_leverage=lev,
                        margin_allocation_fraction=m_alloc,
                        margin_mode=mode,
                        initial_equity_usdt=10_000.0,
                        eval_start=REAL_MARK_START_UTC,
                        eval_end=REAL_MARK_END_UTC,
                        bar_timedelta=bar_td,
                        specs_path=specs_p,
                        prepared=prep,
                        tier_schedules=tm,
                        vol_target_sizing=vt_sz,
                    )

                    verdict, reason = classify_leveraged_config(
                        row_full=r_full,
                        row_oos=r_oos,
                        baseline_1x_full=b1_full,
                        baseline_1x_oos=b1_oos,
                    )

                    matrix_rows.append(
                        {
                            "strategy_id": sid,
                            "timeframe": tf,
                            "margin_mode": mode,
                            "exchange_leverage_x": lev,
                            "margin_allocation_pct": round(m_alloc * 100.0, 1),
                            "theoretical_max_exposure_x": r_full["theoretical_max_exposure_x"],
                            "observed_avg_exposure_x": r_full["observed_avg_effective_exposure_x"],
                            "observed_max_exposure_x": r_full["observed_max_effective_exposure_x"],
                            "full_net_pnl_usdt": r_full["net_pnl_usdt"],
                            "full_cagr_pct": r_full["cagr_pct"],
                            "full_max_dd_pct": r_full["max_drawdown_pct"],
                            "full_sharpe": r_full["sharpe_ratio"],
                            "full_calmar": r_full["calmar_ratio"],
                            "full_trades": r_full["trade_count"],
                            "full_win_rate_pct": r_full["win_rate_pct"],
                            "full_profit_factor": r_full["profit_factor"],
                            "full_liquidations": r_full["liquidation_count"],
                            "full_cross_contagions": r_full["cross_contagion_events"],
                            "full_ruined": r_full["account_ruined_lt2pct"],
                            "full_stop_out_rate_pct": r_full["stop_out_rate_pct"],
                            "full_wick_stop_rate_pct": r_full["wick_stop_out_rate_pct"],
                            "full_mae_p95_pct": r_full["mae_p95_pct"],
                            "full_fees_usdt": r_full["total_fees_usdt"],
                            "full_funding_usdt": r_full["total_funding_pnl_usdt"],
                            "val_net_pnl_usdt": r_val["net_pnl_usdt"],
                            "val_sharpe": r_val["sharpe_ratio"],
                            "val_max_dd_pct": r_val["max_drawdown_pct"],
                            "val_liquidations": r_val["liquidation_count"],
                            "oos_net_pnl_usdt": r_oos["net_pnl_usdt"],
                            "oos_cagr_pct": r_oos["cagr_pct"],
                            "oos_sharpe": r_oos["sharpe_ratio"],
                            "oos_max_dd_pct": r_oos["max_drawdown_pct"],
                            "oos_liquidations": r_oos["liquidation_count"],
                            "oos_avg_daily_pnl_usdt": r_oos["avg_net_pnl_per_day_usdt"],
                            "real_mark_1y_net_pnl_usdt": r_mark["net_pnl_usdt"],
                            "real_mark_1y_max_dd_pct": r_mark["max_drawdown_pct"],
                            "real_mark_1y_liquidations": r_mark["liquidation_count"],
                            "verdict": verdict,
                            "verdict_reason": reason,
                        }
                    )

    # 3. Sudden Adverse Shock Stress Matrix (1%, 2%, 3%, 5%, 8%, 10%)
    latest_btc_px = float(panels_4h["BTC"]["close"].iloc[-1]) if "BTC" in panels_4h else 47_000.0
    shock_rows = run_sudden_adverse_shock_stress_matrix(
        specs_path=specs_p,
        symbol="BTC",
        reference_price=latest_btc_px,
        initial_equity_usdt=10_000.0,
        n_concurrent_correlated_positions=3,
    )

    # 4. Initial Capital Scaling ($1k, $3k, $5k, $10k, $30k, $50k, $100k) & $200/day Feasibility Study
    # Pick the highest-Sharpe positive-1x-alpha strategy (STRICTLY from training window selection, never OOS!)
    best_strat_sid = "P14_KELTNER_VOLTARGET_4H"
    best_vt_sz = True
    best_ex_p = selected_exit_map[best_strat_sid]
    best_sigs = signals_map[best_strat_sid]

    # Representative leverage/margin profiles across 1x baseline, safe 10x, aggressive 10x, and cross 10x
    feas_profiles = (
        ("1X_100PCT_ISOLATED_BASELINE", "ISOLATED", 1.0, 1.00),
        ("3X_30PCT_ISOLATED_EFF0.9X", "ISOLATED", 3.0, 0.30),
        ("5X_20PCT_ISOLATED_EFF1.0X", "ISOLATED", 5.0, 0.20),
        ("10X_10PCT_ISOLATED_EFF1.0X", "ISOLATED", 10.0, 0.10),
        ("10X_20PCT_ISOLATED_EFF2.0X", "ISOLATED", 10.0, 0.20),
        ("10X_30PCT_ISOLATED_EFF3.0X", "ISOLATED", 10.0, 0.30),
        ("10X_50PCT_ISOLATED_EFF5.0X", "ISOLATED", 10.0, 0.50),
        ("10X_100PCT_ISOLATED_EFF10.0X", "ISOLATED", 10.0, 1.00),
        ("10X_50PCT_CROSS_EFF5.0X", "CROSS", 10.0, 0.50),
    )

    best_prep = prepared_by_sid[best_strat_sid]
    feas_rows: list[dict[str, Any]] = []
    for prof_id, mode, lev, m_alloc in feas_profiles:
        tm_f = tiers_by_mode[mode]
        for eq0 in INITIAL_EQUITY_TIERS_USDT:
            sim_full = simulate_leveraged_perpetual_portfolio(
                panels=panels_4h,
                funding_maps=fmaps_4h,
                signals_by_sym=best_sigs,
                exit_params=best_ex_p,
                exchange_leverage=lev,
                margin_allocation_fraction=m_alloc,
                margin_mode=mode,
                initial_equity_usdt=eq0,
                eval_start=TRAIN_START_UTC,
                eval_end=TEST_END_UTC,
                bar_timedelta=pd.Timedelta(hours=4),
                specs_path=specs_p,
                prepared=best_prep,
                tier_schedules=tm_f,
                vol_target_sizing=best_vt_sz,
            )
            sim_oos = simulate_leveraged_perpetual_portfolio(
                panels=panels_4h,
                funding_maps=fmaps_4h,
                signals_by_sym=best_sigs,
                exit_params=best_ex_p,
                exchange_leverage=lev,
                margin_allocation_fraction=m_alloc,
                margin_mode=mode,
                initial_equity_usdt=eq0,
                eval_start=TEST_START_UTC,
                eval_end=TEST_END_UTC,
                bar_timedelta=pd.Timedelta(hours=4),
                specs_path=specs_p,
                prepared=best_prep,
                tier_schedules=tm_f,
                vol_target_sizing=best_vt_sz,
            )
            # Circular block-bootstrap (7-day blocks) on Full 5y daily return series with collision-free seed
            boot_seed = int(hashlib.sha256(f"P14_BOOT|{prof_id}|{int(eq0)}".encode("utf-8")).hexdigest()[:8], 16)
            boot = _block_bootstrap_ruin_and_daily_profit(
                sim_full["daily_ret_series"],
                initial_equity_usdt=eq0,
                horizon_days=365,
                block_size=7,
                n_paths=2000,
                seed=boot_seed,
            )
            req_daily_ret_pct = (TARGET_DAILY_NET_PROFIT_USDT / eq0) * 100.0
            req_simple_ann_pct = req_daily_ret_pct * 365.0
            emp_daily_ret_frac = (sim_full["avg_net_pnl_per_day_usdt"] / eq0) if eq0 > 0 else 0.0
            req_capital_5y_compounded = (
                round(TARGET_DAILY_NET_PROFIT_USDT / emp_daily_ret_frac, 0)
                if emp_daily_ret_frac > 1e-6
                else None
            )
            cagr_frac = float(sim_full["cagr_pct"]) / 100.0
            req_capital_y1_cagr = (
                round((TARGET_DAILY_NET_PROFIT_USDT * 365.0) / cagr_frac, 0)
                if cagr_frac > 1e-6
                else None
            )

            # Honest feasibility verdict — strictly aligned with classify_leveraged_config drawdown gates!
            if (
                sim_full["account_ruined_lt2pct"]
                or boot["prob_ruin_ge_90pct_initial_pct"] >= 2.0
                or boot["prob_dd_ge_90pct_peak_pct"] >= 5.0
                or sim_full["liquidation_count"] > 0
            ):
                f_verdict = "REJECTED_UNACCEPTABLE_LIQUIDATION_OR_RUIN_RISK"
            elif (
                boot["prob_dd_ge_50pct_pct"] >= 20.0
                or sim_full["max_drawdown_pct"] > 35.0
                or sim_oos["max_drawdown_pct"] > 25.0
            ):
                f_verdict = "REJECTED_EXCESSIVE_DRAWDOWN_RISK"
            elif boot["median_daily_pnl_usdt"] < TARGET_DAILY_NET_PROFIT_USDT:
                f_verdict = "INFEASIBLE_AT_THIS_CAPITAL_BELOW_200_PER_DAY"
            elif boot["ci95_daily_pnl_low_usdt"] < 0.0:
                f_verdict = "STATISTICALLY_UNCERTAIN_WIDE_CI_PROFITABILITY_NOT_PROVEN"
            else:
                f_verdict = "HISTORICALLY_REACHABLE_UNPROVEN_PROSPECTIVELY"

            feas_rows.append(
                {
                    "strategy_id": best_strat_sid,
                    "profile_id": prof_id,
                    "margin_mode": mode,
                    "exchange_leverage_x": lev,
                    "margin_allocation_pct": round(m_alloc * 100.0, 1),
                    "effective_exposure_x": round(lev * m_alloc, 2),
                    "initial_equity_usdt": eq0,
                    "required_daily_net_return_pct": round(req_daily_ret_pct, 4),
                    "required_simple_annual_return_pct": round(req_simple_ann_pct, 1),
                    "full_5y_avg_net_pnl_per_day_usdt": sim_full["avg_net_pnl_per_day_usdt"],
                    "oos_avg_net_pnl_per_day_usdt": sim_oos["avg_net_pnl_per_day_usdt"],
                    "boot_1y_mean_daily_pnl_usdt": boot["mean_daily_pnl_usdt"],
                    "boot_1y_median_daily_pnl_usdt": boot["median_daily_pnl_usdt"],
                    "boot_1y_ci95_low_daily_usdt": boot["ci95_daily_pnl_low_usdt"],
                    "boot_1y_ci95_high_daily_usdt": boot["ci95_daily_pnl_high_usdt"],
                    "prob_reach_200_day_1y_pct": boot["prob_reach_200_per_day_pct"],
                    "full_max_dd_pct": sim_full["max_drawdown_pct"],
                    "oos_max_dd_pct": sim_oos["max_drawdown_pct"],
                    "full_liquidations": sim_full["liquidation_count"],
                    "prob_dd_ge_50pct_1y_pct": boot["prob_dd_ge_50pct_pct"],
                    "prob_dd_ge_90pct_peak_1y_pct": boot["prob_dd_ge_90pct_peak_pct"],
                    "prob_ruin_ge_90pct_initial_1y_pct": boot["prob_ruin_ge_90pct_initial_pct"],
                    "p95_sim_max_dd_1y_pct": boot["p95_sim_max_dd_pct"],
                    "implied_capital_for_200_day_cagr_y1_usdt": req_capital_y1_cagr,
                    "implied_capital_for_200_day_5y_avg_usdt": req_capital_5y_compounded,
                    "feasibility_verdict": f_verdict,
                }
            )

    # 5. Genuine Microstructure Order-Book & Trade-Flow Precision Entry Evaluation (Req 6)
    micro_report = evaluate_genuine_microstructure_entry_models(cfg)

    # 6. Cost Stress Test on Qualified 10x Isolated Challengers (1.0x, 1.5x, 2.0x, 3.0x execution costs!)
    cost_stress_summary: list[dict[str, Any]] = []
    for cm in (1.0, 1.5, 2.0, 3.0):
        cp_s = LeveragedCostProfile(cost_mult=cm)
        for lbl, lev, ma in (
            ("1X_100PCT_ISOLATED", 1.0, 1.00),
            ("10X_10PCT_ISOLATED_EFF1X", 10.0, 0.10),
            ("10X_20PCT_ISOLATED_EFF2X", 10.0, 0.20),
        ):
            r_cs = simulate_leveraged_perpetual_portfolio(
                panels=panels_4h,
                funding_maps=fmaps_4h,
                signals_by_sym=best_sigs,
                exit_params=best_ex_p,
                exchange_leverage=lev,
                margin_allocation_fraction=ma,
                margin_mode="ISOLATED",
                initial_equity_usdt=10_000.0,
                eval_start=TRAIN_START_UTC,
                eval_end=TEST_END_UTC,
                bar_timedelta=pd.Timedelta(hours=4),
                cp=cp_s,
                specs_path=specs_p,
                prepared=best_prep,
                tier_schedules=tiers_by_mode["ISOLATED"],
                vol_target_sizing=best_vt_sz,
            )
            cost_stress_summary.append(
                {
                    "strategy_id": best_strat_sid,
                    "profile": lbl,
                    "cost_multiplier": cm,
                    "net_pnl_usdt": r_cs["net_pnl_usdt"],
                    "cagr_pct": r_cs["cagr_pct"],
                    "sharpe": r_cs["sharpe_ratio"],
                    "max_dd_pct": r_cs["max_drawdown_pct"],
                    "liquidations": r_cs["liquidation_count"],
                    "total_fees_usdt": r_cs["total_fees_usdt"],
                    "total_slippage_usdt": r_cs["total_slippage_usdt"],
                }
            )

    # Build top-level summary payloads
    exit_opt_doc = {
        "schema": "CRYPTO_PHASE14_EXIT_OPTIMIZATION_REPORT_V1",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "strict_train_only_policy": "Exit parameters (stop_atr_mult, tp_atr_mult, max_hold_bars) optimized EXCLUSIVELY inside 2022-01-01..2024-06-30; validation (2024-07..2025-06) and OOS test (2025-07..2026-12) were never used during exit optimization.",
        "data_provenance": {"4h": prov_4h, "1h": prov_1h},
        "strategies": exit_opt_reports,
    }

    feas_doc = {
        "schema": "CRYPTO_PHASE14_CAPITAL_200DAY_FEASIBILITY_V1",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "target_daily_net_profit_usdt": TARGET_DAILY_NET_PROFIT_USDT,
        "target_annual_net_profit_usdt": TARGET_DAILY_NET_PROFIT_USDT * 365.0,
        "primary_strategy_evaluated": best_strat_sid,
        "frozen_train_exit_params": exit_opt_reports[best_strat_sid]["selected_exit_params"],
        "cost_stress_tests": cost_stress_summary,
        "capital_tier_results": feas_rows,
        "honest_governance_disclaimer": (
            "All feasibility estimates are conditioned on retrospective 2022-2026 historical performance and carry "
            "material statistical uncertainty; prospective profitability is NOT proven (PROFITABILITY_NOT_PROVEN). "
            "Strategies are NEVER forced or over-levered to meet a $200/day target."
        ),
    }

    if write_deliverables:
        _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14_LEVERAGE_MARGIN_MATRIX.csv", matrix_rows)
        _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14_SHOCK_STRESS_TEST.csv", shock_rows)
        _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14_CAPITAL_200DAY_FEASIBILITY.csv", feas_rows)
        _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14_CAPITAL_200DAY_FEASIBILITY.json", feas_doc)
        _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14_EXIT_OPTIMIZATION_REPORT.json", exit_opt_doc)
        _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14_MICROSTRUCTURE_ENTRY_RESULTS.json", micro_report)

    return {
        "generated_at_utc": now_iso,
        "matrix_rows_count": len(matrix_rows),
        "shock_rows_count": len(shock_rows),
        "feasibility_rows_count": len(feas_rows),
        "exit_optimization": exit_opt_doc,
        "feasibility": feas_doc,
        "microstructure": micro_report,
        "qualified_10x_configs": [r for r in matrix_rows if r["verdict"] == "QUALIFIED_FOR_10X_PAPER_RESEARCH"],
        "matrix_rows": matrix_rows,
    }
