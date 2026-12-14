"""Tests for exact OKX liquidation math, transaction costs, 1-bar execution delay, and honest OOS rejection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.backtest.engine import BacktestConfig, run_portfolio_backtest
from crypto_assistant_v1.backtest.margin import (
    compute_isolated_liquidation_price,
    load_okx_mmr_tiers,
    lookup_position_tier,
)
from crypto_assistant_v1.backtest.metrics import evaluate_backtest_metrics
from crypto_assistant_v1.safety import PROJECT_ROOT


def test_exact_isolated_liquidation_price_algebra() -> None:
    """Verify equity at liquidation price equals exact maintenance margin + liquidation fee."""
    entry = 100_000.0
    lev = 5.0
    mmr = 0.004
    liq_fee = 0.0005

    # LONG check: IM + (P_liq - entry) == P_liq * (mmr + liq_fee) (per 1 BTC)
    p_liq_long = compute_isolated_liquidation_price("LONG", entry, lev, mmr, liq_fee)
    im = entry / lev
    equity_at_liq = im + (p_liq_long - entry)
    required_mm = p_liq_long * (mmr + liq_fee)
    assert equity_at_liq == pytest.approx(required_mm, rel=1e-9)

    # SHORT check: IM + (entry - P_liq) == P_liq * (mmr + liq_fee)
    p_liq_short = compute_isolated_liquidation_price("SHORT", entry, lev, mmr, liq_fee)
    equity_short = im + (entry - p_liq_short)
    required_mm_short = p_liq_short * (mmr + liq_fee)
    assert equity_short == pytest.approx(required_mm_short, rel=1e-9)

    # Paying negative funding moves liquidation price closer to entry (more dangerous)
    p_liq_after_funding = compute_isolated_liquidation_price(
        "LONG", entry, lev, mmr, liq_fee, net_funding_cashflow_rate=-0.02
    )
    assert p_liq_after_funding > p_liq_long


def test_backtest_execution_delay_liquidation_and_rejection() -> None:
    """Verify signal at bar t enters at bar t+1 open, 20x flash crash liquidates, and losing strategy is rejected."""
    ts = pd.date_range("2026-06-01", periods=60, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * 60,
            "high": [100.5] * 60,
            "low": [99.5] * 60,
            "close": [100.0] * 60,
            "volume": [10_000.0] * 60,
            "vol_quote": [1_000_000.0] * 60,
            "funding_rate": [0.0001] * 60,
            "rv_24": [0.5] * 60,
            "vol_regime": ["NORMAL_VOL"] * 60,
            "ret_168": [0.0] * 60,
            "action": ["NO_ACTION"] * 60,
            "tp_dist": [0.10] * 60,
            "sl_dist": [0.08] * 60,
            "decision_calibrated_prob": [0.55] * 60,
            "decision_net_ev": [0.002] * 60,
        }
    )
    # Signal emitted at bar 5 close -> MUST fill at bar 6 open (102.0), NOT bar 5 close (100.0)!
    df.loc[5, "action"] = "LONG"
    df.loc[6, "open"] = 102.0
    # Flash crash on bar 7 to 90.0 (-11.8% from 102) -> MUST liquidate 20x long BEFORE 8% SL check? Wait: at 20x liq is ~4.5% drop (~97.4), above 8% SL (~93.8)!
    df.loc[7, "low"] = 90.0
    df.loc[7, "close"] = 91.0

    bt = run_portfolio_backtest(
        {"BTC": df},
        BacktestConfig(
            initial_capital_usdt=10_000.0,
            market_type="perp",
            leverage=20.0,
            horizon_bars=12,
            is_stress_test_unauthorized=True,
            cost_params=CostParameters(market_type="perp"),
        ),
    )
    assert len(bt["trades"]) == 1
    tr = bt["trades"][0]
    assert tr["entry_time_utc"] == ts[6].isoformat()
    assert tr["entry_price_fill"] >= 102.0  # Entered at bar 6 open + slippage
    assert tr["exit_reason"] == "LIQUIDATION"
    assert bt["summary_raw"]["liquidation_count"] == 1

    metrics = evaluate_backtest_metrics(bt, bootstrap_iterations=200)
    assert metrics["oos_strategy_verdict"] == "REJECTED_OOS"
    assert metrics["target_200_usdt_daily_evaluation"]["implied_min_capital_point_estimate_usdt"] is None


def test_transaction_cost_liquidity_cap() -> None:
    cm = TransactionCostModel(CostParameters(max_bar_volume_participation=0.02))
    assert cm.cap_notional_by_liquidity(1_000_000.0, 10_000_000.0) == pytest.approx(200_000.0)
    assert cm.funding_cashflow_usdt("LONG", 10_000.0, 0.0001) == pytest.approx(-1.0)
    assert cm.funding_cashflow_usdt("SHORT", 10_000.0, 0.0001) == pytest.approx(1.0)


def test_okx_contract_denominated_position_tier_lookup() -> None:
    """Regression test (Auditor A Finding #2): exact contract-based OKX tier lookup at live prices."""
    tiers = load_okx_mmr_tiers(PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json")
    # BTC ctVal=0.01: $600k @ $48,000 = 12.5 BTC = 1,250 contracts > Tier-1 cap (1,000) -> Tier-2 MMR 0.0050
    t_btc, cnt_btc = lookup_position_tier("BTC", 600_000.0, 48_000.0, tiers)
    assert cnt_btc == pytest.approx(1250.0, rel=1e-6)
    assert t_btc.mmr == pytest.approx(0.005, rel=1e-6)
    # SOL ctVal=1.0: $350k @ $57.8 = 6,055 contracts > Tier-1 cap (5,000) -> Tier-2 MMR 0.0050
    t_sol, cnt_sol = lookup_position_tier("SOL", 350_000.0, 57.8, tiers)
    assert cnt_sol > 5000.0
    assert t_sol.mmr >= 0.005


def test_standard_sortino_and_geometric_return_consistency() -> None:
    """Regression test (Auditor A Finding #12 & B #14): Sortino divides by N (all days) and reports geom return."""
    dates = pd.date_range("2026-01-01", periods=10, freq="D", tz="UTC")
    # 8 positive days (+1%), 2 negative days (-1%)
    rets = np.array([0.01] * 8 + [-0.01] * 2)
    eq = 10_000.0 * np.cumprod(1.0 + rets)
    prev_eq = np.insert(eq[:-1], 0, 10_000.0)
    daily_df = pd.DataFrame({"date_utc": dates, "equity_usdt": eq, "daily_pnl_usdt": eq - prev_eq, "daily_return": rets})
    res = evaluate_backtest_metrics(
        {
            "trades": [],
            "daily_equity": daily_df,
            "summary_raw": {
                "market_type": "perp",
                "leverage": 1.0,
                "is_stress_test_unauthorized": False,
                "initial_capital_usdt": 10_000.0,
                "final_equity_usdt": float(eq[-1]),
                "total_fees_usdt": 0.0,
                "total_slippage_usdt": 0.0,
                "total_funding_pnl_usdt": 0.0,
                "liquidation_count": 0,
                "liquidity_capped_entries": 0,
            },
        },
        bootstrap_iterations=100,
    )
    expected_down_sd = np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2))
    expected_sortino = (np.mean(rets) / expected_down_sd) * np.sqrt(365.0)
    assert res["sortino_ratio"] == pytest.approx(expected_sortino, abs=0.01)
    expected_geom_bps = ((eq[-1] / 10_000.0) ** (1.0 / 10.0) - 1.0) * 10000.0
    assert res["geom_daily_return_bps"] == pytest.approx(expected_geom_bps, abs=0.01)
