"""Phase 14 Addendum — Comprehensive Regression Suite for 10x Leveraged Perpetual Futures Research.

Covers ALL quantitative, operational, isolation, and WeChat UX requirements:
1. OKX isolated & cross 99-tier margin loading (`okx_instrument_specs.json`), exact fixed-point
   isolated liquidation price algebra with engine default `LeveragedCostProfile().liq_fee_rate`
   (`5 bps`), funding impact on liquidation distance, and cross-margin collateral contagion.
2. Strict distinction between exchange leverage (`10x`) and effective portfolio exposure (`1.0x`),
   plus symmetric CROSS vs ISOLATED intrabar stop-loss / liquidation precedence.
3. Exact bar-close 8h funding settlement causality (intrabar exits do NOT pay future bar-close
   funding; surviving positions DO).
4. Sudden adverse price shock stress matrix (all 360 rows satisfy exact capital conservation
   `post_shock_equity - initial_equity == net_pnl_impact`, `net_pnl_impact >= -initial_equity`,
   and identical ISOLATED vs CROSS liquidation distance at 100% margin).
5. Zero look-ahead bias across ALL 6 entry signal generators (future-bar mutation invariance),
   train-only exit policy optimization (`test_window_touched_during_optimization == False`), and
   ruined/losing account Sharpe never positive.
6. End-to-end `run_phase14_10x_live_paper_cycle` lifecycle (strictly isolated via
   `AppConfig(artifacts_dir_override=...)`): forward-only inception, idempotency, open -> funding ->
   exact MTM accounting identity (`realized + unrealized == total_mtm`, including negative-funding
   edge case) -> close, staleness fail-closed -> watchdog detection, DB-level immutability triggers
   (checking `tbl_name` + `RAISE(ABORT`), SHA-256 hash chain, and zero root preregistration mutation.
7. Separate bilingual Phase 14 leveraged WeChat daily summary rendering (both open & flat paths,
   exact `~9.56%` buffer, zero raw internal IDs) and strictly isolated dispatch (dry-run + mocked
   live API via `AppConfig(artifacts_dir_override=...)`, asserting ZERO writes to production
   `artifacts/notifications/wechat_serverchan.db`).
8. Strict Phase 13D baseline preservation (9/9 frozen V1 models, 7/7 contracts, 10/10 existing
   ledgers untouched & PASS).
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import AppConfig
from crypto_assistant_v1.notifications.bilingual_ux import (
    BILINGUAL_DISCLAIMER,
    render_bilingual_phase14_leveraged_daily_summary,
)
from crypto_assistant_v1.notifications.wechat_serverchan import (
    CATEGORY_PRIORITY,
    dispatch_phase14_leveraged_daily_summary,
)
from crypto_assistant_v1.phase13b.annual_reselection import verify_all_ten_ledgers_readonly
from crypto_assistant_v1.phase13b.challengers import _compute_atr
from crypto_assistant_v1.phase13d.parameter_freeze import verify_prospective_parameter_freeze
from crypto_assistant_v1.phase14 import live_10x_paper_engine as live_p14
from crypto_assistant_v1.phase14.entry_and_exit_models import (
    ExitPolicyParams,
    generate_causal_entry_signals,
    optimize_exit_policy_strictly_in_train,
    prepare_aligned_perp_arrays,
    simulate_leveraged_perpetual_portfolio,
)
from crypto_assistant_v1.phase14.leveraged_margin_engine import (
    LeveragedCostProfile,
    OpenLeveragedPosition,
    compute_cross_portfolio_margin_status,
    compute_cross_position_est_liq_price,
    compute_effective_exposure,
    compute_exact_isolated_liq_price,
    load_okx_tiers_by_mode,
    run_sudden_adverse_shock_stress_matrix,
)
from crypto_assistant_v1.phase14.live_10x_paper_engine import (
    Phase14LeveragedPaperLedger,
    _init_live_portfolio_state,
    _recompute_live_mtm,
    ensure_phase14_preregistration,
    run_phase14_10x_live_paper_cycle,
)
from crypto_assistant_v1.safety import PROJECT_ROOT
from scripts.run_phase9_ops_watchdog import _check_live_status_freshness


def _make_synthetic_ohlcv(n: int = 450, seed: int = 42, drift: float = 0.0005, start: str = "2023-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq="4h", tz="UTC")
    rets = rng.normal(drift, 0.015, size=n)
    close = 30000.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 30000.0
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.012, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.012, size=n))
    vol = rng.uniform(500.0, 2000.0, size=n)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "mark_open": open_,
            "mark_high": high,
            "mark_low": low,
            "mark_close": close,
            "has_real_okx_mark": np.zeros(n, dtype=bool),
            "settled_funding_8h": rng.normal(0.0001, 0.0003, size=n),
            "perp_taker_delta": rng.normal(0.0, 100.0, size=n),
            "spot_taker_delta": rng.normal(0.0, 80.0, size=n),
            "perp_cvd": np.cumsum(rng.normal(0.0, 100.0, size=n)),
            "imbalance_top5": rng.uniform(-0.8, 0.8, size=n),
            "imbalance_top20": rng.uniform(-0.8, 0.8, size=n),
            "spread_bps": rng.uniform(0.1, 3.0, size=n),
            "taker_delta": rng.normal(0.0, 50.0, size=n),
            "rolling_24_cvd": rng.normal(0.0, 200.0, size=n),
        }
    )
    df["atr_14"] = _compute_atr(df, 14)
    df["ema_20"] = df["close"].ewm(span=20, adjust=False, min_periods=20).mean()
    df["ema_50"] = df["close"].ewm(span=50, adjust=False, min_periods=50).mean()
    df["ema_200"] = df["close"].ewm(span=200, adjust=False, min_periods=120).mean()
    return df


def _make_open_pos(
    *,
    symbol: str,
    side: str,
    entry_px: float,
    qty: float,
    lev: float,
    alloc_margin: float,
    mode: str = "ISOLATED",
) -> OpenLeveragedPosition:
    return OpenLeveragedPosition(
        trade_id=f"T_{symbol}_{side}",
        symbol=symbol,
        side=side,
        side_sign=1 if side == "LONG" else -1,
        opened_at_utc="2026-01-01T00:00:00Z",
        entry_ref_price=entry_px,
        entry_fill_price=entry_px,
        qty_base=qty,
        entry_notional_usdt=abs(qty * entry_px),
        exchange_leverage=lev,
        allocated_margin_usdt=alloc_margin,
        isolated_collateral_usdt=alloc_margin,
        entry_fee_usdt=abs(qty * entry_px) * 0.0005,
        entry_slippage_usdt=0.0,
        stop_loss=None,
        take_profit=None,
        max_hold_bars=24,
        margin_mode=mode,
    )


def test_okx_isolated_and_cross_tiers_and_liquidation_algebra() -> None:
    specs_path = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"
    cp = LeveragedCostProfile()
    assert cp.liq_fee_rate == pytest.approx(0.0005)
    assert cp.entry_slip_rate == pytest.approx(0.0004)
    assert cp.stop_slip_rate == pytest.approx(0.0010)

    iso_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="ISOLATED")
    cross_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="CROSS")
    assert len(iso_tiers["BTC"].tiers) == 99
    assert len(cross_tiers["BTC"].tiers) == 99
    assert iso_tiers["BTC"].ct_val == pytest.approx(0.01)

    # 10x LONG BTC @ $50,000, $1,000 isolated margin => $10,000 notional (0.2 BTC)
    # Tier 1 mmr=0.004, engine default liq_fee=0.0005 => isolated liq distance ~9.59% ($45,203.52)
    liq_long, mmr_long, _ = compute_exact_isolated_liq_price(
        symbol="BTC",
        side="LONG",
        entry_fill_price=50_000.0,
        qty_base=0.2,
        isolated_collateral_usdt=1_000.0,
        liq_fee_rate=cp.liq_fee_rate,
        tier_schedules=iso_tiers,
    )
    assert 45_150.0 < liq_long < 45_250.0
    assert mmr_long == pytest.approx(0.004)

    # Negative funding drains isolated collateral -> raises LONG liquidation price closer to entry!
    liq_long_after_funding, _, _ = compute_exact_isolated_liq_price(
        symbol="BTC",
        side="LONG",
        entry_fill_price=50_000.0,
        qty_base=0.2,
        isolated_collateral_usdt=850.0,
        liq_fee_rate=cp.liq_fee_rate,
        tier_schedules=iso_tiers,
    )
    assert liq_long_after_funding > liq_long

    # 20x SHORT BTC @ $50,000, $500 isolated margin => $10,000 notional -> liq distance ~4.53% above entry (~$52,265)
    liq_short_20x, _, _ = compute_exact_isolated_liq_price(
        symbol="BTC",
        side="SHORT",
        entry_fill_price=50_000.0,
        qty_base=0.2,
        isolated_collateral_usdt=500.0,
        liq_fee_rate=cp.liq_fee_rate,
        tier_schedules=iso_tiers,
    )
    assert 52_200.0 < liq_short_20x < 52_350.0


def test_exchange_leverage_distinct_from_effective_exposure_and_cross_contagion() -> None:
    specs_path = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"
    cp = LeveragedCostProfile()
    cross_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="CROSS")

    # 10x exchange leverage with 10% margin allocation ($1,000 of $10,000 equity) = 1.0x effective exposure!
    pos_btc = _make_open_pos(symbol="BTC", side="LONG", entry_px=50_000.0, qty=0.2, lev=10.0, alloc_margin=1_000.0, mode="ISOLATED")
    eff = compute_effective_exposure({"BTC": pos_btc}, {"BTC": 50_000.0}, equity_usdt=10_000.0)
    assert eff == pytest.approx(1.0)

    # Cross-margin collateral contagion test: ETH drops -19.5% while BTC is FLAT -> breaches cross maint & liquidates BOTH
    pos_btc_c = _make_open_pos(symbol="BTC", side="LONG", entry_px=50_000.0, qty=1.0, lev=10.0, alloc_margin=5_000.0, mode="CROSS")
    pos_eth_c = _make_open_pos(symbol="ETH", side="LONG", entry_px=2_000.0, qty=25.0, lev=10.0, alloc_margin=5_000.0, mode="CROSS")
    status = compute_cross_portfolio_margin_status(
        wallet_balance_usdt=10_000.0,
        positions={"BTC": pos_btc_c, "ETH": pos_eth_c},
        mark_prices={"BTC": 50_000.0, "ETH": 1_610.0},
        liq_fee_rate=cp.liq_fee_rate,
        cross_tiers=cross_tiers,
    )
    assert status["breached"] is True
    assert status["cross_equity_usdt"] <= status["total_maint_req_usdt"]

    est_liq_btc, mmr_btc = compute_cross_position_est_liq_price(
        symbol="BTC",
        side="LONG",
        entry_fill_price=50_000.0,
        qty_base=1.0,
        wallet_balance_usdt=10_000.0,
        other_positions_upnl_usdt=0.0,
        other_positions_maint_usdt=225.0,
        liq_fee_rate=cp.liq_fee_rate,
        cross_tiers=cross_tiers,
    )
    assert 40_000.0 < est_liq_btc < 41_000.0
    assert mmr_btc > 0.0


def test_cross_vs_isolated_stop_precedence_and_bar_close_funding_causality() -> None:
    """Auditor A BLOCKING-2 & BLOCKING-4 regression checks:
    1. Single-asset 10x/100% LONG (`open=100, low=80, sl=95.5, liq=90.44`) must execute stop-loss
       identically in BOTH ISOLATED and CROSS modes (0 liquidations in both!).
    2. An intrabar stop-loss exit MUST NOT be charged future end-of-bar 8h funding at `bar_close`;
       a surviving position held across `bar_close` MUST settle that funding!
    """
    specs_path = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=5, freq="4h", tz="UTC")
    # Bar 0: signal=+1 at close=100; Bar 1: enters at open=100; Bar 2 (08:00..12:00): open=100, low=80 -> hits SL=95.5
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [100.5, 100.5, 100.5, 100.5, 100.5],
            "low": [99.5, 99.5, 80.0, 99.5, 99.5],
            "close": [100.0, 100.0, 99.0, 100.0, 100.0],
            "volume": [1000.0] * 5,
            "mark_open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "mark_high": [100.5, 100.5, 100.5, 100.5, 100.5],
            "mark_low": [99.5, 99.5, 80.0, 99.5, 99.5],
            "mark_close": [100.0, 100.0, 99.0, 100.0, 100.0],
            "atr_14": [10.0] * 5,
            "vol_scale": [1.0] * 5,
        }
    )
    sig = pd.Series([1, 0, 0, 0, 0], index=df.index, dtype=np.int8)
    # Huge funding spike right at bar 2 close (2026-01-01T12:00:00Z) — intrabar SL on bar 2 must NOT pay it!
    fmap = {"BTC": {pd.Timestamp("2026-01-01T12:00:00Z"): 0.01}}
    exit_p = ExitPolicyParams(stop_atr_mult=2.5, tp_atr_mult=6.0, max_hold_bars=24, trailing_stop=False, hard_stop_cap_pct=0.045)

    sim_iso = simulate_leveraged_perpetual_portfolio(
        panels={"BTC": df},
        funding_maps=fmap,
        signals_by_sym={"BTC": sig},
        exit_params=exit_p,
        exchange_leverage=10.0,
        margin_allocation_fraction=1.0,
        margin_mode="ISOLATED",
        initial_equity_usdt=10_000.0,
        bar_timedelta=pd.Timedelta(hours=4),
        specs_path=specs_path,
    )
    sim_cross = simulate_leveraged_perpetual_portfolio(
        panels={"BTC": df},
        funding_maps=fmap,
        signals_by_sym={"BTC": sig},
        exit_params=exit_p,
        exchange_leverage=10.0,
        margin_allocation_fraction=1.0,
        margin_mode="CROSS",
        initial_equity_usdt=10_000.0,
        bar_timedelta=pd.Timedelta(hours=4),
        specs_path=specs_path,
    )
    assert sim_iso["liquidation_count"] == 0
    assert sim_cross["liquidation_count"] == 0
    assert sim_iso["final_equity_usdt"] == pytest.approx(sim_cross["final_equity_usdt"], abs=0.05)
    # Intrabar stop-out on bar 2 exited BEFORE 12:00 UTC bar-close funding -> 0 funding paid!
    assert sim_iso["total_funding_pnl_usdt"] == pytest.approx(0.0, abs=1e-6)
    assert sim_cross["total_funding_pnl_usdt"] == pytest.approx(0.0, abs=1e-6)

    # Now keep bar 2 calm (low=99.5) so position SURVIVES across 12:00 UTC bar close -> MUST pay negative funding!
    df_hold = df.copy()
    df_hold.loc[2, ["low", "mark_low"]] = 99.5
    sim_hold = simulate_leveraged_perpetual_portfolio(
        panels={"BTC": df_hold},
        funding_maps=fmap,
        signals_by_sym={"BTC": sig},
        exit_params=exit_p,
        exchange_leverage=10.0,
        margin_allocation_fraction=0.10,
        margin_mode="ISOLATED",
        initial_equity_usdt=10_000.0,
        bar_timedelta=pd.Timedelta(hours=4),
        specs_path=specs_path,
    )
    assert sim_hold["total_funding_pnl_usdt"] < -90.0


def test_sudden_adverse_shock_stress_matrix_capital_conservation_and_symmetry() -> None:
    specs_path = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"
    rows = run_sudden_adverse_shock_stress_matrix(
        specs_path=specs_path,
        symbol="BTC",
        reference_price=47_000.0,
        initial_equity_usdt=10_000.0,
        n_concurrent_correlated_positions=3,
    )
    assert len(rows) == 360
    # Exact capital conservation across EVERY SINGLE ROW (zero -$10,050 / -$10,100 over-loss bugs!)
    for r in rows:
        assert r["post_shock_equity_usdt"] >= 0.0
        assert r["net_pnl_impact_usdt"] >= -r["initial_equity_usdt"] - 1e-6
        assert r["post_shock_equity_usdt"] - r["initial_equity_usdt"] == pytest.approx(r["net_pnl_impact_usdt"], abs=0.02)

    by_key = {
        (r["margin_mode"], float(r["exchange_leverage_x"]), float(r["margin_allocation_pct"]), float(r["adverse_shock_pct"])): r
        for r in rows
    }
    # At 100% margin allocation, ISOLATED and CROSS have identical liquidation distance!
    for lev in (1.0, 3.0, 5.0, 10.0, 20.0):
        assert by_key[("ISOLATED", lev, 100.0, 10.0)]["liquidation_distance_pct"] == pytest.approx(
            by_key[("CROSS", lev, 100.0, 10.0)]["liquidation_distance_pct"], abs=0.01
        )
    assert by_key[("ISOLATED", 20.0, 100.0, 5.0)]["liquidated"] is True
    assert by_key[("CROSS", 10.0, 100.0, 10.0)]["equity_drawdown_pct"] == pytest.approx(100.0)
    assert by_key[("ISOLATED", 10.0, 10.0, 10.0)]["equity_drawdown_pct"] <= 10.5
    assert by_key[("ISOLATED", 10.0, 10.0, 10.0)]["post_shock_equity_usdt"] >= 8_950.0


def test_zero_lookahead_all_six_strategies_train_only_opt_and_ruined_sharpe() -> None:
    df = _make_synthetic_ohlcv(n=450, seed=101)
    cutoff = 300
    df_mut = df.copy()
    df_mut.loc[cutoff + 1 :, ["open", "high", "low", "close", "settled_funding_8h", "perp_taker_delta", "spot_taker_delta"]] *= 5.0

    # Verify ALL 7 entry signal generators strictly causal under future mutation!
    for sid in (
        "P14_KELTNER_VOLTARGET_4H",
        "P14_KELTNER_SQUEEZE_BREAKOUT_4H",
        "P14_VOL_BREAKOUT_BOTH_4H",
        "P14_EMA_PULLBACK_PRECISION_1H",
        "P14_FUNDING_EXHAUSTION_4H",
        "P14_TAKER_FLOW_CVD_PRECISION_1H",
        "P14_L2_ORDERBOOK_FLOW_PRECISION_5M",
    ):
        s_orig = generate_causal_entry_signals(df, sid)
        s_mut = generate_causal_entry_signals(df_mut, sid)
        pd.testing.assert_series_equal(s_orig.iloc[: cutoff + 1], s_mut.iloc[: cutoff + 1], check_names=False)

    specs_path = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"
    iso_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="ISOLATED")
    bars = {
        "BTC": _make_synthetic_ohlcv(n=450, seed=1),
        "ETH": _make_synthetic_ohlcv(n=450, seed=2),
        "SOL": _make_synthetic_ohlcv(n=450, seed=3),
    }
    sigs = {sym: generate_causal_entry_signals(d, "P14_KELTNER_VOLTARGET_4H") for sym, d in bars.items()}
    fmaps = {s: {} for s in bars}
    opt = optimize_exit_policy_strictly_in_train(
        strategy_id="P14_KELTNER_VOLTARGET_4H",
        panels=bars,
        funding_maps=fmaps,
        signals_by_sym=sigs,
        train_start=pd.Timestamp("2023-01-01", tz="UTC"),
        train_end=pd.Timestamp("2023-03-01", tz="UTC"),
        bar_timedelta=pd.Timedelta(hours=4),
        min_train_trades=1,
        specs_path=specs_path,
        vol_target_sizing=True,
    )
    assert opt["test_window_touched_during_optimization"] is False
    assert opt["grid_size_evaluated_in_train"] == 24
    best_cfg = ExitPolicyParams(**opt["selected_exit_params"])
    prepared = prepare_aligned_perp_arrays(
        panels=bars,
        funding_maps=fmaps,
        signals_by_sym=sigs,
        bar_timedelta=pd.Timedelta(hours=4),
    )
    sim = simulate_leveraged_perpetual_portfolio(
        panels=bars,
        funding_maps=fmaps,
        signals_by_sym=sigs,
        exit_params=best_cfg,
        exchange_leverage=10.0,
        margin_allocation_fraction=0.10,
        margin_mode="ISOLATED",
        initial_equity_usdt=10_000.0,
        bar_timedelta=pd.Timedelta(hours=4),
        cp=LeveragedCostProfile(),
        prepared=prepared,
        tier_schedules=iso_tiers,
        vol_target_sizing=True,
    )
    assert sim["exchange_leverage_x"] == 10.0
    assert sim["theoretical_max_exposure_x"] == pytest.approx(1.0)
    if sim["net_pnl_usdt"] < 0.0 or sim["account_ruined_lt2pct"]:
        assert sim["sharpe_ratio"] <= 0.0


def test_phase14_live_engine_end_to_end_lifecycle_mtm_identity_and_staleness_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auditor B MAJOR-2, MAJOR-3, MAJOR-5 & MINOR-6/7/8 full lifecycle test (zero production side effects!)."""
    tmp_art = PROJECT_ROOT / "artifacts" / "phase14" / "_pytest_tmp_live_e2e"
    root_prereg = PROJECT_ROOT / "CRYPTO_PHASE14_PREREGISTERED_10X_PORTFOLIOS.json"
    root_mtime_before = root_prereg.stat().st_mtime if root_prereg.is_file() else None
    try:
        if tmp_art.exists():
            shutil.rmtree(tmp_art)
        tmp_art.mkdir(parents=True, exist_ok=True)
        cfg_tmp = AppConfig(artifacts_dir_override=tmp_art)
        assert cfg_tmp.artifacts_dir == tmp_art

        # 1. Direct MTM exact identity test (including negative funding exceeding small collateral!)
        specs_path = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"
        iso_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="ISOLATED")
        cp = LeveragedCostProfile()
        st = _init_live_portfolio_state(live_p14.PHASE14_PREREGISTERED_PORTFOLIOS[0], "2026-12-15T08:00:00Z")
        alloc_m = 333.33
        ent_fee = 1.6667
        st["wallet_balance_usdt"] = 10_000.0 - alloc_m - ent_fee
        st["open_positions"]["BTC"] = {
            "symbol": "BTC",
            "side": "LONG",
            "side_sign": 1,
            "opened_at_utc": "2026-12-15T08:00:00Z",
            "entry_fill_price": 50_000.0,
            "qty_base": (alloc_m * 10.0) / 50_000.0,
            "exchange_leverage_x": 10.0,
            "allocated_margin_usdt": alloc_m,
            "isolated_collateral_usdt": alloc_m - 10.0,  # -$10 funding paid
            "entry_fee_usdt": ent_fee,
            "accrued_funding_usdt": -10.0,
            "stop_loss": 47_750.0,
            "take_profit": 55_000.0,
            "liq_price_est": 45_200.0,
        }
        _recompute_live_mtm(st, {"BTC": 50_000.0}, iso_tiers, cp)
        assert st["realized_net_pnl_usdt"] + st["unrealized_net_pnl_usdt"] == pytest.approx(st["total_mtm_pnl_usdt"], abs=1e-3)

        # Extreme negative funding edge case (collateral < 0) must still clamp cleanly & preserve identity!
        st["open_positions"]["BTC"]["isolated_collateral_usdt"] = -5.0
        _recompute_live_mtm(st, {"BTC": 50_000.0}, iso_tiers, cp)
        assert st["realized_net_pnl_usdt"] + st["unrealized_net_pnl_usdt"] == pytest.approx(st["total_mtm_pnl_usdt"], abs=1e-3)
        assert st["unrealized_net_pnl_usdt"] == pytest.approx(-(alloc_m + ent_fee), abs=1e-2)

        # 2. Full end-to-end cycle on synthetic 4h bars: inception -> idempotent -> open -> funding -> TP close -> stale fail-closed!
        base_start = pd.Timestamp("2026-10-01T00:00:00Z")
        bars_full = {
            sym: _make_synthetic_ohlcv(n=220, seed=10 + idx, start=str(base_start.tz_localize(None)))
            for idx, sym in enumerate(("BTC", "ETH", "SOL"))
        }
        # Bar 215 open = 2026-11-05T20:00Z, close = 2026-11-06T00:00Z (inception)
        # Bar 216 open = 2026-11-06T00:00Z, close = 2026-11-06T04:00Z (force LONG entry on BTC)
        # Bar 217 open = 2026-11-06T04:00Z, close = 2026-11-06T08:00Z (hold + settle 08:00 funding)
        # Bar 218 open = 2026-11-06T08:00Z, close = 2026-11-06T12:00Z (hit TP -> close!)
        b216_c = float(bars_full["BTC"].loc[216, "close"])
        bars_full["BTC"].loc[217, ["open", "high", "low", "close"]] = [b216_c, b216_c * 1.005, b216_c * 0.995, b216_c * 1.002]
        bars_full["BTC"].loc[218, ["open", "high", "low", "close"]] = [b216_c * 1.002, b216_c * 1.25, b216_c * 1.001, b216_c * 1.20]

        t215_close = (bars_full["BTC"].loc[215, "timestamp"] + pd.Timedelta(hours=4)).to_pydatetime()
        t216_close = (bars_full["BTC"].loc[216, "timestamp"] + pd.Timedelta(hours=4)).to_pydatetime()
        t217_close = (bars_full["BTC"].loc[217, "timestamp"] + pd.Timedelta(hours=4)).to_pydatetime()
        t218_close = (bars_full["BTC"].loc[218, "timestamp"] + pd.Timedelta(hours=4)).to_pydatetime()

        current_mark_ref = {"ts": t215_close.strftime("%Y-%m-%dT%H:%M:%SZ"), "px": {s: float(bars_full[s].loc[215, "close"]) for s in bars_full}}

        def _fake_load_ohlcv(_cfg, sym, _mtype, _tf):
            return bars_full[sym][["timestamp", "open", "high", "low", "close", "volume"]].copy()

        def _fake_load_funding(_cfg, sym, **_kw):
            if sym == "BTC":
                return pd.DataFrame({"timestamp": [pd.Timestamp(t217_close)], "funding_rate": [0.0005]})
            return pd.DataFrame(columns=["timestamp", "funding_rate"])

        def _fake_marks(_cfg):
            return (
                dict(current_mark_ref["px"]),
                {s: f"mock:{current_mark_ref['ts']}" for s in bars_full},
                {s: current_mark_ref["ts"] for s in bars_full},
            )

        def _fake_sigs(df, _sid):
            s = pd.Series(0, index=df.index, dtype=np.int8)
            if len(df) > 216 and abs(float(df.loc[216, "close"]) - b216_c) < 1e-6:
                s.iloc[216] = 1
            return s

        monkeypatch.setattr(live_p14, "load_live_ohlcv_merged", _fake_load_ohlcv)
        monkeypatch.setattr(live_p14, "load_phase13a_settled_funding_8h", _fake_load_funding)
        monkeypatch.setattr(live_p14, "_load_live_okx_mark_prices", _fake_marks)
        monkeypatch.setattr(live_p14, "generate_causal_entry_signals", _fake_sigs)

        # Cycle 1: Strict forward-only inception (0 backfilled trades!)
        r1 = run_phase14_10x_live_paper_cycle(cfg_tmp, now_utc=t215_close + timedelta(minutes=5))
        assert r1["status"] == "OK"
        assert r1["newly_emitted_events_count"] == 3
        assert all(p["open_positions_count"] == 0 and p["settled_trades"] == 0 for p in r1["portfolios"])

        # Cycle 2: Idempotent rerun on same bar -> 0 new events
        r2 = run_phase14_10x_live_paper_cycle(cfg_tmp, now_utc=t215_close + timedelta(minutes=10))
        assert r2["newly_emitted_events_count"] == 0

        # Cycle 3: Bar 216 closes -> opens BTC LONG in all 3 isolated portfolios
        current_mark_ref["ts"] = t216_close.strftime("%Y-%m-%dT%H:%M:%SZ")
        current_mark_ref["px"] = {s: float(bars_full[s].loc[216, "close"]) for s in bars_full}
        r3 = run_phase14_10x_live_paper_cycle(cfg_tmp, now_utc=t216_close + timedelta(minutes=5))
        assert r3["newly_emitted_events_count"] == 3
        for p in r3["portfolios"]:
            assert p["open_positions_count"] == 1
            assert p["realized_net_pnl_usdt"] + p["unrealized_net_pnl_usdt"] == pytest.approx(p["total_mtm_pnl_usdt"], abs=0.02)

        # Cycle 4: Bar 217 closes -> holds BTC LONG + settles negative 08:00 funding -> MTM identity still holds!
        current_mark_ref["ts"] = t217_close.strftime("%Y-%m-%dT%H:%M:%SZ")
        current_mark_ref["px"] = {s: float(bars_full[s].loc[217, "close"]) for s in bars_full}
        r4 = run_phase14_10x_live_paper_cycle(cfg_tmp, now_utc=t217_close + timedelta(minutes=5))
        for p in r4["portfolios"]:
            assert p["open_positions_count"] == 1
            assert p["cumulative_funding_pnl_usdt"] < 0.0
            assert p["realized_net_pnl_usdt"] + p["unrealized_net_pnl_usdt"] == pytest.approx(p["total_mtm_pnl_usdt"], abs=0.02)

        # Cycle 5: Bar 218 hits Take-Profit -> closes with profit & 0 open positions!
        current_mark_ref["ts"] = t218_close.strftime("%Y-%m-%dT%H:%M:%SZ")
        current_mark_ref["px"] = {s: float(bars_full[s].loc[218, "close"]) for s in bars_full}
        r5 = run_phase14_10x_live_paper_cycle(cfg_tmp, now_utc=t218_close + timedelta(minutes=5))
        assert r5["newly_emitted_events_count"] == 3
        for p in r5["portfolios"]:
            assert p["open_positions_count"] == 0
            assert p["settled_trades"] == 1
            assert p["realized_net_pnl_usdt"] > 0.0
            assert p["unrealized_net_pnl_usdt"] == pytest.approx(0.0, abs=0.01)
            assert p["realized_net_pnl_usdt"] == pytest.approx(p["total_mtm_pnl_usdt"], abs=0.02)

        # DB immutability triggers & stronger verify_integrity check
        led_db = tmp_art / "phase14" / "phase14_10x_paper_ledger.db"
        con = sqlite3.connect(str(led_db))
        try:
            with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_PHASE14_LEDGER_UPDATE_FORBIDDEN"):
                con.execute("UPDATE p14_ledger_events SET event_type = 'TAMPERED' WHERE seq_id = 1")
            with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_PHASE14_LEDGER_DELETE_FORBIDDEN"):
                con.execute("DELETE FROM p14_ledger_events WHERE seq_id = 1")
        finally:
            con.close()
        integ = Phase14LeveragedPaperLedger(tmp_art / "phase14", read_only=True).verify_integrity()
        assert integ["status"] == "PASS"
        assert integ["events_checked"] == 9
        assert integ["immutability_triggers_verified"] is True

        # Cycle 6a: Stale live OKX mark (> 30m old) triggers DEGRADED_FAIL_CLOSED!
        r_stale_mark = run_phase14_10x_live_paper_cycle(cfg_tmp, now_utc=t218_close + timedelta(minutes=45))
        assert r_stale_mark["status"] == "DEGRADED_FAIL_CLOSED"
        assert "stale_live_mark" in r_stale_mark["reason"]

        # Cycle 6b: Stale 4h bar (> 6h past final available bar 219) triggers stale_4h_bar DEGRADED_FAIL_CLOSED!
        t219_close = (bars_full["BTC"].loc[219, "timestamp"] + pd.Timedelta(hours=4)).to_pydatetime()
        current_mark_ref["ts"] = (t219_close + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ")
        r_stale_bar = run_phase14_10x_live_paper_cycle(cfg_tmp, now_utc=t219_close + timedelta(hours=8))
        assert r_stale_bar["status"] == "DEGRADED_FAIL_CLOSED"
        assert "stale_4h_bar" in r_stale_bar["reason"]

        st_path = tmp_art / "phase14" / "phase14_10x_live_status.json"
        doc_fc = json.loads(st_path.read_text(encoding="utf-8"))
        doc_fc["updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        st_path.write_text(json.dumps(doc_fc), encoding="utf-8")
        wd_fc = _check_live_status_freshness(st_path)
        assert wd_fc["status"] == "DEGRADED_FAIL_CLOSED"
        assert len(wd_fc["fail_closed_strategies"]) == 3

        # Sealed root preregistration deliverable MUST NOT have been overwritten by isolated test!
        if root_mtime_before is not None:
            assert root_prereg.stat().st_mtime == root_mtime_before
    finally:
        if tmp_art.exists():
            shutil.rmtree(tmp_art)


def test_separate_leveraged_wechat_daily_summary_rendering_and_strict_db_isolation() -> None:
    """Auditor B BLOCKING-1 & MAJOR-4 verification:
    - Verifies BOTH open-position AND flat-account bilingual rendering (`~9.56%`, zero raw IDs).
    - Uses `AppConfig(artifacts_dir_override=tmp_art)` and proves ZERO writes to production
      `artifacts/notifications/wechat_serverchan.db` during both dry-run and mocked live HTTP dispatch!
    """
    assert "phase14_leveraged_daily_report" in CATEGORY_PRIORITY

    # 1. Open position + Flat account rendering
    sample_status = {
        "live_mark_prices": {"BTC": 45890.0, "ETH": 1401.84, "SOL": 56.26},
        "ledger_integrity": {"status": "PASS", "events_checked": 5},
        "portfolios": [
            {
                "portfolio_id": "P14_LIVE_KELTNER_VT_10X_ISO_10PCT",
                "display_name_zh": "10x逐仓·10%保证金·波动率目标压缩突破（4H）",
                "display_name_en": "10x Isolated / 10% Margin Keltner Vol-Target Breakout (4H)",
                "margin_mode": "ISOLATED",
                "exchange_leverage_x": 10.0,
                "target_margin_allocation_pct": 10.0,
                "max_effective_exposure_x": 1.0,
                "allocated_margin_usdt": 333.33,
                "allocated_margin_pct": 3.33,
                "effective_exposure_x": 0.333,
                "realized_net_pnl_usdt": 12.5,
                "unrealized_net_pnl_usdt": 18.4,
                "total_mtm_pnl_usdt": 30.9,
                "total_net_return_pct": 0.309,
                "max_drawdown_pct": 0.42,
                "liquidation_count": 0,
                "open_positions_count": 1,
                "settled_trades": 1,
                "open_positions_detail": [
                    {
                        "symbol": "BTC",
                        "instrument": "BTC-USDT-SWAP",
                        "side": "LONG",
                        "mark_price": 45890.0,
                        "stop_loss": 44200.0,
                        "estimated_liquidation_price": 41502.9,
                        "distance_to_liquidation_pct": 9.56,
                        "unrealized_net_pnl_usdt": 18.4,
                    }
                ],
            },
            {
                "portfolio_id": "P14_LIVE_KELTNER_VT_10X_ISO_5PCT",
                "display_name_zh": "10x逐仓·5%保证金·低回撤压缩突破（4H）",
                "display_name_en": "10x Isolated / 5% Margin Keltner Vol-Target Breakout (4H)",
                "margin_mode": "ISOLATED",
                "exchange_leverage_x": 10.0,
                "target_margin_allocation_pct": 5.0,
                "max_effective_exposure_x": 0.5,
                "allocated_margin_usdt": 0.0,
                "allocated_margin_pct": 0.0,
                "effective_exposure_x": 0.0,
                "realized_net_pnl_usdt": 0.0,
                "unrealized_net_pnl_usdt": 0.0,
                "total_mtm_pnl_usdt": 0.0,
                "total_net_return_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "liquidation_count": 0,
                "open_positions_count": 0,
                "settled_trades": 0,
                "open_positions_detail": [],
            },
        ],
    }
    title, body = render_bilingual_phase14_leveraged_daily_summary(
        phase14_live_status=sample_status,
        historical_summary={
            "primary_10x_10pct_cagr_pct": 9.91,
            "primary_10x_10pct_max_dd_pct": 16.49,
            "primary_10x_10pct_oos_pnl_usdt": 597.73,
            "implied_capital_for_200day_usdt": 736630.0,
        },
        report_slot_label="20:00 晚报 / Evening",
        now_utc=datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc),
    )
    assert "杠杆研究日报" in title and "LEVERAGED RESEARCH REPORT" in title
    assert "10x（逐仓 / Isolated）" in body
    assert "$333.33 USDT" in body
    assert "0.33x" in body
    assert "$41,502.90" in body
    assert "9.56%" in body
    assert "8.98%" not in body
    assert "+$30.90" in body
    assert "$736,630" in body
    assert BILINGUAL_DISCLAIMER in body
    assert "P14_LIVE_KELTNER_VT_10X_ISO_10PCT" not in body
    assert "P14_LIVE_KELTNER_VT_10X_ISO_5PCT" not in body

    # 2. Strict production DB isolation check!
    prod_db = PROJECT_ROOT / "artifacts" / "notifications" / "wechat_serverchan.db"
    prod_count_before = None
    if prod_db.is_file():
        con_p = sqlite3.connect(f"file:{prod_db}?mode=ro", uri=True)
        try:
            prod_count_before = con_p.execute("SELECT COUNT(*) FROM wechat_delivery_receipts").fetchone()[0]
        finally:
            con_p.close()

    tmp_art = PROJECT_ROOT / "artifacts" / "phase14" / "_pytest_tmp_wx"
    try:
        if tmp_art.exists():
            shutil.rmtree(tmp_art)
        (tmp_art / "phase14").mkdir(parents=True, exist_ok=True)
        (tmp_art / "phase14" / "phase14_10x_live_status.json").write_text(json.dumps(sample_status), encoding="utf-8")
        fake_key = tmp_art / "fake_serverchan.key"
        fake_key.write_text("SCT_FAKE_UNIT_TEST_KEY_99914014", encoding="utf-8")

        cfg_tmp = AppConfig(
            artifacts_dir_override=tmp_art,
            notifications={"wechat_serverchan": {"enabled": True, "key_file": str(fake_key)}},
        )
        assert cfg_tmp.artifacts_dir == tmp_art

        def _mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"code": 0, "data": {"pushid": "99914014"}})

        # Dry-run test
        res_dry = dispatch_phase14_leveraged_daily_summary(
            cfg_tmp,
            slot_label="UnitTestDry",
            dedup_key="p14_isolated_dry_test",
            dry_run=True,
            transport=httpx.MockTransport(_mock_handler),
        )
        assert res_dry["separate_leveraged_summary"] is True
        assert res_dry["receipt"]["category"] == "phase14_leveraged_daily_report"
        assert res_dry["receipt"]["delivery_mode"] == "DRY_RUN_OUTBOX"

        # Mocked live API test (verifies HTTP transport + secret redaction!)
        res_live = dispatch_phase14_leveraged_daily_summary(
            cfg_tmp,
            slot_label="UnitTestLive",
            dedup_key="p14_isolated_live_test",
            dry_run=False,
            transport=httpx.MockTransport(_mock_handler),
        )
        assert res_live["receipt"]["delivery_mode"] == "SERVERCHAN_LIVE_API"
        assert res_live["receipt"]["delivered"] is True
        assert res_live["receipt"]["pushid"] == "99914014"
        assert "SCT_FAKE_UNIT_TEST_KEY_99914014" not in json.dumps(res_live["receipt"])
        assert (tmp_art / "notifications" / "wechat_serverchan.db").is_file()
    finally:
        if tmp_art.exists():
            shutil.rmtree(tmp_art)

    if prod_count_before is not None:
        con_p2 = sqlite3.connect(f"file:{prod_db}?mode=ro", uri=True)
        try:
            prod_count_after = con_p2.execute("SELECT COUNT(*) FROM wechat_delivery_receipts").fetchone()[0]
        finally:
            con_p2.close()
        assert prod_count_after == prod_count_before, "Unit test polluted production wechat_serverchan.db!"


def test_phase13d_baseline_freeze_and_ten_ledgers_untouched() -> None:
    """Mandatory Isolation Contract: Phase 14 must NEVER alter Phase 13D frozen models, contracts, or 10 ledgers."""
    cfg = AppConfig()
    frz = verify_prospective_parameter_freeze(cfg, require_initialized=True)
    assert frz["status"] == "PASS", f"Phase 13D freeze drift detected: {frz}"
    assert frz["models_verified"] == 9
    assert frz["contracts_verified"] == 7

    ok10, ledger_map = verify_all_ten_ledgers_readonly(cfg)
    assert ok10 is True, f"Phase 13D 10-ledger integrity failure: {ledger_map}"
    assert len(ledger_map) == 10

    p14_prereg = ensure_phase14_preregistration(cfg, write_root_deliverable=False)
    assert len(p14_prereg["portfolios"]) == 3
    p14_integ = Phase14LeveragedPaperLedger(cfg.artifacts_dir / "phase14", read_only=True).verify_integrity()
    assert p14_integ["status"] == "PASS"
    assert p14_integ["immutability_triggers_verified"] is True
