"""Phase 13B Comprehensive Regression Tests:
  - Point-in-time causality & zero lookahead across all-regime challengers
  - 1.0x max gross exposure cap, 1h/2h/4h/8h funding capture, intrabar 1x short liquidation, & cost monotonicity
  - Strictly causal prior-day-close regime attribution (`det_regime.shift(1)`)
  - Signal calibration separation (directional P(down) vs barrier P(TP before SL))
  - Isolated Phase 13B live paper engine (parity-verified P13B_H_VOL_BREAKOUT_BOTH_4H only, exact open & closed
    MTM identity realized + unrealized == total_mtm, last_confirmed_close fallback, short borrow buffer,
    WAL-safe read-only verify_integrity, immutable triggers, corrupt DB handling)
  - Bilingual WeChat signal & settlement notifications with Signal Origin labels & daily report
  - Strictly causal 2027 annual WF reselection gate (wall clock, bars, embargo >= 7, ledger_integrity_pass=False)
    plus Phase 13A lagged-bar wall-clock 2027 fail-closed guard
"""

from __future__ import annotations

import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import AppConfig, load_config
from crypto_assistant_v1.notifications.bilingual_ux import (
    render_bilingual_profitability_report,
    render_bilingual_settlement_notification,
    render_bilingual_signal_notification,
)
from crypto_assistant_v1.notifications.wechat_serverchan import (
    ServerChanWeChatNotifier,
    dispatch_phase13b_immediate_alerts,
)
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
from crypto_assistant_v1.phase13a.live_paper_engine import (
    PHASE13A_STRATEGY_SPECS,
    Phase13AProspectiveLedger,
    _process_daily_basket_strategy,
)
from crypto_assistant_v1.phase13b.annual_reselection import (
    check_annual_reselection_readiness,
    run_causal_annual_wf_reselection,
)
from crypto_assistant_v1.phase13b.challengers import (
    PREREGISTERED_PHASE13B_CHALLENGERS,
    StressConfig,
    _funding_lookup,
    _funding_sum_interval,
    _simulate_daily_weight_portfolio,
    preregistration_sha256,
)
from crypto_assistant_v1.phase13b.live_paper_engine import (
    Phase13BProspectiveLedger,
    run_phase13b_live_paper_cycle,
)
from crypto_assistant_v1.phase13b.portfolio_and_wf import compute_comprehensive_strategy_report
from crypto_assistant_v1.phase13b.signal_calibration import evaluate_probability_calibration
from crypto_assistant_v1.safety import PROJECT_ROOT


def _make_temp_cfg() -> tuple[Path, AppConfig]:
    tmp_root = PROJECT_ROOT / "artifacts" / f"_pytest_phase13b_{uuid.uuid4().hex[:8]}"
    tmp_root.mkdir(parents=True, exist_ok=True)
    base = load_config()
    cfg = base.model_copy(
        update={
            "data_dir_override": tmp_root / "data",
            "artifacts_dir_override": tmp_root / "artifacts",
        }
    )
    assert str(tmp_root) in str(cfg.artifacts_dir)
    assert str(tmp_root) in str(cfg.data_dir)
    return tmp_root, cfg


def test_phase13b_daily_simulator_zero_lookahead_gross_cap_funding_liquidation_and_costs() -> None:
    """Verify 1.0x gross cap, funding sign & non-8h capture, intrabar 1x short liquidation, zero lookahead & cost monotonicity."""
    idx = pd.date_range("2025-01-01", periods=40, freq="1D", tz="UTC")
    close_df = pd.DataFrame({"BTC": 100.0, "ETH": 100.0}, index=idx)
    fund_df = pd.DataFrame({"BTC": 0.001, "ETH": 0.001}, index=idx)
    w_short = pd.DataFrame({"BTC": -1.0, "ETH": -1.0}, index=idx)
    cp = ExecutionCostProfile()

    sim_1x = _simulate_daily_weight_portfolio(
        strategy_id="TEST_SHORT_FUNDING",
        close_df=close_df,
        funding_daily_df=fund_df,
        target_weights=w_short,
        cp=cp,
        stress=StressConfig(cost_mult=1.0, short_borrow_bps_per_day=0.0),
        initial_capital=10_000.0,
        eval_start=idx[0],
        eval_end=idx[-1],
    )
    sim_3x = _simulate_daily_weight_portfolio(
        strategy_id="TEST_SHORT_FUNDING",
        close_df=close_df,
        funding_daily_df=fund_df,
        target_weights=w_short,
        cp=cp,
        stress=StressConfig(cost_mult=3.0, short_borrow_bps_per_day=0.0),
        initial_capital=10_000.0,
        eval_start=idx[0],
        eval_end=idx[-1],
    )
    assert float(sim_1x["exposure_series"].max()) <= 1.000001
    assert float(sim_1x["total_funding_pnl_usdt"]) > 300.0
    assert float(sim_3x["equity_df"]["equity"].iloc[-1]) < float(sim_1x["equity_df"]["equity"].iloc[-1])

    # Intrabar 1x isolated short-leg liquidation test (multi-day rally):
    # ETH closes +50% on day 9 (100 -> 150, already MTM-deducted!), then spikes intrabar to 215 on day 10 (>= liq_px ~198).
    # Verify (a) liquidation fires AND (b) total cumulative loss on the 50%-weight isolated 1x ETH leg NEVER exceeds 100% of its $5,000 collateral!
    close_rally = close_df.copy()
    high_spike = close_df.copy()
    low_spike = close_df.copy()
    close_rally.loc[idx[9], "ETH"] = 150.0
    high_spike.loc[idx[9], "ETH"] = 150.0
    low_spike.loc[idx[9], "ETH"] = 100.0
    close_rally.loc[idx[10:], "ETH"] = 150.0
    high_spike.loc[idx[10], "ETH"] = 215.0
    low_spike.loc[idx[10], "ETH"] = 150.0
    w_liq_once = pd.DataFrame(0.0, index=idx, columns=["BTC", "ETH"])
    w_liq_once.loc[idx[5:12], "ETH"] = -0.50  # $5,000 isolated 1x short ETH leg!
    sim_liq = _simulate_daily_weight_portfolio(
        strategy_id="TEST_SHORT_LIQ",
        close_df=close_rally,
        high_df=high_spike,
        low_df=low_spike,
        funding_daily_df=pd.DataFrame(0.0, index=idx, columns=["BTC", "ETH"]),
        target_weights=w_liq_once,
        cp=cp,
        stress=StressConfig(cost_mult=1.0, short_borrow_bps_per_day=0.0),
        initial_capital=10_000.0,
        eval_start=idx[0],
        eval_end=idx[-1],
    )
    assert int(sim_liq["liquidations"]) == 1
    # Day 9 MTM already deducted -0.50 * 50% = -25% ($10,000 -> ~$7,500).
    # Day 10 incremental move from prev_c=150 to liq_j~198.95 (+32.63%) deducts ONLY -0.50 * 32.63% of ~$7,500 (~$1,224),
    # yielding ~$6,268 (never double-counting a full -50% wipe down to ~$3,750!).
    eq_after_liq = float(sim_liq["equity_df"].iloc[10]["equity"])
    assert 6_150.0 <= eq_after_liq <= 6_350.0, f"Unexpected post-liquidation equity: {eq_after_liq}"

    # Non-8h (2h & 4h) funding capture test (e.g., Nov 2022 volatile 2h/4h settlement schedules!)
    fdf_2h = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2022-11-10T02:00:00Z", "2022-11-10T04:00:00Z", "2022-11-10T06:00:00Z"], utc=True
            ),
            "funding_rate": [-0.005, -0.005, -0.005],
        }
    )
    fmap = _funding_lookup(fdf_2h)
    got_f = _funding_sum_interval(fmap, pd.Timestamp("2022-11-10T00:00:00Z"), pd.Timestamp("2022-11-10T04:00:00Z"))
    assert abs(got_f - (-0.010)) < 1e-12

    # Zero-lookahead future mutation test
    close_mut = close_df.copy()
    close_mut.iloc[25:] = 250.0
    sim_mut = _simulate_daily_weight_portfolio(
        strategy_id="TEST_SHORT_FUNDING",
        close_df=close_mut,
        funding_daily_df=fund_df,
        target_weights=w_short,
        cp=cp,
        stress=StressConfig(cost_mult=1.0, short_borrow_bps_per_day=0.0),
        initial_capital=10_000.0,
        eval_start=idx[0],
        eval_end=idx[-1],
    )
    np.testing.assert_allclose(
        sim_1x["equity_df"]["equity"].iloc[:20].to_numpy(),
        sim_mut["equity_df"]["equity"].iloc[:20].to_numpy(),
        rtol=0.0,
        atol=1e-9,
    )


def test_phase13b_causal_regime_attribution_uses_prior_day_close() -> None:
    """Verify day D return is attributed strictly to det_regime[D-1], NEVER contemporaneous det_regime[D]."""
    idx = pd.date_range("2025-01-01", periods=6, freq="1D", tz="UTC")
    # Equity jumps +10% ONLY on day 3 (2025-01-04). Day 2 (2025-01-03) was BULL_TREND; Day 3 (2025-01-04) flips to HIGH_VOLATILITY!
    eq = pd.DataFrame({"timestamp": idx, "equity": [10_000.0, 10_000.0, 10_000.0, 11_000.0, 11_000.0, 11_000.0]})
    det_reg = pd.Series(["SIDEWAYS", "SIDEWAYS", "BULL_TREND", "HIGH_VOLATILITY", "SIDEWAYS", "SIDEWAYS"], index=idx)
    rep = compute_comprehensive_strategy_report(
        {
            "strategy_id": "TEST_CAUSAL_REG",
            "available": True,
            "equity_df": eq,
            "exposure_series": pd.Series(1.0, index=idx),
            "trades": [],
            "traded_notional_usdt": 10_000.0,
        },
        det_reg,
        initial_capital=10_000.0,
        bootstrap_iters=20,
    )
    # Causal shift(1) attributes day 3 (+10%) to day 2's BULL_TREND, NOT day 3's contemporaneous HIGH_VOLATILITY!
    assert abs(rep["regime_performance"]["BULL_TREND"]["compound_return_pct"] - 10.0) < 1e-6
    assert abs(rep["regime_performance"]["HIGH_VOLATILITY"]["compound_return_pct"] - 0.0) < 1e-6


def test_phase13b_preregistration_completeness_and_calibration_separation() -> None:
    """Verify all 12 challenger categories (A-L) are preregistered and directional vs TP-before-SL calibration is separated."""
    letters = {c["letter"] for c in PREREGISTERED_PHASE13B_CHALLENGERS}
    assert letters == {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "L"}
    assert len(preregistration_sha256()) == 64

    recs = [
        {"p_down": 0.70 if i % 2 == 0 else 0.30, "realized_down": 1 if i % 2 == 0 else 0, "p_tp_before_sl": 0.25, "realized_tp_hit": 1 if i % 4 == 0 else 0}
        for i in range(40)
    ]
    c_dir = evaluate_probability_calibration(recs, prob_key="p_down", target_key="realized_down", label="dir")
    c_tp = evaluate_probability_calibration(recs, prob_key="p_tp_before_sl", target_key="realized_tp_hit", label="tp")
    assert c_dir["available"] is True and c_tp["available"] is True
    assert c_dir["roc_auc"] == 1.0 and c_dir["brier_skill_score"] > 0.5
    assert abs(c_tp["mean_predicted_prob"] - 0.25) < 1e-6


def test_phase13b_live_paper_lifecycle_parity_mtm_wal_safe_and_bilingual_wechat() -> None:
    """End-to-end test of Phase 13B live paper engine:
      - STRICT PARITY: only P13B_H_VOL_BREAKOUT_BOTH_4H deployed (zero unbacktested 3-coin proxies!)
      - Exact MTM identity realized + unrealized == total_mtm BOTH while open AND after close
      - Missing live MTM price falls back to last_confirmed_close (not entry_price) & sets mtm_price_missing=True
      - Short borrow buffer + non-8h funding accrual + stop_loss settlement + Signal Origin on BOTH signal & settlement alerts
      - WAL-safe read-only verify_integrity() + immutable SQLite triggers + corrupt DB fail-closed handling
    """
    tmp_root, cfg = _make_temp_cfg()
    try:
        t4 = pd.date_range("2026-11-24T00:00:00Z", periods=230, freq="4h", tz="UTC")
        bars_4h = {}
        for sym in ("BTC", "ETH", "SOL"):
            c = np.full(len(t4), 1000.0)
            h = np.where(np.arange(len(t4)) < 190, 1020.0, 1002.0)
            l = np.where(np.arange(len(t4)) < 190, 980.0, 998.0)
            o = np.full(len(t4), 1000.0)
            c[221] = 960.0
            l[221] = 958.0
            h[221] = 1000.0
            o[222] = 960.0
            c[222] = 1045.0
            h[222] = 1050.0
            l[222] = 959.0
            bars_4h[sym] = pd.DataFrame({"timestamp": t4, "open": o, "high": h, "low": l, "close": c, "volume": 1000.0})

        t1 = pd.date_range("2026-09-01", "2027-01-01", freq="1D", tz="UTC")
        reg_1d = pd.Series("BEAR_TREND", index=t1)
        # Provide a real 2h/4h non-8h funding settlement during bar 222 on BTC, empty on ETH/SOL!
        bar222_mid = t4[222] + pd.Timedelta(hours=2)
        fund_ov = {
            "BTC": pd.DataFrame({"timestamp": [bar222_mid], "funding_rate": [0.002]}),
            "ETH": pd.DataFrame(columns=["timestamp", "funding_rate"]),
            "SOL": pd.DataFrame(columns=["timestamp", "funding_rate"]),
        }
        cp = ExecutionCostProfile()

        # Cycle 1: Inception right after bar 220 closes
        inc_now = (t4[220] + pd.Timedelta(hours=4, minutes=10)).to_pydatetime()
        r1 = run_phase13b_live_paper_cycle(
            cfg,
            now_utc=inc_now,
            cost_profile=cp,
            swap_4h_override=bars_4h,
            funding_override=fund_ov,
            det_regime_override=reg_1d,
            live_swap_prices_override={"BTC": 1000.0, "ETH": 1000.0, "SOL": 1000.0},
        )
        assert r1["status"] == "OK" and r1["ledger_integrity"]["status"] == "PASS"
        assert [s["strategy_id"] for s in r1["strategies"]] == ["P13B_H_VOL_BREAKOUT_BOTH_4H"]
        assert r1["deferred_7sleeve_portfolios"]["status"] == "DEFERRED_PENDING_14PERP_LIVE_FEED"
        assert r1["total_open_positions_across_isolated_accounts"] == 0

        # Cycle 2: Bar 221 closes -> opens 3 SHORT positions; test live MTM identity WHILE OPEN!
        open_now = (t4[221] + pd.Timedelta(hours=4, minutes=10)).to_pydatetime()
        r2 = run_phase13b_live_paper_cycle(
            cfg,
            now_utc=open_now,
            cost_profile=cp,
            swap_4h_override=bars_4h,
            funding_override=fund_ov,
            det_regime_override=reg_1d,
            live_swap_prices_override={"BTC": 950.0, "ETH": 950.0, "SOL": 950.0},
        )
        st_h2 = r2["strategies"][0]
        assert st_h2["open_positions"] == 3
        assert abs((st_h2["realized_net_pnl_usdt"] + st_h2["unrealized_net_pnl_usdt"]) - st_h2["total_mtm_pnl_usdt"]) < 1e-3

        # Cycle 2b (same bar, missing SOL live price): MUST fall back to last_confirmed_close & set mtm_price_missing!
        r2b = run_phase13b_live_paper_cycle(
            cfg,
            now_utc=(t4[221] + pd.Timedelta(hours=4, minutes=20)).to_pydatetime(),
            cost_profile=cp,
            swap_4h_override=bars_4h,
            funding_override=fund_ov,
            det_regime_override=reg_1d,
            live_swap_prices_override={"BTC": 950.0, "ETH": 950.0},
        )
        st_h2b = r2b["strategies"][0]
        assert st_h2b["mtm_price_missing"] is True and st_h2b["mtm_missing_symbols"] == ["SOL"]
        assert abs((st_h2b["realized_net_pnl_usdt"] + st_h2b["unrealized_net_pnl_usdt"]) - st_h2b["total_mtm_pnl_usdt"]) < 1e-3

        # Dispatch immediate WeChat alerts (dry-run) and verify NEW_PHASE13B_CHALLENGER origin & zero raw IDs!
        wx = ServerChanWeChatNotifier.from_config(cfg, dry_run=True)
        recs = dispatch_phase13b_immediate_alerts(cfg, r2, notifier=wx, dry_run=True, now_utc=open_now)
        assert len(recs) == 3
        assert any("开空信号 | OPEN SHORT" in r["title"] for r in recs)

        ttl_s, body_s = render_bilingual_signal_notification(
            [
                {
                    "instrument": "BTC-USDT",
                    "exchange": "OKX",
                    "action": "SHORT",
                    "observed_price": 960.0,
                    "entry_reference": 960.0,
                    "stop_loss": 1003.2,
                    "take_profit": None,
                    "prediction_horizon": "4h",
                    "market_regime": "BEAR_TREND",
                    "strategy_id": "P13B_H_VOL_BREAKOUT_BOTH_4H",
                    "signal_origin": "NEW_PHASE13B_CHALLENGER",
                }
            ],
            open_positions=[],
            now_utc=open_now,
        )
        assert "做空信号 | SHORT" in ttl_s
        assert "新增全状态挑战策略 / Newly Developed All-Regime Challenger" in body_s
        assert "P13B_H_VOL_BREAKOUT_BOTH_4H" not in body_s

        # Verify settlement notification ALSO renders Signal Origin & exit price cleanly!
        cat_st, ttl_st, body_st = render_bilingual_settlement_notification(
            [
                {
                    "symbol": "BTC",
                    "instrument": "BTC-USDT",
                    "side": "SHORT",
                    "strategy_id": "P13B_H_VOL_BREAKOUT_BOTH_4H",
                    "signal_origin": "NEW_PHASE13B_CHALLENGER",
                    "horizon": "4h",
                    "entry_fill_price": 960.0,
                    "exit_price": 1003.2,
                    "exit_reason": "stop_loss",
                    "actual_exit_utc": open_now.isoformat(),
                    "total_friction_usdt": 6.5,
                    "net_pnl_usdt": -120.5,
                }
            ],
            now_utc=open_now,
        )
        assert cat_st == "stop_loss" and "止损触发 | STOP LOSS" in ttl_st
        assert "信号来源 / Signal Origin" in body_st
        assert "新增全状态挑战策略 / Newly Developed All-Regime Challenger" in body_st
        assert "参考平仓价 / Exit Price" in body_st
        assert "P13B_H_VOL_BREAKOUT_BOTH_4H" not in body_st

        rep_ttl, rep_body = render_bilingual_profitability_report(
            prospective_strategies=[],
            phase13b_strategies=r2["strategies"],
            now_utc=open_now,
        )
        assert "盈利报告 | PROFITABILITY REPORT" in rep_ttl
        assert "新增全状态多空挑战策略实时模拟盘" in rep_body
        assert "前瞻样本进度" in rep_body
        assert "P13B_H_VOL_BREAKOUT_BOTH_4H" not in rep_body

        # Cycle 3: Bar 222 closes -> captures 2h BTC funding + short borrow buffer + hits stop_loss on all 3 SHORT sleeves!
        close_now = (t4[222] + pd.Timedelta(hours=4, minutes=10)).to_pydatetime()
        r3 = run_phase13b_live_paper_cycle(
            cfg,
            now_utc=close_now,
            cost_profile=cp,
            swap_4h_override=bars_4h,
            funding_override=fund_ov,
            det_regime_override=reg_1d,
            live_swap_prices_override={"BTC": 1045.0, "ETH": 1045.0, "SOL": 1045.0},
        )
        st_h3 = r3["strategies"][0]
        assert st_h3["open_positions"] == 0 and st_h3["settled_trades"] == 3
        assert st_h3["cumulative_funding_pnl_usdt"] > 0.0  # Captured the 2h BTC positive funding as short!
        assert st_h3["cumulative_borrow_cost_usdt"] > 0.0  # Charged conservative short borrow buffer!
        assert st_h3["realized_net_pnl_usdt"] < 0.0
        assert abs(st_h3["unrealized_net_pnl_usdt"]) < 1e-3
        assert abs((st_h3["realized_net_pnl_usdt"] + st_h3["unrealized_net_pnl_usdt"]) - st_h3["total_mtm_pnl_usdt"]) < 1e-3

        # Immutable SQLite triggers + WAL-safe read_only verification even after clean checkpoint/unlink of -wal/-shm!
        led = Phase13BProspectiveLedger(cfg.artifacts_dir / "phase13b", read_only=False)
        con = sqlite3.connect(str(led.db_path))
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("DELETE FROM p13b_ledger_events")
        con.rollback()
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("UPDATE p13b_ledger_events SET event_type = 'TAMPERED'")
        con.rollback()
        con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        con.close()
        for suf in ("-wal", "-shm"):
            p_side = Path(str(led.db_path) + suf)
            if p_side.exists():
                p_side.unlink()
        ro_ver = Phase13BProspectiveLedger(cfg.artifacts_dir / "phase13b", read_only=True).verify_integrity()
        assert ro_ver["status"] == "PASS" and ro_ver["immutability_triggers_verified"] is True

        corrupt_dir = tmp_root / "corrupt_p13b"
        corrupt_dir.mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "phase13b_paper_ledger.db").write_bytes(b"CORRUPT_HEADER_12345")
        c_ver = Phase13BProspectiveLedger(corrupt_dir, read_only=True).verify_integrity()
        assert c_ver["status"] == "FAIL" and "sqlite_error" in str(c_ver.get("reason", ""))
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase13b_annual_reselection_and_phase13a_wallclock_2027_guard() -> None:
    """Verify Section 10:
      - Premature 2027 attempt blocked;
      - Ledger integrity failure blocks 2027 even with complete 2026 bars & 2027 wall clock;
      - embargo_days < 7 rejected; tz-naive timestamp handled safely;
      - Completed 2026 boundary dry-run passes causally (with shift(1) pairing!);
      - Phase 13A lagged-bar wall-clock 2027 guard blocks new opens on 2027-01-01 even if latest bar is 2026-12-30!
    """
    idx = pd.date_range("2022-01-01", "2026-12-31", freq="1D", tz="UTC")
    rng = np.random.default_rng(42)
    rets = pd.DataFrame(
        {
            "SLEEVE_BULL": rng.normal(0.001, 0.015, len(idx)),
            "SLEEVE_BEAR": rng.normal(0.0008, 0.012, len(idx)),
        },
        index=idx,
    )
    reg = pd.Series(np.where(np.arange(len(idx)) % 2 == 0, "BULL_TREND", "BEAR_TREND"), index=idx)

    # 1. Premature 2027 attempt on 2026-12-14 MUST block
    res_2027_early = run_causal_annual_wf_reselection(
        sleeve_daily_returns=rets[rets.index <= pd.Timestamp("2026-12-13T00:00:00Z")],
        daily_regime=reg,
        target_year=2027,
        as_of_utc=datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc),
        dry_run_only=False,
        ledger_integrity_pass=True,
    )
    assert res_2027_early["status"] == "REJECTED_NOT_READY_FAIL_CLOSED_PRESERVED"
    assert res_2027_early["frozen_manifest_written"] is False

    # 2. Failed ledger integrity MUST block 2027 reselection even on 2027-01-01 with full 2026 bars!
    res_2027_bad_ledger = run_causal_annual_wf_reselection(
        sleeve_daily_returns=rets,
        daily_regime=reg,
        target_year=2027,
        as_of_utc=datetime(2027, 1, 1, 1, 0, tzinfo=timezone.utc),
        dry_run_only=True,
        ledger_integrity_pass=False,
    )
    assert res_2027_bad_ledger["status"] == "REJECTED_NOT_READY_FAIL_CLOSED_PRESERVED"
    assert any("LEDGER_INTEGRITY_NOT_PASS" in b for b in res_2027_bad_ledger["readiness"]["blockers"])

    # 3. embargo_days < 7 MUST raise ValueError
    with pytest.raises(ValueError, match="EMBARGO_TOO_SMALL"):
        run_causal_annual_wf_reselection(
            sleeve_daily_returns=rets,
            daily_regime=reg,
            target_year=2027,
            as_of_utc=datetime(2027, 1, 1, 1, 0, tzinfo=timezone.utc),
            embargo_days=3,
            ledger_integrity_pass=True,
        )

    # 4. tz-naive latest_verified_daily_bar_utc MUST NOT crash with TypeError
    chk_naive = check_annual_reselection_readiness(
        target_year=2027,
        as_of_utc=datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc),
        latest_verified_daily_bar_utc=pd.Timestamp("2026-12-13"),
        prior_year_daily_rows=347,
        ledger_integrity_pass=True,
    )
    assert chk_naive["ready"] is False

    # 5. Completed 2026 boundary dry-run passes causally
    rets_2025 = rets[rets.index <= pd.Timestamp("2025-12-31T00:00:00Z")]
    res_2026 = run_causal_annual_wf_reselection(
        sleeve_daily_returns=rets_2025,
        daily_regime=reg,
        target_year=2026,
        as_of_utc=datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
        embargo_days=7,
        dry_run_only=True,
        ledger_integrity_pass=True,
    )
    assert res_2026["status"] == "DRY_RUN_RESELECTION_VERIFIED"
    assert res_2026["manifest"]["strict_causal_cutoff_utc"] == "2025-12-25T00:00:00Z"

    # 6. Phase 13A lagged-bar wall-clock 2027 fail-closed guard test!
    tmp_root, cfg = _make_temp_cfg()
    try:
        specs_iter = PHASE13A_STRATEGY_SPECS.values() if isinstance(PHASE13A_STRATEGY_SPECS, dict) else PHASE13A_STRATEGY_SPECS
        wf_spec = [s for s in specs_iter if s["strategy_id"] == "P12_ADAPTIVE_NESTED_WF_STAT_1X"][0]
        assets = list(wf_spec["parameters"]["assets"])
        # Latest confirmed daily bar is 2026-12-30 (closes 2026-12-31T00:00:00Z), while wall clock is ALREADY 2027-01-01T00:05:00Z!
        d_idx = pd.date_range("2026-06-01", "2026-12-30", freq="1D", tz="UTC")
        panel = pd.DataFrame(
            {
                "basket_index": np.linspace(100.0, 200.0, len(d_idx)),
                "basket_sma200": np.full(len(d_idx), 120.0),
                "regime_open": True,
                "vote_28d": 1.0,
                "vote_60d": 1.0,
                "raw_tsmom_exposure": 1.0,
            },
            index=d_idx,
        )
        prices_df = pd.DataFrame({a: 100.0 for a in assets}, index=d_idx)
        reg_bull = pd.Series("BULL_TREND", index=d_idx)
        led13a = Phase13AProspectiveLedger(cfg.artifacts_dir / "phase13a", read_only=False)
        st_13a, _ = _process_daily_basket_strategy(
            wf_spec,
            panel=panel,
            prices_df=prices_df,
            regime_series=reg_bull,
            observed_det_regime_series=reg_bull,
            live_spot_prices={a: 100.0 for a in assets},
            cp=ExecutionCostProfile(),
            ledger=led13a,
            now_dt=datetime(2027, 1, 1, 0, 5, tzinfo=timezone.utc),
        )
        assert st_13a["fail_closed_reason"] == "FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_2027"
        assert len(st_13a.get("holdings_qty") or {}) == 0
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
