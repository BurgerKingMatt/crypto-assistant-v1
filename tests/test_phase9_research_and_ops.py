"""Comprehensive Phase 9 test suite covering attribution, challenger causality (including exact-hour Fed releases),
gross PnL parity, gap-through SL & sequential partial-TP fills, genuine time-exit-only, multiple-testing,
microstructure v2 side-filtered 50-level wall detector & cross-run Challenger G streak persistence,
and macOS operational reliability (flock, fail-closed verifiers, duplicate reconcile-only, corrupt JSON, plists).
"""

from __future__ import annotations

import json
import plistlib
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.phase9.attribution import _split_spread_and_impact_rate
from crypto_assistant_v1.phase9.challengers import (
    _run_strategy_eval,
    build_causal_market_panel,
    compute_benjamini_hochberg_q,
    compute_block_bootstrap_p_value,
    compute_deflated_sharpe_ratio,
    compute_whites_reality_check,
    generate_challenger_signals,
)
from crypto_assistant_v1.phase9.execution_exits import ExitSizingPolicy, run_exit_policy_backtest
from crypto_assistant_v1.phase9.microstructure_collector import (
    _load_ct_vals,
    detect_wall_absorption_or_cancellation,
    init_microstructure_db,
    parse_orderbook_metrics,
    update_imbalance_streak,
)
from crypto_assistant_v1.phase9.ops_service import (
    check_stale_data_and_discrepancy,
    detect_sleep_or_restart_gap,
    exclusive_ops_lock,
    run_idempotent_paper_ops_cycle,
    run_watchdog_health_check,
)
from crypto_assistant_v1.phase9.preregistration import CHALLENGER_REGISTRY
from crypto_assistant_v1.safety import PROJECT_ROOT


def _synthetic_ohlcv(n: int = 320, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=n, freq="1h")
    rets = rng.normal(0.0, 0.008, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[100.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.012, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.012, size=n))
    vol = rng.uniform(500.0, 3000.0, size=n)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "vol_quote": vol * close,
        }
    )


def test_spread_and_impact_decomposition_sums_exactly_to_cost_model() -> None:
    params = CostParameters(market_type="perp", base_half_spread_bps=1.5, impact_coefficient_bps=15.0)
    cm = TransactionCostModel(params)
    for notional in (1_000.0, 15_000.0, 500_000.0):
        for vol_mult in (0.8, 1.5, 4.0):
            sp, imp, tot = _split_spread_and_impact_rate(cm, notional, 5_000_000.0, vol_mult)
            expected = cm.one_way_slippage_rate(notional, 5_000_000.0, vol_mult)
            assert abs((sp + imp) - expected) < 1e-12
            assert abs(tot - expected) < 1e-12


def test_preregistration_blocks_c_g_h_historically() -> None:
    by_id = {c["id"]: c for c in CHALLENGER_REGISTRY}
    assert set(by_id.keys()) == set("ABCDEFGHIJKLMN")
    for blocked_id in ("C", "G", "H"):
        assert by_id[blocked_id]["historical_status"] == "BLOCKED_HISTORICAL_REQUIRES_PROSPECTIVE_COLLECTION"


@pytest.mark.parametrize(
    "code,idx",
    [
        ("CHAL_A_SHORT_SQUEEZE_CONT", 0),
        ("CHAL_B_SHORT_SQUEEZE_EXHAUST", 1),
        ("CHAL_D_SPOT_PERP_CVD_DIV", 3),
        ("CHAL_E_PRICE_OI_DIVERGENCE", 4),
        ("CHAL_F_FUNDING_BASIS_DISLOC", 5),
        ("CHAL_I_BREAKOUT_RETEST", 8),
        ("CHAL_J_FAILED_BREAKOUT_REJECT", 9),
        ("CHAL_K_VWAP_MEAN_REVERSION", 10),
        ("CHAL_L_WEEKEND_LIQ_VOL_REGIME", 11),
        ("CHAL_M_MACRO_EVENT_REACTION", 12),
        ("CHAL_N_MTF_REGIME_ENSEMBLE", 13),
    ],
)
def test_all_testable_challengers_strictly_causal_under_future_mutation(code: str, idx: int) -> None:
    """Mutating future bars t > cutoff (INCLUDING an exact `:00:00` Fed event at cut_ts + 1h) MUST NEVER change signals at t <= cutoff."""
    df_a = _synthetic_ohlcv(n=300, seed=11)
    df_b = df_a.copy()
    cutoff = 210
    df_b.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 4.5
    df_b.loc[cutoff + 1 :, ["volume", "vol_quote"]] *= 20.0

    ts = df_a["timestamp"]
    spot_a = df_a.copy()
    spot_a["close"] *= 0.999
    spot_b = df_b.copy()
    spot_b["close"] *= 0.999

    fund_ts = ts[::8]
    fund_a = pd.DataFrame({"timestamp": fund_ts, "realized_rate": np.linspace(-0.0005, 0.0006, len(fund_ts))})
    fund_b = fund_a.copy()
    fund_b.loc[fund_b["timestamp"] > ts.iloc[cutoff], "realized_rate"] = 0.05

    oi_a = pd.DataFrame({"timestamp": ts, "oi_ccy": np.linspace(1000, 1400, len(ts))})
    oi_b = oi_a.copy()
    oi_b.loc[cutoff + 1 :, "oi_ccy"] = 99999.0

    pt_a = pd.DataFrame({"timestamp": ts, "perp_taker_buy": 600.0, "perp_taker_sell": 400.0})
    pt_b = pt_a.copy()
    pt_b.loc[cutoff + 1 :, "perp_taker_buy"] = 1.0
    st_a = pd.DataFrame({"timestamp": ts, "spot_taker_buy": 450.0, "spot_taker_sell": 550.0})
    st_b = st_a.copy()
    st_b.loc[cutoff + 1 :, "spot_taker_sell"] = 99999.0

    # Include exact `:00:00` Fed event at `ts[cutoff] + 1h` (exact bar_close_utc of cutoff) in `fed_b`:
    # MUST NOT fire on pre-event bar `cutoff`!
    fed_a = [ts.iloc[120], ts.iloc[180] + pd.Timedelta(minutes=10)]
    fed_b = fed_a + [ts.iloc[cutoff] + pd.Timedelta(hours=1), ts.iloc[250]]

    panel_a = build_causal_market_panel(df_a, spot_a, fund_a, oi_a, pt_a, st_a, fed_event_times_utc=fed_a)
    panel_b = build_causal_market_panel(df_b, spot_b, fund_b, oi_b, pt_b, st_b, fed_event_times_utc=fed_b)

    # Verify exact `:00:00` event at `ts[120]` fires strictly on post-event bar `120` (closing at ts[120]+1h), NOT `119`!
    assert bool(panel_a.loc[119, "fed_event_just_published"]) is False
    assert bool(panel_a.loc[120, "fed_event_just_published"]) is True
    assert bool(panel_b.loc[cutoff, "fed_event_just_published"]) is False

    params = CHALLENGER_REGISTRY[idx]["frozen_params"]
    sig_a = generate_challenger_signals(code, panel_a, params)
    sig_b = generate_challenger_signals(code, panel_b, params)

    cut_ts = ts.iloc[cutoff]
    sub_a = sig_a[sig_a["timestamp"] <= cut_ts]["action"].tolist()
    sub_b = sig_b[sig_b["timestamp"] <= cut_ts]["action"].tolist()
    assert sub_a == sub_b


def test_challenger_eval_reports_exact_nonzero_gross_pnl_and_accounting_bridge() -> None:
    df = _synthetic_ohlcv(n=300, seed=42)
    panel = build_causal_market_panel(df)
    summary, _, _ = _run_strategy_eval(
        "BL3_SIMPLE_MOMENTUM",
        {"BTC": panel},
        {"horizon_bars": 24},
        CostParameters(market_type="perp"),
        {},
    )
    assert summary["trade_count"] > 0
    assert summary["gross_pnl_usdt"] != 0.0
    # Accounting bridge: closed_net == gross - costs (within rounding/open-position fee tolerance)
    assert abs((summary["gross_pnl_usdt"] - summary["total_costs_usdt"]) - summary["closed_trades_net_pnl_usdt"]) <= 10.0


def test_multiple_testing_statistics_monotonicity_and_bounds() -> None:
    p_vals = [0.004, 0.02, 0.04, 0.50, 0.90]
    q_vals = compute_benjamini_hochberg_q(p_vals)
    assert len(q_vals) == len(p_vals)
    assert all(q >= p - 1e-12 and 0.0 <= q <= 1.0 for p, q in zip(p_vals, q_vals))
    assert q_vals[0] <= q_vals[1] <= q_vals[2] <= q_vals[3] <= q_vals[4]

    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.01, size=200)
    strong = rng.normal(0.004, 0.005, size=200)
    assert compute_deflated_sharpe_ratio(strong, n_trials=5) > compute_deflated_sharpe_ratio(noise, n_trials=5)
    p_strong = compute_block_bootstrap_p_value(strong)
    assert 0.0 < p_strong < 0.05  # Phipson-Smyth finite-sample correction strictly > 0

    wrc = compute_whites_reality_check(
        {"s1": pd.Series(noise), "s2": pd.Series(rng.normal(-0.001, 0.01, size=200))},
        n_boot=500,
    )
    assert 0.0 < wrc["p_value_wrc"] <= 1.0


def test_exit_simulator_conservative_gap_through_sequential_partial_and_true_time_exit() -> None:
    """Verify conservative tie-break, gap-through SL inside [low, high], sequential partial+full TP, and true time-only exit."""
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=6, freq="1h")
    # 1. Ambiguous bar hits BOTH SL and TP
    df_amb = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * 6,
            "high": [100.5, 100.5, 108.0, 100.5, 100.5, 100.5],
            "low": [99.5, 99.5, 92.0, 99.5, 99.5, 99.5],
            "close": [100.0] * 6,
            "volume": [1e5] * 6,
            "vol_quote": [1e7] * 6,
            "funding_rate": [0.0] * 6,
            "rv_24": [0.4] * 6,
            "action": ["NO_ACTION", "LONG", "NO_ACTION", "NO_ACTION", "NO_ACTION", "NO_ACTION"],
        }
    )
    cp = CostParameters(market_type="perp")
    cons = run_exit_policy_backtest(
        {"BTC": df_amb},
        ExitSizingPolicy("CONS", stop_mode="fixed", stop_value=0.02, target_mode="fixed_pct", target_value=0.03, intrabar_ordering="conservative"),
        cp,
    )
    opt = run_exit_policy_backtest(
        {"BTC": df_amb},
        ExitSizingPolicy("OPT", stop_mode="fixed", stop_value=0.02, target_mode="fixed_pct", target_value=0.03, intrabar_ordering="optimistic"),
        cp,
    )
    assert cons["ambiguous_same_bar_sl_tp_events"] == 1
    assert cons["out_of_bar_range_fills"] == 0
    assert cons["sl_hits"] == 1 and cons["tp_hits"] == 0
    assert opt["tp_hits"] == 1 and opt["sl_hits"] == 0
    assert opt["net_profit_usdt"] > cons["net_profit_usdt"]

    # 2. Explosive favorable bar traversing BOTH partial TP (1 ATR) AND full TP (2.5 ATR) MUST execute 50/50 sequentially!
    df_exp = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [100.5, 100.5, 112.0, 100.5, 100.5, 100.5],
            "low": [99.5, 99.5, 99.8, 99.5, 99.5, 99.5],
            "close": [100.0, 100.0, 111.0, 100.0, 100.0, 100.0],
            "volume": [1e5] * 6,
            "vol_quote": [1e7] * 6,
            "funding_rate": [0.0] * 6,
            "rv_24": [0.4] * 6,
            "atr_pct_14": [0.02] * 6,
            "action": ["NO_ACTION", "LONG", "NO_ACTION", "NO_ACTION", "NO_ACTION", "NO_ACTION"],
        }
    )
    full_only = run_exit_policy_backtest(
        {"BTC": df_exp},
        ExitSizingPolicy("FULL", stop_mode="atr", stop_value=1.5, target_mode="fixed_atr", target_value=2.5, horizon_bars=4, partial_tp_enabled=False),
        cp,
    )
    part_and_full = run_exit_policy_backtest(
        {"BTC": df_exp},
        ExitSizingPolicy("PART", stop_mode="atr", stop_value=1.5, target_mode="fixed_atr", target_value=2.5, horizon_bars=4, partial_tp_enabled=True, partial_tp_fraction=0.5, partial_tp_atr_mult=1.0),
        cp,
    )
    assert part_and_full["partial_tp_fills"] == 1
    assert part_and_full["tp_hits"] == 1
    assert part_and_full["out_of_bar_range_fills"] == 0
    # 50% closed at +2% and 50% at +5% MUST earn strictly less than 100% closed at +5%
    assert part_and_full["net_profit_usdt"] < full_only["net_profit_usdt"]

    # 3. Genuine TIME_EXIT_ONLY (stop_mode="none") MUST have 0 stop-outs even on -10% drawdown bar
    df_crash = df_amb.copy()
    df_crash.loc[2, "low"] = 85.0
    t_only = run_exit_policy_backtest(
        {"BTC": df_crash},
        ExitSizingPolicy("TIME_ONLY", stop_mode="none", stop_value=0.0, target_mode="time_only", target_value=0.0, horizon_bars=3),
        cp,
    )
    assert t_only["sl_hits"] == 0 and t_only["trade_count"] == 1


def test_microstructure_v2_wall_detector_streak_persistence_and_ct_vals() -> None:
    # 1. Verify _load_ct_vals reads actual okx_instrument_specs.json schema (`swap` key)
    cfg = load_config()
    ct_vals = _load_ct_vals(cfg)
    assert ct_vals["BTC"] == 0.01 and ct_vals["ETH"] == 0.1 and ct_vals["SOL"] == 1.0

    # 2. Challenger G streak persistence across consecutive calls (threshold 0.35!)
    s1 = update_imbalance_streak(0.42, 10_000, None, imbalance_thresh=0.35)
    assert s1 == (1, 1, 10_000)
    s2 = update_imbalance_streak(0.45, 15_000, s1, imbalance_thresh=0.35)
    assert s2 == (1, 2, 15_000)
    # Weak imbalance below pre-registered 0.35 resets streak to 0!
    s_weak = update_imbalance_streak(0.20, 20_000, s2, imbalance_thresh=0.35)
    assert s_weak == (0, 0, 20_000)
    # Gap > 60s resets streak cleanly to 1
    s_gap = update_imbalance_streak(0.45, 100_000, s2, imbalance_thresh=0.35, max_continuity_gap_ms=60_000)
    assert s_gap == (1, 1, 100_000)

    # 3. Challenger H v2 detector: side filtering, out-of-book range, and min USD notional floor
    prev_asks = [(100.0, 10_000.0), (100.5, 10_000.0), (101.0, 120_000.0), (101.5, 10_000.0)]
    curr_asks = [(100.0, 10_000.0), (100.5, 10_000.0), (101.0, 5_000.0), (101.5, 10_000.0)]

    # Genuine BUY aggressor lifting ASK wall -> WALL_ABSORBED
    trades_buy = [{"ts": 1005, "px": "101.0", "sz": "990.0", "side": "buy"}]
    ev_abs = detect_wall_absorption_or_cancellation(prev_asks, curr_asks, "ASK", trades_buy, 1000, 2000, ct_val=1.0)
    assert len(ev_abs) == 1 and ev_abs[0]["classification"] == "WALL_ABSORBED"

    # Opposite SELL aggressor trades MUST NOT mark ASK wall as absorbed!
    trades_sell = [{"ts": 1005, "px": "101.0", "sz": "990.0", "side": "sell"}]
    ev_opp = detect_wall_absorption_or_cancellation(prev_asks, curr_asks, "ASK", trades_sell, 1000, 2000, ct_val=1.0)
    assert len(ev_opp) == 1 and ev_opp[0]["classification"] == "WALL_CANCELLED_OR_SPOOFED"

    # Scrolled strictly outside current book range (price moved DOWN, ASK 101.0 scrolled past max ask 100.8) -> WALL_OUT_OF_BOOK_RANGE!
    curr_asks_lower = [(99.5, 10_000.0), (100.0, 10_000.0), (100.5, 10_000.0), (100.8, 10_000.0)]
    ev_oob = detect_wall_absorption_or_cancellation(prev_asks, curr_asks_lower, "ASK", trades_buy, 1000, 2000, ct_val=1.0)
    assert len(ev_oob) == 1 and ev_oob[0]["classification"] == "WALL_OUT_OF_BOOK_RANGE"

    # $500 dust MUST NOT be flagged as a wall even if 10x median
    dust_asks = [(100.0, 20.0), (100.5, 20.0), (101.0, 500.0), (101.5, 20.0)]
    assert detect_wall_absorption_or_cancellation(dust_asks, dust_asks, "ASK", [], 1000, 2000, ct_val=1.0) == []

    raw_bk = {"ts": "1700000000000", "bids": [["100.0", "10"], ["99.5", "10"]], "asks": [["100.2", "5"], ["100.5", "5"]]}
    parsed = parse_orderbook_metrics(raw_bk, ct_val=1.0)
    assert parsed is not None and parsed["top5_imbalance"] > 0.0 and len(parsed["bids_all"]) == 2


def test_ops_fail_closed_gates_duplicate_reconcile_corrupt_json_and_all_6_plist_vars(tmp_path: Path) -> None:
    # 1. Fail-closed stale data, discrepancy, AND missing verifier outage rejection
    now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    stale_ms = int((now - timedelta(seconds=300)).timestamp() * 1000)
    assert not check_stale_data_and_discrepancy(stale_ms, now, 100_000.0, [100_005.0])["accepted"]

    fresh_ms = int((now - timedelta(seconds=5)).timestamp() * 1000)
    assert not check_stale_data_and_discrepancy(fresh_ms, now, 100_000.0, [100_800.0])["accepted"]
    # Total verifier outage MUST fail CLOSED!
    chk_no_ver = check_stale_data_and_discrepancy(fresh_ms, now, 100_000.0, [], require_verifier=True)
    assert not chk_no_ver["accepted"]
    assert "no_cross_exchange_verifier_available" in chk_no_ver["rejection_reasons"]
    assert check_stale_data_and_discrepancy(fresh_ms, now, 100_000.0, [100_010.0])["accepted"]

    # 2. Sleep/restart gap detection + corrupt JSON resilience
    hb_path = tmp_path / "heartbeat.json"
    hb_path.write_text(json.dumps({"last_ok_utc": "2026-12-13T08:00:00Z"}), encoding="utf-8")
    gap = detect_sleep_or_restart_gap(hb_path, now, expected_interval_seconds=900.0)
    assert gap["gap_detected"] is True and gap["action_required"] == "RUN_CATCHUP_RECONCILIATION"

    hb_path.write_text("{corrupt_json", encoding="utf-8")
    gap_corrupt = detect_sleep_or_restart_gap(hb_path, now, expected_interval_seconds=900.0)
    assert gap_corrupt["gap_detected"] is True

    # 3. Exclusive lock contention check inside workspace artifacts tmp lock
    lock_file = PROJECT_ROOT / "artifacts" / "phase9" / "ops" / "_pytest_lock_check.lock"
    try:
        with exclusive_ops_lock(lock_file) as first:
            assert first is True
            with exclusive_ops_lock(lock_file) as second:
                assert second is False
    finally:
        if lock_file.exists():
            lock_file.unlink()

    # 4. Mocked integration test: duplicate-bar cycle MUST still invoke run_paper_cycle(freeze_new_predictions=False)!
    # Strictly isolated inside workspace temp dir so pytest NEVER contends with live paper_cycle.lock or heartbeat.json!
    iso_ops_root = PROJECT_ROOT / "artifacts" / "phase9" / "_pytest_iso_ops"
    if iso_ops_root.exists():
        shutil.rmtree(iso_ops_root)
    iso_ops_root.mkdir(parents=True, exist_ok=True)
    cfg = load_config().model_copy(update={"artifacts_dir_override": iso_ops_root})
    mock_calls: list[dict] = []

    def _fake_paper_cycle(_cfg, offline_replay_safe=False, freeze_new_predictions=True):
        mock_calls.append({"offline": offline_replay_safe, "freeze": freeze_new_predictions})
        return {
            "frozen_count": 0 if not freeze_new_predictions else 9,
            "reconciled_count": 2,
            "ledger_integrity": {"status": "PASS"},
            "prospective_performance": {"total_frozen_predictions": 27, "reconciled_total": 8},
        }

    try:
        with patch("crypto_assistant_v1.phase9.ops_service.run_paper_cycle", side_effect=_fake_paper_cycle):
            r1 = run_idempotent_paper_ops_cycle(cfg, allow_live_network=False)
            r2 = run_idempotent_paper_ops_cycle(cfg, allow_live_network=False)
        assert r2["duplicate_bar_detected"] is True
        assert r2["status"] == "OK_DUPLICATE_PREVENTED_RECONCILE_ONLY"
        assert r2["cycle_report_summary"]["reconciled_this_cycle"] == 2
        assert mock_calls[-1]["freeze"] is False

        # 6. Watchdog checks both heartbeat & microstructure freshness strictly inside isolated dir (ZERO live pollution!)
        wd = run_watchdog_health_check(cfg)
        assert "microstructure_stream_status" in wd
        assert wd["ledger_integrity"]["status"] == "PASS"
    finally:
        if iso_ops_root.exists():
            shutil.rmtree(iso_ops_root)

    # 5. Validate all dedicated Crypto macOS LaunchAgent plists embed ALL 6 mandatory safety env vars
    plist_dir = PROJECT_ROOT / "ops" / "launchd"
    plists = sorted(plist_dir.glob("com.cryptoassistant.v1.*.plist"))
    assert len(plists) >= 4
    for p in plists:
        with p.open("rb") as fh:
            data = plistlib.load(fh)
        env = data.get("EnvironmentVariables", {})
        assert env.get("REAL_MONEY") == "NO"
        assert env.get("AUTO_TRADING") == "NO"
        assert env.get("EXECUTION_AUTHORIZED") == "false"
        assert env.get("execution_authorized") == "false"
        assert env.get("PROMOTION") == "false"
        assert env.get("PROFITABILITY_STATUS") == "PROFITABILITY_NOT_PROVEN"
