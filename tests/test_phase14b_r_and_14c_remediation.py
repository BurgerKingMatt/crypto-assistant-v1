"""Comprehensive adversarial & verification tests for Phase 14B-R (BLOCKING-01/02, MAJOR-01..06)
and Phase 14C (native OKX PIT collector, separate WeChat research channels, benchmarks, checkpoints, recovery)."""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import AppConfig
from crypto_assistant_v1.notifications.bilingual_ux import (
    render_bilingual_phase14b_research_signal,
    render_bilingual_phase14c_prospective_daily_report,
)
from crypto_assistant_v1.notifications.wechat_serverchan import (
    dispatch_phase14b_separate_research_signals,
    dispatch_phase14c_prospective_daily_report,
)
from crypto_assistant_v1.phase14.leveraged_margin_engine import LeveragedCostProfile, load_okx_tiers_by_mode
from crypto_assistant_v1.phase14b.live_phase14b_paper_engine import (
    PHASE14B_PREREGISTERED_PORTFOLIOS,
    Phase14BLivePaperLedger,
    run_phase14b_live_paper_cycle,
)
from crypto_assistant_v1.phase14b_r.realistic_revalidation import (
    compute_exact_drawdown_suite,
    run_phase14b_r_leverage_stress_tests,
    simulate_realistic_perpetual_path,
)
from crypto_assistant_v1.phase14b_r.timestamp_and_parity_audit import (
    run_preregistration_timestamp_audit,
)
from crypto_assistant_v1.phase14b_r.wechat_fill_audit_v2 import (
    Phase14BRWeChatFillAuditV2Ledger,
    simulate_1m_path_v2_uncontaminated,
)
from crypto_assistant_v1.phase14c.prospective_validation import (
    Phase14CValidationLedger,
    _observed_regimes_since,
    evaluate_prospective_checkpoints,
    run_isolated_failure_and_recovery_drills,
)
from crypto_assistant_v1.safety import PROJECT_ROOT


@pytest.fixture()
def isolated_ws_dir() -> Path:
    d = PROJECT_ROOT / "artifacts" / ".pytest_phase14br_14c_tmp"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        if d.exists():
            shutil.rmtree(d)


def _build_synthetic_breakout_panel() -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic 245-bar 4H panel with clean breakout LONG signal strictly on bar index 236 (and quiet 237..240)."""
    n_bars = 245
    ts = pd.date_range("2026-11-01T00:00:00Z", periods=n_bars, freq="4h", tz="UTC")
    rng = np.random.default_rng(777)
    close = 50_000.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.006, size=n_bars))
    close[220:236] = 52_000.0 + np.linspace(-30.0, 30.0, 16)
    open_p = np.concatenate([[50_000.0], close[:-1]])
    high = np.maximum(open_p, close) * 1.003
    low = np.minimum(open_p, close) * 0.997
    # Bar 236: crisp breakout above EMA20 + 2.2*ATR14 & above EMA100!
    open_p[236], close[236], high[236], low[236] = 52_020.0, 53_800.0, 53_900.0, 52_000.0
    # Bars 237+: pull back inside channel so ONLY bar 236 generates a breakout signal (signal[237:] == 0)!
    for k in range(237, n_bars):
        open_p[k], close[k], high[k], low[k] = 52_100.0, 52_100.0, 52_200.0, 52_000.0
    df = pd.DataFrame({"timestamp": ts, "open": open_p, "high": high, "low": low, "close": close, "volume": 1000.0})
    oi = pd.DataFrame({"timestamp": ts, "okx_oi_ccy": 30_000.0 * np.cumprod(1.0 + np.full(n_bars, 0.005))})
    oi["oi_chg_4h"] = oi["okx_oi_ccy"].pct_change(1, fill_method=None)
    oi.attrs["live_oi_stale"] = False
    oi.attrs["live_oi_age_seconds"] = 30.0
    f_times = pd.date_range("2026-11-01T00:00:00Z", "2026-12-25T00:00:00Z", freq="8h", tz="UTC")
    f_df = pd.DataFrame({"timestamp": f_times, "funding_rate": np.full(len(f_times), 0.0001)})
    return ts, df, oi, f_df


def test_blocking01_adversarial_six_failure_scenarios(isolated_ws_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BLOCKING-01 Adversarial Suite covering ALL 6 mandatory failure modes:
    1. Mac sleep & multi-bar recovery (historical catchup bar MUST emit MISSED_SIGNAL, NEVER fill!).
    2. Expired signal post-recovery (>1800s after bar close -> MISSED_SIGNAL, zero fill).
    3. Delayed/stale market data & missing executable bid/ask -> fail-closed or MISSED_SIGNAL.
    4. Executable bid/ask chased > 25 bps outside valid entry range -> MISSED_SIGNAL, zero fill.
    5. Process termination / restart idempotency (re-running same bar NEVER double-fills).
    6. Network outage & recovery verified via isolated PIT collector drill.
    """
    import crypto_assistant_v1.phase14b.live_phase14b_paper_engine as p14b_live

    ts, df_full, oi_df, f_df = _build_synthetic_breakout_panel()
    monkeypatch.setattr(p14b_live, "load_phase13a_settled_funding_8h", lambda _cfg, _sym: f_df)

    # --- Scenario A: Mac Sleep / Multi-Bar Catchup (bar 236 signal occurred DURING sleep; wake up at bar 238!) ---
    cfg_sleep = AppConfig(artifacts_dir_override=isolated_ws_dir / "sleep_case")
    box = {"end_idx": 236, "mark": 53_800.0, "delay_min": 5, "ob_stale": False, "ob_offset_bps": 1.0, "stale": False}

    monkeypatch.setattr(p14b_live, "load_live_ohlcv_merged", lambda _c, _s, _m, _t: df_full.iloc[: box["end_idx"]].copy())

    def _feeds(_cfg, *, now_dt_override=None):
        if box["stale"]:
            return ({"BTC": {"stale": True}, "ETH": {"stale": True}, "SOL": {"stale": True}}, {}, {})
        lcl = ts[box["end_idx"] - 1] + pd.Timedelta(hours=4)
        obs = (lcl + pd.Timedelta(minutes=max(1, box["delay_min"] - 1))).strftime("%Y-%m-%dT%H:%M:%SZ")
        px = box["mark"]
        ask = px * (1.0 + box["ob_offset_bps"] / 10_000.0)
        bid = px * (1.0 - 1.0 / 10_000.0)
        marks = {
            s: {
                "snapshot_ts_utc": obs, "mark_price": px, "swap_mid": px, "funding_rate_current": 0.0001,
                "age_seconds": 30.0, "stale": False,
                "orderbook_ts_utc": obs, "orderbook_age_seconds": 30.0, "orderbook_stale": box["ob_stale"],
                "best_bid": bid, "best_ask": ask, "spread_bps": 2.0,
            }
            for s in ("BTC", "ETH", "SOL")
        }
        return marks, {s: oi_df for s in ("BTC", "ETH", "SOL")}, {}

    monkeypatch.setattr(p14b_live, "_load_live_mark_oi_and_1m_extremes", _feeds)

    # Inception at bar 235
    now_235 = (ts[235] + pd.Timedelta(hours=4, minutes=5)).to_pydatetime()
    c_init = run_phase14b_live_paper_cycle(cfg_sleep, now_utc_override=now_235)
    assert c_init["status"] == "OK" and c_init["portfolios"][0]["open_positions_count"] == 0

    # Mac sleeps across bars 236 (breakout signal!), 237, and wakes up at bar 238!
    box["end_idx"] = 239  # bars 0..238 closed
    now_238 = (ts[238] + pd.Timedelta(hours=4, minutes=5)).to_pydatetime()
    c_wake = run_phase14b_live_paper_cycle(cfg_sleep, now_utc_override=now_238)
    assert c_wake["status"] == "OK"
    # MUST NOT open retrospective paper positions on catchup bar 236!
    assert c_wake["portfolios"][0]["open_positions_count"] == 0
    assert c_wake["portfolios"][0]["settled_trades"] == 0
    assert c_wake["portfolios"][0]["total_mtm_pnl_usdt"] == 0.0
    assert c_wake["portfolios"][0]["missed_signals_count"] == 3  # BTC, ETH, SOL all logged as MISSED_SIGNAL!
    assert c_wake["portfolios"][0]["actual_forward_fills_count"] == 0
    assert len(c_wake["offline_downtime_shadow_reconstructions"]) >= 3
    assert all(x["fill_classification"] == "HISTORICAL_RECONSTRUCTION" and x["excluded_from_prospective_pnl"] for x in c_wake["offline_downtime_shadow_reconstructions"])

    # --- Scenario B: Expired Signal on Latest Bar (45 min > 30 min validity window) ---
    cfg_exp = AppConfig(artifacts_dir_override=isolated_ws_dir / "expired_case")
    box["end_idx"] = 236
    run_phase14b_live_paper_cycle(cfg_exp, now_utc_override=now_235)
    box["end_idx"] = 237
    box["delay_min"] = 45
    c_exp = run_phase14b_live_paper_cycle(cfg_exp, now_utc_override=(ts[236] + pd.Timedelta(hours=4, minutes=45)).to_pydatetime())
    assert c_exp["portfolios"][0]["open_positions_count"] == 0
    assert c_exp["portfolios"][0]["missed_signals_count"] == 3

    # --- Scenario C: Stale/Missing Executable Bid/Ask Quote -> MISSED_SIGNAL (NEVER falls back to bar close!) ---
    cfg_nob = AppConfig(artifacts_dir_override=isolated_ws_dir / "no_ob_case")
    box["end_idx"] = 236
    box["delay_min"] = 5
    box["ob_stale"] = False
    run_phase14b_live_paper_cycle(cfg_nob, now_utc_override=now_235)
    box["end_idx"] = 237
    box["ob_stale"] = True
    c_nob = run_phase14b_live_paper_cycle(cfg_nob, now_utc_override=(ts[236] + pd.Timedelta(hours=4, minutes=5)).to_pydatetime())
    assert c_nob["portfolios"][0]["open_positions_count"] == 0
    assert c_nob["portfolios"][0]["missed_signals_count"] == 3

    # --- Scenario D: Executable Ask Chased +60 bps (>25 bps range guard) -> MISSED_SIGNAL ---
    cfg_rng = AppConfig(artifacts_dir_override=isolated_ws_dir / "range_case")
    box["end_idx"] = 236
    box["ob_stale"] = False
    box["ob_offset_bps"] = 1.0
    run_phase14b_live_paper_cycle(cfg_rng, now_utc_override=now_235)
    box["end_idx"] = 237
    box["ob_offset_bps"] = 60.0  # Chased +60 bps beyond bar close!
    c_rng = run_phase14b_live_paper_cycle(cfg_rng, now_utc_override=(ts[236] + pd.Timedelta(hours=4, minutes=5)).to_pydatetime())
    assert c_rng["portfolios"][0]["open_positions_count"] == 0
    assert c_rng["portfolios"][0]["missed_signals_count"] == 3

    # --- Scenario E: Valid Forward Fill + Process Crash/Restart Idempotency + Delayed Data Fail-Closed ---
    cfg_ok = AppConfig(artifacts_dir_override=isolated_ws_dir / "valid_restart_case")
    box["end_idx"] = 236
    box["ob_offset_bps"] = 2.0
    run_phase14b_live_paper_cycle(cfg_ok, now_utc_override=now_235)
    box["end_idx"] = 237
    now_236 = (ts[236] + pd.Timedelta(hours=4, minutes=5)).to_pydatetime()
    c_fill1 = run_phase14b_live_paper_cycle(cfg_ok, now_utc_override=now_236)
    c_fill2 = run_phase14b_live_paper_cycle(cfg_ok, now_utc_override=now_236)  # simulated restart on same bar!
    assert c_fill1["portfolios"][0]["open_positions_count"] == 3
    assert c_fill1["portfolios"][0]["actual_forward_fills_count"] == 3
    assert c_fill2["newly_emitted_events_count"] == 0  # idempotent restart: ZERO duplicate fills!
    assert c_fill2["portfolios"][0]["open_positions_count"] == 3
    # Stale market data fails closed without mutating positions!
    box["stale"] = True
    c_st = run_phase14b_live_paper_cycle(cfg_ok, now_utc_override=now_236)
    assert c_st["status"] == "DEGRADED_FAIL_CLOSED"
    assert c_st["portfolios"][0]["open_positions_count"] == 3


def test_blocking02_and_major01_conservative_liq_and_initial_peak_dd() -> None:
    """BLOCKING-02 & MAJOR-01:
    1. A 4H flash crash breaching BOTH 4.5% hard stop AND 10x isolated liquidation MUST liquidate under
       `conservative_liq_before_stop=True` (never assuming stop fills ahead of liquidation).
    2. Drawdown suite MUST preserve initial $10,000 peak (Day-1 -12% loss -> 12% DD, NOT 0%!) and satisfy
       `intrabar_adverse_dd >= 4h_mtm_dd >= daily_dd`.
    """
    tiers = load_okx_tiers_by_mode(margin_mode="ISOLATED")
    cp = LeveragedCostProfile(cost_mult=1.0)
    ts = pd.date_range("2026-01-01T00:00:00Z", periods=6, freq="4h", tz="UTC")
    # Bar 0: signal LONG; Bar 1: enters at 50,000; Bar 2: flash crash -11% to 44,500 (crosses BOTH 4.5% stop AND 10x liq ~45,250!)
    n = len(ts)
    arr = {
        "present": np.ones(n, dtype=bool),
        "open": np.array([50_000.0, 50_000.0, 50_000.0, 48_000.0, 48_000.0, 48_000.0]),
        "high": np.array([50_100.0, 50_100.0, 50_050.0, 48_100.0, 48_100.0, 48_100.0]),
        "low": np.array([49_900.0, 49_900.0, 44_500.0, 47_900.0, 47_900.0, 47_900.0]),
        "close": np.array([50_000.0, 50_000.0, 48_000.0, 48_000.0, 48_000.0, 48_000.0]),
        "mark_open": np.array([50_000.0, 50_000.0, 50_000.0, 48_000.0, 48_000.0, 48_000.0]),
        "mark_high": np.array([50_100.0, 50_100.0, 50_050.0, 48_100.0, 48_100.0, 48_100.0]),
        "mark_low": np.array([49_900.0, 49_900.0, 44_500.0, 47_900.0, 47_900.0, 47_900.0]),
        "mark_close": np.array([50_000.0, 50_000.0, 48_000.0, 48_000.0, 48_000.0, 48_000.0]),
        "has_real_mark": np.ones(n, dtype=bool),
        "atr_14": np.full(n, 500.0),
        "vol_scale": np.ones(n),
        "bar_funding": np.zeros(n),
        "signal": np.array([1, 0, 0, 0, 0, 0], dtype=np.int8),
    }
    prep = {"symbols": ["BTC"], "timeline": ts, "timeline_ns": ts.asi8, "arrays": {"BTC": arr}}
    r_cons = simulate_realistic_perpetual_path(
        prep=prep, stop_mode="CLOSE_CONFIRM_PLUS_HARD", stop_atr_mult=1.8, hard_stop_cap_pct=0.045,
        max_hold_bars=60, exchange_leverage=10.0, margin_allocation_fraction=0.20,
        eval_start=ts[0], eval_end=ts[-1], cp=cp, tiers=tiers, conservative_liq_before_stop=True,
    )
    assert r_cons["liquidations_total"] == 1
    assert r_cons["liquidations_real_mark_window"] == 1
    assert r_cons["optimistic_stop_would_have_saved_count"] == 1
    assert r_cons["drawdown_intrabar_adverse_bound"]["max_drawdown_pct"] >= r_cons["drawdown_4h_mtm"]["max_drawdown_pct"] >= r_cons["drawdown_daily"]["max_drawdown_pct"]

    # Day-1 loss MUST NOT drop initial $10,000 equity peak!
    idx_d = pd.date_range("2026-01-01T00:00:00Z", periods=3, freq="1D", tz="UTC")
    eq_drop = pd.Series([8_800.0, 9_000.0, 9_100.0], index=idx_d)
    dd = compute_exact_drawdown_suite(eq_drop, initial_capital=10_000.0)
    assert abs(dd["max_drawdown_pct"] - 12.0) < 1e-6
    assert abs(dd["initial_capital_drawdown_pct"] - 12.0) < 1e-6


def test_major02_wechat_v2_no_samebar_contamination_no_fallback_and_independent_funding(isolated_ws_dir: Path) -> None:
    """MAJOR-02:
    1. Passive limit fill MUST NOT trigger SL from entry bar's pre-fill high/low!
    2. Funding MUST be recomputed strictly over `(entry_ts, exit_ts]`!
    3. Missing 1m data MUST return `NOT_VERIFIED_MISSING_MARKET_DATA` (`net_pnl_usdt=None`), NEVER falling back!
    4. Versioned correction ledger MUST enforce immutability triggers.
    """
    t0 = pd.Timestamp("2026-12-14T07:59:00Z")
    t1 = pd.Timestamp("2026-12-14T08:00:00Z")
    t2 = pd.Timestamp("2026-12-14T08:01:00Z")
    bars = pd.DataFrame([
        # Entry bar t0 has an intrabar wick UP to 106 (above SHORT SL=105) BEFORE closing at 100!
        {"ts": t0, "open": 100.0, "high": 106.0, "low": 99.5, "close": 100.0},
        # Next bars t1, t2 fall cleanly to 95 (TP=95 hit!)
        {"ts": t1, "open": 100.0, "high": 100.5, "low": 97.0, "close": 97.5},
        {"ts": t2, "open": 97.5, "high": 98.0, "low": 94.5, "close": 95.0},
    ])
    # Settled 8h funding at 08:00 UTC (+0.001 -> SHORT receives positive funding!)
    fmap = {t1: 0.001}
    res = simulate_1m_path_v2_uncontaminated(
        bars, side="SHORT", entry_ts=t0, expiration_ts=t2, entry_price=100.0,
        stop_loss=105.0, take_profit=95.0, notional_usdt=1000.0, fill_fraction=0.50,
        entry_fee_rate=0.0002, exit_fee_rate=0.0005, entry_extra_slip_rate=0.0, exit_slip_rate=0.0,
        settled_fmap=fmap, exclude_entry_bar_intrabar_hl=True,
    )
    assert res["status"] == "SETTLED"
    assert res["exit_reason"] == "TAKE_PROFIT"  # Did NOT falsely stop out on pre-fill wick 106 in bar t0!
    assert res["same_bar_pre_fill_hl_excluded"] is True
    assert res["funding_recomputed_independently"] is True
    assert res["funding_usdt"] > 0.0  # SHORT received 08:00 UTC funding!

    # Missing market data -> NOT_VERIFIED_MISSING_MARKET_DATA (zero fallback!)
    res_miss = simulate_1m_path_v2_uncontaminated(
        pd.DataFrame(columns=["ts", "open", "high", "low", "close"]),
        side="SHORT", entry_ts=t0, expiration_ts=t2, entry_price=100.0,
        stop_loss=105.0, take_profit=95.0, notional_usdt=1000.0, fill_fraction=1.0,
        entry_fee_rate=0.0005, exit_fee_rate=0.0005, entry_extra_slip_rate=0.0, exit_slip_rate=0.0,
        settled_fmap=fmap, exclude_entry_bar_intrabar_hl=False,
    )
    assert res_miss["status"] == "NOT_VERIFIED_MISSING_MARKET_DATA"
    assert res_miss["net_pnl_usdt"] is None

    # v2 correction ledger immutability triggers
    ld = Phase14BRWeChatFillAuditV2Ledger(isolated_ws_dir / "phase14b_r", read_only=False)
    ld.append_record("AUDIT_T1", "PRIMARY", "REC1", {"ok": True})
    assert Phase14BRWeChatFillAuditV2Ledger(isolated_ws_dir / "phase14b_r", read_only=True).verify_integrity(require_initialized=True)["status"] == "PASS"
    con = sqlite3.connect(str(ld.db_path))
    try:
        with pytest.raises(sqlite3.DatabaseError, match="IMMUTABLE_WECHAT_AUDIT_V2_UPDATE_FORBIDDEN"):
            con.execute("UPDATE wechat_fill_audit_v2_events SET channel='HACK' WHERE seq_id=1")
    finally:
        con.close()


def test_phase14c_separate_wechat_channels_checkpoints_and_recovery_zero_prod_pollution(isolated_ws_dir: Path) -> None:
    """Phase 14C Req #9, #10, #11, #12:
    - Separate Phase 14B research signal channel renders all 10 mandatory fields & NEVER mixes with primary channel.
    - Separate Phase 14C daily prospective report renders realized/unrealized/winrate/DD/fees/funding/liqs/benchmarks/sample.
    - 7/30/60/90d checkpoints strictly block premature profitability claims.
    - 4 isolated recovery drills pass with ZERO production DB pollution.
    """
    prod_wdb = PROJECT_ROOT / "artifacts" / "notifications" / "wechat_serverchan.db"
    prod_before = None
    if prod_wdb.is_file():
        con_p = sqlite3.connect(f"file:{prod_wdb}?mode=ro", uri=True)
        try:
            prod_before = int(con_p.execute("SELECT COUNT(*) FROM wechat_delivery_receipts").fetchone()[0])
        finally:
            con_p.close()

    # 1. Verify all 10 mandatory fields in Phase 14B separate research channel renderer!
    ttl, body = render_bilingual_phase14b_research_signal(
        portfolio_label_zh="10x逐仓·20%保证金 OI+费率突破v2",
        portfolio_label_en="10x ISO 20% Margin OI+Funding v2",
        instrument="BTC-USDT",
        action="LONG",
        observed_price=48_000.0,
        entry_range=[47_880.0, 48_120.0],
        stop_loss_text_zh="盘中4.5%硬止损 45,840",
        stop_loss_text_en="4.5% hard stop 45,840",
        exit_rule_zh="1.8 ATR 4H收盘跟踪退出，最长60柱",
        exit_rule_en="1.8 ATR 4H close-confirmed trailing exit, max 60 bars",
        signal_expiration_utc="2026-12-16T04:00:00Z",
        exchange_leverage_x=10.0,
        allocated_margin_usdt=666.67,
        allocated_margin_pct=20.0,
        effective_exposure_x=0.67,
        estimated_liq_price=43_620.0,
    )
    assert "独立研究频道" in ttl
    for req_tok in ("Instrument", "LONG", "Entry Range", "Stop Loss", "Exit Rule", "Signal Expiration", "Exchange Leverage", "Allocated Margin", "Effective Exposure", "Est. Liquidation Price", "43,620", "10x"):
        assert req_tok in body, f"Missing mandatory Req #9 field: {req_tok}"

    # 2. Dispatch via isolated MockTransport & verify strict channel separation + Phase14CValidationLedger recording!
    fake_key = isolated_ws_dir / "fake_p14c.key"
    fake_key.write_text("SCT_FAKE_P14C_UNIT_TEST_KEY\n", encoding="utf-8")
    cfg_iso = AppConfig(
        artifacts_dir_override=isolated_ws_dir,
        notifications={"wechat_serverchan": {"enabled": True, "key_file": str(fake_key)}},
    )
    # Seed minimal Phase 14B ledger & status in isolated dir
    p14b_ld = Phase14BLivePaperLedger(isolated_ws_dir / "phase14b", read_only=False)
    p14b_ld.ensure_portfolio_initialized(PHASE14B_PREREGISTERED_PORTFOLIOS[0])
    p14b_st = {
        "portfolios": [{
            "portfolio_id": "P14B_LIVE_OI_FUND_CLOSECONF_10X_20PCT",
            "strategy_id": "P14B_MTF_OI_FUNDING_CLOSECONF_4H",
            "exchange_leverage_x": 10.0, "margin_allocation_pct": 20.0, "effective_exposure_x": 0.0,
            "last_bar_close_utc": "2026-12-16T00:00:00Z",
        }]
    }

    def _mock_sc(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": 0, "data": {"pushid": "77714099"}})

    res_sig = dispatch_phase14b_separate_research_signals(
        cfg_iso, p14b_st, emit_no_action_verification=True, dry_run=False, transport=httpx.MockTransport(_mock_sc)
    )
    assert len(res_sig) == 1
    assert res_sig[0]["receipt"]["category"] == "phase14b_research_signal"
    assert res_sig[0]["receipt"]["category"] != "research_signal"  # Strictly separate from primary channel!
    assert res_sig[0]["receipt"]["delivered"] is True
    assert Phase14CValidationLedger(isolated_ws_dir / "phase14c", read_only=True).verify_integrity(require_initialized=True)["dispatches_checked"] == 1

    # 3. Daily prospective report dispatch (populated status verifying ALL 8 mandatory daily metrics!)
    pop_status = {
        "preregistration_timestamp_audit_status": "PASS",
        "ledger_integrity": {"status": "PASS"},
        "okx_pit_evidence_store": {"status": "PASS"},
        "portfolios_benchmark_attribution": [{
            "portfolio_id": "P14B_LIVE_OI_FUND_CLOSECONF_10X_20PCT",
            "exchange_leverage_x": 10.0,
            "margin_allocation_pct": 20.0,
            "eligible_4h_bars_evaluated": 12,
            "missed_signals_count": 0,
            "performance": {
                "realized_net_pnl_usdt": 125.50, "unrealized_mtm_pnl_usdt": -15.25,
                "total_mtm_pnl_usdt": 110.25, "total_mtm_roi_pct": 1.1025,
                "win_rate_pct": 66.7, "max_drawdown_pct": 2.34,
                "fees_usdt": 14.20, "slippage_usdt": 6.80, "funding_pnl_usdt": -1.45,
                "settled_trades": 3, "open_positions_count": 1, "liquidation_count": 0,
            },
            "isolated_matched_benchmarks": {"ew3_1x_passive_long_pnl_usdt": -45.0, "btc_1x_passive_long_pnl_usdt": -60.0},
            "attribution": {"matched_market_beta_usdt": -12.0, "net_timing_alpha_usdt": 122.25},
        }],
        "checkpoints_evaluation": [{
            "portfolio_id": "P14B_LIVE_OI_FUND_CLOSECONF_10X_20PCT",
            "elapsed_days_wallclock": 2.0,
            "checkpoints": [{"target_days": 7, "status": "INSUFFICIENT_OBSERVATION_WINDOW"}],
        }],
    }
    p14c_st_path = isolated_ws_dir / "phase14c" / "phase14c_live_status.json"
    p14c_st_path.parent.mkdir(parents=True, exist_ok=True)
    p14c_st_path.write_text(json.dumps(pop_status), encoding="utf-8")
    res_day = dispatch_phase14c_prospective_daily_report(
        cfg_iso, slot_label="UnitTest", dedup_key="p14c_daily_unit_test", dry_run=False, transport=httpx.MockTransport(_mock_sc)
    )
    assert res_day["receipt"]["category"] == "phase14c_prospective_daily_report"
    assert res_day["receipt"]["delivered"] is True
    for tok in ("+$125.50", "-$15.25", "+$110.25", "66.7%", "2.34%", "$14.20", "$6.80", "-$1.45", "0 次", "+$122.25"):
        assert tok in res_day["body_rendered"], f"Missing rendered Phase 14C daily metric: {tok}"

    # 4. Recovery drills PASS & production timestamp audit + checkpoints PASS cleanly
    drills = run_isolated_failure_and_recovery_drills(cfg_iso, write_deliverables=False)
    assert drills["overall_status"] == "PASS"

    prod_cfg = AppConfig()
    ts_res = run_preregistration_timestamp_audit(prod_cfg, write_deliverables=False)
    assert ts_res["status"] == "PASS"
    assert len(ts_res["invalid_records_preserved_and_excluded"]) == 0
    cp_res = evaluate_prospective_checkpoints(prod_cfg, write_deliverables=False)
    assert cp_res["any_profitability_claim_authorized"] is False
    assert all(c["status"] == "INSUFFICIENT_OBSERVATION_WINDOW" for p in cp_res["portfolios"] for c in p["checkpoints"])

    # Verify ZERO pollution to production WeChat DB!
    if prod_before is not None:
        con_p2 = sqlite3.connect(f"file:{prod_wdb}?mode=ro", uri=True)
        try:
            prod_after = int(con_p2.execute("SELECT COUNT(*) FROM wechat_delivery_receipts").fetchone()[0])
            assert prod_after == prod_before
        finally:
            con_p2.close()


def test_round1_audit_remediations_idempotency_deleted_db_live_2a_2c_and_regimes(
    isolated_ws_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit verification of Round-1 independent audit fixes:
    1. BLOCKING-B1: Deleted v2 audit DB detected via marker even when `require_initialized=False`.
    2. BLOCKING-B2 & MINOR-B1: Repeat 15-min polling of `dispatch_phase14b_separate_research_signals` after an
       `OPEN_LONG` event writes EXACTLY 1 row to BOTH `wechat_serverchan.db` AND `p14c_research_signal_dispatches`
       (ZERO `SKIPPED_DUPLICATE` ledger spam!), and renders actual single-position equity % (6.7%, cap 20.0%).
    3. MAJOR-B2 & MINOR-B3: Live engine 2A conservative liq-before-stop, 2C forming-bar 0.75% mark/trade divergence
       buffer + uncapped 1m range slip + `exit_observed_utc`, AND pre-bar-close `orderbook_ts_utc < bar_close_utc` rejection.
    4. MAJOR-B3: `_observed_regimes_since` accumulates multiple distinct regimes across persisted snapshots.
    5. MINOR-A1: Stress test account equity loss NEVER exceeds 100.0% across all 306 scenarios.
    """
    import crypto_assistant_v1.phase14b.live_phase14b_paper_engine as p14b_live

    # 1. BLOCKING-B1: Deleted v2 audit DB detected via marker even with default `require_initialized=False`
    v2_dir = isolated_ws_dir / "v2_del_test"
    ld_v2 = Phase14BRWeChatFillAuditV2Ledger(v2_dir, read_only=False)
    ld_v2.append_record("WX_V2_DEL_1", "PRIMARY", "R1", {"ok": True})
    (v2_dir / "wechat_fill_audit_v2.json").write_text('{"ok": true}', encoding="utf-8")
    ld_v2.db_path.unlink()
    del_chk = Phase14BRWeChatFillAuditV2Ledger(v2_dir, read_only=True).verify_integrity()
    assert del_chk["status"] == "FAIL" and "missing_v2_audit_db" in del_chk["reason"]

    # 2. BLOCKING-B2 & MINOR-B1: Repeat dispatcher polling idempotency (EXACTLY 1 receipt + 1 dispatch row!)
    disp_dir = isolated_ws_dir / "disp_idem_test"
    fake_key = disp_dir / "fake_k.key"
    disp_dir.mkdir(parents=True, exist_ok=True)
    fake_key.write_text("SCT_FAKE_IDEM_TEST_KEY\n", encoding="utf-8")
    cfg_disp = AppConfig(
        artifacts_dir_override=disp_dir,
        notifications={"wechat_serverchan": {"enabled": True, "key_file": str(fake_key)}},
    )
    p14b_ld = Phase14BLivePaperLedger(disp_dir / "phase14b", read_only=False)
    spec0 = PHASE14B_PREREGISTERED_PORTFOLIOS[0]
    p14b_ld.ensure_portfolio_initialized(spec0)
    st0 = p14b_ld.get_state(spec0["portfolio_id"])
    assert st0 is not None
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p14b_ld.commit_atomic_update(st0, [{
        "event_id": f"{spec0['portfolio_id']}:OPEN:BTC:{now_iso}:LONG",
        "portfolio_id": spec0["portfolio_id"],
        "strategy_id": spec0["strategy_id"],
        "event_type": "OPEN_LONG",
        "bar_close_utc": now_iso,
        "payload": {
            "symbol": "BTC", "side": "LONG", "fill_classification": "ACTUAL_FORWARD_PAPER_FILL",
            "entry_fill_price": 50_000.0, "bar_close_reference_price": 49_995.0,
            "allocated_margin_usdt": 666.67, "liq_price_est": 45_500.0,
            "hard_stop": 47_750.0, "trail_stop": 48_500.0,
        },
    }])
    p14b_st_doc = {
        "portfolios": [{
            "portfolio_id": spec0["portfolio_id"], "strategy_id": spec0["strategy_id"],
            "exchange_leverage_x": 10.0, "margin_allocation_pct": 20.0,
            "wallet_balance_usdt": 9_330.0, "allocated_margin_usdt": 666.67,
            "effective_exposure_x": 0.67, "last_bar_close_utc": now_iso,
        }]
    }
    sent_bodies: list[str] = []

    def _mock_sc_cnt(req: httpx.Request) -> httpx.Response:
        sent_bodies.append(req.content.decode("utf-8", errors="ignore"))
        return httpx.Response(200, json={"code": 0, "data": {"pushid": f"888000{len(sent_bodies)}"}})

    r1 = dispatch_phase14b_separate_research_signals(cfg_disp, p14b_st_doc, dry_run=False, transport=httpx.MockTransport(_mock_sc_cnt))
    r2 = dispatch_phase14b_separate_research_signals(cfg_disp, p14b_st_doc, dry_run=False, transport=httpx.MockTransport(_mock_sc_cnt))
    r3 = dispatch_phase14b_separate_research_signals(cfg_disp, p14b_st_doc, dry_run=False, transport=httpx.MockTransport(_mock_sc_cnt))
    assert len(r1) == 1 and len(r2) == 0 and len(r3) == 0  # Zero repeat pushes!
    assert len(sent_bodies) == 1
    assert "6.7%" in sent_bodies[0] and "20.0%" in sent_bodies[0]  # Actual single-pos % AND portfolio cap!
    # Verify EXACTLY 1 row in BOTH wechat_serverchan.db AND immutable p14c_research_signal_dispatches!
    con_w = sqlite3.connect(str(disp_dir / "notifications" / "wechat_serverchan.db"))
    try:
        assert int(con_w.execute("SELECT COUNT(*) FROM wechat_delivery_receipts").fetchone()[0]) == 1
    finally:
        con_w.close()
    assert Phase14CValidationLedger(disp_dir / "phase14c", read_only=True).verify_integrity(require_initialized=True)["dispatches_checked"] == 1

    # 3. MAJOR-B2 & MINOR-B3: Pre-bar-close OB rejection + Live 2A conservative liq + Live 2C 0.75% mark-div liq!
    ts, df_full, oi_df, f_df = _build_synthetic_breakout_panel()
    monkeypatch.setattr(p14b_live, "load_phase13a_settled_funding_8h", lambda _cfg, _sym: f_df)

    # 3a. MINOR-B3: Fresh quote (age <= 300s) observed BEFORE bar_close_utc MUST be rejected as MISSED_SIGNAL!
    cfg_pre = AppConfig(artifacts_dir_override=isolated_ws_dir / "pre_bar_ob_case")
    st_box: dict[str, Any] = {"end_idx": 236, "ob_before_close": False, "m1_low": None, "df_cur": df_full.copy()}
    monkeypatch.setattr(p14b_live, "load_live_ohlcv_merged", lambda _c, _s, _m, _t: st_box["df_cur"].iloc[: st_box["end_idx"]].copy())

    def _feeds_live(_cfg, *, now_dt_override=None):
        lcl = ts[st_box["end_idx"] - 1] + pd.Timedelta(hours=4)
        ob_ts = (lcl - pd.Timedelta(seconds=10)) if st_box["ob_before_close"] else (lcl + pd.Timedelta(seconds=30))
        px = 53_800.0
        marks = {
            s: {
                "snapshot_ts_utc": (lcl + pd.Timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "mark_price": px, "swap_mid": px, "funding_rate_current": 0.0001,
                "age_seconds": 10.0, "stale": False,
                "orderbook_ts_utc": ob_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "orderbook_age_seconds": 30.0, "orderbook_stale": False,
                "best_bid": px - 5.0, "best_ask": px + 5.0, "spread_bps": 1.8,
            }
            for s in ("BTC", "ETH", "SOL")
        }
        m1_map = {}
        if st_box["m1_low"] is not None:
            m1_ts = lcl + pd.Timedelta(minutes=10)
            m1_map = {
                s: pd.DataFrame([{"timestamp": m1_ts, "open": px, "high": px + 10.0, "low": st_box["m1_low"], "close": px}])
                for s in ("BTC", "ETH", "SOL")
            }
        return marks, {s: oi_df for s in ("BTC", "ETH", "SOL")}, m1_map

    monkeypatch.setattr(p14b_live, "_load_live_mark_oi_and_1m_extremes", _feeds_live)
    now_235 = (ts[235] + pd.Timedelta(hours=4, minutes=2)).to_pydatetime()
    run_phase14b_live_paper_cycle(cfg_pre, now_utc_override=now_235)
    st_box["end_idx"] = 237
    st_box["ob_before_close"] = True
    c_pre = run_phase14b_live_paper_cycle(cfg_pre, now_utc_override=(ts[236] + pd.Timedelta(hours=4, minutes=1)).to_pydatetime())
    assert c_pre["portfolios"][0]["open_positions_count"] == 0 and c_pre["portfolios"][0]["missed_signals_count"] == 3

    # 3b. MAJOR-B2: Live 2C forming-bar liquidation via 0.75% mark/trade divergence buffer on 1m extreme + exact `exit_observed_utc`!
    cfg_2c = AppConfig(artifacts_dir_override=isolated_ws_dir / "live_2c_liq_case")
    st_box["end_idx"] = 236
    st_box["ob_before_close"] = False
    st_box["m1_low"] = None
    run_phase14b_live_paper_cycle(cfg_2c, now_utc_override=now_235)
    st_box["end_idx"] = 237
    now_236 = (ts[236] + pd.Timedelta(hours=4, minutes=2)).to_pydatetime()
    c_open = run_phase14b_live_paper_cycle(cfg_2c, now_utc_override=now_236)
    assert c_open["portfolios"][0]["open_positions_count"] == 3
    liq_btc = float(c_open["portfolios"][0]["open_positions"]["BTC"]["liq_price_est"])
    # Set 1m trade low strictly ABOVE liq_btc by +0.4% (so raw trade low > liq, BUT after 0.75% mark/trade buffer it breaches liq_btc!)
    st_box["m1_low"] = liq_btc * 1.004
    now_236_later = (ts[236] + pd.Timedelta(hours=4, minutes=15)).to_pydatetime()
    c_2c = run_phase14b_live_paper_cycle(cfg_2c, now_utc_override=now_236_later)
    assert c_2c["portfolios"][0]["open_positions_count"] == 0
    assert c_2c["portfolios"][0]["liquidation_count"] == 3
    con_2c = sqlite3.connect(str(isolated_ws_dir / "live_2c_liq_case" / "phase14b" / "phase14b_paper_ledger.db"))
    try:
        ex_rows = con_2c.execute("SELECT event_type, payload_json FROM p14b_paper_events WHERE event_type = 'LIQUIDATION_ISOLATED_LIVE'").fetchall()
        assert len(ex_rows) >= 3
        pl_ex = json.loads(ex_rows[0][1])
        assert pl_ex["exit_observed_utc"] == now_236_later.strftime("%Y-%m-%dT%H:%M:%SZ")
    finally:
        con_2c.close()

    # 3c. MAJOR-B2: Live 2A confirmed-bar conservative liq-before-stop!
    cfg_2a = AppConfig(artifacts_dir_override=isolated_ws_dir / "live_2a_liq_case")
    st_box["end_idx"] = 236
    st_box["m1_low"] = None
    run_phase14b_live_paper_cycle(cfg_2a, now_utc_override=now_235)
    st_box["end_idx"] = 237
    c_o2a = run_phase14b_live_paper_cycle(cfg_2a, now_utc_override=now_236)
    assert c_o2a["portfolios"][0]["open_positions_count"] == 3
    # Next confirmed 4H bar (237) flashes down -10.5% crossing BOTH 4.5% stop AND 10x isolated liq!
    df_crash = df_full.copy()
    df_crash.loc[237, "open"] = 53_800.0
    df_crash.loc[237, "low"] = 47_500.0
    df_crash.loc[237, "close"] = 51_000.0
    st_box["df_cur"] = df_crash
    st_box["end_idx"] = 238
    c_2a = run_phase14b_live_paper_cycle(cfg_2a, now_utc_override=(ts[237] + pd.Timedelta(hours=4, minutes=2)).to_pydatetime())
    assert c_2a["portfolios"][0]["open_positions_count"] == 0
    assert c_2a["portfolios"][0]["liquidation_count"] == 3

    # 4. MAJOR-B3: Multi-regime accumulation across persisted Phase 14C snapshots
    reg_dir = isolated_ws_dir / "multi_regime_test"
    cfg_reg = AppConfig(artifacts_dir_override=reg_dir)
    ld_r = Phase14CValidationLedger(reg_dir / "phase14c", read_only=False)
    ld_r.append_validation_event("SNAP_R1", "PROSPECTIVE_MONITOR_SNAPSHOT", {"primary_regime": "BULL_TREND"})
    ld_r.append_validation_event("SNAP_R2", "PROSPECTIVE_MONITOR_SNAPSHOT", {"primary_regime": "SIDEWAYS"})
    (reg_dir / "latest").mkdir(parents=True, exist_ok=True)
    (reg_dir / "latest" / "MARKET_REGIME.json").write_text('{"primary_regime": "HIGH_VOLATILITY"}', encoding="utf-8")
    obs_regs = _observed_regimes_since(cfg_reg, "2026-12-15T00:00:00Z")
    assert obs_regs == ["BULL_TREND", "HIGH_VOLATILITY", "SIDEWAYS"]

    # 5. MINOR-A1: Stress test account equity loss MUST NEVER exceed 100.0%!
    st_rows = run_phase14b_r_leverage_stress_tests(load_okx_tiers_by_mode(margin_mode="ISOLATED"))
    assert len(st_rows) == 306
    assert max(r["account_equity_loss_pct"] for r in st_rows) <= 100.0
