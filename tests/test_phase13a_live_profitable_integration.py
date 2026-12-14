"""Phase 13A Regression Tests:
- Historical-to-live causal feature & execution parity for all 5 historically profitable Phase 12 strategies.
- Isolated 10,000 USDT / 1x paper portfolios, exact Realized + Unrealized == Total MTM identity,
  native frequency discipline (zero artificial intraday signals), entry/scale/rebalance/funding/stop/exit.
- Append-only SHA-256 hash-chained SQLite ledger immutability triggers, WAL-safe RO probe, fail-closed guards.
- Unified signal engine integration + immediate & scheduled bilingual WeChat notification UX (zero raw IDs).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.bilingual_ux import BILINGUAL_DISCLAIMER
from crypto_assistant_v1.notifications.wechat_serverchan import (
    ServerChanWeChatNotifier,
    dispatch_phase13a_immediate_alerts,
    format_wechat_profitability_report_zh,
)
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
from crypto_assistant_v1.phase12.adaptive_benchmark import (
    run_regime_gated_quattro_4h,
    run_regime_gated_tradelab_tsmom,
)
from crypto_assistant_v1.phase12.signal_engine import build_unified_signals
from crypto_assistant_v1.phase13a.live_marketdata import (
    TRADELAB_BASKET_ASSETS,
    collect_phase13a_market_data,
    load_phase13a_live_spot_prices,
    load_phase13a_settled_funding_8h,
    load_phase13a_spot_1d_merged,
)
from crypto_assistant_v1.phase13a.live_paper_engine import (
    PHASE13A_TARGET_STRATEGY_IDS,
    Phase13AProspectiveLedger,
    compute_quattro_4h_causal_panel,
    compute_tradelab_basket_causal_panel,
    ensure_phase13a_preregistration,
    run_phase13a_live_paper_cycle,
)
from crypto_assistant_v1.safety import PROJECT_ROOT


def _make_1d_series(n: int = 260, start: str = "2026-01-01", base: float = 100.0, drift: float = 0.002, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq="1D", tz="UTC")
    rets = drift + rng.normal(0.0, 0.01, size=n)
    close = base * np.exp(np.cumsum(rets))
    open_p = np.concatenate([[base], close[:-1]])
    high = np.maximum(open_p, close) * 1.01
    low = np.minimum(open_p, close) * 0.99
    return pd.DataFrame({"timestamp": ts, "open": open_p, "high": high, "low": low, "close": close, "volume": 1000.0})


def _make_4h_series(n: int = 1600, start: str = "2026-01-01", base: float = 100.0, drift: float = 0.0005, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq="4h", tz="UTC")
    rets = drift + rng.normal(0.0, 0.004, size=n)
    close = base * np.exp(np.cumsum(rets))
    open_p = np.concatenate([[base], close[:-1]])
    high = np.maximum(open_p, close) * 1.005
    low = np.minimum(open_p, close) * 0.995
    return pd.DataFrame({"timestamp": ts, "open": open_p, "high": high, "low": low, "close": close, "volume": 500.0})


def test_phase13a_historical_to_live_feature_parity_and_zero_lookahead() -> None:
    """Verify exact causal feature parity against Phase 12 backtest and zero look-ahead under future mutation."""
    frames = {sym: _make_1d_series(260, base=50.0 + 10.0 * i, drift=0.0025, seed=20 + i) for i, sym in enumerate(TRADELAB_BASKET_ASSETS)}
    cutoff_dt = datetime(2026, 9, 10, 0, 0, 0, tzinfo=timezone.utc)
    cp = ExecutionCostProfile()
    one_way = cp.spot_taker_fee + cp.spot_half_spread + cp.base_slippage

    p_clean, _ = compute_tradelab_basket_causal_panel(frames, one_way_rebalance_cost=one_way, now_utc=cutoff_dt)

    # Mutate all bars strictly AFTER cutoff_dt massively -> causal panel up to cutoff_dt MUST be bit-for-bit identical!
    frames_mut = {}
    for sym, df in frames.items():
        m = df.copy()
        m.loc[m["timestamp"] >= pd.Timestamp(cutoff_dt), ["open", "high", "low", "close"]] *= 9.5
        frames_mut[sym] = m
    p_mut, _ = compute_tradelab_basket_causal_panel(frames_mut, one_way_rebalance_cost=one_way, now_utc=cutoff_dt)
    pd.testing.assert_frame_equal(p_clean, p_mut)

    # Exact parity against `run_regime_gated_tradelab_tsmom()` exposure on the same bars
    det_all = pd.Series("BULL_TREND", index=p_clean.index)
    bt = run_regime_gated_tradelab_tsmom(
        frames,
        det_all,
        regime_exposure_map={"BULL_TREND": 1.0, "BEAR_TREND": 1.0, "SIDEWAYS": 1.0, "HIGH_VOLATILITY": 1.0, "UNKNOWN": 1.0},
        start_utc="2026-08-01T00:00:00Z",
        end_utc=cutoff_dt.isoformat(),
        cost_profile=cp,
    )
    # bt["exposure"][t] == raw_tsmom_exposure[t-1] (strictly causal shift(1))!
    expected_exp = p_clean["raw_tsmom_exposure"].shift(1).reindex(bt["exposure"].index).fillna(0.0)
    np.testing.assert_allclose(bt["exposure"].to_numpy(), expected_exp.to_numpy(), atol=1e-9)

    # Quattro 4H causal panel zero-lookahead check
    df4 = _make_4h_series(1600, base=40000.0, drift=0.0004, seed=41)
    df1 = _make_1d_series(260, base=40000.0, drift=0.0024, seed=42)
    q_clean = compute_quattro_4h_causal_panel(df4, df1, now_utc=cutoff_dt)
    df4_mut = df4.copy()
    df4_mut.loc[df4_mut["timestamp"] >= pd.Timestamp(cutoff_dt), ["open", "high", "low", "close"]] *= 0.25
    df1_mut = df1.copy()
    df1_mut.loc[df1_mut["timestamp"] >= pd.Timestamp(cutoff_dt), ["open", "high", "low", "close"]] *= 0.25
    q_mut = compute_quattro_4h_causal_panel(df4_mut, df1_mut, now_utc=cutoff_dt)
    pd.testing.assert_frame_equal(q_clean, q_mut)


def test_phase13a_isolated_portfolios_lifecycle_funding_stop_mtm_and_wechat() -> None:
    """End-to-end multi-bar simulation of ALL 5 Phase 13A strategies verifying:
    - Isolated 10k/1x accounts & exact Realized + Unrealized == Total MTM identity at every step.
    - Native frequency discipline (intraday re-run creates ZERO duplicate bar signals).
    - Daily basket open -> HV 0.5x scale-down -> BEAR regime_exit with fees & slippage.
    - 4H Quattro Multi breakout LONG -> 8h funding settlement -> hard_stop / regime_exit.
    - Unified signal engine integration & bilingual WeChat immediate + scheduled report UX (zero raw P12_* leaks).
    """
    cfg = load_config()
    tmp_root = PROJECT_ROOT / "artifacts" / "_pytest_phase13a_e2e"
    try:
        cfg_iso = cfg.model_copy(update={"artifacts_dir_override": tmp_root / "artifacts", "data_dir_override": tmp_root / "data"})
        cp = ExecutionCostProfile()

        # Construct strong uptrend 7-asset 1D spot series (240 days: 2026-01-01 .. 2026-08-28)
        # Day 235 (2026-08-24) -> BULL_TREND (raw TSMOM=1.0)
        # Day 236 (2026-08-25) -> HIGH_VOLATILITY (BEAR_AVOID_HV05 & ADAPTIVE_WF_STAT scale 1.0 -> 0.5!)
        # Day 237 (2026-08-26) -> BEAR_TREND (BEAR_AVOID_HV05 & ADAPTIVE_WF_STAT regime_exit to 0.0!)
        spot_1d = {}
        for i, sym in enumerate(TRADELAB_BASKET_ASSETS):
            ts = pd.date_range("2026-01-01", periods=240, freq="1D", tz="UTC")
            px = (50.0 + 20.0 * i) * np.exp(np.linspace(0.0, 0.85, 240))
            spot_1d[sym] = pd.DataFrame(
                {"timestamp": ts, "open": px * 0.998, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1000.0}
            )

        # Construct 4H swap series for BTC, ETH, SOL where bar 2026-08-24T04:00Z breaks out above dhigh20 & d_ema200,
        # bar 2026-08-24T08:00Z enters LONG at open & pays 8h funding, bar 2026-08-24T12:00Z drops -6% hitting 5% hard_stop!
        q4 = {}
        q1 = {}
        f8 = {}
        for i, sym in enumerate(("BTC", "ETH", "SOL")):
            base = 40000.0 if sym == "BTC" else (2000.0 if sym == "ETH" else 100.0)
            ts1 = pd.date_range("2026-01-01", periods=240, freq="1D", tz="UTC")
            p1 = base * np.exp(np.linspace(0.0, 0.35, 240))
            q1[sym] = pd.DataFrame({"timestamp": ts1, "open": p1, "high": p1 * 1.01, "low": p1 * 0.99, "close": p1, "volume": 5000.0})

            ts4 = pd.date_range("2026-08-10T00:00:00Z", periods=100, freq="4h", tz="UTC")
            # Flat consolidation at base * 1.50 (well above EMA200 ~ base*1.25), then crisp breakout at idx=85 (2026-08-24T04:00Z)
            p4 = np.full(100, base * 1.50)
            h4 = np.full(100, base * 1.51)
            l4 = np.full(100, base * 1.49)
            o4 = np.full(100, base * 1.50)
            # Breakout bar idx=85 (2026-08-24T04:00Z, closes 08:00Z) — inception bar (preview only, zero retroactive fill)
            p4[85] = base * 1.56
            h4[85] = base * 1.57
            # Bar idx=86 (2026-08-24T08:00Z, closes 12:00Z): closes at 1.58*base > dhigh20 -> IMMEDIATELY opens LONG at 12:00Z!
            o4[86] = base * 1.56
            p4[86] = base * 1.58
            h4[86] = base * 1.59
            l4[86] = base * 1.55
            # Bar idx=87 (2026-08-24T12:00Z, closes 16:00Z): stays safely above 5% stop (1.58*0.95=1.501), settles 16:00Z 8h funding!
            o4[87] = base * 1.58
            h4[87] = base * 1.59
            l4[87] = base * 1.55
            p4[87] = base * 1.57
            # Bar idx=88 (2026-08-24T16:00Z, closes 20:00Z): sharp wick hits 5% hard_stop (1.501)!
            o4[88] = base * 1.57
            h4[88] = base * 1.58
            l4[88] = base * 1.46  # <= stop_px!
            p4[88] = base * 1.49
            o4[89:] = base * 1.49
            p4[89:] = base * 1.49
            h4[89:] = base * 1.50
            l4[89:] = base * 1.48
            q4[sym] = pd.DataFrame({"timestamp": ts4, "open": o4, "high": h4, "low": l4, "close": p4, "volume": 1000.0})
            f8[sym] = pd.DataFrame(
                [
                    {"timestamp": pd.Timestamp("2026-08-24T08:00:00Z"), "funding_rate": 0.0002, "source": "okx_settled_funding_history"},
                    {"timestamp": pd.Timestamp("2026-08-24T16:00:00Z"), "funding_rate": 0.0005, "source": "okx_settled_funding_history"},
                ]
            )

        reg_idx = pd.DatetimeIndex(spot_1d["BTC"]["timestamp"])
        det_reg = pd.Series("BULL_TREND", index=reg_idx)
        det_reg.loc[det_reg.index == pd.Timestamp("2026-08-25T00:00:00Z")] = "HIGH_VOLATILITY"
        det_reg.loc[det_reg.index >= pd.Timestamp("2026-08-26T00:00:00Z")] = "BEAR_TREND"
        stat_reg = det_reg.copy()

        def _assert_mtm_identities(doc: dict) -> None:
            assert len(doc["strategies"]) == 5
            assert {s["strategy_id"] for s in doc["strategies"]} == set(PHASE13A_TARGET_STRATEGY_IDS)
            for s in doc["strategies"]:
                diff = abs((s["realized_net_pnl_usdt"] + s["unrealized_net_pnl_usdt"]) - s["total_mtm_pnl_usdt"])
                assert diff < 1e-3, f"MTM identity drift on {s['strategy_id']}: {s}"
                assert s["profitability_status"] == "PROFITABILITY_NOT_PROVEN"

        # Step 1 (Inception at 2026-08-24 08:15 UTC):
        # - Daily bar 2026-08-23 closed -> BULL_TREND -> 3 daily basket strategies open 1.0x LONG cleanly!
        # - 4H bar idx=85 (04:00Z..08:00Z) closes with breakout preview -> Quattro stays FLAT on inception (zero retroactive fill)!
        t1 = datetime(2026, 8, 24, 8, 15, 0, tzinfo=timezone.utc)
        live_sp_1 = {s: float(spot_1d[s].loc[spot_1d[s]["timestamp"] == pd.Timestamp("2026-08-23T00:00:00Z"), "close"].iloc[0]) for s in TRADELAB_BASKET_ASSETS}
        live_sw_1 = {s: float(q4[s].iloc[85]["close"]) for s in ("BTC", "ETH", "SOL")}
        r1 = run_phase13a_live_paper_cycle(
            cfg_iso,
            now_utc=t1,
            cost_profile=cp,
            asset_1d_frames_override=spot_1d,
            quattro_4h_override=q4,
            quattro_1d_override=q1,
            funding_8h_override=f8,
            det_regime_override=det_reg,
            stat_regime_override=stat_reg,
            live_spot_prices_override=live_sp_1,
            live_swap_prices_override=live_sw_1,
        )
        _assert_mtm_identities(r1)
        by_id1 = {s["strategy_id"]: s for s in r1["strategies"]}
        assert by_id1["P12_UNCOND_TRADELAB_TSMOM_1X"]["open_positions"] == 1
        assert by_id1["P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X"]["open_positions"] == 1
        assert by_id1["P12_ADAPTIVE_NESTED_WF_STAT_1X"]["open_positions"] == 1
        # Zero retroactive fill on Quattro inception bar!
        assert by_id1["P12_UNCOND_QUATTRO_MULTI_1X"]["open_positions"] == 0
        assert by_id1["P12_REGIME_BULL_QUATTRO_MULTI_1X"]["open_positions"] == 0
        assert by_id1["P12_UNCOND_QUATTRO_MULTI_1X"]["latest_signal"]["action"] == "LONG"

        # Step 1b (Intraday re-run 30 mins later with HIGHER spot prices):
        # MUST emit ZERO new signals & update live MTM unrealized P&L strictly upward!
        ev_count_before = Phase13AProspectiveLedger(cfg_iso.artifacts_dir / "phase13a", read_only=True).verify_integrity()["events_checked"]
        live_sp_1b = {s: p * 1.03 for s, p in live_sp_1.items()}
        r1b = run_phase13a_live_paper_cycle(
            cfg_iso,
            now_utc=t1 + timedelta(minutes=30),
            cost_profile=cp,
            asset_1d_frames_override=spot_1d,
            quattro_4h_override=q4,
            quattro_1d_override=q1,
            funding_8h_override=f8,
            det_regime_override=det_reg,
            stat_regime_override=stat_reg,
            live_spot_prices_override=live_sp_1b,
            live_swap_prices_override=live_sw_1,
        )
        _assert_mtm_identities(r1b)
        ev_count_after = Phase13AProspectiveLedger(cfg_iso.artifacts_dir / "phase13a", read_only=True).verify_integrity()["events_checked"]
        assert ev_count_after == ev_count_before  # Zero artificial intraday signals!
        assert r1b["newly_emitted_events_count"] == 0
        by_id1b = {s["strategy_id"]: s for s in r1b["strategies"]}
        assert by_id1b["P12_UNCOND_TRADELAB_TSMOM_1X"]["unrealized_net_pnl_usdt"] > 200.0

        # Step 2 (2026-08-24 12:15 UTC): 4H bar idx=86 closes -> BOTH Quattro Multi strategies open 3 LONG sleeves!
        t2 = datetime(2026, 8, 24, 12, 15, 0, tzinfo=timezone.utc)
        live_sw_2 = {s: float(q4[s].iloc[86]["close"]) for s in ("BTC", "ETH", "SOL")}
        r2 = run_phase13a_live_paper_cycle(
            cfg_iso,
            now_utc=t2,
            cost_profile=cp,
            asset_1d_frames_override=spot_1d,
            quattro_4h_override=q4,
            quattro_1d_override=q1,
            funding_8h_override=f8,
            det_regime_override=det_reg,
            stat_regime_override=stat_reg,
            live_spot_prices_override=live_sp_1b,
            live_swap_prices_override=live_sw_2,
        )
        _assert_mtm_identities(r2)
        by_id2 = {s["strategy_id"]: s for s in r2["strategies"]}
        assert by_id2["P12_UNCOND_QUATTRO_MULTI_1X"]["open_positions"] == 3
        assert by_id2["P12_REGIME_BULL_QUATTRO_MULTI_1X"]["open_positions"] == 3
        assert by_id2["P12_UNCOND_QUATTRO_MULTI_1X"]["cumulative_fees_usdt"] > 0.0
        assert by_id2["P12_UNCOND_QUATTRO_MULTI_1X"]["cumulative_slippage_usdt"] > 0.0

        # Step 3a (2026-08-24 16:15 UTC): 4H bar idx=87 closes -> REAL 16:00Z 8h funding settles on all 3 open sleeves!
        t3a = datetime(2026, 8, 24, 16, 15, 0, tzinfo=timezone.utc)
        live_sw_3a = {s: float(q4[s].iloc[87]["close"]) for s in ("BTC", "ETH", "SOL")}
        r3a = run_phase13a_live_paper_cycle(
            cfg_iso,
            now_utc=t3a,
            cost_profile=cp,
            asset_1d_frames_override=spot_1d,
            quattro_4h_override=q4,
            quattro_1d_override=q1,
            funding_8h_override=f8,
            det_regime_override=det_reg,
            stat_regime_override=stat_reg,
            live_spot_prices_override=live_sp_1b,
            live_swap_prices_override=live_sw_3a,
        )
        _assert_mtm_identities(r3a)
        by_id3a = {s["strategy_id"]: s for s in r3a["strategies"]}
        assert by_id3a["P12_UNCOND_QUATTRO_MULTI_1X"]["open_positions"] == 3
        assert by_id3a["P12_UNCOND_QUATTRO_MULTI_1X"]["cumulative_funding_pnl_usdt"] < -1.0  # Real 8h funding deducted!
        assert by_id3a["P12_UNCOND_QUATTRO_MULTI_1X"]["latest_signal"]["action"] == "HOLD_OPEN_LONG"

        # Step 3b (2026-08-24 20:15 UTC): 4H bar idx=88 closes -> 5% hard_stop triggers on all 3 sleeves!
        t3 = datetime(2026, 8, 24, 20, 15, 0, tzinfo=timezone.utc)
        live_sw_3 = {s: float(q4[s].iloc[88]["close"]) for s in ("BTC", "ETH", "SOL")}
        r3 = run_phase13a_live_paper_cycle(
            cfg_iso,
            now_utc=t3,
            cost_profile=cp,
            asset_1d_frames_override=spot_1d,
            quattro_4h_override=q4,
            quattro_1d_override=q1,
            funding_8h_override=f8,
            det_regime_override=det_reg,
            stat_regime_override=stat_reg,
            live_spot_prices_override=live_sp_1b,
            live_swap_prices_override=live_sw_3,
        )
        _assert_mtm_identities(r3)
        by_id3 = {s["strategy_id"]: s for s in r3["strategies"]}
        assert by_id3["P12_UNCOND_QUATTRO_MULTI_1X"]["open_positions"] == 0
        assert by_id3["P12_UNCOND_QUATTRO_MULTI_1X"]["settled_trades"] == 3
        assert by_id3["P12_UNCOND_QUATTRO_MULTI_1X"]["realized_net_pnl_usdt"] < 0.0
        assert by_id3["P12_UNCOND_QUATTRO_MULTI_1X"]["cumulative_funding_pnl_usdt"] < -1.0
        assert by_id3["P12_UNCOND_QUATTRO_MULTI_1X"]["max_drawdown_pct"] > 4.0

        # Step 4 (2026-08-26 00:30 UTC -> bar 2026-08-25 HIGH_VOLATILITY closed):
        # BEAR_AVOID_HV05 & ADAPTIVE_WF_STAT scale down 1.0x -> 0.5x while UNCOND stays 1.0x!
        t4 = datetime(2026, 8, 26, 0, 30, 0, tzinfo=timezone.utc)
        live_sp_4 = {s: float(spot_1d[s].loc[spot_1d[s]["timestamp"] == pd.Timestamp("2026-08-25T00:00:00Z"), "close"].iloc[0]) for s in TRADELAB_BASKET_ASSETS}
        r4 = run_phase13a_live_paper_cycle(
            cfg_iso,
            now_utc=t4,
            cost_profile=cp,
            asset_1d_frames_override=spot_1d,
            quattro_4h_override=q4,
            quattro_1d_override=q1,
            funding_8h_override=f8,
            det_regime_override=det_reg,
            stat_regime_override=stat_reg,
            live_spot_prices_override=live_sp_4,
            live_swap_prices_override=live_sw_3,
        )
        _assert_mtm_identities(r4)
        by_id4 = {s["strategy_id"]: s for s in r4["strategies"]}
        assert by_id4["P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X"]["latest_signal"]["target_exposure_x"] == 0.5
        assert by_id4["P12_ADAPTIVE_NESTED_WF_STAT_1X"]["latest_signal"]["target_exposure_x"] == 0.5
        assert by_id4["P12_UNCOND_TRADELAB_TSMOM_1X"]["latest_signal"]["target_exposure_x"] == 1.0

        # Step 5 (2026-08-27 00:30 UTC -> bar 2026-08-26 BEAR_TREND closed):
        # BEAR_AVOID_HV05 & ADAPTIVE_WF_STAT regime_exit to 0.0x (settled_trades == 1) while UNCOND stays open!
        t5 = datetime(2026, 8, 27, 0, 30, 0, tzinfo=timezone.utc)
        live_sp_5 = {s: float(spot_1d[s].loc[spot_1d[s]["timestamp"] == pd.Timestamp("2026-08-26T00:00:00Z"), "close"].iloc[0]) for s in TRADELAB_BASKET_ASSETS}
        r5 = run_phase13a_live_paper_cycle(
            cfg_iso,
            now_utc=t5,
            cost_profile=cp,
            asset_1d_frames_override=spot_1d,
            quattro_4h_override=q4,
            quattro_1d_override=q1,
            funding_8h_override=f8,
            det_regime_override=det_reg,
            stat_regime_override=stat_reg,
            live_spot_prices_override=live_sp_5,
            live_swap_prices_override=live_sw_3,
        )
        _assert_mtm_identities(r5)
        by_id5 = {s["strategy_id"]: s for s in r5["strategies"]}
        assert by_id5["P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X"]["open_positions"] == 0
        assert by_id5["P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X"]["settled_trades"] == 1
        assert by_id5["P12_ADAPTIVE_NESTED_WF_STAT_1X"]["open_positions"] == 0
        assert by_id5["P12_ADAPTIVE_NESTED_WF_STAT_1X"]["settled_trades"] == 1
        assert by_id5["P12_UNCOND_TRADELAB_TSMOM_1X"]["open_positions"] == 1

        # Step 6: Verify immediate bilingual WeChat dispatch on Step 2 (OPEN) & Step 3 (STOP_LOSS) & Step 5 (CLOSE)
        # ZERO raw P12_* IDs in user-facing text, while internal audit metadata preserves full strategy_id!
        kf = tmp_root / "serverchan.key"
        kf.write_text("SCT777777Phase13ATestKey123456\n", encoding="utf-8")
        pushed: list[dict[str, str]] = []

        def _mock_sc(req: httpx.Request) -> httpx.Response:
            body_txt = req.content.decode("utf-8", errors="ignore")
            pushed.append({"url": str(req.url), "body": body_txt})
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"pushid": f"p13a_{len(pushed)}"}})

        wx = ServerChanWeChatNotifier(
            tmp_root / "wx",
            key_file=kf,
            daily_quota_limit=900,
            rate_limit_per_minute=20,
            min_interval_seconds=0.0,
            dry_run=False,
            transport=httpx.MockTransport(_mock_sc),
        )
        rec_open = dispatch_phase13a_immediate_alerts(cfg_iso, r2, notifier=wx, now_utc=t2)
        rec_stop = dispatch_phase13a_immediate_alerts(cfg_iso, r3, notifier=wx, now_utc=t3)
        rec_scale_down = dispatch_phase13a_immediate_alerts(cfg_iso, r4, notifier=wx, now_utc=t4)
        rec_close = dispatch_phase13a_immediate_alerts(cfg_iso, r5, notifier=wx, now_utc=t5)
        assert len(rec_open) == 6 and all(r["delivered"] is True for r in rec_open)
        assert len(rec_stop) == 6 and all(r["delivered"] is True and r["category"] == "stop_loss" for r in rec_stop)
        # Step 4 de-risking scale-down (1.0x -> 0.5x) MUST render as explicit 🟡 平多信号 | CLOSE LONG (ZERO generic CLOSE!)
        assert len(rec_scale_down) == 2 and all(r["delivered"] is True for r in rec_scale_down)
        assert all(r["title"].startswith("🟡 平多信号 | CLOSE LONG · 七币种现货组合（风控减仓）") for r in rec_scale_down)
        assert len(rec_close) == 2 and all(r["delivered"] is True for r in rec_close)
        assert all(r["title"].startswith("🟢 开多信号 | OPEN LONG") for r in rec_open)
        assert all(r["title"].startswith("🛑 止损触发 | STOP LOSS") for r in rec_stop)
        assert all(r["title"].startswith("🟡 平多信号 | CLOSE LONG · 七币种现货组合") for r in rec_close)
        # Verify ZERO raw P12_* IDs, ZERO raw `7-ASSET-SPOT-BASKET` tokens, and ZERO `未知 / Unknown` leaks in pushed payloads!
        from urllib.parse import parse_qs
        for p_item in pushed:
            parsed = parse_qs(p_item["body"])
            ttl_sent = (parsed.get("title") or [""])[0]
            desp_sent = (parsed.get("desp") or [""])[0]
            assert "7-ASSET-SPOT-BASKET" not in ttl_sent and "7-ASSET-SPOT-BASKET" not in desp_sent
            assert "未知 / Unknown" not in desp_sent
            for raw_sid in PHASE13A_TARGET_STRATEGY_IDS:
                assert raw_sid not in ttl_sent and raw_sid not in desp_sent
        for r in rec_open + rec_stop + rec_scale_down + rec_close:
            assert r["metadata"]["strategy_id"] in PHASE13A_TARGET_STRATEGY_IDS

        # Verify daily bilingual profitability report includes ALL 5 Phase 13A strategies with zero raw IDs & zero wide tables!
        ttl_pr, body_pr = format_wechat_profitability_report_zh(
            historical_ranking=[],
            prospective_existing=[],
            prospective_phase11=[],
            prospective_phase13a=r5["strategies"],
            quota_status=wx.get_quota_status(t5),
            report_slot_label="20:00 晚报 / Evening",
            now_utc=t5,
        )
        assert ttl_pr.startswith("📊 盈利报告 | PROFITABILITY REPORT")
        assert "历史盈利候选实时模拟盘" in body_pr
        for readable_nm in (
            "多币种时间序列动量 / Multi-Asset Momentum",
            "避熊降波多币种动量 / Bear-Avoidance Momentum",
            "多币种4小时通道趋势 / Multi-Asset 4h Trend",
            "牛市多币种通道趋势 / Bull Multi-Asset Trend",
            "统计自适应多状态组合 / Adaptive Regime Portfolio",
        ):
            assert readable_nm in body_pr
        for raw_sid in PHASE13A_TARGET_STRATEGY_IDS:
            assert raw_sid not in body_pr and raw_sid not in ttl_pr
        assert "|---" not in body_pr
        assert body_pr.count(BILINGUAL_DISCLAIMER) == 1

        # Verify unified signal engine exposes `phase13a_profitable_candidates` cleanly
        fake_reg = {
            "primary_regime": "BULL_TREND",
            "statistical_regime": "BULL_TREND",
            "per_instrument_regime": {f"{s}-USDT": {"local_regime": "BULL_TREND", "observed_daily_close": 100.0} for s in ("BTC", "ETH", "SOL")},
        }
        uni = build_unified_signals(
            cfg_iso,
            regime_snapshot=fake_reg,
            portfolio_status={"open_positions": [], "strategies_10k_1x": []},
            now_utc=t5,
        )
        assert uni["phase13a_profitable_candidates"] is not None
        assert len(uni["phase13a_profitable_candidates"]["strategies"]) == 5
        # Verify UNCOND_TRADELAB LONG participates in BTC-USDT contributing candidates with zero invented probability/EV!
        btc_sig = [s for s in uni["signals"] if s["instrument"] == "BTC-USDT"][0]
        p13_cands = [c for c in btc_sig["contributing_candidates"] if c["source_family"] == "PHASE13A_PROFITABLE_CANDIDATE"]
        assert any(c["strategy_id"] == "P12_UNCOND_TRADELAB_TSMOM_1X" and c["action"] == "LONG" for c in p13_cands)
        assert all(c["best_side_probability"] is None and c["expected_net_return"] is None for c in p13_cands)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase13a_immutable_ledger_triggers_wal_probe_and_fail_closed_stale_basket() -> None:
    """Verify DB-level immutability triggers, SHA-256 chain, 0o555 WAL RO probe, missing-DB fail-closed,
    and fail-closed constituent staleness check (NEVER silently shrinks 7 -> 6 coins!)."""
    cfg = load_config()
    tmp_root = PROJECT_ROOT / "artifacts" / "_pytest_phase13a_ledger"
    try:
        cfg_iso = cfg.model_copy(update={"artifacts_dir_override": tmp_root / "artifacts"})
        p13_dir = cfg_iso.artifacts_dir / "phase13a"
        ensure_phase13a_preregistration(cfg_iso)

        # Missing DB after preregistration MUST fail closed!
        ro_miss = Phase13AProspectiveLedger(p13_dir, read_only=True)
        assert ro_miss.verify_integrity()["status"] == "FAIL"

        led = Phase13AProspectiveLedger(p13_dir, read_only=False)
        res = led.append_event(
            event_id="TEST:EV:1",
            strategy_id="P12_UNCOND_TRADELAB_TSMOM_1X",
            portfolio_type="SPOT",
            timeframe="1d",
            event_type="BAR_SIGNAL_FROZEN",
            bar_close_utc="2026-12-14T00:00:00Z",
            payload={"target_exposure_x": 0.0},
        )
        assert res["status"] == "APPENDED"
        assert led.verify_integrity()["status"] == "PASS"

        # DB triggers MUST reject UPDATE and DELETE
        con = sqlite3.connect(str(led.db_path))
        try:
            with pytest.raises(sqlite3.IntegrityError):
                con.execute("UPDATE p13a_ledger_events SET event_type = 'TAMPERED' WHERE seq_id = 1")
            with pytest.raises(sqlite3.IntegrityError):
                con.execute("DELETE FROM p13a_ledger_events WHERE seq_id = 1")
        finally:
            con.close()

        # WAL-safe read-only probe inside 0o555 dir without -wal/-shm
        for suf in ("-wal", "-shm"):
            f = Path(str(led.db_path) + suf)
            if f.exists():
                f.unlink()
        os.chmod(p13_dir, 0o555)
        try:
            ro = Phase13AProspectiveLedger(p13_dir, read_only=True)
            integ = ro.verify_integrity()
            assert integ["status"] == "PASS"
            assert integ["events_checked"] == 1
            assert integ["immutability_triggers_verified"] is True
        finally:
            os.chmod(p13_dir, 0o755)

        # Fail-closed stale basket check: drop DOGE's latest bar -> MUST raise ValueError, NOT shrink 7 -> 6!
        frames = {sym: _make_1d_series(220, seed=50 + i) for i, sym in enumerate(TRADELAB_BASKET_ASSETS)}
        frames["DOGE"] = frames["DOGE"].iloc[:-1].copy()
        with pytest.raises(ValueError, match="FAIL_CLOSED_STALE_OR_MISSING_CONSTITUENTS"):
            compute_tradelab_basket_causal_panel(frames, now_utc=datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc))
    finally:
        if tmp_root.exists():
            os.chmod(tmp_root, 0o755)
            p13_d = tmp_root / "artifacts" / "phase13a"
            if p13_d.exists():
                os.chmod(p13_d, 0o755)
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase13a_isolated_marketdata_collector_and_loaders() -> None:
    """Verify isolated Phase 13A market data ingestion for 7 spot coins + 3 swap settled 8h funding histories."""
    cfg = load_config()
    tmp_root = PROJECT_ROOT / "artifacts" / "_pytest_phase13a_mdata"

    class _FakeOkx:
        def get_ticker(self, inst_id: str) -> dict:
            px = {"BTC-USDT": 47000.0, "ETH-USDT": 1480.0, "BNB-USDT": 520.0, "SOL-USDT": 58.0, "ADA-USDT": 0.42, "XRP-USDT": 1.15, "DOGE-USDT": 0.14}[inst_id]
            return {"bidPx": str(px * 0.9999), "askPx": str(px * 1.0001), "last": str(px)}

        def get_candles_paginated(self, inst_id: str, bar: str, target_bars: int = 20, confirmed_only: bool = True) -> pd.DataFrame:
            ts = pd.Timestamp("2026-12-13T00:00:00Z")
            return pd.DataFrame([{"timestamp": ts, "ts_ms": int(ts.timestamp() * 1000), "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 500.0, "vol_quote": 50500.0}])

        def get_funding_rate_history(self, inst_id: str, target_records: int = 30) -> pd.DataFrame:
            ts = pd.Timestamp("2026-12-14T08:00:00Z")
            return pd.DataFrame([{"timestamp": ts, "ts_ms": int(ts.timestamp() * 1000), "funding_rate": 0.0001, "realized_rate": 0.00012}])

        def close(self) -> None:
            pass

    try:
        db_p = tmp_root / "data" / "phase13a" / "phase13a_marketdata.db"
        now_dt = datetime(2026, 12, 14, 9, 30, 0, tzinfo=timezone.utc)
        res = collect_phase13a_market_data(cfg, db_path=db_p, force_daily_refresh=True, client=_FakeOkx(), now_utc=now_dt)
        assert res["status"] == "OK"
        assert res["updated_tickers"] == 7
        assert res["inserted_ohlcv_1d_rows"] == 7
        assert res["inserted_funding_rows"] == 3

        sp = load_phase13a_live_spot_prices(cfg, TRADELAB_BASKET_ASSETS, db_path=db_p, now_utc=now_dt)
        assert set(sp.keys()) == set(TRADELAB_BASKET_ASSETS)
        assert all(d["source"] == "okx_live_spot_ticker" and d["fresh"] is True for d in sp.values())

        df_bnb = load_phase13a_spot_1d_merged(cfg, "BNB", db_path=db_p)
        assert not df_bnb.empty
        assert pd.Timestamp("2026-12-13T00:00:00Z") in set(df_bnb["timestamp"])

        df_f = load_phase13a_settled_funding_8h(cfg, "BTC", db_path=db_p)
        assert not df_f.empty
        row_latest = df_f[df_f["timestamp"] == pd.Timestamp("2026-12-14T08:00:00Z")]
        assert len(row_latest) == 1 and float(row_latest["funding_rate"].iloc[0]) == pytest.approx(0.00012)
        assert row_latest["source"].iloc[0] == "okx_settled_funding_history"
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase13a_audit_repairs_stat_hmm_parity_funding_shift_midnight_regime_and_2027_guard() -> None:
    """Regression test verifying EVERY Round-1 Quant & Ops audit fix:
    1) Blocking #1: `_compute_daily_regime_series_live()` loads full 2022-2026 BTC funding history
       achieving exact parity with `evaluate_live_market_regime()` (`REGIME_STAT_GAUSSIAN_HMM_V1`).
    2) Blocking #2: `okx_funding_snapshot_fallback` shifts OKX `nextFundingTime` by -8h and excludes
       unsettled future timestamps (`> now_utc`).
    3) Major #3/#4/#7: Quattro midnight UTC `20:00Z` close uses Day D's freshly closed regime (`regime_exit`),
       supports immediate `donchian_exit`, logs explicit `FUNDING_EVIDENCE_MISSING` when 8h funding absent.
    4) Major #5: `P12_ADAPTIVE_NESTED_WF_STAT_1X` fails closed on `2027-01-01` (beyond frozen 2026 outer year).
    5) Minor #9: Missing live spot price in `_mark_daily_basket_mtm()` falls back to cost basis (never $0.00).
    """
    from crypto_assistant_v1.phase12.regime_detector import evaluate_live_market_regime
    from crypto_assistant_v1.phase13a.live_paper_engine import (
        _compute_daily_regime_series_live,
        _mark_daily_basket_mtm,
    )

    cfg = load_config()
    now_live = datetime(2026, 12, 14, 9, 45, 0, tzinfo=timezone.utc)

    # 1. Blocking #1: Live STAT HMM parity against Phase 12 `evaluate_live_market_regime()` on workspace data
    if (PROJECT_ROOT / "data" / "phase11" / "binance" / "BTC_funding_8h.parquet").is_file():
        det_s, stat_s = _compute_daily_regime_series_live(cfg, now_live)
        reg12 = evaluate_live_market_regime(cfg, now_utc=now_live)
        assert str(det_s.iloc[-1]) == str(reg12["primary_regime"])
        assert str(stat_s.iloc[-1]) == str(reg12["statistical_regime"])
        f_full = load_phase13a_settled_funding_8h(cfg, "BTC", include_binance_history=True, now_utc=now_live)
        assert len(f_full) > 5000  # Full 2022-2026 history present!
        assert f_full["timestamp"].max() <= pd.Timestamp(now_live)

    # 2. Blocking #2: Snapshot fallback shifts OKX `nextFundingTime` by -8h & excludes unsettled future timestamps!
    tmp_root = PROJECT_ROOT / "artifacts" / "_pytest_p13a_audit_repairs"
    try:
        ms_dir = tmp_root / "data" / "phase9"
        ms_dir.mkdir(parents=True, exist_ok=True)
        ms_db = ms_dir / "microstructure_stream.db"
        con = sqlite3.connect(str(ms_db))
        con.execute("CREATE TABLE funding_and_basis_snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_ts_utc TEXT, symbol TEXT, funding_rate_current REAL, next_funding_time_ms INTEGER)")
        # Snapshot at 07:54Z: `fundingRate=-0.0001` settles at 08:00Z -> OKX `nextFundingTime` is 16:00Z!
        # Snapshot at 09:42Z: `fundingRate=+0.0002` settles at 16:00Z (UNSETTLED at 09:45Z!) -> OKX `nextFundingTime` is next day 00:00Z!
        t_16z_ms = int(pd.Timestamp("2026-12-14T16:00:00Z").timestamp() * 1000)
        t_24z_ms = int(pd.Timestamp("2026-12-15T00:00:00Z").timestamp() * 1000)
        con.execute("INSERT INTO funding_and_basis_snapshots VALUES (1, '2026-12-14T07:54:00Z', 'BTC', -0.0001, ?)", (t_16z_ms,))
        con.execute("INSERT INTO funding_and_basis_snapshots VALUES (2, '2026-12-14T09:42:00Z', 'BTC', +0.0002, ?)", (t_24z_ms,))
        con.commit()
        con.close()

        cfg_f = cfg.model_copy(update={"data_dir_override": tmp_root / "data", "artifacts_dir_override": tmp_root / "artifacts"})
        df_snap = load_phase13a_settled_funding_8h(cfg_f, "BTC", db_path=tmp_root / "data" / "phase13a" / "none.db", data_phase11_dir=tmp_root / "no_p11", now_utc=now_live)
        # At 09:45Z: ONLY the 08:00Z settled rate (-0.0001) should appear; 16:00Z unsettled rate MUST be excluded!
        assert len(df_snap) == 1
        assert df_snap["timestamp"].iloc[0] == pd.Timestamp("2026-12-14T08:00:00Z")
        assert float(df_snap["funding_rate"].iloc[0]) == pytest.approx(-0.0001)

        # 3. Major #4/#5/#7: Midnight UTC regime_exit + FUNDING_EVIDENCE_MISSING + 2027 fail-closed guard!
        cp = ExecutionCostProfile()
        spot_1d = {}
        for i, sym in enumerate(TRADELAB_BASKET_ASSETS):
            ts = pd.date_range("2026-06-01", periods=220, freq="1D", tz="UTC")  # Crosses into 2027-01-06!
            px = (50.0 + 10.0 * i) * np.exp(np.linspace(0.0, 0.7, 220))
            spot_1d[sym] = pd.DataFrame({"timestamp": ts, "open": px, "high": px * 1.01, "low": px * 0.99, "close": px, "volume": 1000.0})

        q4 = {}
        q1 = {}
        for sym in ("BTC", "ETH", "SOL"):
            ts1 = pd.date_range("2026-06-01", periods=220, freq="1D", tz="UTC")
            p1 = 1000.0 * np.exp(np.linspace(0.0, 0.3, 220))
            q1[sym] = pd.DataFrame({"timestamp": ts1, "open": p1, "high": p1 * 1.01, "low": p1 * 0.99, "close": p1, "volume": 1000.0})
            ts4 = pd.date_range("2026-12-20T00:00:00Z", periods=80, freq="4h", tz="UTC")
            p4 = np.full(80, 1600.0)
            h4 = np.full(80, 1610.0)
            l4 = np.full(80, 1590.0)
            o4 = np.full(80, 1600.0)
            # Breakout on 2026-12-30T12:00Z (idx=63, closes 16:00Z -> opens LONG!)
            p4[63] = 1660.0
            h4[63] = 1670.0
            # Hold across 2026-12-30T16:00Z..20:00Z (idx=64) & 2026-12-30T20:00Z..2026-12-31T00:00Z (idx=65, midnight UTC!)
            # At 2026-12-31T00:00Z: (a) 00:00Z 8h funding boundary has empty funding -> FUNDING_EVIDENCE_MISSING!
            #                       (b) Day 2026-12-30 closed BEAR_TREND -> P12_REGIME_BULL_QUATTRO_MULTI_1X MUST immediately regime_exit!
            o4[64:] = 1660.0
            p4[64:] = 1660.0
            h4[64:] = 1670.0
            l4[64:] = 1650.0
            # And on 2026-12-31T00:00Z..04:00Z (idx=66), close drops below dlow10 -> UNCOND triggers donchian_exit!
            p4[66] = 1580.0
            l4[66] = 1580.0
            q4[sym] = pd.DataFrame({"timestamp": ts4, "open": o4, "high": h4, "low": l4, "close": p4, "volume": 1000.0})

        reg_idx = pd.DatetimeIndex(spot_1d["BTC"]["timestamp"])
        det_r = pd.Series("BULL_TREND", index=reg_idx)
        det_r.loc[det_r.index >= pd.Timestamp("2026-12-30T00:00:00Z")] = "BEAR_TREND"
        stat_r = pd.Series("BULL_TREND", index=reg_idx)
        empty_f = {sym: pd.DataFrame(columns=["timestamp", "funding_rate", "source"]) for sym in ("BTC", "ETH", "SOL")}
        sp_px = {s: float(spot_1d[s]["close"].iloc[-1]) for s in TRADELAB_BASKET_ASSETS}
        sw_px = {s: 1660.0 for s in ("BTC", "ETH", "SOL")}

        # Inception at 2026-12-30 12:15Z (idx=62 closed) -> then step to 16:15Z (idx=63 opens LONG!)
        run_phase13a_live_paper_cycle(
            cfg_f, now_utc=datetime(2026, 12, 30, 12, 15, tzinfo=timezone.utc), cost_profile=cp,
            asset_1d_frames_override=spot_1d, quattro_4h_override=q4, quattro_1d_override=q1,
            funding_8h_override=empty_f, det_regime_override=det_r, stat_regime_override=stat_r,
            live_spot_prices_override=sp_px, live_swap_prices_override=sw_px,
        )
        r_open = run_phase13a_live_paper_cycle(
            cfg_f, now_utc=datetime(2026, 12, 30, 16, 15, tzinfo=timezone.utc), cost_profile=cp,
            asset_1d_frames_override=spot_1d, quattro_4h_override=q4, quattro_1d_override=q1,
            funding_8h_override=empty_f, det_regime_override=det_r, stat_regime_override=stat_r,
            live_spot_prices_override=sp_px, live_swap_prices_override=sw_px,
        )
        assert {s["strategy_id"]: s for s in r_open["strategies"]}["P12_REGIME_BULL_QUATTRO_MULTI_1X"]["open_positions"] == 3

        # Step to 2026-12-31 00:15Z (midnight UTC bar idx=65 closed!):
        # - BULL_QUATTRO MUST immediately `regime_exit` at 2026-12-31T00:00:00Z using freshly closed 2026-12-30 BEAR_TREND!
        # - `missing_funding_events` MUST be > 0 and explicit `FUNDING_EVIDENCE_MISSING` event recorded!
        r_mid = run_phase13a_live_paper_cycle(
            cfg_f, now_utc=datetime(2026, 12, 31, 0, 15, tzinfo=timezone.utc), cost_profile=cp,
            asset_1d_frames_override=spot_1d, quattro_4h_override=q4, quattro_1d_override=q1,
            funding_8h_override=empty_f, det_regime_override=det_r, stat_regime_override=stat_r,
            live_spot_prices_override=sp_px, live_swap_prices_override=sw_px,
        )
        by_mid = {s["strategy_id"]: s for s in r_mid["strategies"]}
        assert by_mid["P12_REGIME_BULL_QUATTRO_MULTI_1X"]["open_positions"] == 0
        assert by_mid["P12_REGIME_BULL_QUATTRO_MULTI_1X"]["settled_trades"] == 3
        assert by_mid["P12_REGIME_BULL_QUATTRO_MULTI_1X"]["missing_funding_events"] == 3
        assert by_mid["P12_UNCOND_QUATTRO_MULTI_1X"]["open_positions"] == 3
        assert by_mid["P12_UNCOND_QUATTRO_MULTI_1X"]["missing_funding_events"] == 3
        led_evs = Phase13AProspectiveLedger(cfg_f.artifacts_dir / "phase13a", read_only=True).list_events(limit=200)
        assert any(e["event_type"] == "FUNDING_EVIDENCE_MISSING" for e in led_evs)
        bull_closes = [e for e in led_evs if e["strategy_id"] == "P12_REGIME_BULL_QUATTRO_MULTI_1X" and e["event_type"] == "POSITION_CLOSED"]
        assert len(bull_closes) == 3 and all(e["payload"]["exit_reason"] == "regime_exit" and e["payload"]["actual_exit_utc"] == "2026-12-31T00:00:00Z" for e in bull_closes)

        # Step to 2026-12-31 04:15Z (idx=66 closed -> UNCOND triggers `donchian_exit`!)
        r_don = run_phase13a_live_paper_cycle(
            cfg_f, now_utc=datetime(2026, 12, 31, 4, 15, tzinfo=timezone.utc), cost_profile=cp,
            asset_1d_frames_override=spot_1d, quattro_4h_override=q4, quattro_1d_override=q1,
            funding_8h_override=empty_f, det_regime_override=det_r, stat_regime_override=stat_r,
            live_spot_prices_override=sp_px, live_swap_prices_override={s: 1580.0 for s in ("BTC", "ETH", "SOL")},
        )
        assert {s["strategy_id"]: s for s in r_don["strategies"]}["P12_UNCOND_QUATTRO_MULTI_1X"]["open_positions"] == 0
        led_evs2 = Phase13AProspectiveLedger(cfg_f.artifacts_dir / "phase13a", read_only=True).list_events(limit=200)
        uncond_closes = [e for e in led_evs2 if e["strategy_id"] == "P12_UNCOND_QUATTRO_MULTI_1X" and e["event_type"] == "POSITION_CLOSED"]
        assert len(uncond_closes) == 3 and all(e["payload"]["exit_reason"] == "donchian_exit" for e in uncond_closes)

        # Step to 2027-01-01 00:30Z -> `P12_ADAPTIVE_NESTED_WF_STAT_1X` MUST FAIL CLOSED, exit safely, AND refresh last_signal!
        r_2027 = run_phase13a_live_paper_cycle(
            cfg_f, now_utc=datetime(2027, 1, 1, 0, 30, tzinfo=timezone.utc), cost_profile=cp,
            asset_1d_frames_override=spot_1d, quattro_4h_override=q4, quattro_1d_override=q1,
            funding_8h_override=empty_f, det_regime_override=det_r, stat_regime_override=stat_r,
            live_spot_prices_override=sp_px, live_swap_prices_override={s: 1580.0 for s in ("BTC", "ETH", "SOL")},
        )
        st_wf = {s["strategy_id"]: s for s in r_2027["strategies"]}["P12_ADAPTIVE_NESTED_WF_STAT_1X"]
        assert st_wf["open_positions"] == 0
        assert st_wf["fail_closed_reason"] == "FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_2027"
        assert st_wf["latest_signal"]["action"] in ("CLOSE", "NO_ACTION")
        assert st_wf["latest_signal"]["target_exposure_x"] == 0.0
        assert st_wf["latest_signal"].get("fail_closed") is True

        # Round-2 audit repair: 15 minutes later (2027-01-01 00:45Z, bars_to_process == []),
        # `fail_closed_reason` MUST PERSIST across intraday cycles (NEVER cleared back to None)!
        r_2027_intraday = run_phase13a_live_paper_cycle(
            cfg_f, now_utc=datetime(2027, 1, 1, 0, 45, tzinfo=timezone.utc), cost_profile=cp,
            asset_1d_frames_override=spot_1d, quattro_4h_override=q4, quattro_1d_override=q1,
            funding_8h_override=empty_f, det_regime_override=det_r, stat_regime_override=stat_r,
            live_spot_prices_override=sp_px, live_swap_prices_override={s: 1580.0 for s in ("BTC", "ETH", "SOL")},
        )
        st_wf_intra = {s["strategy_id"]: s for s in r_2027_intraday["strategies"]}["P12_ADAPTIVE_NESTED_WF_STAT_1X"]
        assert st_wf_intra["fail_closed_reason"] == "FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_2027"
        assert st_wf_intra["open_positions"] == 0

        # Round-2 audit minor #1: corrupt/unopenable SQLite ledger MUST return status=FAIL without uncaught exception
        corrupt_dir = tmp_root / "corrupt_ledger"
        corrupt_dir.mkdir(parents=True, exist_ok=True)
        (corrupt_dir / "phase13a_paper_ledger.db").write_bytes(b"NOT_A_VALID_SQLITE_DB_HEADER_1234567890")
        c_led = Phase13AProspectiveLedger(corrupt_dir, read_only=True)
        c_ver = c_led.verify_integrity()
        assert c_ver["status"] == "FAIL"
        assert "sqlite_error" in str(c_ver.get("reason", ""))

        # Round-2 audit minor #2: multi-signal batch title with 7-ASSET-SPOT-BASKET MUST use readable label (NEVER "7")
        from crypto_assistant_v1.notifications.bilingual_ux import render_bilingual_signal_notification
        batch_title, _ = render_bilingual_signal_notification(
            [
                {"instrument": "7-ASSET-SPOT-BASKET", "exchange": "OKX", "action": "LONG", "market_regime": "BULL_TREND", "prediction_horizon": "1d"},
                {"instrument": "BTC-USDT", "exchange": "OKX", "action": "LONG", "market_regime": "BULL_TREND", "prediction_horizon": "4h"},
            ],
            open_positions=[],
        )
        assert "七币种现货组合" in batch_title and "· 7 " not in batch_title and "· 7/" not in batch_title

        # 5. Minor #9: Missing live price in `_mark_daily_basket_mtm` MUST NOT value held coin at $0.00!
        st_mock = {
            "initial_capital_usdt": 10000.0,
            "cash_usdt": 0.0,
            "holdings_qty": {"BTC": 0.1, "DOGE": 10000.0},
            "holdings_cost_basis_usdt": {"BTC": 5000.0, "DOGE": 5000.0},
            "realized_net_pnl_usdt": 0.0,
            "peak_mtm_equity_usdt": 10000.0,
            "max_drawdown_pct": 0.0,
        }
        _mark_daily_basket_mtm(st_mock, {"BTC": 50000.0}, cp)  # DOGE missing!
        assert st_mock["mtm_price_missing"] is True
        assert st_mock["mtm_equity_usdt"] > 9950.0  # NOT ~5000!
        assert st_mock["max_drawdown_pct"] < 1.0
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
