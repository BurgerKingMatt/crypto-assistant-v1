"""Phase 13BC Consolidated Master Task Regression Suite.

Verifies every P0, P1, and P2 engineering and quantitative invariant:
  1. Immutable recommendation IDs & full explicit lifecycle taxonomy (OPEN/HOLD/CLOSE_LONG/SHORT,
     TAKE_PROFIT, STOP_LOSS, EXPIRED, NO_ACTION) with ZERO ambiguous generic `CLOSE`.
  2. Single-Owner Incumbent Lock (unrelated/opposing strategies CANNOT implicitly close active REC-...).
  3. Profitability-Driven Model Selection Contract (`POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05`)
     including `P13B_H_VOL_BREAKOUT_BOTH_4H`, unqualified cohort exclusion, & zero EV/prob fabrication.
  4. Dedicated immutable `WeChatRecommendationProspectiveLedger` (triggers, hash chain, receipt link,
     independent MTM/realized/drawdown accounting NEVER substituted by standalone strategies).
  5. 4-Tier Notification Severity routing (`CRITICAL`/`HIGH` immediate push vs `MEDIUM`/`INFO` grouped digest).
  6. True 5x 7-Sleeve 14-Perp live portfolio engine (`Phase13BCSevenSleeveLedger`), strict closed-bar
     causality, dynamic post-2026-12-14 progression, <= 1.0x gross cap, and 2-cycle idempotency.
  7. High-Volatility 2D regime causal `shift(1)` non-lookahead & all 10 immutable ledgers read-only integrity.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import AppConfig, load_config
from crypto_assistant_v1.notifications.bilingual_ux import (
    LIFECYCLE_ACTION_TITLES,
    render_bilingual_profitability_report,
    render_bilingual_settlement_notification,
    render_bilingual_signal_notification,
)
from crypto_assistant_v1.notifications.wechat_serverchan import (
    ServerChanWeChatNotifier,
    dispatch_phase10b_settlement_alerts,
    dispatch_phase12a_immediate_signal_alerts,
)
from crypto_assistant_v1.phase12.signal_engine import (
    PHASE13BC_SELECTION_POLICY_ID,
    build_unified_signals,
)
from crypto_assistant_v1.phase13b.annual_reselection import verify_all_eight_ledgers_readonly
from crypto_assistant_v1.phase13bc.high_vol_research import build_causal_2d_regime_series
from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import (
    SEVEN_SLEEVE_IDS,
    Phase13BCSevenSleeveLedger,
    run_phase13bc_7sleeve_live_cycle,
)
from crypto_assistant_v1.phase13bc.recommendation_lifecycle import (
    UNIFIED_LIFECYCLE_ACTIONS,
    WeChatRecommendationProspectiveLedger,
    classify_notification_severity,
    make_immutable_recommendation_id,
)
from crypto_assistant_v1.safety import PROJECT_ROOT


def _make_isolated_cfg(tmp_root: Path) -> AppConfig:
    base = load_config()
    cfg = base.model_copy(
        update={
            "data_dir_override": tmp_root / "data",
            "artifacts_dir_override": tmp_root / "artifacts",
        }
    )
    assert cfg.artifacts_dir == tmp_root / "artifacts"
    return cfg


def test_phase13bc_immutable_rec_ledger_triggers_lifecycle_and_profitability() -> None:
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase13bc" / "_pytest_rec_ledger"
    try:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        led = WeChatRecommendationProspectiveLedger(tmp_dir, read_only=False)
        rid = make_immutable_recommendation_id("BTC-USDT", "SHORT", "2026-12-14T08:39:55Z", "pred_63447e7c38ac4511")
        assert rid == "REC-BTC-SHORT-20261214T083955Z-63447e7c"

        # 1. Open SHORT recommendation
        op = led.open_recommendation(
            recommendation_id=rid,
            instrument="BTC-USDT",
            side="SHORT",
            owner_strategy_id="V1_12H_SHORT",
            signal_origin="EXISTING_BASELINE",
            source_ref="pred_63447e7c38ac4511",
            opened_at_utc="2026-12-14T08:39:55Z",
            expiration_utc="2026-12-14T20:39:55Z",
            entry_reference=[46817.99, 46911.71],
            paper_fill_price=46864.85,
            notional_usdt=3333.33,
            stop_loss=47675.85,
            take_profit=45648.35,
            calibrated_prob=0.5844,
            expected_net_return=0.002975,
        )
        assert op["status"] == "OPENED" and op["action"] == "OPEN_SHORT"

        # 2. Overlapping second recommendation on BTC-USDT MUST be blocked by Incumbent Lock!
        rid2 = make_immutable_recommendation_id("BTC-USDT", "LONG", "2026-12-14T10:00:00Z", "p13b_long")
        blk = led.open_recommendation(
            recommendation_id=rid2,
            instrument="BTC-USDT",
            side="LONG",
            owner_strategy_id="P13B_H_VOL_BREAKOUT_BOTH_4H",
            signal_origin="NEW_PHASE13B_CHALLENGER",
            source_ref="p13b_long",
            opened_at_utc="2026-12-14T10:00:00Z",
            expiration_utc="2026-12-14T14:00:00Z",
            entry_reference=46900.0,
            paper_fill_price=46900.0,
            notional_usdt=3333.33,
            stop_loss=46000.0,
            take_profit=None,
            calibrated_prob=None,
            expected_net_return=None,
        )
        assert blk["status"] == "BLOCKED_INCUMBENT_ACTIVE"
        assert blk["incumbent_recommendation_id"] == rid

        # 3. Link real WeChat publication receipt
        assert led.link_wechat_receipt(
            recommendation_id=rid,
            receipt_id=11,
            pushid="75357676",
            published_at_utc="2026-12-14T08:59:28Z",
        )

        # 4. Mid-flight mark-to-market -> HOLD_SHORT (non-zero unrealized PnL, neither SL nor TP hit)
        h = led.update_or_close_active_recommendation(
            recommendation_id=rid,
            observed_price=46200.0,
            bar_path_high=47100.0,
            bar_path_low=46150.0,
            now_utc=datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc),
        )
        assert h["status"] == "ACTIVE" and h["lifecycle_action"] == "HOLD_SHORT"
        assert h["unrealized_mtm_pnl_usdt"] > 30.0
        assert h["emit_immediate_wechat"] is False

        # 5. Conservative SL-before-TP check when BOTH bar_path_high >= SL and bar_path_low <= TP!
        c_sl = led.update_or_close_active_recommendation(
            recommendation_id=rid,
            observed_price=45500.0,
            bar_path_high=47800.0,  # Breaches SL 47675.85!
            bar_path_low=45400.0,   # Also breaches TP 45648.35!
            now_utc=datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc),
        )
        assert c_sl["status"] == "CLOSED" and c_sl["lifecycle_action"] == "STOP_LOSS"
        assert c_sl["net_pnl_usdt"] < 0.0 and c_sl["emit_immediate_wechat"] is True

        # 6. Dedicated profitability summary reflects settled trade independently!
        prof = led.compute_profitability_summary(10_000.0)
        assert prof["settled_recommendations"] == 1 and prof["active_recommendations"] == 0
        assert abs(prof["realized_net_pnl_usdt"] - c_sl["net_pnl_usdt"]) < 1e-3
        assert prof["max_drawdown_pct"] > 0.0
        assert prof["profitability_status"] == "PROFITABILITY_NOT_PROVEN"

        # 7. DB immutability triggers strictly forbid UPDATE / DELETE!
        con = sqlite3.connect(str(led.db_path))
        try:
            with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_WECHAT_REC_LEDGER_UPDATE_FORBIDDEN"):
                con.execute("UPDATE unified_rec_events SET lifecycle_action = 'FAKE' WHERE seq_id = 1")
            with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_WECHAT_REC_LEDGER_DELETE_FORBIDDEN"):
                con.execute("DELETE FROM unified_rec_events WHERE seq_id = 1")
        finally:
            con.close()

        # 8. WAL-safe read-only integrity verification PASS
        ro = WeChatRecommendationProspectiveLedger(tmp_dir, read_only=True).verify_integrity()
        assert ro["status"] == "PASS" and ro["immutability_triggers_verified"] is True
        assert ro["events_checked"] == 3
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_phase13bc_single_owner_lock_policy5_selection_and_zero_generic_close() -> None:
    cfg = load_config()
    now_dt = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)

    active_btc_short = {
        "recommendation_id": "REC-BTC-SHORT-20261214T083955Z-63447e7c",
        "instrument": "BTC-USDT",
        "side": "SHORT",
        "owner_strategy_id": "V1_12H_SHORT",
        "signal_origin": "EXISTING_BASELINE",
        "source_ref": "pred_63447e7c38ac4511",
        "opened_at_utc": "2026-12-14T08:39:55Z",
        "expiration_utc": "2026-12-14T20:39:55Z",
        "entry_reference": [46817.99, 46911.71],
        "paper_fill_price": 46864.85,
        "notional_usdt": 3333.33,
        "stop_loss": 47675.85,
        "take_profit": 45648.35,
        "calibrated_prob": 0.5844,
        "expected_net_return": 0.002975,
        "current_action": "HOLD_SHORT",
        "unrealized_mtm_pnl_usdt": -5.34,
        "wechat_receipt_id": 11,
        "wechat_pushid": "75357676",
    }
    # Opposing COHORT_H (excluded losing cohort) + opposing P13B_H LONG on BTC + P13B_H SHORT vs V1_4H SHORT on ETH
    cohort_h_long = {
        "source_family": "PHASE10_COHORT",
        "strategy_id": "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
        "prediction_id": "coh_h_1",
        "horizon": "1h",
        "frozen_at_utc": "2026-12-14T11:30:00Z",
        "resolve_after_utc": "2026-12-14T12:30:00Z",
        "expired": False,
        "observed_price": 46850.0,
        "action": "LONG",
        "best_ev_side": "LONG",
        "best_side_probability": 0.60,
        "p_up": 0.60,
        "p_down": 0.40,
        "expected_net_return": 0.003,
        "entry_reference": 46850.0,
        "stop_loss": 46000.0,
        "take_profit": 47500.0,
    }
    p13b_h_eth_short = {
        "source_family": "PHASE13B_ALL_REGIME_CHALLENGER",
        "signal_origin": "NEW_PHASE13B_CHALLENGER",
        "strategy_id": "P13B_H_VOL_BREAKOUT_BOTH_4H",
        "prediction_id": "p13b_h_eth_1",
        "horizon": "4h",
        "frozen_at_utc": "2026-12-14T08:00:00Z",
        "resolve_after_utc": "2026-12-14T16:00:00Z",
        "expired": False,
        "observed_price": 1500.0,
        "action": "SHORT",
        "best_ev_side": "SHORT",
        "best_side_probability": None,
        "p_up": None,
        "p_down": None,
        "expected_net_return": None,
        "entry_reference": 1500.0,
        "stop_loss": 1567.5,
        "take_profit": None,
    }
    v1_12h_eth_short = {
        "source_family": "V1_FROZEN_MODEL",
        "strategy_id": "V1_12H_SHORT",
        "prediction_id": "v1_eth_12h",
        "horizon": "12h",
        "frozen_at_utc": "2026-12-14T08:00:00Z",
        "resolve_after_utc": "2026-12-14T20:00:00Z",
        "expired": False,
        "observed_price": 1500.0,
        "action": "SHORT",
        "best_ev_side": "SHORT",
        "best_side_probability": 0.56,
        "p_up": 0.44,
        "p_down": 0.56,
        "expected_net_return": 0.002,
        "entry_reference": [1498.0, 1502.0],
        "stop_loss": 1550.0,
        "take_profit": 1440.0,
        "data_quality_status": "PASS",
    }

    fake_reg_bear = {
        "primary_regime": "BEAR_TREND",
        "statistical_regime": "BEAR_TREND",
        "per_instrument_regime": {
            "BTC-USDT": {"local_regime": "BEAR_TREND", "observed_daily_close": 46850.0},
            "ETH-USDT": {"local_regime": "BEAR_TREND", "observed_daily_close": 1500.0},
            "SOL-USDT": {"local_regime": "BEAR_TREND", "observed_daily_close": 62.0},
        },
    }
    cohort_h_sol_long = {**cohort_h_long, "observed_price": 62.0, "entry_reference": 62.0, "stop_loss": 55.0, "take_profit": 70.0}
    with patch("crypto_assistant_v1.phase12.signal_engine._read_latest_v1_predictions", return_value={"BTC-USDT": [], "ETH-USDT": [v1_12h_eth_short], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_latest_phase10_cohort_signals", return_value={"BTC-USDT": [cohort_h_long], "ETH-USDT": [cohort_h_long], "SOL-USDT": [cohort_h_sol_long]}), \
         patch("crypto_assistant_v1.phase12.signal_engine._evaluate_phase12_rule_candidates", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_phase13a_unified_candidates", return_value=({"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}, None)), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_phase13b_unified_candidates", return_value=({"BTC-USDT": [], "ETH-USDT": [p13b_h_eth_short], "SOL-USDT": []}, None)), \
         patch("crypto_assistant_v1.phase12.signal_engine._load_post_freeze_ohlcv_bars", return_value=pd.DataFrame()):
        res = build_unified_signals(
            cfg,
            regime_snapshot=fake_reg_bear,
            portfolio_status={"open_positions": [], "strategies_10k_1x": []},
            now_utc=now_dt,
            active_recommendations=[active_btc_short],
        )

    assert res["selection_policy_id"] == PHASE13BC_SELECTION_POLICY_ID
    assert res["generic_close_eliminated"] is True
    by_i = {s["instrument"]: s for s in res["signals"]}

    # 1. BTC-USDT: Single-Owner Incumbent Lock holds REC-BTC-SHORT untouched despite COHORT_H LONG!
    btc = by_i["BTC-USDT"]
    assert btc["action"] == "HOLD_SHORT"
    assert btc["recommendation_id"] == "REC-BTC-SHORT-20261214T083955Z-63447e7c"
    assert btc["incumbent_locked"] is True
    assert btc["stop_loss"] == 47675.85 and btc["take_profit"] == 45648.35
    assert btc["notification_severity"] == "INFO"

    # 2. ETH-USDT: Policy 5 picks Tier-1 `P13B_H_VOL_BREAKOUT_BOTH_4H` (4h) OVER longer-horizon `V1_12H_SHORT` (12h)
    #    proving horizon-first was replaced by profitability-driven selection AND zero EV/prob fabrication!
    eth = by_i["ETH-USDT"]
    assert eth["action"] == "OPEN_SHORT"
    assert eth["strategy_id"] == "P13B_H_VOL_BREAKOUT_BOTH_4H"
    assert eth["calibrated_directional_probability"] is None
    assert eth["expected_net_return_after_costs"] is None
    assert eth["recommendation_id"].startswith("REC-ETH-SHORT-")
    assert eth["notification_severity"] == "HIGH"

    # 3. SOL-USDT: Excluded losing `COHORT_H` CANNOT open a primary unified recommendation!
    sol = by_i["SOL-USDT"]
    assert sol["action"] == "NO_ACTION"
    assert any(x["strategy_id"] == "COHORT_H_LIQ_WALL_ABSORB_CANCEL" for x in sol["excluded_unqualified_candidates"])

    # 4. Every action strictly inside explicit Phase 13BC taxonomy (ZERO generic `CLOSE`!)
    for s in res["signals"]:
        assert s["action"] in UNIFIED_LIFECYCLE_ACTIONS
        assert s["action"] != "CLOSE"


def test_phase13bc_four_tier_severity_and_bilingual_rendering() -> None:
    # Verify exact 4-tier classification
    assert classify_notification_severity(channel="PRIMARY_UNIFIED_RECOMMENDATION", action_or_event="CRITICAL_SYSTEM_FAILURE") == "CRITICAL"
    assert classify_notification_severity(channel="PRIMARY_UNIFIED_RECOMMENDATION", action_or_event="OPEN_SHORT", strategy_id="V1_12H_SHORT") == "HIGH"
    assert classify_notification_severity(channel="PRIMARY_UNIFIED_RECOMMENDATION", action_or_event="HOLD_SHORT", strategy_id="V1_12H_SHORT") == "INFO"
    assert classify_notification_severity(channel="INDEPENDENT_STRATEGY_EVENT", action_or_event="POSITION_SETTLEMENT", strategy_id="COHORT_H_LIQ_WALL_ABSORB_CANCEL") == "MEDIUM"

    # Verify COHORT_H settlement goes to digest_queue (0 immediate WeChat sends!) while V1_12H_SHORT sends explicit CLOSE_SHORT/EXPIRED!
    tmp_root = PROJECT_ROOT / "artifacts" / "phase13bc" / "_pytest_severity_routing"
    try:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        cfg = _make_isolated_cfg(tmp_root)
        p10b_dir = cfg.artifacts_dir / "phase10b"
        p10b_dir.mkdir(parents=True, exist_ok=True)
        db_p = p10b_dir / "capital_constrained_portfolios.db"
        con = sqlite3.connect(str(db_p))
        con.execute(
            """
            CREATE TABLE portfolio_admissions (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, portfolio_id TEXT, strategy_id TEXT,
                symbol TEXT, horizon TEXT, side TEXT, entry_fill_price REAL, signal_id TEXT
            );
            """
        )
        con.execute(
            """
            CREATE TABLE portfolio_settlements (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, portfolio_id TEXT, strategy_id TEXT,
                symbol TEXT, exit_reason TEXT, actual_exit_utc TEXT, total_friction_usdt REAL,
                net_pnl_usdt REAL, signal_id TEXT, recorded_at_utc TEXT
            );
            """
        )
        con.execute(
            "INSERT INTO portfolio_admissions (portfolio_id, strategy_id, symbol, horizon, side, entry_fill_price, signal_id) VALUES ('PORTFOLIO_10K_1X', 'COHORT_H_LIQ_WALL_ABSORB_CANCEL', 'BTC', '1h', 'LONG', 47000.0, 'sig_h1')"
        )
        con.execute(
            "INSERT INTO portfolio_settlements (portfolio_id, strategy_id, symbol, exit_reason, actual_exit_utc, total_friction_usdt, net_pnl_usdt, signal_id, recorded_at_utc) VALUES ('PORTFOLIO_10K_1X', 'COHORT_H_LIQ_WALL_ABSORB_CANCEL', 'BTC', 'HORIZON_EXPIRED', '2026-12-14T11:43:00Z', 7.2, -12.5, 'sig_h1', '2026-12-14T11:44:00Z')"
        )
        con.commit()
        con.close()

        wx = ServerChanWeChatNotifier(cfg.artifacts_dir / "notifications", dry_run=True)
        recs = dispatch_phase10b_settlement_alerts(cfg, "2026-12-14T11:44:00Z", notifier=wx, dry_run=True)
        # COHORT_H MUST NOT trigger an immediate WeChat push — routed to MEDIUM digest_queue instead!
        assert recs == []
        pending_dig = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).list_pending_digest_items()
        assert len(pending_dig) == 1 and pending_dig[0]["severity"] == "MEDIUM"

        # Verify explicit bilingual settlement titles NEVER emit generic `🟡 平仓信号 | CLOSE`
        _, t_cl_l, b_cl_l = render_bilingual_settlement_notification(
            [{"instrument": "BTC-USDT", "side": "LONG", "exit_reason": "DONCHIAN_EXIT", "net_pnl_usdt": 120.5, "strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X"}]
        )
        _, t_cl_s, b_cl_s = render_bilingual_settlement_notification(
            [{"instrument": "BTC-USDT", "side": "SHORT", "exit_reason": "REGIME_EXIT", "net_pnl_usdt": 88.0, "strategy_id": "V1_12H_SHORT", "recommendation_id": "REC-BTC-SHORT-20261214T083955Z-63447e7c"}]
        )
        assert t_cl_l.startswith(LIFECYCLE_ACTION_TITLES["CLOSE_LONG"])
        assert t_cl_s.startswith(LIFECYCLE_ACTION_TITLES["CLOSE_SHORT"])
        assert "REC-BTC-SHORT-20261214T083955Z-63447e7c" in b_cl_s
        assert "主推荐信号 / Primary Unified Recommendation" in b_cl_s
        assert "独立策略模拟事件" in b_cl_l

        # Verify daily report includes dedicated Unified WeChat Recommendation Track Record + 7-Sleeve + Digest!
        ttl_rep, body_rep = render_bilingual_profitability_report(
            prospective_strategies=[],
            phase13bc_7sleeve_strategies=[
                {"strategy_id": "P13B_PORT_RISK_PARITY_1X", "native_timeframe": "1d", "realized_net_pnl_usdt": 0.0, "unrealized_net_pnl_usdt": 0.0, "total_mtm_pnl_usdt": 0.0, "max_drawdown_pct": 0.0, "open_positions": 0, "settled_trades": 0, "prospective_sample_progress": "0/30"}
            ],
            wechat_rec_summary={
                "available": True, "realized_net_pnl_usdt": 0.0, "unrealized_mtm_pnl_usdt": -5.34,
                "total_mtm_pnl_usdt": -5.34, "mtm_roi_pct": -0.05, "max_drawdown_pct": 0.05,
                "active_recommendations": 1, "settled_recommendations": 0, "prospective_sample_progress": "0/30",
            },
            digest_items=pending_dig,
        )
        assert "微信统一主推荐专属实战账本" in body_rep
        assert "7子策略14币永续多空组合" in body_rep
        assert "常规观察汇总" in body_rep
        assert "P13B_PORT_RISK_PARITY_1X" not in body_rep  # Zero raw internal ID leak!
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase13bc_7sleeve_live_idempotency_post_dec14_progression_and_hv_2d_causality() -> None:
    tmp_root = PROJECT_ROOT / "artifacts" / "phase13bc" / "_pytest_7sleeve_live"
    try:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        cfg = _make_isolated_cfg(tmp_root)

        # Synthetic 80-day 7-sleeve panel running through 2026-12-15 (proving post-2026-12-14 progression!)
        idx_d1 = pd.date_range("2026-09-25", "2026-12-13", freq="1D", tz="UTC")
        rng = np.random.default_rng(42)
        ret_d1 = pd.DataFrame(rng.normal(0.0008, 0.009, size=(len(idx_d1), len(SEVEN_SLEEVE_IDS))), index=idx_d1, columns=list(SEVEN_SLEEVE_IDS))
        exp_d1 = pd.DataFrame(0.6, index=idx_d1, columns=list(SEVEN_SLEEVE_IDS))
        reg_d1 = pd.Series("BULL_TREND", index=idx_d1)
        px_14 = {f"C{i}": 100.0 for i in range(14)}

        # Cycle 1 & Cycle 2 on 2026-12-14T12:00Z -> inception + strict idempotency
        r1 = run_phase13bc_7sleeve_live_cycle(
            cfg,
            now_utc=datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc),
            sleeve_panel_override=(ret_d1, exp_d1, reg_d1),
            live_14perp_prices_override=px_14,
        )
        r2 = run_phase13bc_7sleeve_live_cycle(
            cfg,
            now_utc=datetime(2026, 12, 14, 12, 15, tzinfo=timezone.utc),
            sleeve_panel_override=(ret_d1, exp_d1, reg_d1),
            live_14perp_prices_override=px_14,
        )
        assert r1["status"] == "OK" and r2["status"] == "OK"
        assert r1["ledger_integrity"]["events_checked"] == 5
        assert r2["ledger_integrity"]["events_checked"] == 5  # Strictly idempotent!

        # Cycle 3 on 2026-12-15T01:00Z with newly closed 2026-12-14 bar -> all 5 portfolios settle 1 daily cycle cleanly!
        idx_d2 = pd.date_range("2026-09-25", "2026-12-14", freq="1D", tz="UTC")
        ret_d2 = pd.concat([ret_d1, pd.DataFrame([[0.01] * len(SEVEN_SLEEVE_IDS)], index=[pd.Timestamp("2026-12-14T00:00:00Z")], columns=list(SEVEN_SLEEVE_IDS))])
        exp_d2 = pd.concat([exp_d1, pd.DataFrame([[0.6] * len(SEVEN_SLEEVE_IDS)], index=[pd.Timestamp("2026-12-14T00:00:00Z")], columns=list(SEVEN_SLEEVE_IDS))])
        reg_d2 = pd.concat([reg_d1, pd.Series(["BULL_TREND"], index=[pd.Timestamp("2026-12-14T00:00:00Z")])])

        r3 = run_phase13bc_7sleeve_live_cycle(
            cfg,
            now_utc=datetime(2026, 12, 15, 1, 0, tzinfo=timezone.utc),
            sleeve_panel_override=(ret_d2, exp_d2, reg_d2),
            live_14perp_prices_override=px_14,
        )
        assert r3["status"] == "OK"
        for st in r3["strategies"]:
            assert st["settled_trades"] == 1
            assert st["last_processed_bar_close_utc"] == "2026-12-15T00:00:00Z"
            assert st["realized_net_pnl_usdt"] > 0.0
            assert st["latest_signal"]["gross_target_weight_x"] <= 1.0 + 1e-6

        # DB immutability triggers on 7-Sleeve ledger
        led_7 = Phase13BCSevenSleeveLedger(cfg.artifacts_dir / "phase13bc", read_only=False)
        con = sqlite3.connect(str(led_7.db_path))
        try:
            with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_PHASE13BC_7SLEEVE_UPDATE_FORBIDDEN"):
                con.execute("UPDATE p13bc_7s_events SET event_type = 'FAKE' WHERE seq_id = 1")
            with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_PHASE13BC_7SLEEVE_DELETE_FORBIDDEN"):
                con.execute("DELETE FROM p13bc_7s_events WHERE seq_id = 1")
        finally:
            con.close()
        assert Phase13BCSevenSleeveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity()["status"] == "PASS"

        # 2D High-Volatility regime strict causality: mutating future prices starting at idx 80 MUST NOT change idx < 80!
        dates = pd.date_range("2025-01-01", periods=150, freq="1D", tz="UTC")
        btc_1 = pd.DataFrame({"timestamp": dates, "close": np.linspace(40000.0, 55000.0, 150), "high": np.linspace(40500.0, 55500.0, 150), "low": np.linspace(39500.0, 54500.0, 150)})
        btc_2 = btc_1.copy()
        btc_2.loc[120:, "close"] = 10000.0  # Massive future crash starting at idx 120!
        reg_hv = pd.Series("HIGH_VOLATILITY", index=dates)
        sub1 = build_causal_2d_regime_series({"tradelab_spot_1d": {"BTC": btc_1}, "det_regime": reg_hv})
        sub2 = build_causal_2d_regime_series({"tradelab_spot_1d": {"BTC": btc_2}, "det_regime": reg_hv})
        assert list(sub1["regime_2d"].iloc[:120]) == list(sub2["regime_2d"].iloc[:120])  # Strict zero-lookahead causality!
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase13bc_all_ten_workspace_ledgers_readonly_integrity_pass() -> None:
    cfg = load_config()
    all_ok, checks = verify_all_eight_ledgers_readonly(cfg)
    assert len(checks) == 10
    assert "phase13bc_wechat_rec" in checks and "phase13bc_7sleeve" in checks
    assert all_ok is True, f"Failed ledgers: {checks}"


def test_phase13bc_round1_audit_repairs_contract_parity_write_after_publish_and_post_dec14_panel() -> None:
    from crypto_assistant_v1.notifications.bilingual_ux import determine_signal_status
    from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
    from crypto_assistant_v1.phase12.signal_engine import _selection_priority_and_eligibility
    from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import (
        _build_live_merged_14perp_universe,
        _compute_7sleeve_daily_panel,
    )

    # 1. [A-MAJOR-1] Exact parity with CRYPTO_PHASE13BC_MODEL_SELECTION_CONTRACT.json
    assert _selection_priority_and_eligibility("V1_12H_SHORT", "BULL_TREND", "SHORT")[0] is False
    assert _selection_priority_and_eligibility("V1_12H_SHORT", "BEAR_TREND", "SHORT")[0] is True
    assert _selection_priority_and_eligibility("V1_12H_SHORT", "HIGH_VOLATILITY", "SHORT")[0] is True
    assert _selection_priority_and_eligibility("V1_4H_LONG", "BULL_TREND", "LONG")[0] is False
    assert _selection_priority_and_eligibility("COHORT_D_SPOT_PERP_DIVERGENCE", "HIGH_VOLATILITY", "SHORT")[0] is False
    assert _selection_priority_and_eligibility("COHORT_D_SPOT_PERP_DIVERGENCE", "HIGH_VOLATILITY", "LONG")[0] is False
    assert _selection_priority_and_eligibility("COHORT_D_SPOT_PERP_DIVERGENCE", "SIDEWAYS", "SHORT")[0] is True
    assert _selection_priority_and_eligibility("COHORT_F_RESISTANCE_REJECTION", "HIGH_VOLATILITY", "LONG")[0] is False

    # 2. [B-02] Reachable EXPIRED closure status (NEVER mislabeled "stale expired entry signal"!)
    st_code, st_txt = determine_signal_status(
        {
            "action": "EXPIRED",
            "signal_expiration_utc": "2026-12-14T20:39:55Z",
        },
        now_utc=datetime(2026, 12, 14, 20, 45, 0, tzinfo=timezone.utc),
    )
    assert st_code == "POSITION_CLOSURE"
    assert "到期平仓" in st_txt

    # 3. [B-01 + B-02 + B-06] Write-after-publish, append-only invalidation, fail-closed missing DB,
    #    original receipt preservation, and settlement-rendered closure with exit_price & net_pnl_usdt!
    tmp_root = PROJECT_ROOT / "artifacts" / "phase13bc" / "_pytest_r1_repairs"
    try:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        cfg_iso = _make_isolated_cfg(tmp_root)
        p13bc_dir = cfg_iso.artifacts_dir / "phase13bc"
        p13bc_dir.mkdir(parents=True, exist_ok=True)
        # Fail-closed when initialized marker exists without DB!
        (p13bc_dir / "phase13bc_7sleeve_preregistered.json").write_text("{}", encoding="utf-8")
        assert WeChatRecommendationProspectiveLedger(p13bc_dir, read_only=True).verify_integrity()["status"] == "FAIL"

        led = WeChatRecommendationProspectiveLedger(p13bc_dir, read_only=False)
        # Open an unpublished row -> MUST NOT be counted in published WeChat profitability!
        rid_unpub = "REC-ETH-LONG-20261214T122032Z-unpub001"
        led.open_recommendation(
            recommendation_id=rid_unpub,
            instrument="ETH-USDT",
            side="LONG",
            owner_strategy_id="COHORT_F_RESISTANCE_REJECTION",
            signal_origin="EXISTING_BASELINE",
            source_ref="unpub1",
            opened_at_utc="2026-12-14T12:20:32Z",
            expiration_utc="2026-12-15T00:20:32Z",
            entry_reference=1450.0,
            paper_fill_price=1450.0,
            notional_usdt=3333.33,
            stop_loss=1400.0,
            take_profit=1500.0,
            calibrated_prob=0.55,
            expected_net_return=0.002,
            wechat_receipt_id=None,
        )
        p0 = led.compute_profitability_summary(10_000.0)
        assert p0["active_recommendations"] == 0 and p0["unpublished_or_voided_excluded_count"] == 1
        # Append-only governance invalidation releases ETH lock without modifying unified_rec_events!
        v_res = led.invalidate_unpublished_policy_violation(recommendation_id=rid_unpub, reason="policy5_excluded_cohort_f")
        assert v_res["status"] == "VOIDED_UNPUBLISHED"
        assert led.get_active_positions() == []
        assert WeChatRecommendationProspectiveLedger(p13bc_dir, read_only=True).verify_integrity()["status"] == "PASS"

        # Test write-after-publish via dispatch_phase12a_immediate_signal_alerts (mock live HTTP 200)
        kf = tmp_root / "sc.key"
        kf.write_text("SCT999999TestKey1234567890\n", encoding="utf-8")
        sent_bodies: list[str] = []

        def _mock_ok(req: httpx.Request) -> httpx.Response:
            sent_bodies.append(req.content.decode("utf-8", errors="ignore"))
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"pushid": f"p_{len(sent_bodies)}"}})

        wx = ServerChanWeChatNotifier(
            cfg_iso.artifacts_dir / "notifications",
            key_file=kf,
            min_interval_seconds=0.0,
            dry_run=False,
            transport=httpx.MockTransport(_mock_ok),
        )
        rid_ok = "REC-BTC-SHORT-20261214T130000Z-liveopen"
        p12_open = {
            "updated_at_utc": "2026-12-14T13:01:00Z",
            "primary_regime": "BEAR_TREND",
            "newly_transitioned_recommendations": [
                {
                    "transition_type": "PENDING_OPEN",
                    "recommendation_id": rid_ok,
                    "instrument": "BTC-USDT",
                    "side": "SHORT",
                    "action": "OPEN_SHORT",
                    "severity": "HIGH",
                    "owner_strategy_id": "V1_12H_SHORT",
                    "signal_origin": "EXISTING_BASELINE",
                    "source_ref": "pred_liveopen",
                    "opened_at_utc": "2026-12-14T13:00:00Z",
                    "expiration_utc": "2026-12-15T01:00:00Z",
                    "entry_reference": 46800.0,
                    "paper_fill_price": 46800.0,
                    "notional_usdt": 3333.33,
                    "stop_loss": 47500.0,
                    "take_profit": 45600.0,
                    "calibrated_prob": 0.68,
                    "expected_net_return": 0.004,
                    "signal": {
                        "recommendation_id": rid_ok,
                        "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                        "notification_severity": "HIGH",
                        "instrument": "BTC-USDT",
                        "exchange": "OKX",
                        "action": "OPEN_SHORT",
                        "observed_price": 46800.0,
                        "entry_reference": 46800.0,
                        "stop_loss": 47500.0,
                        "take_profit": 45600.0,
                        "prediction_horizon": "12h",
                        "signal_timestamp_utc": "2026-12-14T13:00:00Z",
                        "signal_expiration_utc": "2026-12-15T01:00:00Z",
                        "market_regime": "BEAR_TREND",
                        "strategy_id": "V1_12H_SHORT",
                        "risk_level": "MEDIUM",
                    },
                }
            ],
            "newly_appended_signals": [],
        }
        r_open = dispatch_phase12a_immediate_signal_alerts(cfg_iso, p12_open, notifier=wx, dry_run=False)
        assert len(r_open) == 1 and r_open[0]["delivered"] is True
        act_list = led.get_active_positions()
        assert len(act_list) == 1 and act_list[0]["recommendation_id"] == rid_ok
        orig_rec_id = act_list[0]["wechat_receipt_id"]
        assert orig_rec_id is not None and act_list[0]["wechat_pushid"] == "p_1"

        # Linking a second receipt MUST preserve original opening receipt (`p_1`)!
        led.link_wechat_receipt(recommendation_id=rid_ok, receipt_id=999, pushid="p_999", published_at_utc="2026-12-14T14:00:00Z")
        assert led.get_active_positions()[0]["wechat_pushid"] == "p_1"

        # Closure dispatch via `newly_transitioned_recommendations` renders settlement with exit_price & net_pnl_usdt!
        p12_close = {
            "updated_at_utc": "2026-12-15T01:00:05Z",
            "primary_regime": "BEAR_TREND",
            "newly_transitioned_recommendations": [
                {
                    "transition_type": "CLOSED",
                    "recommendation_id": rid_ok,
                    "instrument": "BTC-USDT",
                    "action": "TAKE_PROFIT",
                    "severity": "HIGH",
                    "settlement": {
                        "original_side": "SHORT",
                        "owner_strategy_id": "V1_12H_SHORT",
                        "entry_fill_price": 46800.0,
                        "exit_price": 45600.0,
                        "exit_reason": "take_profit_hit_short",
                        "total_friction_usdt": 6.0,
                        "net_pnl_usdt": 79.47,
                    },
                    "signal": {"prediction_horizon": "12h", "signal_origin": "EXISTING_BASELINE", "strategy_id": "V1_12H_SHORT"},
                }
            ],
            "newly_appended_signals": [],
        }
        r_close = dispatch_phase12a_immediate_signal_alerts(cfg_iso, p12_close, notifier=wx, dry_run=False)
        assert len(r_close) == 1 and r_close[0]["category"] == "take_profit"
        assert r_close[0]["title"].startswith("🎯 止盈触发 | TAKE PROFIT")
        from urllib.parse import parse_qs
        desp_close = (parse_qs(sent_bodies[-1]).get("desp") or [""])[0]
        assert "$45,600.00" in desp_close and "+$79.47" in desp_close and rid_ok in desp_close

        # 4. [A-BLOCKING-1] End-to-end `_compute_7sleeve_daily_panel()` post-2026-12-14 progression WITHOUT override!
        #    Extend actual workspace universe synthetically with 2 new closed days (2026-12-14 & 2026-12-15)
        #    and verify ALL 7 sleeves advance cleanly to 2026-12-15 with ZERO 2026-12-13 freeze & ZERO 1-day Trade-Lab lag!
        cfg_real = load_config()
        live_uni = _build_live_merged_14perp_universe(cfg_real, datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc))
        for d_add in (pd.Timestamp("2026-12-14T00:00:00Z"), pd.Timestamp("2026-12-15T00:00:00Z")):
            for s, df in live_uni["tradelab_spot_1d"].items():
                last = df.iloc[-1:].copy()
                last["timestamp"] = d_add
                last["close"] = float(last["close"].iloc[0]) * 1.03
                last["high"] = float(last["close"].iloc[0]) * 1.01
                last["low"] = float(last["close"].iloc[0]) * 0.99
                live_uni["tradelab_spot_1d"][s] = pd.concat([df, last], ignore_index=True)
            for s, df in live_uni["perp_1d"].items():
                last = df.iloc[-1:].copy()
                last["timestamp"] = d_add
                last["close"] = float(last["close"].iloc[0]) * 1.03
                last["high"] = float(last["close"].iloc[0]) * 1.01
                last["low"] = float(last["close"].iloc[0]) * 0.99
                live_uni["perp_1d"][s] = pd.concat([df, last], ignore_index=True)
            for s, df in live_uni["okx_swap_1d"].items():
                last = df.iloc[-1:].copy()
                last["timestamp"] = d_add
                last["close"] = float(last["close"].iloc[0]) * 1.03
                live_uni["okx_swap_1d"][s] = pd.concat([df, last], ignore_index=True)
            for s, df in live_uni["okx_swap_4h"].items():
                rows_4h = []
                base_c = float(df["close"].iloc[-1])
                for h_off in (0, 4, 8, 12, 16, 20):
                    r4 = df.iloc[-1:].copy()
                    r4["timestamp"] = d_add + pd.Timedelta(hours=h_off)
                    r4["open"] = base_c * (1.0 + 0.004 * (h_off / 4))
                    r4["close"] = base_c * (1.0 + 0.005 * ((h_off / 4) + 1))
                    r4["high"] = float(r4["close"].iloc[0]) * 1.005
                    r4["low"] = float(r4["open"].iloc[0]) * 0.995
                    rows_4h.append(r4)
                live_uni["okx_swap_4h"][s] = (
                    pd.concat([df, *rows_4h], ignore_index=True)
                    .drop_duplicates("timestamp", keep="last")
                    .sort_values("timestamp")
                    .reset_index(drop=True)
                )
            live_uni["det_regime"].loc[d_add] = "BULL_TREND"

        ret_p, exp_p, reg_p = _compute_7sleeve_daily_panel(
            live_uni,
            ExecutionCostProfile(),
            eval_end=pd.Timestamp("2026-12-16T00:00:00Z"),
        )
        assert ret_p.index[-1] == pd.Timestamp("2026-12-15T00:00:00Z")
        assert not ret_p.loc[pd.Timestamp("2026-12-15T00:00:00Z")].isna().any()
        assert not exp_p.loc[pd.Timestamp("2026-12-15T00:00:00Z")].isna().any()
        # Verify ALL 7 raw sleeves genuinely reach 2026-12-15 (never frozen at 2026-12-13 or truncated!)
        from crypto_assistant_v1.phase13b.challengers import run_all_phase13b_challengers
        from crypto_assistant_v1.phase13b.portfolio_and_wf import build_benchmark_and_phase13a_comparators
        from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import SEVEN_SLEEVE_IDS

        bm_chk = build_benchmark_and_phase13a_comparators(
            live_uni, cp=ExecutionCostProfile(), eval_end=pd.Timestamp("2026-12-16T00:00:00Z")
        )
        ch_chk = run_all_phase13b_challengers(
            live_uni,
            cp=ExecutionCostProfile(),
            eval_end=pd.Timestamp("2026-12-16T00:00:00Z"),
            only_strategy_ids=set(SEVEN_SLEEVE_IDS),
        )
        all_raw_7 = {**bm_chk, **ch_chk}
        for sid in SEVEN_SLEEVE_IDS:
            assert sid in all_raw_7
            assert pd.Timestamp(all_raw_7[sid]["equity_df"]["timestamp"].iloc[-1]) == pd.Timestamp("2026-12-15T00:00:00Z"), (
                f"{sid} did not advance to 2026-12-15!"
            )
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

