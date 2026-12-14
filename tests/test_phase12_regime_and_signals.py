"""Phase 12 regression tests: causal regime classifiers (zero look-ahead), nested walk-forward causality,
1x isolated short liquidation, unified signal engine anti-contradiction/zero-fabrication/CLOSE rules,
isolated immutable Phase 12 SHA-256 ledger + WAL probe, and concise aggregated WeChat signal formatting.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.wechat_serverchan import format_wechat_phase12_research_signal_zh
from crypto_assistant_v1.phase12.adaptive_benchmark import (
    build_nested_walk_forward_regime_map,
    combine_disjoint_regime_sleeves,
    compute_effective_sample_size_daily,
    perturb_regime_series_for_error_stress,
    run_donchian_short_4h_challenger,
    run_regime_adaptive_portfolio,
    run_regime_gated_tradelab_tsmom,
)
from crypto_assistant_v1.phase12.regime_detector import (
    build_causal_daily_regime_features,
    classify_deterministic_regime_causal,
    classify_statistical_regime_causal,
    load_live_ohlcv_merged,
    verify_regime_classifiers_zero_lookahead,
)
from crypto_assistant_v1.phase12.signal_engine import (
    Phase12ProspectiveLedger,
    _read_latest_phase10_cohort_signals,
    _read_open_paper_positions_and_portfolio_status,
    build_unified_signals,
)
from crypto_assistant_v1.safety import PROJECT_ROOT


def _make_daily_ohlcv(n: int = 750, drift: float = 0.0008, vol: float = 0.02, seed: int = 42, start: str = "2023-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n, freq="1D", tz="UTC")
    rets = rng.normal(drift, vol, size=n)
    close = 30_000.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = 30_000.0
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.008, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.008, size=n)))
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(500.0, 1500.0, size=n),
        }
    )


def test_regime_classifiers_zero_lookahead_and_unknown_fail_closed() -> None:
    df_1d = _make_daily_ohlcv(n=720, seed=101)
    la = verify_regime_classifiers_zero_lookahead(df_1d)
    assert la["passed"] is True
    assert la["deterministic_mismatches"] == 0
    assert la["statistical_mismatches"] == 0

    # Inject NaN close on final rows -> deterministic & statistical classifiers MUST fail closed to UNKNOWN
    df_nan = df_1d.copy()
    df_nan.loc[df_nan.index[-3:], "close"] = np.nan
    feat, _ = build_causal_daily_regime_features(df_nan, cutoff_utc=None)
    det = classify_deterministic_regime_causal(feat)
    stat = classify_statistical_regime_causal(feat, det)
    assert det["regime"].iloc[-1] == "UNKNOWN"
    assert stat["regime"].iloc[-1] == "UNKNOWN"


def test_nested_walk_forward_strict_causality_and_exposure_cap() -> None:
    """Mutating outer year 2025 sleeve returns MUST NOT change year 2025's inner-selected sleeve map!"""
    dates = pd.date_range("2022-01-01", "2025-12-31", freq="1D", tz="UTC")
    rng = np.random.default_rng(7)
    reg = pd.Series(np.where(np.arange(len(dates)) % 90 < 45, "BULL_TREND", "BEAR_TREND"), index=dates)

    def _make_sleeve(daily_r: np.ndarray) -> dict:
        eq = 10_000.0 * np.cumprod(1.0 + daily_r)
        return {
            "equity_df": pd.DataFrame({"timestamp": dates, "equity": eq}),
            "trades": [],
            "exposure": pd.Series(1.0, index=dates),
            "traded_notional": 10_000.0,
        }

    r_good = np.where(reg == "BULL_TREND", 0.002, -0.001) + rng.normal(0.0, 0.002, len(dates))
    r_bad = np.full(len(dates), -0.0005)
    sleeves_orig = {"SLEEVE_A": _make_sleeve(r_good), "SLEEVE_B": _make_sleeve(r_bad), "CASH": _make_sleeve(np.zeros(len(dates)))}

    # Mutate 2025 dramatically (SLEEVE_A crashes, SLEEVE_B rockets) -> 2025 selection MUST remain identical!
    m25 = np.asarray(dates >= pd.Timestamp("2025-01-01T00:00:00Z"))
    r_good_mut = r_good.copy()
    r_bad_mut = r_bad.copy()
    r_good_mut[m25] = -0.02
    r_bad_mut[m25] = +0.02
    sleeves_mut = {"SLEEVE_A": _make_sleeve(r_good_mut), "SLEEVE_B": _make_sleeve(r_bad_mut), "CASH": _make_sleeve(np.zeros(len(dates)))}

    cands_orig = {
        "BULL_TREND": {"SLEEVE_A": (sleeves_orig["SLEEVE_A"], 1.0), "SLEEVE_B": (sleeves_orig["SLEEVE_B"], 1.0)},
        "BEAR_TREND": {"SLEEVE_A": (sleeves_orig["SLEEVE_A"], 1.0)},
    }
    cands_mut = {
        "BULL_TREND": {"SLEEVE_A": (sleeves_mut["SLEEVE_A"], 1.0), "SLEEVE_B": (sleeves_mut["SLEEVE_B"], 1.0)},
        "BEAR_TREND": {"SLEEVE_A": (sleeves_mut["SLEEVE_A"], 1.0)},
    }
    wf_orig, _ = build_nested_walk_forward_regime_map(reg, cands_orig, outer_years=(2023, 2024, 2025))
    wf_mut, _ = build_nested_walk_forward_regime_map(reg, cands_mut, outer_years=(2023, 2024, 2025))
    assert wf_orig[2025] == wf_mut[2025]

    port = run_regime_adaptive_portfolio(reg, sleeves_orig, {"BULL_TREND": ("SLEEVE_A", 1.0), "BEAR_TREND": ("CASH", 0.0)}, yearly_dynamic_map=wf_orig)
    assert float(port["exposure"].max()) <= 1.0 + 1e-9
    assert compute_effective_sample_size_daily(r_good) >= 1.0

    # Regime perturbation helper sanity
    pert = perturb_regime_series_for_error_stress(reg, delay_days=2, flip_prob=0.15, seed=99)
    assert pert.iloc[0] == "UNKNOWN"
    assert (pert != reg).mean() > 0.05


def test_4h_open_of_bar_regime_exit_precedes_intrabar_stop_and_disjoint_combine() -> None:
    """Audit Round-1 B2 & B1/B4 regression:
    1) On a bar where open is safe (< stop_px) and regime turns off, open-of-bar `regime_exit`
       MUST execute BEFORE intrabar `highs[i] >= stop_px` hard_stop.
    2) `combine_disjoint_regime_sleeves` over disjoint sleeves preserves underlying fees/funding
       and matches sequential compounded equity with zero double-counting.
    """
    ts4 = pd.date_range("2024-01-01", periods=320, freq="4h", tz="UTC")
    ts1 = pd.date_range("2023-01-01", periods=450, freq="1D", tz="UTC")
    d1_px = np.linspace(200.0, 90.0, len(ts1))
    df1 = pd.DataFrame({"timestamp": ts1, "open": d1_px, "high": d1_px * 1.01, "low": d1_px * 0.99, "close": d1_px, "volume": 1000.0})

    # Breakdown enters short around bar 35 (2024-01-06T20:00Z). On 2024-01-08 (ts1 flips to BULL_TREND on 2024-01-07 -> effective 2024-01-08 00:00Z = bar 42),
    # bar 42 opens safely at 75.0 (< stop ~79) and spikes intrabar to 95.0 (> stop).
    # MUST exit at open via `regime_exit`, NOT intrabar `hard_stop`!
    px4 = np.full(len(ts4), 90.0)
    px4[30:42] = np.linspace(90.0, 75.0, 12)
    px4[42:] = 75.0
    hi4 = px4 * 1.005
    hi4[42] = 95.0  # spikes past 5% hard stop intrabar AFTER safe open!
    df4 = pd.DataFrame({"timestamp": ts4, "open": px4, "high": hi4, "low": px4 * 0.995, "close": px4, "volume": 1000.0})

    reg = pd.Series("BEAR_TREND", index=ts1)
    reg.loc[ts1 >= pd.Timestamp("2024-01-07T00:00:00Z")] = "BULL_TREND"
    res = run_donchian_short_4h_challenger(df4, df1, None, reg, allowed_regimes={"BEAR_TREND"}, symbol="BTC")
    assert len(res["trades"]) >= 1
    assert res["trades"][-1]["exit_reason"] == "regime_exit"
    assert res["trades"][-1]["liquidated"] is False

    # Disjoint sleeve combiner exact accounting check
    dates = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    eq1 = np.array([10000, 10100, 10200, 10200, 10200, 10200, 10200, 10200, 10200, 10200], dtype=float)
    eq2 = np.array([10000, 10000, 10000, 10000, 10000, 10500, 10500, 10500, 10500, 10500], dtype=float)
    sl1 = {
        "equity_df": pd.DataFrame({"timestamp": dates, "equity": eq1}),
        "trades": [{"entry_time": "2024-01-02T00:00:00+00:00", "exit_time": "2024-01-03T00:00:00+00:00", "gross_pnl_usdt": 220.0, "fees_usdt": 10.0, "spread_slippage_usdt": 10.0, "exit_friction_usdt": 5.0, "funding_pnl_usdt": 0.0, "net_pnl_usdt": 200.0}],
        "exposure": pd.Series([0, 1, 1, 0, 0, 0, 0, 0, 0, 0], index=dates, dtype=float),
        "traded_notional": 20000.0,
    }
    sl2 = {
        "equity_df": pd.DataFrame({"timestamp": dates, "equity": eq2}),
        "trades": [{"entry_time": "2024-01-06T00:00:00+00:00", "exit_time": "2024-01-06T12:00:00+00:00", "gross_pnl_usdt": 480.0, "fees_usdt": 15.0, "spread_slippage_usdt": 5.0, "exit_friction_usdt": 10.0, "funding_pnl_usdt": 40.0, "net_pnl_usdt": 500.0}],
        "exposure": pd.Series([0, 0, 0, 0, 0, 1, 0, 0, 0, 0], index=dates, dtype=float),
        "traded_notional": 20000.0,
    }
    comb = combine_disjoint_regime_sleeves([("SL1", sl1, 1.0), ("SL2", sl2, 1.0)], dates)
    # 10000 * 1.02 * 1.05 = 10710.0 exact!
    assert abs(float(comb["equity_df"]["equity"].iloc[-1]) - 10710.0) < 1e-6
    assert len(comb["trades"]) == 2
    assert sum(t["funding_pnl_usdt"] for t in comb["trades"]) == pytest.approx(40.0 * 1.02, rel=1e-4)
    assert float(comb["exposure"].max()) <= 1.0 + 1e-9


def test_bear_short_4h_isolated_1x_liquidation_and_regime_gating() -> None:
    """Bear 4H short challenger MUST trigger isolated 1x short liquidation on a sudden +120% spike."""
    ts4 = pd.date_range("2024-01-01", periods=320, freq="4h", tz="UTC")
    ts1 = pd.date_range("2023-01-01", periods=450, freq="1D", tz="UTC")
    # Daily downtrend so close < ema200
    d1_px = np.linspace(200.0, 90.0, len(ts1))
    df1 = pd.DataFrame({"timestamp": ts1, "open": d1_px, "high": d1_px * 1.01, "low": d1_px * 0.99, "close": d1_px, "volume": 1000.0})

    # 4H drops to trigger Donchian 20-bar low breakdown around bar 40, then rockets +130% on bar 50 -> triggers 1x short liquidation!
    px4 = np.full(len(ts4), 90.0)
    px4[30:45] = np.linspace(90.0, 75.0, 15)
    px4[45:] = 185.0
    hi4 = px4 * 1.01
    hi4[45] = 200.0
    df4 = pd.DataFrame({"timestamp": ts4, "open": px4, "high": hi4, "low": px4 * 0.99, "close": px4, "volume": 1000.0})
    reg_bear = pd.Series("BEAR_TREND", index=ts1)

    res = run_donchian_short_4h_challenger(df4, df1, None, reg_bear, allowed_regimes={"BEAR_TREND"}, symbol="BTC")
    assert any(t.get("liquidated") for t in res["trades"])

    # When gated strictly to BULL_TREND while market is BEAR_TREND -> ZERO trades!
    res_blocked = run_donchian_short_4h_challenger(df4, df1, None, reg_bear, allowed_regimes={"BULL_TREND"}, symbol="BTC")
    assert len(res_blocked["trades"]) == 0


def test_unified_signal_engine_conflict_unknown_close_and_zero_fabrication() -> None:
    cfg = load_config()
    now_dt = datetime(2026, 12, 14, 7, 0, 0, tzinfo=timezone.utc)
    fake_reg_unknown = {"primary_regime": "UNKNOWN", "statistical_regime": "UNKNOWN", "per_instrument_regime": {}}
    fake_port_empty = {"open_positions": [], "strategies_10k_1x": []}

    # 1. UNKNOWN regime -> strictly NO_ACTION on all 3 instruments (with empty active recommendations)
    with patch("crypto_assistant_v1.phase12.signal_engine._read_latest_v1_predictions", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_latest_phase10_cohort_signals", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._evaluate_phase12_rule_candidates", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}):
        out_unk = build_unified_signals(cfg, regime_snapshot=fake_reg_unknown, portfolio_status=fake_port_empty, now_utc=now_dt, active_recommendations=[])
        assert out_unk["official_executable_recommendations_enabled"] is False
        assert len(out_unk["signals"]) == 3
        for s in out_unk["signals"]:
            assert s["action"] == "NO_ACTION"
            assert s["calibrated_directional_probability"] is None
            assert s["stop_loss"] is None
            assert s["take_profit"] is None

    # 2. Contradictory qualified LONG vs SHORT on BTC-USDT -> conflict_detected=True & NO_ACTION!
    c_long = {"source_family": "PHASE12_REGIME_RULE", "strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X", "horizon": "4h", "frozen_at_utc": "2026-12-14T06:00:00Z", "resolve_after_utc": "2026-12-14T10:00:00Z", "expired": False, "observed_price": 50000.0, "action": "LONG", "best_side_probability": None, "p_up": None, "p_down": None, "expected_net_return": None, "entry_reference": 50000.0, "stop_loss": 49000.0, "take_profit": None}
    c_short = {"source_family": "PHASE10_COHORT", "strategy_id": "COHORT_D", "horizon": "4h", "frozen_at_utc": "2026-12-14T06:00:00Z", "resolve_after_utc": "2026-12-14T10:00:00Z", "expired": False, "observed_price": 50000.0, "action": "SHORT", "best_side_probability": 0.62, "p_up": 0.38, "p_down": 0.62, "expected_net_return": 0.005, "entry_reference": [49950.0, 50050.0], "stop_loss": 51000.0, "take_profit": 48500.0}
    fake_reg_bull = {"primary_regime": "BULL_TREND", "statistical_regime": "BULL_TREND", "per_instrument_regime": {"BTC-USDT": {"local_regime": "BULL_TREND", "observed_daily_close": 50000.0}}}
    with patch("crypto_assistant_v1.phase12.signal_engine._read_latest_v1_predictions", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_latest_phase10_cohort_signals", return_value={"BTC-USDT": [c_short], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._evaluate_phase12_rule_candidates", return_value={"BTC-USDT": [c_long], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._load_post_freeze_ohlcv_bars", return_value=pd.DataFrame()):
        out_conf = build_unified_signals(cfg, regime_snapshot=fake_reg_bull, portfolio_status=fake_port_empty, now_utc=now_dt, active_recommendations=[])
        btc_s = [s for s in out_conf["signals"] if s["instrument"] == "BTC-USDT"][0]
        assert btc_s["conflict_detected"] is True
        assert btc_s["action"] == "NO_ACTION"

    # 3. Active primary LONG recommendation during HIGH_VOLATILITY -> emits explicit CLOSE_LONG with immutable REC ID!
    fake_reg_hv = {"primary_regime": "HIGH_VOLATILITY", "statistical_regime": "HIGH_VOLATILITY", "per_instrument_regime": {"BTC-USDT": {"local_regime": "HIGH_VOLATILITY", "observed_daily_close": 48000.0}}}
    active_long_rec = {
        "recommendation_id": "REC-BTC-LONG-20261214T040000Z-test1234",
        "instrument": "BTC-USDT",
        "side": "LONG",
        "owner_strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "signal_origin": "HISTORICAL_PROFITABLE_CANDIDATE",
        "source_ref": "test_bull_long",
        "opened_at_utc": "2026-12-14T04:00:00Z",
        "expiration_utc": "2026-12-14T16:00:00Z",
        "entry_reference": 48200.0,
        "paper_fill_price": 48200.0,
        "notional_usdt": 3333.33,
        "stop_loss": 45500.0,
        "take_profit": None,
        "calibrated_prob": None,
        "expected_net_return": None,
        "current_action": "HOLD_LONG",
    }
    with patch("crypto_assistant_v1.phase12.signal_engine._read_latest_v1_predictions", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_latest_phase10_cohort_signals", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._evaluate_phase12_rule_candidates", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._load_post_freeze_ohlcv_bars", return_value=pd.DataFrame()):
        out_cls = build_unified_signals(cfg, regime_snapshot=fake_reg_hv, portfolio_status=fake_port_empty, now_utc=now_dt, active_recommendations=[active_long_rec])
        btc_c = [s for s in out_cls["signals"] if s["instrument"] == "BTC-USDT"][0]
        assert btc_c["action"] == "CLOSE_LONG"
        assert btc_c["recommendation_id"] == "REC-BTC-LONG-20261214T040000Z-test1234"


def test_phase12_immutable_ledger_wal_probe_and_wechat_section8_formatter() -> None:
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase12" / "_pytest_p12_ledger"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        led = Phase12ProspectiveLedger(tmp_dir, read_only=False)
        a1 = led.append_event(
            event_id="P12_TEST:1",
            strategy_id="P12_ADAPTIVE_DET_V1_1X",
            instrument="BTC-USDT",
            market_regime="HIGH_VOLATILITY",
            event_type="UNIFIED_SIGNAL_SNAPSHOT",
            signal_ts_utc="2026-12-14T07:00:00Z",
            payload={"action": "NO_ACTION"},
        )
        assert a1["status"] == "APPENDED"
        a2 = led.append_event(
            event_id="P12_TEST:1",
            strategy_id="P12_ADAPTIVE_DET_V1_1X",
            instrument="BTC-USDT",
            market_regime="HIGH_VOLATILITY",
            event_type="UNIFIED_SIGNAL_SNAPSHOT",
            signal_ts_utc="2026-12-14T07:00:00Z",
            payload={"action": "NO_ACTION"},
        )
        assert a2["status"] == "DUPLICATE_IGNORED"

        # DB triggers MUST reject UPDATE and DELETE
        con = sqlite3.connect(str(led.db_path))
        with pytest.raises(sqlite3.IntegrityError, match="append-only immutable"):
            con.execute("UPDATE phase12_events SET market_regime = 'BULL_TREND' WHERE seq_id = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only immutable"):
            con.execute("DELETE FROM phase12_events WHERE seq_id = 1")
        con.rollback()
        con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        con.close()

        # WAL read-only probe fallback in 0o555 dir without -shm
        for suf in ("-wal", "-shm"):
            p = Path(str(led.db_path) + suf)
            if p.exists():
                p.unlink()
        os.chmod(tmp_dir, 0o555)
        try:
            ro = Phase12ProspectiveLedger(tmp_dir, read_only=True)
            integ = ro.verify_integrity()
            assert integ["status"] == "PASS"
            assert integ["events_checked"] == 1
            assert integ["immutability_triggers_verified"] is True
        finally:
            os.chmod(tmp_dir, 0o755)

        # Verify Phase 12B bilingual signal formatter preserves exact field order, translates regimes/strategies,
        # omits raw debug IDs/flags, and never fabricates unavailable probability or return fields
        sigs = [
            {
                "instrument": "BTC-USDT",
                "exchange": "OKX",
                "action": "SHORT",
                "observed_price": 47400.25,
                "entry_reference": [47350.0, 47450.0],
                "stop_loss": 48100.0,
                "take_profit": 46200.0,
                "prediction_horizon": "12h",
                "signal_timestamp_utc": "2026-12-14T07:00:00Z",
                "signal_expiration_utc": "2026-12-14T19:00:00Z",
                "risk_level": "HIGH",
                "market_regime": "HIGH_VOLATILITY",
                "strategy_id": "V1_12H_SHORT",
                "calibrated_directional_probability": 0.612,
                "expected_net_return_after_costs": 0.0042,
                "evidence_and_validation_status": {
                    "operation_mode": "PAPER_RESEARCH_ONLY",
                    "profitability_status": "PROFITABILITY_NOT_PROVEN",
                    "validation_tier": "PROSPECTIVE_PAPER_INSUFFICIENT_SAMPLE",
                },
            },
            {
                "instrument": "ETH-USDT",
                "exchange": "OKX",
                "action": "NO_ACTION",
                "observed_price": 1482.5,
                "entry_reference": None,
                "stop_loss": None,
                "take_profit": None,
                "prediction_horizon": "4h",
                "signal_timestamp_utc": "2026-12-14T07:00:00Z",
                "signal_expiration_utc": "2026-12-14T11:00:00Z",
                "risk_level": "HIGH",
                "market_regime": "HIGH_VOLATILITY",
                "strategy_id": "P12_UNIFIED_REGIME_GATE",
                "calibrated_directional_probability": None,
                "expected_net_return_after_costs": None,
                "evidence_and_validation_status": {
                    "operation_mode": "PAPER_RESEARCH_ONLY",
                    "profitability_status": "PROFITABILITY_NOT_PROVEN",
                    "validation_tier": "NO_ACTION_INSUFFICIENT_EDGE_OR_RISK_OFF",
                },
            },
        ]
        ttl, body = format_wechat_phase12_research_signal_zh(
            sigs, now_utc=datetime(2026, 12, 14, 7, 15, 0, tzinfo=timezone.utc)
        )
        assert ttl.startswith("🔴 做空信号 | SHORT")
        for req_field in (
            "标的 / Instrument",
            "操作 / Action",
            "状态 / Status",
            "当前价格 / Observed Price",
            "参考入场 / Entry Range",
            "参考止盈 / Take Profit",
            "参考止损 / Stop Loss",
            "方向概率 / Probability",
            "预期净收益 / Expected Return",
            "预测周期 / Horizon",
            "有效期至 / Expires",
            "风险等级 / Risk Level",
            "市场环境 / Market Regime",
            "参考策略 / Strategy",
        ):
            assert req_field in body
        assert "高波动 / High Volatility" in body
        assert "12小时做空模型 / 12h Short Model" in body
        assert "暂不适用 / N/A" in body
        assert "模拟研究，盈利尚未验证。\nPaper research, profitability unproven." in body
        for forbidden in ("V1_12H_SHORT", "P12_UNIFIED_REGIME_GATE", "PAPER_RESEARCH_ONLY", "PROFITABILITY_NOT_PROVEN", "REAL_MONEY=NO"):
            assert forbidden not in body and forbidden not in ttl
    finally:
        if tmp_dir.exists():
            os.chmod(tmp_dir, 0o755)
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_audit_round1_signal_prob_isolation_fail_closed_db_and_live_db_schemas() -> None:
    """Audit Round-1 Security/Ops B1, B2, B3, M1, M2, M4, m1 regression tests."""
    cfg = load_config()
    now_dt = datetime(2026, 12, 14, 7, 30, 0, tzinfo=timezone.utc)

    # 1. M1 & M4: When v1_list has non-empty directional prediction, UNKNOWN / conflict / CLOSE MUST NOT leak
    #    V1's calibrated_directional_probability or expected_net_return_after_costs onto P12_UNIFIED_REGIME_GATE,
    #    and signal_expiration_utc MUST be strictly > now_dt!
    c_v1_stale_dir = {
        "source_family": "V1_FROZEN_MODEL",
        "strategy_id": "V1_4H_MODEL",
        "horizon": "4h",
        "frozen_at_utc": "2026-12-14T00:00:00Z",
        "resolve_after_utc": "2026-12-14T04:00:00Z",
        "expired": False,
        "observed_price": 50000.0,
        "action": "LONG",
        "best_side_probability": 0.71,
        "p_up": 0.71,
        "p_down": 0.29,
        "expected_net_return": 0.008,
        "entry_reference": [49950.0, 50050.0],
        "stop_loss": 49000.0,
        "take_profit": 51500.0,
        "data_quality_status": "PASS",
    }
    fake_reg_unk = {"primary_regime": "UNKNOWN", "statistical_regime": "UNKNOWN", "per_instrument_regime": {"BTC-USDT": {"local_regime": "UNKNOWN", "observed_daily_close": 50000.0}}}
    fake_port_empty = {"open_positions": [], "strategies_10k_1x": []}
    with patch("crypto_assistant_v1.phase12.signal_engine._read_latest_v1_predictions", return_value={"BTC-USDT": [c_v1_stale_dir], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_latest_phase10_cohort_signals", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._evaluate_phase12_rule_candidates", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}):
        out_u = build_unified_signals(cfg, regime_snapshot=fake_reg_unk, portfolio_status=fake_port_empty, now_utc=now_dt, active_recommendations=[])
        btc_u = [s for s in out_u["signals"] if s["instrument"] == "BTC-USDT"][0]
        assert btc_u["action"] == "NO_ACTION"
        assert btc_u["strategy_id"] == "P12_UNIFIED_REGIME_GATE"
        assert btc_u["calibrated_directional_probability"] is None
        assert btc_u["expected_net_return_after_costs"] is None
        assert datetime.fromisoformat(btc_u["signal_expiration_utc"].replace("Z", "+00:00")) > now_dt

    # 2. m1: Missing ledger DB after preregistration manifest exists MUST fail closed (FAIL, not PASS!)
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase12" / "_pytest_p12_missing_db"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        (tmp_dir / "phase12_preregistered_strategies.json").write_text("{}", encoding="utf-8")
        ro_missing = Phase12ProspectiveLedger(tmp_dir, read_only=True)
        integ_m = ro_missing.verify_integrity()
        assert integ_m["status"] == "FAIL"
        assert integ_m["note"] == "missing_ledger_after_preregistration"
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # 3. B1, B2, B3, M2: Live production read-only integration verification on workspace DBs (if present)
    p10b_db = PROJECT_ROOT / "artifacts" / "phase10b" / "capital_constrained_portfolios.db"
    if p10b_db.exists():
        ps = _read_open_paper_positions_and_portfolio_status(cfg)
        # Check open positions read `ADMITTED%` rows when open positions exist in DB
        con = sqlite3.connect(str(p10b_db))
        try:
            n_open_db = con.execute(
                """
                SELECT COUNT(*)
                FROM portfolio_admissions a
                LEFT JOIN portfolio_settlements s
                  ON a.portfolio_id = s.portfolio_id AND a.strategy_id = s.strategy_id AND a.signal_id = s.signal_id
                WHERE a.portfolio_id = 'PORTFOLIO_10K_1X' AND a.decision LIKE 'ADMITTED%' AND s.seq IS NULL
                """
            ).fetchone()[0]
        finally:
            con.close()
        if n_open_db > 0:
            assert len(ps["open_positions"]) > 0
        # Check realized + unrealized == total_mtm consistency on strategies_10k_1x
        for row in ps["strategies_10k_1x"]:
            if row["unrealized_net_pnl_usdt"] != 0.0:
                assert abs((row["realized_net_pnl_usdt"] + row["unrealized_net_pnl_usdt"]) - row["total_mtm_pnl_usdt"]) < 0.05

    p10_db = PROJECT_ROOT / "artifacts" / "phase10" / "prospective_cohorts.db"
    if p10_db.exists():
        p10_sigs = _read_latest_phase10_cohort_signals(cfg, now_dt)
        assert set(p10_sigs.keys()) == {"BTC-USDT", "ETH-USDT", "SOL-USDT"}

    # B2: Live ohlcv_live merge works cleanly for BTC 4h and 1d
    btc_1d_live = load_live_ohlcv_merged(cfg, "BTC", "swap", "1d")
    assert not btc_1d_live.empty
    assert pd.to_datetime(btc_1d_live["timestamp"], utc=True).is_monotonic_increasing


def test_audit_round2_negative_ev_cohort_gate_primary_horizon_wf_warmup_and_scaled_notional() -> None:
    """Audit Round-2 B3b/N1, NEW-2, NEW-3 regression tests."""
    from crypto_assistant_v1.phase10.prospective_cohorts import PROSPECTIVE_COHORT_SPECS

    cfg = load_config()
    now_dt = datetime(2026, 12, 14, 7, 45, 0, tzinfo=timezone.utc)

    # 1. B3b: Verify live Phase 10 cohort ingestion ONLY returns each cohort's preregistered primary_horizon!
    prim_map = {str(s["cohort_id"]): str(s["primary_horizon"]) for s in PROSPECTIVE_COHORT_SPECS}
    p10_db = PROJECT_ROOT / "artifacts" / "phase10" / "prospective_cohorts.db"
    if p10_db.exists():
        p10_live = _read_latest_phase10_cohort_signals(cfg, now_dt)
        for inst, clist in p10_live.items():
            for c in clist:
                assert c["horizon"] == prim_map[c["strategy_id"]], f"Non-primary horizon leaked for {c['strategy_id']}: {c['horizon']}"

    # 2. N1: Negative-EV Phase 10 cohort trades MUST NEVER:
    #    (a) suppress HIGH_VOLATILITY CLOSE on open LONG (ETH-USDT),
    #    (b) override positive-EV V1_12H_SHORT (SOL-USDT),
    #    (c) emit a negative-EV LONG signal in BEAR_TREND / BULL_TREND (BTC-USDT)!
    neg_coh_long = {
        "source_family": "PHASE10_COHORT",
        "strategy_id": "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
        "horizon": "1h",
        "frozen_at_utc": "2026-12-14T07:30:00Z",
        "resolve_after_utc": "2026-12-14T08:30:00Z",
        "expired": False,
        "observed_price": 1480.0,
        "action": "LONG",
        "best_ev_side": "LONG",
        "best_side_probability": 0.56,
        "p_up": 0.56,
        "p_down": 0.44,
        "expected_net_return": -0.000143,
        "entry_reference": 1480.0,
        "stop_loss": 1470.0,
        "take_profit": 1500.0,
    }
    neg_coh_short = {**neg_coh_long, "strategy_id": "COHORT_G_PERSISTENT_OB_IMBALANCE", "horizon": "15m", "action": "SHORT", "expected_net_return": -0.000054}
    pos_v1_short = {
        "source_family": "V1_FROZEN_MODEL",
        "strategy_id": "V1_12H_SHORT",
        "horizon": "12h",
        "frozen_at_utc": "2026-12-14T06:00:00Z",
        "resolve_after_utc": "2026-12-14T18:00:00Z",
        "expired": False,
        "observed_price": 57.7,
        "action": "SHORT",
        "best_ev_side": "SHORT",
        "best_side_probability": 0.6187,
        "p_up": 0.3813,
        "p_down": 0.6187,
        "expected_net_return": 0.003027,
        "entry_reference": [57.65, 57.75],
        "stop_loss": 59.1,
        "take_profit": 56.1,
        "data_quality_status": "PASS",
    }
    fake_hv = {"primary_regime": "HIGH_VOLATILITY", "statistical_regime": "HIGH_VOLATILITY", "per_instrument_regime": {}}
    fake_port = {
        "open_positions": [{"instrument": "ETH-USDT", "side": "LONG", "strategy_id": "V1_4H_LONG", "signal_id": "sig_eth_1"}],
        "strategies_10k_1x": [],
    }
    active_eth_long = {
        "recommendation_id": "REC-ETH-LONG-20261214T040000Z-eth00001",
        "instrument": "ETH-USDT",
        "side": "LONG",
        "owner_strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "signal_origin": "HISTORICAL_PROFITABLE_CANDIDATE",
        "source_ref": "sig_eth_1",
        "opened_at_utc": "2026-12-14T04:00:00Z",
        "expiration_utc": "2026-12-14T16:00:00Z",
        "entry_reference": 1500.0,
        "paper_fill_price": 1500.0,
        "notional_usdt": 3333.33,
        "stop_loss": 1400.0,
        "take_profit": None,
        "calibrated_prob": None,
        "expected_net_return": None,
        "current_action": "HOLD_LONG",
    }
    with patch("crypto_assistant_v1.phase12.signal_engine._read_latest_v1_predictions", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": [pos_v1_short]}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_latest_phase10_cohort_signals", return_value={"BTC-USDT": [neg_coh_long], "ETH-USDT": [neg_coh_long, neg_coh_short], "SOL-USDT": [neg_coh_long]}), \
         patch("crypto_assistant_v1.phase12.signal_engine._evaluate_phase12_rule_candidates", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._load_post_freeze_ohlcv_bars", return_value=pd.DataFrame()):
        out_hv = build_unified_signals(cfg, regime_snapshot=fake_hv, portfolio_status=fake_port, now_utc=now_dt, active_recommendations=[active_eth_long])
        by_i = {s["instrument"]: s for s in out_hv["signals"]}
        assert by_i["ETH-USDT"]["action"] == "CLOSE_LONG"
        assert by_i["SOL-USDT"]["action"] == "OPEN_SHORT"
        assert by_i["SOL-USDT"]["strategy_id"] == "V1_12H_SHORT"
        assert by_i["BTC-USDT"]["action"] == "NO_ACTION"

        # Non-HV regime (BEAR_TREND) MUST ALSO reject negative-EV LONG cohort!
        fake_bear = {"primary_regime": "BEAR_TREND", "statistical_regime": "BEAR_TREND", "per_instrument_regime": {}}
        out_bear = build_unified_signals(cfg, regime_snapshot=fake_bear, portfolio_status={"open_positions": [], "strategies_10k_1x": []}, now_utc=now_dt, active_recommendations=[])
        by_b = {s["instrument"]: s for s in out_bear["signals"]}
        assert by_b["BTC-USDT"]["action"] == "NO_ACTION"
        assert by_b["SOL-USDT"]["action"] == "OPEN_SHORT"

    # 3. NEW-2: Phantom 2021 warmup days outside sleeve index MUST NOT inflate train_regime_days!
    reg_dates = pd.date_range("2021-01-01", "2023-12-31", freq="1D", tz="UTC")
    reg_s = pd.Series("SIDEWAYS", index=reg_dates)
    reg_s.loc[(reg_dates >= "2021-01-01") & (reg_dates <= "2021-06-30")] = "BULL_TREND"  # 181 phantom 2021 days!
    reg_s.loc[(reg_dates >= "2022-01-01") & (reg_dates <= "2022-01-08")] = "BULL_TREND"  # only 8 actual 2022 days (< 15)!
    sl_dates = pd.date_range("2022-01-01", "2023-12-31", freq="1D", tz="UTC")
    sl_bull = {"equity_df": pd.DataFrame({"timestamp": sl_dates, "equity": np.linspace(10000.0, 12000.0, len(sl_dates))}), "trades": []}
    ym, fa = build_nested_walk_forward_regime_map(reg_s, {"BULL_TREND": {"SL_BULL": (sl_bull, 1.0)}}, outer_years=(2023,))
    assert fa[0]["selections"]["BULL_TREND"]["train_regime_days"] < 15
    assert ym[2023]["BULL_TREND"] == ("CASH", 0.0)

    # 4. NEW-3: combine_disjoint_regime_sleeves scales traded_notional_usdt by exact portfolio/sleeve ratio!
    d10 = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    sl_a = {
        "equity_df": pd.DataFrame({"timestamp": d10, "equity": [10000, 12000, 12000, 12000, 12000, 12000, 12000, 12000, 12000, 12000]}),
        "trades": [{"entry_time": "2024-01-02T00:00:00Z", "exit_time": "2024-01-02T12:00:00Z", "gross_pnl_usdt": 2020.0, "fees_usdt": 10.0, "spread_slippage_usdt": 10.0, "funding_pnl_usdt": 0.0, "net_pnl_usdt": 2000.0, "traded_notional_usdt": 20000.0}],
        "exposure": pd.Series([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], index=d10, dtype=float),
        "traded_notional": 20000.0,
    }
    sl_b = {
        "equity_df": pd.DataFrame({"timestamp": d10, "equity": [10000, 10000, 10000, 10000, 10000, 11000, 11000, 11000, 11000, 11000]}),
        "trades": [{"entry_time": "2024-01-06T00:00:00Z", "exit_time": "2024-01-06T12:00:00Z", "gross_pnl_usdt": 1020.0, "fees_usdt": 10.0, "spread_slippage_usdt": 10.0, "funding_pnl_usdt": 0.0, "net_pnl_usdt": 1000.0, "traded_notional_usdt": 20000.0}],
        "exposure": pd.Series([0, 0, 0, 0, 0, 1, 0, 0, 0, 0], index=d10, dtype=float),
        "traded_notional": 20000.0,
    }
    cb = combine_disjoint_regime_sleeves([("A", sl_a, 1.0), ("B", sl_b, 1.0)], d10)
    # Trade A enters at port_eq=10k/sl_a=10k -> 20,000; Trade B enters at port_eq=12k/sl_b=10k -> 24,000! Total = 44,000 exact!
    assert cb["traded_notional"] == pytest.approx(44000.0, rel=1e-6)


def test_audit_round3_path_stop_invalidation_and_simulated_trade_outcome_exclusion() -> None:
    """Audit Round-3 R3-3 & R3-2 regression tests:
    1) R3-3: Candidate whose price breached stop_loss post-freeze and later rebounded above stop_loss
       MUST be rejected and MUST NOT suppress HIGH_VOLATILITY CLOSE on an open LONG position.
    2) R3-2: A settled `cohort_outcomes` row with `record_kind='SIMULATED_TRADE'` MUST be excluded
       by `_read_latest_phase10_cohort_signals()` even when `now_dt < resolve_after_utc`.
    """
    cfg = load_config()
    now_dt = datetime(2026, 12, 14, 8, 10, 0, tzinfo=timezone.utc)

    # 1. R3-3: Path stop breach (low=1456.36 <= stop_loss=1469.9148) followed by rebound (obs_price=1486.235)
    zombie_long = {
        "source_family": "PHASE10_COHORT",
        "strategy_id": "COHORT_E_BREAKOUT_RETEST",
        "horizon": "24h",
        "frozen_at_utc": "2026-12-13T10:19:22Z",
        "resolve_after_utc": "2026-12-14T10:19:22Z",
        "expired": False,
        "observed_price": 1486.235,
        "action": "LONG",
        "best_ev_side": "LONG",
        "best_side_probability": 0.56,
        "p_up": 0.56,
        "p_down": 0.44,
        "expected_net_return": 0.000121,
        "entry_reference": 1484.025,
        "stop_loss": 1469.9148,
        "take_profit": 1512.2454,
    }
    post_freeze_dip = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-12-13T11:00:00Z", periods=4, freq="1h", tz="UTC"),
            "open": [1484.0, 1475.0, 1460.0, 1480.0],
            "high": [1486.0, 1478.0, 1472.0, 1488.0],
            "low": [1472.0, 1466.21, 1456.36, 1476.0],  # Breaches stop_loss=1469.9148!
            "close": [1475.0, 1468.0, 1470.0, 1486.235],
        }
    )
    fake_hv = {
        "primary_regime": "HIGH_VOLATILITY",
        "statistical_regime": "HIGH_VOLATILITY",
        "per_instrument_regime": {"ETH-USDT": {"local_regime": "HIGH_VOLATILITY", "observed_daily_close": 1486.235}},
    }
    fake_port = {
        "open_positions": [{"instrument": "ETH-USDT", "side": "LONG", "strategy_id": "V1_4H_LONG", "signal_id": "sig_eth_open"}],
        "strategies_10k_1x": [],
    }
    active_eth_r3 = {
        "recommendation_id": "REC-ETH-LONG-20261214T040000Z-ethr3001",
        "instrument": "ETH-USDT",
        "side": "LONG",
        "owner_strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "signal_origin": "HISTORICAL_PROFITABLE_CANDIDATE",
        "source_ref": "sig_eth_open",
        "opened_at_utc": "2026-12-14T04:00:00Z",
        "expiration_utc": "2026-12-14T16:00:00Z",
        "entry_reference": 1486.0,
        "paper_fill_price": 1486.0,
        "notional_usdt": 3333.33,
        "stop_loss": 1400.0,
        "take_profit": None,
        "calibrated_prob": None,
        "expected_net_return": None,
        "current_action": "HOLD_LONG",
    }
    with patch("crypto_assistant_v1.phase12.signal_engine._read_latest_v1_predictions", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._read_latest_phase10_cohort_signals", return_value={"BTC-USDT": [], "ETH-USDT": [zombie_long], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._evaluate_phase12_rule_candidates", return_value={"BTC-USDT": [], "ETH-USDT": [], "SOL-USDT": []}), \
         patch("crypto_assistant_v1.phase12.signal_engine._load_post_freeze_ohlcv_bars", return_value=post_freeze_dip):
        out_r3 = build_unified_signals(cfg, regime_snapshot=fake_hv, portfolio_status=fake_port, now_utc=now_dt, active_recommendations=[active_eth_r3])
        eth_s = {s["instrument"]: s for s in out_r3["signals"]}["ETH-USDT"]
        assert eth_s["action"] == "CLOSE_LONG"
        assert eth_s["recommendation_id"] == "REC-ETH-LONG-20261214T040000Z-ethr3001"

    # 2. R3-2: Settled SIMULATED_TRADE row in cohort_outcomes MUST be excluded even when now_dt < resolve_after_utc
    tmp_root = PROJECT_ROOT / "artifacts" / "phase12" / "_pytest_r3_p10_db"
    try:
        p10_dir = tmp_root / "phase10"
        p10_dir.mkdir(parents=True, exist_ok=True)
        db_p = p10_dir / "prospective_cohorts.db"
        con = sqlite3.connect(str(db_p))
        con.execute("CREATE TABLE cohort_forecasts (forecast_id TEXT, observed_price REAL, p_up_forecast REAL, data_status TEXT, eligible_trade_signal INTEGER)")
        con.execute("CREATE TABLE cohort_simulated_trades (seq INTEGER PRIMARY KEY, trade_id TEXT, forecast_id TEXT, cohort_id TEXT, symbol TEXT, horizon TEXT, side TEXT, frozen_at_utc TEXT, resolve_after_utc TEXT, entry_price REAL, invalidation_price REAL, target_price REAL, expected_net_return REAL)")
        con.execute("CREATE TABLE cohort_outcomes (seq INTEGER PRIMARY KEY, record_kind TEXT, ref_id TEXT)")
        con.execute("INSERT INTO cohort_forecasts VALUES ('fc_1', 1484.0, 0.56, 'READY', 1)")
        con.execute("INSERT INTO cohort_simulated_trades VALUES (1, 'tr_1', 'fc_1', 'COHORT_E_BREAKOUT_RETEST', 'ETH', '24h', 'LONG', '2026-12-13T10:19:22Z', '2026-12-14T10:19:22Z', 1484.0, 1469.9, 1512.2, 0.001)")
        # First confirm unsettled trade IS returned
        con.commit()
        fake_cfg = type("FakeCfg", (), {"artifacts_dir": tmp_root})()
        res_open = _read_latest_phase10_cohort_signals(fake_cfg, now_dt)
        assert len(res_open["ETH-USDT"]) == 1
        # Now insert SIMULATED_TRADE outcome -> MUST be excluded even before resolve_after_utc!
        con.execute("INSERT INTO cohort_outcomes VALUES (1, 'SIMULATED_TRADE', 'tr_1')")
        con.commit()
        con.close()
        res_settled = _read_latest_phase10_cohort_signals(fake_cfg, now_dt)
        assert len(res_settled["ETH-USDT"]) == 0
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase12a_paid_wechat_retry_rate_limit_all_8_immediate_events_and_no_reserved_slots() -> None:
    """Phase 12A regression test:
    - Paid ServerChan membership removes 5/day limit & reserved slots while keeping bounded daily quota & per-minute rate limit.
    - Transient HTTP 429 / 503 retries cleanly and failed transport never poisons dedup_key.
    - All 8 immediate event types (LONG, SHORT, CLOSE, STOP_LOSS, TAKE_PROFIT, POSITION_REVERSAL,
      CRITICAL_MARKET_RISK, CRITICAL_SYSTEM_FAILURE) dispatch immediately without delaying to 08:00/20:00.
    """
    import json
    import httpx
    from crypto_assistant_v1.notifications.wechat_serverchan import (
        IMMEDIATE_SIGNAL_EVENT_TYPES,
        ServerChanWeChatNotifier,
        classify_settlement_event_type,
        dispatch_latest_valid_unified_signal_to_wechat,
        dispatch_phase12a_immediate_signal_alerts,
        format_wechat_settlement_alert_zh,
    )

    assert set(IMMEDIATE_SIGNAL_EVENT_TYPES) == {
        "LONG",
        "SHORT",
        "CLOSE",
        "STOP_LOSS",
        "TAKE_PROFIT",
        "POSITION_REVERSAL",
        "CRITICAL_MARKET_RISK",
        "CRITICAL_SYSTEM_FAILURE",
    }

    tmp_root = PROJECT_ROOT / "artifacts" / "notifications" / "_pytest_p12a_wechat"
    try:
        tmp_root.mkdir(parents=True, exist_ok=True)
        fake_key = "SCT888888PaidTurboTestKey987654321"
        kf = tmp_root / "serverchan.key"
        kf.write_text(fake_key + "\n", encoding="utf-8")

        # 1. Transient HTTP 429 -> 503 -> 200 retry recovery
        call_n = {"n": 0}

        def _flaky_handler(request: httpx.Request) -> httpx.Response:
            call_n["n"] += 1
            if call_n["n"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"}, json={"code": 429, "message": "too many requests"})
            if call_n["n"] == 2:
                return httpx.Response(503, text="service unavailable")
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"pushid": f"paid_{call_n['n']}"}})

        n_retry = ServerChanWeChatNotifier(
            tmp_root / "retry_dir",
            key_file=kf,
            daily_quota_limit=900,
            rate_limit_per_minute=20,
            min_interval_seconds=0.0,
            max_retries=3,
            retry_backoff_seconds=0.0,
            dry_run=False,
            transport=httpx.MockTransport(_flaky_handler),
        )
        t0 = datetime(2026, 12, 14, 8, 50, 0, tzinfo=timezone.utc)
        rec = n_retry.send_markdown("Retry Signal", "body", category="research_signal", dedup_key="retry_sig_1", now_utc=t0)
        assert rec["delivered"] is True
        assert rec["http_status"] == 200
        assert rec["pushid"] == "paid_3"
        assert rec["metadata"]["attempts"] == 3
        assert fake_key not in str(rec)

        # 2. Failed transport error MUST NOT count against API quota & MUST NOT permanently block retry of same dedup_key!
        fail_mode = {"fail": True}

        def _net_handler(request: httpx.Request) -> httpx.Response:
            if fail_mode["fail"]:
                raise httpx.ConnectError("simulated offline")
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"pushid": "recovered_1"}})

        n_net = ServerChanWeChatNotifier(
            tmp_root / "net_dir",
            key_file=kf,
            daily_quota_limit=900,
            rate_limit_per_minute=20,
            min_interval_seconds=0.0,
            max_retries=1,
            retry_backoff_seconds=0.0,
            dry_run=False,
            transport=httpx.MockTransport(_net_handler),
        )
        r_fail = n_net.send_markdown("Net Sig", "body", category="research_signal", dedup_key="net_sig_1", now_utc=t0)
        assert r_fail["delivered"] is False
        assert r_fail["counted_against_quota"] is False
        fail_mode["fail"] = False
        r_ok = n_net.send_markdown("Net Sig", "body", category="research_signal", dedup_key="net_sig_1", now_utc=t0)
        assert r_ok["delivered"] is True
        assert r_ok["pushid"] == "recovered_1"

        # 3. Immediate dispatch of LONG, SHORT, CLOSE, POSITION_REVERSAL, CRITICAL_MARKET_RISK & STOP_LOSS/TAKE_PROFIT
        sent_payloads: list[tuple[str, str]] = []

        def _ok_handler(request: httpx.Request) -> httpx.Response:
            sent_payloads.append((str(request.url), request.content.decode("utf-8", errors="ignore")))
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"pushid": f"ok_{len(sent_payloads)}"}})

        n_imm = ServerChanWeChatNotifier(
            tmp_root / "imm_dir",
            key_file=kf,
            daily_quota_limit=900,
            rate_limit_per_minute=20,
            min_interval_seconds=0.0,
            max_retries=1,
            retry_backoff_seconds=0.0,
            dry_run=False,
            transport=httpx.MockTransport(_ok_handler),
        )
        cfg = load_config()
        base_sig = {
            "instrument": "BTC-USDT",
            "exchange": "OKX",
            "observed_price": 46960.0,
            "entry_reference": [46818.0, 46912.0],
            "stop_loss": 47675.8,
            "take_profit": 45648.4,
            "prediction_horizon": "12h",
            "signal_timestamp_utc": "2026-12-14T08:40:00Z",
            "signal_expiration_beijing": "2026-12-15 04:40 CST",
            "market_regime": "HIGH_VOLATILITY",
            "strategy_id": "V1_12H_SHORT",
            "calibrated_directional_probability": 0.7137,
            "expected_net_return_after_costs": 0.00428,
            "evidence_and_validation_status": {
                "operation_mode": "PAPER_RESEARCH_ONLY",
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
                "validation_tier": "PROSPECTIVE_PAPER_INSUFFICIENT_SAMPLE",
            },
        }
        p12_mock = {
            "primary_regime": "HIGH_VOLATILITY",
            "statistical_regime": "HIGH_VOLATILITY",
            "updated_at_utc": "2026-12-14T08:45:00Z",
            "newly_appended_signals": [
                {"instrument": "BTC-USDT", "action": "SHORT", "previous_action": "LONG", "action_changed": True, "signal": {**base_sig, "action": "SHORT"}},
                {"instrument": "SOL-USDT", "action": "CLOSE", "previous_action": "LONG", "action_changed": True, "signal": {**base_sig, "instrument": "SOL-USDT", "action": "CLOSE", "entry_reference": None, "stop_loss": None, "take_profit": None, "calibrated_directional_probability": None, "expected_net_return_after_costs": None}},
            ],
        }
        recs = dispatch_phase12a_immediate_signal_alerts(cfg, p12_mock, notifier=n_imm, now_utc=t0)
        # Expect 3 immediate pushes: POSITION_REVERSAL + CLOSE + CRITICAL_MARKET_RISK
        assert len(recs) == 3
        assert all(r["delivered"] is True for r in recs)
        assert {r["category"] for r in recs} == {"position_reversal", "research_signal", "critical_market_risk"}

        # Verify STOP_LOSS and TAKE_PROFIT settlement classifier & Phase 12B bilingual formatter
        assert classify_settlement_event_type("STOP_LOSS_HIT") == "STOP_LOSS"
        assert classify_settlement_event_type("TAKE_PROFIT_TARGET") == "TAKE_PROFIT"
        cat_sl, ttl_sl, body_sl = format_wechat_settlement_alert_zh(
            [{"symbol": "BTC", "side": "SHORT", "strategy_id": "V1_12H_SHORT", "horizon": "12h", "entry_fill_price": 46900.0, "exit_reason": "STOP_LOSS", "actual_exit_utc": "2026-12-14T10:00:00Z", "total_friction_usdt": 3.5, "net_pnl_usdt": -42.1}]
        )
        assert cat_sl == "stop_loss" and ttl_sl.startswith("🛑 止损触发 | STOP LOSS")
        assert "-$42.10 USDT" in body_sl and "模拟研究，盈利尚未验证。" in body_sl and "V1_12H_SHORT" not in body_sl
        cat_tp, ttl_tp, body_tp = format_wechat_settlement_alert_zh(
            [{"symbol": "SOL", "side": "SHORT", "strategy_id": "V1_12H_SHORT", "horizon": "12h", "entry_fill_price": 57.3, "exit_reason": "TAKE_PROFIT", "actual_exit_utc": "2026-12-14T10:00:00Z", "total_friction_usdt": 3.2, "net_pnl_usdt": +68.4}]
        )
        assert cat_tp == "take_profit" and ttl_tp.startswith("🎯 止盈触发 | TAKE PROFIT")
        assert "+$68.40 USDT" in body_tp and "Paper research, profitability unproven." in body_tp and "V1_12H_SHORT" not in body_tp

        # Verify dispatch_latest_valid_unified_signal_to_wechat pushes actionable signals & skips NO_ACTION
        fake_art = tmp_root / "art_latest"
        (fake_art / "latest").mkdir(parents=True, exist_ok=True)
        (fake_art / "notifications").mkdir(parents=True, exist_ok=True)
        (fake_art / "latest" / "CRYPTO_SIGNALS.json").write_text(
            json.dumps(
                {
                    "generated_at_utc": "2026-12-14T08:44:17Z",
                    "market_regime_primary": "HIGH_VOLATILITY",
                    "signals": [
                        {**base_sig, "action": "SHORT"},
                        {**base_sig, "instrument": "ETH-USDT", "action": "NO_ACTION"},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        cfg_iso = cfg.model_copy(
            update={
                "artifacts_dir_override": fake_art,
                "notifications": {
                    **cfg.notifications,
                    "wechat_serverchan": {
                        **(cfg.notifications.get("wechat_serverchan") or {}),
                        "key_file": str(kf),
                        "min_interval_seconds": 0.0,
                        "retry_backoff_seconds": 0.0,
                    },
                },
            }
        )
        latest_res = dispatch_latest_valid_unified_signal_to_wechat(
            cfg_iso, dry_run=False, now_utc=t0, transport=httpx.MockTransport(_ok_handler)
        )
        assert latest_res["status"] == "DISPATCHED"
        assert latest_res["signals_count"] == 1
        assert latest_res["signals_pushed"][0]["instrument"] == "BTC-USDT"
        assert latest_res["receipt"]["delivered"] is True
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase12b_bilingual_ux_all_categories_ordering_status_and_no_debug_leaks() -> None:
    """Comprehensive Phase 12B regression test covering ALL 15 mandatory UX requirements:
    1-2) All 9 exact action-first bilingual titles.
    3) Exact 12-item signal field ordering via strict monotonic index checks.
    4) Explicit distinction: New entry, Existing position, Position closure, Expired/Invalidated,
       and Price outside reference entry range (below & above).
    5) Exact market regime translations for all 5 regimes.
    6) Zero raw internal IDs, raw JSON, DB metadata, repeated safety flags, or raw UTC strings
       in user-facing messages — while internal SQLite/outbox metadata preserves full audit details.
    7) Single concise bilingual disclaimer.
    8) Daily profitability report separates realized/unrealized/MTM/return%/open/settled/DD,
       avoids wide Markdown tables, and never double-counts overlapping cohorts or sums isolated accounts.
    9) Instrument-appropriate price precision, comma separators, explicit +/- signs, and zero fabrication.
    """
    import json
    import re
    import httpx
    from crypto_assistant_v1.notifications.bilingual_ux import (
        ACTION_TITLES,
        BILINGUAL_DISCLAIMER,
        MARKET_REGIME_LABELS,
        format_price,
        render_bilingual_market_risk_alert,
        render_bilingual_profitability_report,
        render_bilingual_settlement_notification,
        render_bilingual_signal_notification,
        render_bilingual_system_alert,
        translate_regime,
    )
    from crypto_assistant_v1.notifications.wechat_serverchan import ServerChanWeChatNotifier

    now_dt = datetime(2026, 12, 14, 9, 10, 0, tzinfo=timezone.utc)  # 17:10 UTC+8

    # 1. Exact action-first titles dictionary check
    assert ACTION_TITLES == {
        "LONG": "🟢 做多信号 | LONG",
        "SHORT": "🔴 做空信号 | SHORT",
        "CLOSE": "🟡 平仓信号 | CLOSE",
        "NO_ACTION": "⚪ 暂时观望 | NO ACTION",
        "TAKE_PROFIT": "🎯 止盈触发 | TAKE PROFIT",
        "STOP_LOSS": "🛑 止损触发 | STOP LOSS",
        "MARKET_RISK": "⚠️ 市场风险 | MARKET RISK",
        "PROFITABILITY_REPORT": "📊 盈利报告 | PROFITABILITY REPORT",
        "SYSTEM_ALERT": "🚨 系统故障 | SYSTEM ALERT",
    }

    # 2. Exact market regime translations check
    assert translate_regime("BULL_TREND") == "牛市趋势 / Bull Trend"
    assert translate_regime("BEAR_TREND") == "熊市趋势 / Bear Trend"
    assert translate_regime("SIDEWAYS") == "震荡市场 / Sideways"
    assert translate_regime("HIGH_VOLATILITY") == "高波动 / High Volatility"
    assert translate_regime("UNKNOWN") == "未知 / Unknown"
    assert set(MARKET_REGIME_LABELS.keys()) == {"BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN"}

    # 3. Price precision & comma formatting check
    assert format_price(46915.65, "BTC-USDT") == "$46,915.65"
    assert format_price(1468.5, "ETH-USDT") == "$1,468.50"
    assert format_price(57.295, "SOL-USDT") == "$57.295"
    assert format_price(0.1234, "DOGE-USDT") == "$0.1234"
    assert format_price(None, "BTC-USDT") == "暂不适用 / N/A"

    forbidden_tokens = (
        "V1_12H_SHORT",
        "V1_SHORT",
        "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
        "COHORT_D_SPOT_PERP_DIVERGENCE",
        "P12_UNIFIED_REGIME_GATE",
        "PHASE10_ALL_COHORTS",
        "P11_TRADELAB_TSMOM_1X",
        "REAL_MONEY=NO",
        "AUTO_TRADING=NO",
        "execution_authorized=false",
        "PROFITABILITY_NOT_PROVEN",
        "PAPER_RESEARCH_ONLY",
        "\"strategy_id\":",
    )
    raw_utc_re = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

    def _assert_clean_bilingual(title: str, body: str, expected_prefix: str) -> None:
        assert title.startswith(expected_prefix), f"Bad title prefix: {title!r} vs {expected_prefix!r}"
        assert body.count(BILINGUAL_DISCLAIMER) == 1, f"Disclaimer must appear exactly once:\n{body}"
        assert "|---" not in body, f"Wide Markdown table forbidden on mobile:\n{body}"
        assert not raw_utc_re.search(title) and not raw_utc_re.search(body), f"Raw UTC leaked:\n{title}\n{body}"
        for tok in forbidden_tokens:
            assert tok not in title and tok not in body, f"Forbidden debug token {tok!r} leaked:\n{title}\n{body}"

    # 4. Strict 12-item field order on NEW ENTRY LONG signal
    sig_long = {
        "instrument": "ETH-USDT",
        "exchange": "OKX",
        "action": "LONG",
        "observed_price": 1468.51,
        "entry_reference": [1465.0, 1472.0],
        "take_profit": 1525.0,
        "stop_loss": 1440.0,
        "calibrated_directional_probability": 0.645,
        "expected_net_return_after_costs": 0.0058,
        "prediction_horizon": "4h",
        "signal_timestamp_utc": "2026-12-14T09:05:00Z",
        "signal_expiration_utc": "2026-12-14T13:05:00Z",
        "risk_level": "MEDIUM",
        "market_regime": "BULL_TREND",
        "strategy_id": "V1_4H_LONG",
    }
    ttl_long, body_long = render_bilingual_signal_notification([sig_long], open_positions=[], now_utc=now_dt)
    _assert_clean_bilingual(ttl_long, body_long, "🟢 做多信号 | LONG")
    assert "🆕 新开仓研究信号 / New Entry Signal" in body_long
    assert "$1,468.51" in body_long and "$1,525.00" in body_long and "$1,440.00" in body_long
    assert "牛市趋势 / Bull Trend" in body_long
    assert "(UTC+8)" in body_long
    ordered_markers = [
        "标的 / Instrument",
        "操作 / Action",
        "当前价格 / Observed Price",
        "参考入场 / Entry Range",
        "参考止盈 / Take Profit",
        "参考止损 / Stop Loss",
        "方向概率 / Probability",
        "预期净收益 / Expected Return",
        "预测周期 / Horizon",
        "有效期至 / Expires",
        "风险等级 / Risk Level",
        BILINGUAL_DISCLAIMER,
    ]
    positions = [body_long.index(m) for m in ordered_markers]
    assert positions == sorted(positions), f"Field order violated: {list(zip(ordered_markers, positions))}"

    # 5. Existing position + Price below reference entry range (must NEVER look like a new entry!)
    sig_short_existing = {
        "instrument": "BTC-USDT",
        "exchange": "OKX",
        "action": "SHORT",
        "observed_price": 46915.65,
        "entry_reference": [46967.24, 47061.26],
        "take_profit": 45793.87,
        "stop_loss": 47827.83,
        "calibrated_directional_probability": 0.7137,
        "expected_net_return_after_costs": 0.00429,
        "prediction_horizon": "12h",
        "signal_timestamp_utc": "2026-12-14T08:40:00Z",
        "signal_expiration_utc": "2026-12-14T20:40:00Z",
        "risk_level": "HIGH",
        "market_regime": "HIGH_VOLATILITY",
        "strategy_id": "V1_12H_SHORT",
    }
    ttl_ex, body_ex = render_bilingual_signal_notification(
        [sig_short_existing],
        open_positions=[{"instrument": "BTC-USDT", "side": "SHORT", "entry_fill_price": 47238.46, "strategy_id": "V1_12H_SHORT"}],
        now_utc=now_dt,
    )
    _assert_clean_bilingual(ttl_ex, body_ex, "🔴 做空信号 | SHORT")
    assert "（持仓中）" in ttl_ex
    assert "已有同向模拟持仓" in body_ex and "Not a New Entry" in body_ex and "$47,238.46" in body_ex
    assert "当前价格低于参考入场区间" in body_ex and "Price below reference entry range" in body_ex
    assert "🆕 新开仓研究信号" not in body_ex

    # 6. Price ABOVE reference entry range + Expired/Invalidated signal + Position Closure + NO_ACTION (zero fabrication!)
    sig_above = {**sig_long, "observed_price": 1495.0}
    _, body_above = render_bilingual_signal_notification([sig_above], open_positions=[], now_utc=now_dt)
    assert "当前价格高于参考入场区间" in body_above and "Price above reference entry range" in body_above

    sig_expired = {**sig_short_existing, "signal_expiration_utc": "2026-12-14T08:00:00Z"}
    ttl_exp, body_exp = render_bilingual_signal_notification([sig_expired], open_positions=[], now_utc=now_dt)
    _assert_clean_bilingual(ttl_exp, body_exp, "🔴 做空信号 | SHORT")
    assert "（已过期）" in ttl_exp
    assert "信号已过期或失效" in body_exp and "Expired or Invalidated" in body_exp

    sig_close = {
        "instrument": "SOL-USDT",
        "exchange": "OKX",
        "action": "CLOSE",
        "observed_price": 57.295,
        "entry_reference": None,
        "take_profit": None,
        "stop_loss": None,
        "calibrated_directional_probability": None,
        "expected_net_return_after_costs": None,
        "prediction_horizon": "1h",
        "signal_timestamp_utc": "2026-12-14T09:05:00Z",
        "signal_expiration_utc": None,
        "risk_level": "HIGH",
        "market_regime": "HIGH_VOLATILITY",
        "strategy_id": "P12_UNIFIED_REGIME_GATE",
        "conflict_reason": "high_volatility_regime_risk_off_close_open_long",
    }
    ttl_cl, body_cl = render_bilingual_signal_notification([sig_close], now_utc=now_dt)
    _assert_clean_bilingual(ttl_cl, body_cl, "🟡 平仓信号 | CLOSE")
    assert "既有模拟持仓平仓" in body_cl
    assert "$57.295" in body_cl
    assert "方向概率 / Probability" not in body_cl  # Never invented!
    assert "预期净收益 / Expected Return" not in body_cl  # Never invented!
    assert "有效期至 / Expires**：暂不适用 / N/A" in body_cl  # Never invented!

    sig_flat = {**sig_close, "action": "NO_ACTION", "instrument": "ETH-USDT", "observed_price": 1468.51, "conflict_reason": "high_volatility_regime_risk_off_cash"}
    ttl_na, body_na = render_bilingual_signal_notification([sig_flat], now_utc=now_dt)
    _assert_clean_bilingual(ttl_na, body_na, "⚪ 暂时观望 | NO ACTION")
    assert "方向概率 / Probability" not in body_na

    # 7. Settlements (TAKE_PROFIT + STOP_LOSS), MARKET_RISK, SYSTEM_ALERT, PROFITABILITY_REPORT
    cat_tp, ttl_tp, body_tp = render_bilingual_settlement_notification(
        [{"symbol": "SOL", "side": "SHORT", "strategy_id": "V1_12H_SHORT", "horizon": "12h", "entry_fill_price": 57.295, "exit_reason": "TAKE_PROFIT", "actual_exit_utc": "2026-12-14T09:00:00Z", "total_friction_usdt": 1.15, "net_pnl_usdt": 48.25}],
        now_utc=now_dt,
    )
    assert cat_tp == "take_profit"
    _assert_clean_bilingual(ttl_tp, body_tp, "🎯 止盈触发 | TAKE PROFIT")
    assert "+$48.25 USDT" in body_tp

    cat_sl, ttl_sl, body_sl = render_bilingual_settlement_notification(
        [{"symbol": "BTC", "side": "LONG", "strategy_id": "COHORT_H_LIQ_WALL_ABSORB_CANCEL", "horizon": "1h", "entry_fill_price": 47120.5, "exit_reason": "STOP_LOSS", "actual_exit_utc": "2026-12-14T09:00:00Z", "total_friction_usdt": 1.8, "net_pnl_usdt": -31.4}],
        now_utc=now_dt,
    )
    assert cat_sl == "stop_loss"
    _assert_clean_bilingual(ttl_sl, body_sl, "🛑 止损触发 | STOP LOSS")
    assert "-$31.40 USDT" in body_sl

    ttl_mr, body_mr = render_bilingual_market_risk_alert(
        primary_regime="HIGH_VOLATILITY",
        statistical_regime="HIGH_VOLATILITY",
        btc_rv20_ann_pct=158.9,
        btc_rv20_pct_rank=0.99,
        observed_at_utc="2026-12-14T09:00:00Z",
        now_utc=now_dt,
    )
    _assert_clean_bilingual(ttl_mr, body_mr, "⚠️ 市场风险 | MARKET RISK")
    assert "高波动 / High Volatility" in body_mr

    ttl_sa, body_sa = render_bilingual_system_alert(
        summary_zh="账本校验异常（1项）",
        summary_en="Ledger check failed (1 item)",
        affected_areas_bilingual=["实时信号账本校验失败 / Live signal ledger check failed"],
        now_utc=now_dt,
    )
    _assert_clean_bilingual(ttl_sa, body_sa, "🚨 系统故障 | SYSTEM ALERT")

    ttl_pr, body_pr = render_bilingual_profitability_report(
        prospective_strategies=[
            {"strategy_id": "V1_12H_SHORT", "realized_net_pnl_usdt": 16.09, "unrealized_net_pnl_usdt": 16.34, "total_mtm_pnl_usdt": 32.43, "mtm_roi_pct": 0.3243, "open_positions": 1, "settled_trades": 3, "max_drawdown_pct": 0.14},
            {"strategy_id": "COHORT_D_SPOT_PERP_DIVERGENCE", "realized_net_pnl_usdt": 4.92, "unrealized_net_pnl_usdt": 0.0, "total_mtm_pnl_usdt": 4.92, "mtm_roi_pct": 0.0492, "open_positions": 0, "settled_trades": 1, "max_drawdown_pct": 0.0},
            {"strategy_id": "V1_SHORT", "realized_net_pnl_usdt": 15.82, "unrealized_net_pnl_usdt": 16.34, "total_mtm_pnl_usdt": 32.16, "mtm_roi_pct": 0.3216, "open_positions": 1, "settled_trades": 4, "max_drawdown_pct": 0.21},
            {"strategy_id": "PHASE10_ALL_COHORTS", "realized_net_pnl_usdt": -5.68, "unrealized_net_pnl_usdt": -7.83, "total_mtm_pnl_usdt": -13.51, "mtm_roi_pct": -0.1351, "open_positions": 1, "settled_trades": 14, "max_drawdown_pct": 0.24},
        ],
        report_slot_label="08:00 早报 / Morning",
        now_utc=now_dt,
    )
    _assert_clean_bilingual(ttl_pr, body_pr, "📊 盈利报告 | PROFITABILITY REPORT")
    assert "+$32.43" in body_pr and "-$13.51" in body_pr
    assert "绝不合并为单一总资金" in body_pr and "never combined" in body_pr
    assert "请勿重复相加" in body_pr and "do not sum" in body_pr

    # 8. Verify internal audit metadata STILL preserves raw internal IDs even when omitted from user-facing body!
    tmp_audit = PROJECT_ROOT / "artifacts" / "notifications" / "_pytest_p12b_audit"
    try:
        tmp_audit.mkdir(parents=True, exist_ok=True)
        kf = tmp_audit / "serverchan.key"
        kf.write_text("SCT999999Phase12BAuditTestKey123456\n", encoding="utf-8")
        wx = ServerChanWeChatNotifier(
            tmp_audit,
            key_file=kf,
            daily_quota_limit=900,
            rate_limit_per_minute=20,
            min_interval_seconds=0.0,
            dry_run=False,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"code": 0, "message": "success", "data": {"pushid": "b12_1"}})),
        )
        rec = wx.send_markdown(
            ttl_ex,
            body_ex,
            category="research_signal",
            dedup_key="p12b_audit_check_1",
            metadata={"strategy_ids": ["V1_12H_SHORT"], "signals_generated_at_utc": "2026-12-14T08:40:00Z"},
            now_utc=now_dt,
        )
        assert rec["delivered"] is True
        assert rec["metadata"]["strategy_ids"] == ["V1_12H_SHORT"]
        assert "V1_12H_SHORT" not in body_ex
        outbox_row = json.loads((tmp_audit / "wechat_outbox.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
        assert outbox_row["metadata"]["strategy_ids"] == ["V1_12H_SHORT"]
        assert "SCT999999Phase12BAuditTestKey123456" not in json.dumps(outbox_row)
    finally:
        if tmp_audit.exists():
            shutil.rmtree(tmp_audit, ignore_errors=True)
