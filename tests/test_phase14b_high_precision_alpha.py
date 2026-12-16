"""Phase 14B Comprehensive Regression Test Suite.

Covers all 18 Phase 14B requirements with strict production isolation (`AppConfig(artifacts_dir_override=tmp_path)`):
- Immutable WeChat fill audit ledger (triggers, SHA-256 chain, idempotency, causal ceil-minute post-pub audit)
- V1_12H_SHORT exposure-matched bearish benchmark decomposition
- 100% symmetric feature coverage in Train/Val/Test + zero look-ahead across all microstructure & MTF & 14-asset models
- Protective hard catastrophe stop invariant (<= 4.5%, NEVER removed)
- Multiple-testing engine (right-tail profitability HAC p-value, BH-FDR, Holm-Bonferroni, Bailey–López de Prado DSR)
- Phase 14B live paper ledger immutability, SHA-256 preregistration tamper detection, exact MTM identity, fail-closed staleness
- Read-only baseline protection verification (Phase 13D freeze + Phase 14 3 portfolios + Phase 14B ledgers)
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import AppConfig
from crypto_assistant_v1.phase13b.challengers import _compute_atr
from crypto_assistant_v1.phase13d.parameter_freeze import verify_prospective_parameter_freeze
from crypto_assistant_v1.phase14.live_10x_paper_engine import Phase14LeveragedPaperLedger
from crypto_assistant_v1.phase14b.alpha_challengers_and_walkforward import (
    _compute_14asset_target_weights,
    apply_multiple_testing_corrections,
    compute_hac_stats_and_dsr,
    generate_mtf_challenger_signals,
)
from crypto_assistant_v1.phase14b.live_phase14b_paper_engine import (
    PHASE14B_PREREGISTERED_PORTFOLIOS,
    Phase14BLivePaperLedger,
    _recompute_p14b_mtm,
    ensure_phase14b_preregistration,
    run_phase14b_live_paper_cycle,
)
from crypto_assistant_v1.phase14b.microstructure_and_wick_research import (
    _simulate_custom_protective_exit,
    generate_symmetric_microstructure_signals,
)
from crypto_assistant_v1.phase14b.wechat_fill_audit import (
    Phase14BWeChatFillAuditLedger,
    run_v1_12h_short_vs_bearish_benchmarks,
    run_wechat_fill_audit_and_immutable_ledger,
)
from crypto_assistant_v1.safety import PROJECT_ROOT


def _synthetic_ohlcv_df(n: int = 260, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    rets = rng.normal(0.0005, 0.015, size=n)
    close = 50_000.0 * np.cumprod(1.0 + rets)
    open_p = np.concatenate([[50_000.0], close[:-1]])
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.012, size=n))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.012, size=n))
    vol = rng.uniform(100.0, 500.0, size=n)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "settled_funding_8h": rng.normal(0.0001, 0.00015, size=n),
            "open_interest_ccy": 100_000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, size=n)),
            "has_real_oi": True,
            "perp_taker_buy": rng.uniform(1e6, 5e6, size=n),
            "perp_taker_sell": rng.uniform(1e6, 5e6, size=n),
            "spot_taker_buy": rng.uniform(5e5, 3e6, size=n),
            "spot_taker_sell": rng.uniform(5e5, 3e6, size=n),
            "oi_usd": 5e9 * np.cumprod(1.0 + rng.normal(0.0, 0.008, size=n)),
        }
    )
    df["perp_taker_delta"] = df["perp_taker_buy"] - df["perp_taker_sell"]
    df["perp_cvd"] = df["perp_taker_delta"].cumsum()
    df["spot_taker_delta"] = df["spot_taker_buy"] - df["spot_taker_sell"]
    df["spot_cvd"] = df["spot_taker_delta"].cumsum()
    df["oi_chg_4h"] = df["open_interest_ccy"].pct_change(1)
    df["atr_14"] = _compute_atr(df, period=14)
    c = df["close"]
    df["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    df["ema_50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
    df["ema_100"] = c.ewm(span=100, adjust=False, min_periods=100).mean()
    df["ema_80_1h"] = c.ewm(span=80, adjust=False, min_periods=40).mean()
    df["ema_200_1h"] = c.ewm(span=200, adjust=False, min_periods=100).mean()
    df["ema_htf_fast"] = c.ewm(span=40, adjust=False, min_periods=20).mean()
    df["ema_htf_slow"] = c.ewm(span=100, adjust=False, min_periods=40).mean()
    return df


@pytest.fixture
def isolated_ws_dir() -> Path:
    d = PROJECT_ROOT / "artifacts" / f"_pytest_p14b_{uuid.uuid4().hex[:10]}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_wechat_fill_audit_ledger_immutability_and_idempotency(isolated_ws_dir: Path) -> None:
    cfg = AppConfig(artifacts_dir_override=isolated_ws_dir)
    r1 = run_wechat_fill_audit_and_immutable_ledger(cfg, write_deliverables=False)
    r2 = run_wechat_fill_audit_and_immutable_ledger(cfg, write_deliverables=False)
    assert r1["audit_ledger_integrity"]["status"] == "PASS"
    assert r1["audit_ledger_integrity"]["immutability_triggers_verified"] is True
    assert r1["newly_appended_audit_records"] >= 3
    assert r2["newly_appended_audit_records"] == 0  # idempotent!

    # Verify DB-level triggers block UPDATE and DELETE!
    db_p = isolated_ws_dir / "phase14b" / "wechat_fill_audit_ledger.db"
    con = sqlite3.connect(str(db_p))
    try:
        with pytest.raises(sqlite3.DatabaseError, match="IMMUTABLE_PHASE14B_AUDIT_LEDGER_UPDATE_FORBIDDEN"):
            con.execute("UPDATE wechat_fill_audit_records SET wechat_pushid='TAMPERED' WHERE seq_id=1")
        with pytest.raises(sqlite3.DatabaseError, match="IMMUTABLE_PHASE14B_AUDIT_LEDGER_DELETE_FORBIDDEN"):
            con.execute("DELETE FROM wechat_fill_audit_records WHERE seq_id=1")
    finally:
        con.close()

    # Verify outside-entry-range adverse chase detection & strictly post-publication fill timestamps
    summ = r1["primary_unified_recommendations_summary"]
    assert summ["recorded_fills_outside_published_entry_range"] >= 2
    for item in r1["primary_unified_recommendations_detail"]:
        if item["recorded_fill_outside_published_range"]:
            assert item["recorded_adverse_chase_bps"] > 0.0
        lim_ts = item["strict_entry_range_limit_result"].get("fill_ts_utc")
        if lim_ts:
            assert pd.Timestamp(lim_ts) >= pd.Timestamp(item["wechat_published_at_utc"])


def test_v1_12h_short_exposure_matched_bearish_benchmark(isolated_ws_dir: Path) -> None:
    cfg = AppConfig(artifacts_dir_override=isolated_ws_dir)
    r = run_v1_12h_short_vs_bearish_benchmarks(cfg, write_deliverables=False)
    v1 = r["v1_12h_short_prospective_10k_1x"]
    dec = r["alpha_vs_beta_decomposition"]
    assert v1["settled_executable_trades"] >= 4
    assert v1["raw_all_v1_12h_short_predictions_stats"]["total_reconciled"] >= 100
    assert dec["bear_beta_dominance_flag"] is True
    assert dec["excess_pnl_vs_asset_exposure_matched_short_usdt"] < 0.0
    assert dec["statistically_significant_timing_alpha"] is False


def test_zero_lookahead_microstructure_and_mtf_signals() -> None:
    df_base = _synthetic_ohlcv_df(260, seed=101)
    t_cut = 210
    df_mut = df_base.copy()
    # Violently perturb ALL future bars strictly after t_cut!
    df_mut.loc[t_cut + 1 :, ["open", "high", "low", "close"]] *= 1.85
    df_mut.loc[t_cut + 1 :, ["perp_taker_delta", "spot_taker_delta"]] *= -50.0
    df_mut.loc[t_cut + 1 :, "open_interest_ccy"] *= 3.5
    df_mut["perp_cvd"] = df_mut["perp_taker_delta"].cumsum()
    df_mut["spot_cvd"] = df_mut["spot_taker_delta"].cumsum()
    df_mut["oi_chg_4h"] = df_mut["open_interest_ccy"].pct_change(1)
    df_mut["atr_14"] = _compute_atr(df_mut, period=14)
    c = df_mut["close"]
    df_mut["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    df_mut["ema_50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
    df_mut["ema_100"] = c.ewm(span=100, adjust=False, min_periods=100).mean()
    df_mut["ema_80_1h"] = c.ewm(span=80, adjust=False, min_periods=40).mean()
    df_mut["ema_200_1h"] = c.ewm(span=200, adjust=False, min_periods=100).mean()
    df_mut["ema_htf_fast"] = c.ewm(span=40, adjust=False, min_periods=20).mean()
    df_mut["ema_htf_slow"] = c.ewm(span=100, adjust=False, min_periods=40).mean()

    for mid in (
        "P14B_TF_SYM_SPOT_PERP_CVD_CONF_1H",
        "P14B_TF_SPOT_PERP_CVD_DIV_1H",
        "P14B_TF_PERP_ONLY_CVD_PRECISION_1H",
        "P14B_TF_PERP_OI_FUNDING_MTF_1H",
        "P14B_TF_OI_FUNDING_FLUSH_REV_1H",
    ):
        s1 = generate_symmetric_microstructure_signals(df_base, mid).iloc[: t_cut + 1]
        s2 = generate_symmetric_microstructure_signals(df_mut, mid).iloc[: t_cut + 1]
        assert (s1.to_numpy() == s2.to_numpy()).all(), f"Look-ahead detected in {mid}!"

    for sid in (
        "P14B_MTF_KELTNER_CLOSECONF_4H",
        "P14B_MTF_OI_FUNDING_BREAKOUT_4H",
        "P14B_MTF_CARRY_TREND_ASYM_4H",
        "P14B_MTF_KELTNER_BREAKOUT_2H",
    ):
        s1 = generate_mtf_challenger_signals(df_base, sid).iloc[: t_cut + 1]
        s2 = generate_mtf_challenger_signals(df_mut, sid).iloc[: t_cut + 1]
        assert (s1.to_numpy() == s2.to_numpy()).all(), f"Look-ahead detected in {sid}!"


def test_zero_lookahead_14asset_target_weights() -> None:
    dates = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC")
    syms = ("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE")
    frames_base: dict[str, pd.DataFrame] = {}
    frames_mut: dict[str, pd.DataFrame] = {}
    t_cut = 85
    for idx, s in enumerate(syms):
        rng = np.random.default_rng(200 + idx)
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.03, size=len(dates)))
        df = pd.DataFrame({
            "timestamp": dates, "open": close, "high": close * 1.02, "low": close * 0.98,
            "close": close, "volume": 1000.0, "daily_funding": rng.normal(0.0002, 0.0002, size=len(dates)),
        })
        for tag, d_use in (("base", df.copy()), ("mut", df.copy())):
            if tag == "mut":
                d_use.loc[t_cut + 1 :, ["open", "high", "low", "close"]] *= 4.0
            c = d_use["close"]
            d_use["ret_1d"] = c.pct_change(1)
            d_use["vol_20d"] = d_use["ret_1d"].rolling(20, min_periods=10).std() * np.sqrt(365.0)
            d_use["ema_20"] = c.ewm(span=20, adjust=False, min_periods=15).mean()
            d_use["ema_50"] = c.ewm(span=50, adjust=False, min_periods=30).mean()
            d_use["atr_14"] = _compute_atr(d_use, period=14)
            d_use["fund_7d"] = d_use["daily_funding"].rolling(7, min_periods=3).mean()
            (frames_base if tag == "base" else frames_mut)[s] = d_use

    for sid in (
        "P14B_14ASSET_XS_MOM_LS_1D",
        "P14B_14ASSET_FUNDING_CARRY_TREND_1D",
        "P14B_14ASSET_TSMOM_VOLTARGET_1D",
        "P14B_14ASSET_KELTNER_SQUEEZE_1D",
        "P14B_14ASSET_ENSEMBLE_TSMOM_XSLS_1D",
    ):
        w1 = _compute_14asset_target_weights(frames_base, dates, sid).iloc[: t_cut + 1].to_numpy()
        w2 = _compute_14asset_target_weights(frames_mut, dates, sid).iloc[: t_cut + 1].to_numpy()
        assert np.allclose(w1, w2, atol=1e-12, equal_nan=True), f"Look-ahead detected in {sid}!"


def test_protective_hard_stop_cannot_be_removed() -> None:
    # Requirement #8: protective stops must NEVER be removed (>4.5% cap forbidden for 10x isolated!)
    with pytest.raises(AssertionError, match="Hard protective stop MUST remain"):
        _simulate_custom_protective_exit(
            prep={"symbols": [], "timeline": pd.DatetimeIndex([]), "timeline_ns": np.array([]), "arrays": {}},
            stop_mode="CLOSE_CONFIRM_PLUS_HARD",
            stop_atr_mult=1.8,
            hard_stop_cap_pct=0.20,
            max_hold_bars=60,
            confirm_bars=0,
            time_decay_cut_bars=None,
            exchange_leverage=10.0,
            margin_allocation_fraction=0.20,
            eval_start=pd.Timestamp("2024-01-01T00:00:00Z"),
            eval_end=pd.Timestamp("2024-02-01T00:00:00Z"),
            cp=None,  # type: ignore[arg-type]
            tiers={},
        )


def test_multiple_testing_right_tail_and_dsr_monotonicity() -> None:
    rng = np.random.default_rng(7)
    good = rng.normal(0.0025, 0.015, size=500)
    bad = rng.normal(-0.0040, 0.015, size=500)
    st_good_m2 = compute_hac_stats_and_dsr(good, trial_count=2, sr_var_trials=0.001)
    st_good_m50 = compute_hac_stats_and_dsr(good, trial_count=50, sr_var_trials=0.001)
    st_bad = compute_hac_stats_and_dsr(bad, trial_count=20, sr_var_trials=0.001)

    # Losing strategy must NEVER get small right-tail profitability p-value!
    assert st_bad["hac_t_stat"] < -2.0
    assert st_bad["hac_p_value"] > 0.95
    # DSR MUST shrink when trial count M increases!
    assert st_good_m50["dsr"] < st_good_m2["dsr"]

    rows = [{"hac_p_value": st_good_m2["hac_p_value"]}, {"hac_p_value": 0.04}, {"hac_p_value": st_bad["hac_p_value"]}]
    apply_multiple_testing_corrections(rows)
    assert rows[0]["bh_fdr_q_value"] <= rows[0]["holm_p_value"]
    assert rows[2]["bh_fdr_q_value"] > 0.90


def test_phase14b_live_ledger_immutability_mtm_identity_and_prereg_tamper(isolated_ws_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AppConfig(artifacts_dir_override=isolated_ws_dir)
    p14b_dir = isolated_ws_dir / "phase14b"
    prereg = ensure_phase14b_preregistration(cfg, write_root_deliverable=False)
    assert len(prereg["portfolios"]) == 2

    # Tamper with preregistration -> MUST raise RuntimeError!
    p_file = p14b_dir / "phase14b_preregistered_portfolios.json"
    orig_txt = p_file.read_text(encoding="utf-8")
    tampered = json.loads(orig_txt)
    tampered["portfolios"][0]["exchange_leverage_x"] = 50.0
    p_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="PHASE14B_PREREGISTRATION_SHA256_MISMATCH"):
        ensure_phase14b_preregistration(cfg, write_root_deliverable=False)
    p_file.write_text(orig_txt, encoding="utf-8")

    # Test fail-closed behavior when live OI / mark data is stale!
    import crypto_assistant_v1.phase14b.live_phase14b_paper_engine as p14b_live
    monkeypatch.setattr(
        p14b_live,
        "_load_live_mark_oi_and_1m_extremes",
        lambda _cfg: ({"BTC": {"stale": True}, "ETH": {"stale": True}, "SOL": {"stale": True}}, {}, {}),
    )
    st_fc = run_phase14b_live_paper_cycle(cfg, write_root_deliverable=False)
    assert st_fc["status"] == "DEGRADED_FAIL_CLOSED"
    assert len(st_fc["stale_reasons"]) >= 3
    assert all(p["open_positions_count"] == 0 for p in st_fc["portfolios"])

    # Test immutable ledger triggers + SHA-256 chain
    ledger = Phase14BLivePaperLedger(p14b_dir, read_only=False)
    spec = PHASE14B_PREREGISTERED_PORTFOLIOS[0]
    ledger.ensure_portfolio_initialized(spec)
    st = ledger.get_state(spec["portfolio_id"])
    assert st is not None
    # Simulate open position with profit and verify EXACT MTM identity
    st["wallet_balance_usdt"] = 9_330.0
    st["positions"]["BTC"] = {
        "symbol": "BTC", "side": "LONG", "entry_fill_price": 50_000.0,
        "qty_base": 0.1333, "allocated_margin_usdt": 666.5, "isolated_collateral_usdt": 666.5,
        "entry_fee_usdt": 3.5, "liq_price_est": 45_250.0, "trail_stop": 49_000.0, "hard_stop": 47_750.0,
    }
    _recompute_p14b_mtm(st, {"BTC": {"mark_price": 51_500.0}})
    assert abs((st["realized_net_pnl_usdt"] + st["unrealized_mtm_pnl_usdt"]) - st["total_mtm_pnl_usdt"]) < 1e-3

    emitted = ledger.commit_atomic_update(st, [{
        "event_id": "TEST_EV_1", "portfolio_id": spec["portfolio_id"], "strategy_id": spec["strategy_id"],
        "event_type": "OPEN_LONG", "bar_close_utc": "2026-12-15T12:00:00Z", "payload": {"symbol": "BTC"},
    }])
    assert len(emitted) == 1
    assert Phase14BLivePaperLedger(p14b_dir, read_only=True).verify_integrity()["status"] == "PASS"

    con = sqlite3.connect(str(p14b_dir / "phase14b_paper_ledger.db"))
    try:
        with pytest.raises(sqlite3.DatabaseError, match="IMMUTABLE_PHASE14B_LEDGER_UPDATE_FORBIDDEN"):
            con.execute("UPDATE p14b_paper_events SET event_type='HACK' WHERE seq_id=1")
        with pytest.raises(sqlite3.DatabaseError, match="IMMUTABLE_PHASE14B_LEDGER_DELETE_FORBIDDEN"):
            con.execute("DELETE FROM p14b_paper_events WHERE seq_id=1")
    finally:
        con.close()


def test_phase14b_production_baselines_preserved_readonly() -> None:
    cfg = AppConfig()
    assert verify_prospective_parameter_freeze(cfg, require_initialized=True)["status"] == "PASS"
    assert Phase14LeveragedPaperLedger(cfg.artifacts_dir / "phase14", read_only=True).verify_integrity()["status"] == "PASS"
    assert Phase14BLivePaperLedger(cfg.artifacts_dir / "phase14b", read_only=True).verify_integrity()["status"] == "PASS"
    assert Phase14BWeChatFillAuditLedger(cfg.artifacts_dir / "phase14b", read_only=True).verify_integrity()["status"] == "PASS"

    # Verify symmetric microstructure deliverable confirms 100% train/val/test symmetry
    p_ms = PROJECT_ROOT / "CRYPTO_PHASE14B_SYMMETRIC_MICROSTRUCTURE.json"
    if p_ms.is_file():
        doc = json.loads(p_ms.read_text(encoding="utf-8"))
        assert all(r["symmetric_100pct_verified"] for r in doc["symmetric_1h_results"])

    # Verify Round-2 quantitative audit invariants: deduplicated M=13 BH-FDR, true same-clock correlation,
    # 4-fold k=2.2 consistency, and transparent dual-DSR / BY-FDR disclosure!
    p_wf = PROJECT_ROOT / "CRYPTO_PHASE14B_ALPHA_WALKFORWARD_RESULTS.json"
    if p_wf.is_file():
        wf = json.loads(p_wf.read_text(encoding="utf-8"))
        assert wf["validation_design"]["distinct_strategy_families_deduplicated_m"] == 13
        champ = next(r for r in wf["all_challengers"] if r["strategy_id"] == "P14B_MTF_OI_FUNDING_CLOSECONF_4H")
        assert champ["corr_vs_p14_champion"] >= 0.85  # exact same-clock correlation (~0.92), NOT 1-day shifted 0.27!
        assert all(f["selected_k_mult"] == 2.2 for f in champ["fold_details"])
        assert "dsr_empirical_family_var" in champ and "by_fdr_q_value" in champ and "oos_daily_profit_factor_1x" in champ
        # Round-2 MAJOR-1 invariant: adjusted BH-FDR / BY-FDR / Holm MUST ALWAYS be >= raw p across all 26 rows!
        assert all(r["bh_fdr_q_value"] >= r["hac_p_value"] - 1e-6 for r in wf["all_challengers"])
        assert all(r["by_fdr_q_value"] >= r["bh_fdr_q_value"] - 1e-6 for r in wf["all_challengers"])
        assert all(r["holm_p_value"] >= r["hac_p_value"] - 1e-6 for r in wf["all_challengers"])


def test_phase14b_live_e2e_parity_inception_hard_stop_funding_and_deleted_db(
    isolated_ws_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auditor B MAJOR-4: Full happy-path E2E test of live engine parity, forward-only inception, min() common bar,
    multi-bar catchup, 8h funding collateral/liq update, confirmed-bar 4.5% hard catastrophe stop, exit slippage,
    fail-closed non-mutation, and deleted-DB integrity failure."""
    import crypto_assistant_v1.phase14b.live_phase14b_paper_engine as p14b_live
    from crypto_assistant_v1.phase14b.live_phase14b_paper_engine import compute_live_oi_funding_signal_frame

    cfg = AppConfig(artifacts_dir_override=isolated_ws_dir)
    fparams = PHASE14B_PREREGISTERED_PORTFOLIOS[0]["frozen_strategy_params"]
    assert fparams["keltner_mult"] == 2.2

    # 1. Exact live-to-historical signal parity check against `generate_mtf_challenger_signals`!
    n_bars = 240
    ts = pd.date_range("2026-11-01T00:00:00Z", periods=n_bars, freq="4h", tz="UTC")
    rng = np.random.default_rng(777)
    close = 50_000.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.006, size=n_bars))
    # Create an explicit low-vol squeeze + clean upside breakout on bar 236 (index 236)!
    close[220:236] = 52_000.0 + np.linspace(-30.0, 30.0, 16)
    open_p = np.concatenate([[50_000.0], close[:-1]])
    high = np.maximum(open_p, close) * 1.003
    low = np.minimum(open_p, close) * 0.997
    # Bar 236: crisp breakout above EMA20 + 2.2*ATR14 and above EMA100!
    open_p[236] = 52_020.0
    close[236] = 53_800.0
    high[236] = 53_900.0
    low[236] = 52_000.0
    # Bar 237: holds quietly above stop so 8h funding settles!
    open_p[237] = 53_800.0
    close[237] = 54_100.0
    high[237] = 54_300.0
    low[237] = 53_600.0
    # Bar 238: intrabar flash wick -5.5% breaching 4.5% hard catastrophe stop (~51,379), rebounding to close at 52,200 (above hard stop, no fresh breakout!)
    open_p[238] = 54_100.0
    high[238] = 54_200.0
    low[238] = 50_800.0
    close[238] = 52_200.0

    df_full = pd.DataFrame({"timestamp": ts, "open": open_p, "high": high, "low": low, "close": close, "volume": 1000.0})
    oi_series = 30_000.0 * np.cumprod(1.0 + np.full(n_bars, 0.005))  # strictly expanding OI (+0.5%/bar)
    okx_oi_df = pd.DataFrame({"timestamp": ts, "okx_oi_ccy": oi_series})
    okx_oi_df["oi_chg_4h"] = okx_oi_df["okx_oi_ccy"].pct_change(1, fill_method=None)
    okx_oi_df.attrs["live_oi_stale"] = False
    okx_oi_df.attrs["live_oi_age_seconds"] = 60.0

    f_times = pd.date_range("2026-11-01T00:00:00Z", "2026-12-20T00:00:00Z", freq="8h", tz="UTC")
    f_df = pd.DataFrame({"timestamp": f_times, "funding_rate": np.full(len(f_times), 0.0001)})
    fmap = {t: 0.0001 for t in f_times}

    live_sig_df = compute_live_oi_funding_signal_frame(df_full, okx_oi_4h=okx_oi_df, settled_fmap=fmap, frozen_params=fparams)
    # Build identical historical DataFrame for `generate_mtf_challenger_signals`
    hist_df = df_full.copy()
    hist_df["atr_14"] = _compute_atr(hist_df, period=14)
    hist_df["ema_20"] = hist_df["close"].ewm(span=20, adjust=False, min_periods=20).mean()
    hist_df["ema_100"] = hist_df["close"].ewm(span=100, adjust=False, min_periods=100).mean()
    hist_df["has_real_oi"] = True
    hist_df["oi_chg_4h"] = okx_oi_df["oi_chg_4h"].to_numpy()
    hist_df["settled_funding_8h"] = 0.0001
    hist_sig = generate_mtf_challenger_signals(hist_df, "P14B_MTF_OI_FUNDING_BREAKOUT_4H", k_mult=2.2, comp_q=0.45)
    assert (live_sig_df["signal"].to_numpy() == hist_sig.to_numpy()).all(), "Live signal diverged from historical generator!"
    assert int(live_sig_df["signal"].iloc[236]) == 1

    # 2. Controlled multi-cycle live paper engine test!
    state_box = {"end_idx": 236, "btc_extra": 0, "stale": False, "mark_px": 53_800.0}
    monkeypatch.setattr(p14b_live, "load_phase13a_settled_funding_8h", lambda _cfg, _sym: f_df)

    def _mock_ohlcv(_cfg, sym: str, _mt: str, _tf: str) -> pd.DataFrame:
        extra = state_box["btc_extra"] if sym == "BTC" else 0
        return df_full.iloc[: state_box["end_idx"] + extra].copy()

    def _mock_live_feeds(_cfg):
        if state_box["stale"]:
            return ({"BTC": {"stale": True}, "ETH": {"stale": True}, "SOL": {"stale": True}}, {}, {})
        last_close = ts[state_box["end_idx"] - 1] + pd.Timedelta(hours=4)
        obs_iso = (last_close + pd.Timedelta(minutes=9)).strftime("%Y-%m-%dT%H:%M:%SZ")
        px = float(state_box["mark_px"])
        marks = {
            s: {
                "snapshot_ts_utc": obs_iso,
                "mark_price": px,
                "swap_mid": px,
                "funding_rate_current": 0.0001,
                "age_seconds": 30.0,
                "stale": False,
                "orderbook_ts_utc": obs_iso,
                "orderbook_age_seconds": 30.0,
                "orderbook_stale": False,
                "best_bid": px * 0.9999,
                "best_ask": px * 1.0001,
                "spread_bps": 2.0,
            }
            for s in ("BTC", "ETH", "SOL")
        }
        return marks, {s: okx_oi_df for s in ("BTC", "ETH", "SOL")}, {}

    class _FixedDatetime(p14b_live.datetime):
        @classmethod
        def now(cls, tz=None):
            # Always 10 minutes after the latest closed bar of `state_box["end_idx"]`
            last_close = ts[state_box["end_idx"] - 1] + pd.Timedelta(hours=4)
            return (last_close + pd.Timedelta(minutes=10)).to_pydatetime()

    monkeypatch.setattr(p14b_live, "load_live_ohlcv_merged", _mock_ohlcv)
    monkeypatch.setattr(p14b_live, "_load_live_mark_oi_and_1m_extremes", _mock_live_feeds)
    monkeypatch.setattr(p14b_live, "datetime", _FixedDatetime)

    # Cycle 1: Forward-only inception at bar 235 (index 235) with BTC 1 bar ahead (tests min() common bar!)
    state_box["end_idx"] = 236  # rows 0..235 -> last open = ts[235]
    state_box["btc_extra"] = 1  # BTC has bar 236 already, ETH/SOL only up to 235 -> min() MUST keep 235!
    c1 = run_phase14b_live_paper_cycle(cfg, write_root_deliverable=False)
    assert c1["status"] == "OK"
    assert c1["portfolios"][0]["last_bar_close_utc"] == (ts[235] + pd.Timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert c1["portfolios"][0]["open_positions_count"] == 0  # forward-only inception!

    # Cycle 2: Bar 236 confirms across all 3 symbols -> opens LONG!
    state_box["btc_extra"] = 0
    state_box["end_idx"] = 237  # rows 0..236
    c2 = run_phase14b_live_paper_cycle(cfg, write_root_deliverable=False)
    assert c2["status"] == "OK"
    assert c2["portfolios"][0]["open_positions_count"] == 3  # BTC, ETH, SOL all opened on breakout bar 236!
    pre_stale_state = Phase14BLivePaperLedger(isolated_ws_dir / "phase14b", read_only=True).get_state(PHASE14B_PREREGISTERED_PORTFOLIOS[0]["portfolio_id"])
    assert pre_stale_state is not None

    # Cycle 3: Stale fail-closed MUST NOT mutate SQLite state or overwrite MTM/peak equity!
    state_box["stale"] = True
    c3 = run_phase14b_live_paper_cycle(cfg, write_root_deliverable=False)
    assert c3["status"] == "DEGRADED_FAIL_CLOSED"
    post_stale_state = Phase14BLivePaperLedger(isolated_ws_dir / "phase14b", read_only=True).get_state(PHASE14B_PREREGISTERED_PORTFOLIOS[0]["portfolio_id"])
    assert post_stale_state == pre_stale_state

    # Cycle 4: Multi-bar catchup (bars 237 + 238): bar 237 settles 8h funding, bar 238 flashes -5.5% breaching 4.5% hard stop!
    state_box["stale"] = False
    state_box["end_idx"] = 239  # rows 0..238
    state_box["mark_px"] = 54_000.0
    c4 = run_phase14b_live_paper_cycle(cfg, write_root_deliverable=False)
    assert c4["status"] == "OK"
    p0 = c4["portfolios"][0]
    assert p0["open_positions_count"] == 0  # ALL 3 stopped out by confirmed bar 238 intrabar 4.5% hard catastrophe stop!
    assert p0["settled_trades"] == 3
    assert p0["liquidation_count"] == 0
    st_final = Phase14BLivePaperLedger(isolated_ws_dir / "phase14b", read_only=True).get_state(p0["portfolio_id"])
    assert st_final is not None
    assert st_final["total_funding_pnl_usdt"] < 0.0  # LONG paid positive 8h funding on bar 237!
    assert st_final["total_slippage_usdt"] > 0.0
    assert abs((st_final["realized_net_pnl_usdt"] + st_final["unrealized_mtm_pnl_usdt"]) - st_final["total_mtm_pnl_usdt"]) < 1e-3
    assert Phase14BLivePaperLedger(isolated_ws_dir / "phase14b", read_only=True).verify_integrity()["status"] == "PASS"

    # 3. Deleted DB after preregistration MUST return FAIL (MAJOR-1 fix!)
    db_file = isolated_ws_dir / "phase14b" / "phase14b_paper_ledger.db"
    db_file.unlink()
    del_check = Phase14BLivePaperLedger(isolated_ws_dir / "phase14b", read_only=True).verify_integrity()
    assert del_check["status"] == "FAIL"
    assert del_check["reason"] == "missing_db_after_preregistration"
    assert Phase14BWeChatFillAuditLedger(isolated_ws_dir / "phase14b", read_only=True).verify_integrity(require_initialized=True)["status"] == "FAIL"
