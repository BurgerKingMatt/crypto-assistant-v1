"""Phase 10B comprehensive isolated regression tests covering all validation, execution, portfolio & isolation rules.

Every test runs strictly inside isolated workspace temp directories and NEVER mutates live production ledgers,
frozen models, or macOS LaunchAgents.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from crypto_assistant_v1.config import AppConfig, format_utc, load_config
from crypto_assistant_v1.notifications.formatter import format_phase10b_concise_research_notification
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.phase10.microstructure_extended import _connect_ms_db, init_phase10_microstructure_db
from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
from crypto_assistant_v1.phase10b.baseline_guard import verify_phase10b_baseline_protection
from crypto_assistant_v1.phase10b.execution_realism import (
    ObservableMarketEvidence,
    simulate_order_execution,
    walk_orderbook_levels,
)
from crypto_assistant_v1.phase10b.live_ops import run_phase10b_live_portfolio_and_dashboard_cycle
from crypto_assistant_v1.phase10b.portfolios import (
    PREREGISTERED_PORTFOLIO_CONFIGS,
    NormalizedSignal,
    Phase10BPortfolioLedger,
    PortfolioConfig,
    create_phase10b_preregistration,
    simulate_capital_constrained_portfolio,
)
from crypto_assistant_v1.phase10b.strategy_validation import (
    build_strategy_comparison_csv,
    compute_wilson_ci,
    run_phase10b_full_evaluation,
)
from crypto_assistant_v1.rwa.phase10b_research import evaluate_phase10b_isolated_soxl_and_rwa_research
from crypto_assistant_v1.safety import PROJECT_ROOT


def _make_iso_cfg(name: str) -> tuple[Path, AppConfig]:
    base = load_config()
    root = PROJECT_ROOT / "artifacts" / "phase10b" / f"_pytest_{name}"
    if root.exists():
        shutil.rmtree(root)
    (root / "data" / "phase9").mkdir(parents=True, exist_ok=True)
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    cfg = base.model_copy(
        update={
            "data_dir_override": root / "data",
            "artifacts_dir_override": root / "artifacts",
        }
    )
    assert cfg.data_dir == root / "data"
    assert cfg.artifacts_dir == root / "artifacts"
    return root, cfg


def _seed_synthetic_microstructure(
    ms_db: Path,
    start_dt: datetime,
    n_minutes: int,
    price_path_by_sym: dict[str, list[tuple[float, float, float, float]]],
    ob_snapshots: list[dict[str, Any]] | None = None,
    funding_rows: list[tuple[str, str, float, int]] | None = None,
) -> None:
    init_phase10_microstructure_db(ms_db)
    with _connect_ms_db(ms_db) as conn:
        for sym, ohlc_list in price_path_by_sym.items():
            for i in range(min(n_minutes, len(ohlc_list))):
                ts = start_dt + timedelta(minutes=i)
                ts_ms = int(ts.timestamp() * 1000)
                o, h, l, c = ohlc_list[i]
                conn.execute(
                    """
                    INSERT OR REPLACE INTO ohlcv_live (
                        symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc
                    ) VALUES (?, 'swap', '1m', ?, ?, ?, ?, ?, ?, 100.0, 5000000.0, ?)
                    """,
                    (sym, ts_ms, format_utc(ts), o, h, l, c, format_utc(ts)),
                )
        for snap in ob_snapshots or []:
            bids = snap["bids"]
            asks = snap["asks"]
            best_bid = bids[0][0]
            best_ask = asks[0][0]
            mid = 0.5 * (best_bid + best_ask)
            spread_bps = (best_ask - best_bid) / mid * 10_000.0
            b10 = sum(x[1] for x in bids[:10])
            a10 = sum(x[1] for x in asks[:10])
            conn.execute(
                """
                INSERT INTO orderbook_snapshots (
                    snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                    best_bid, best_ask, mid_price, spread_bps,
                    bid_notional_top10_usdt, ask_notional_top10_usdt,
                    top5_imbalance, top10_imbalance, top20_imbalance,
                    imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                ) VALUES (?, ?, ?, ?, 0.01, ?, ?, ?, ?, ?, ?, 0.0, 0.0, 0.0, 0, 0, ?)
                """,
                (
                    snap["snapshot_ts_utc"],
                    int(datetime.fromisoformat(snap["snapshot_ts_utc"].replace("Z", "+00:00")).timestamp() * 1000),
                    snap["symbol"],
                    f"{snap['symbol']}-USDT-SWAP",
                    best_bid,
                    best_ask,
                    mid,
                    spread_bps,
                    b10,
                    a10,
                    json.dumps({"bids": bids, "asks": asks}),
                ),
            )
        for sym, ts_u, fr, nft_ms in funding_rows or []:
            conn.execute(
                """
                INSERT INTO funding_and_basis_snapshots (
                    snapshot_ts_utc, symbol, okx_swap_mid, funding_rate_current,
                    next_funding_time_ms, discrepancy_status
                ) VALUES (?, ?, 50000.0, ?, ?, 'OK')
                """,
                (ts_u, sym, fr, nft_ms),
            )
        conn.commit()


# ---------------------------------------------------------------------------
# 1. L2 Order-Book Walk, Partial Fill, Unfilled & Missing Evidence Guard
# ---------------------------------------------------------------------------


def test_orderbook_walk_partial_fill_unfilled_and_missing_evidence() -> None:
    root, cfg = _make_iso_cfg("exec_realism")
    try:
        # Depth walk: top20 total = 20,000 -> 50% sweep cap = 10,000
        asks = [(100.0, 10_000.0), (100.2, 10_000.0)]
        full = walk_orderbook_levels(asks, 5_000.0)
        assert full["status"] == "FULL_FILL"
        assert full["vwap_fill_price"] == pytest.approx(100.0, rel=1e-6)

        # Desired 15,000 vs 10,000 cap -> PARTIAL_FILL (66.67% >= 25%) walking both levels (5k @ 100.0, 5k @ 100.2 -> 100.0999)
        partial = walk_orderbook_levels(asks, 15_000.0)
        assert partial["status"] == "PARTIAL_FILL"
        assert partial["filled_notional_usdt"] == pytest.approx(10_000.0, abs=1e-3)
        assert partial["vwap_fill_price"] > 100.05

        # Desired 100,000 vs 10,000 cap -> 10% < 25% -> UNFILLED
        unfilled = walk_orderbook_levels(asks, 100_000.0)
        assert unfilled["status"] == "UNFILLED"
        assert unfilled["filled_notional_usdt"] == 0.0

        # Missing OB snapshot -> MUST NOT assume zero spread/slippage/latency; MUST flag missing evidence!
        ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
        t0 = datetime(2026, 12, 14, 0, 0, 0, tzinfo=timezone.utc)
        _seed_synthetic_microstructure(ms_db, t0, 10, {"BTC": [(50000.0, 50010.0, 49990.0, 50000.0)] * 10})
        ev = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)
        fill_missing = simulate_order_execution(
            ev, "BTC", "BUY", 10_000.0, 50_000.0, pd.Timestamp(t0 + timedelta(minutes=5)), is_entry=True
        )
        assert "MISSING_ENTRY_ORDERBOOK_EVIDENCE" in fill_missing.missing_evidence_flags
        assert fill_missing.half_spread_bps >= 1.5
        assert fill_missing.latency_drift_bps > 0.0
        assert fill_missing.total_friction_usdt > fill_missing.fee_usdt

        # Missing 8h funding boundary crossed -> MUST flag & apply conservative non-zero penalty (not silent 0!)
        fund = ev.compute_funding_cashflows_in_window(
            "BTC",
            "LONG",
            10_000.0,
            pd.Timestamp("2026-12-14T07:00:00Z"),
            pd.Timestamp("2026-12-14T09:00:00Z"),
        )
        assert fund["boundaries_crossed"] == 1
        assert fund["missing_boundaries"] == 1
        assert fund["funding_pnl_usdt"] < 0.0
        assert any("MISSING_FUNDING_RATE_AT_" in f for f in fund["missing_evidence_flags"])
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 2. Exact OKX Pre-Settlement Funding, No Overlap, Algebraic Identity & Anti-Leakage
# ---------------------------------------------------------------------------


def test_capital_constrained_portfolio_no_overlap_exact_identity_and_zero_leakage() -> None:
    root, cfg = _make_iso_cfg("portfolio_core")
    try:
        ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
        t0 = datetime(2026, 12, 14, 7, 50, 0, tzinfo=timezone.utc)
        # Price declines steadily from 100.0 to 96.0 over 30m (SHORT wins TP at 97.0)
        bars_btc = [(100.0 - 0.15 * i, 100.05 - 0.15 * i, 99.85 - 0.15 * i, 99.9 - 0.15 * i) for i in range(35)]
        # Exact pre-settlement snapshot for 08:00Z has next_funding_time_ms = 16:00Z!
        nft_16z = int(datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        ob_snaps = [
            {
                "symbol": "BTC",
                "snapshot_ts_utc": "2026-12-14T07:55:10Z",
                "bids": [(99.99, 500_000.0), (99.98, 500_000.0)],
                "asks": [(100.01, 500_000.0), (100.02, 500_000.0)],
            },
            {
                "symbol": "BTC",
                "snapshot_ts_utc": "2026-12-14T08:12:05Z",
                "bids": [(96.99, 500_000.0), (96.98, 500_000.0)],
                "asks": [(97.01, 500_000.0), (97.02, 500_000.0)],
            },
        ]
        funding_rows = [("BTC", "2026-12-14T07:55:00Z", -0.0002, nft_16z)]  # SHORT pays 2 bps at 08:00Z
        _seed_synthetic_microstructure(ms_db, t0, 35, {"BTC": bars_btc}, ob_snapshots=ob_snaps, funding_rows=funding_rows)

        ev = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)
        # Two overlapping SHORT signals on BTC (07:55Z and 07:58Z while first is still open!)
        sigs = [
            NormalizedSignal(
                signal_id="sig_1",
                source_ledger="V1_PAPER",
                strategy_id="V1_12H_SHORT",
                symbol="BTC",
                horizon="12h",
                side="SHORT",
                frozen_at_utc="2026-12-14T07:55:00Z",
                resolve_after_utc="2026-12-14T19:55:00Z",
                reference_price=100.0,
                invalidation_price=105.0,
                take_profit_price=97.0,
                expected_net_return=0.01,
            ),
            NormalizedSignal(
                signal_id="sig_2_overlap",
                source_ledger="V1_PAPER",
                strategy_id="V1_12H_SHORT",
                symbol="BTC",
                horizon="12h",
                side="SHORT",
                frozen_at_utc="2026-12-14T07:58:00Z",
                resolve_after_utc="2026-12-14T19:58:00Z",
                reference_price=99.5,
                invalidation_price=104.5,
                take_profit_price=96.5,
                expected_net_return=0.01,
            ),
        ]

        pcfg_30k = PortfolioConfig("PORTFOLIO_30K_1X", 30_000.0, 1.0, "PRIMARY_VALIDATION_BASELINE_1X")
        res = simulate_capital_constrained_portfolio(sigs, pcfg_30k, ev, as_of_utc="2026-12-14T08:25:00Z")
        assert res["executable_trades_admitted"] == 1
        assert res["settled_executable_trades"] == 1
        assert res["rejections_by_reason"]["REJECTED_OVERLAPPING_SAME_INSTRUMENT"] == 1
        assert res["risk_and_margin_accounting"]["same_instrument_overlap_detected"] is False
        assert res["risk_and_margin_accounting"]["over_allocation_detected"] is False

        # Exact algebraic PnL reconciliation residual must be ~0!
        cb = res["cost_and_funding_breakdown_settled"]
        assert abs(cb["algebraic_reconciliation_residual_usdt"]) < 1e-4
        # Exact funding paid by SHORT when funding_rate == -0.0002 at 08:00Z boundary mark notional (~$9,856 -> -$1.9712)
        assert cb["funding_pnl_usdt"] == pytest.approx(-1.9712, abs=1e-2)

        # Anti-leakage test: evaluating at as_of_utc = 08:02Z (while sig_1 is STILL PENDING!)
        # must preserve open unrealized MTM without end-of-grid cliff AND must match identical result
        # even if future OB snapshots & future crash bars exist after 08:02Z!
        res_early_1 = simulate_capital_constrained_portfolio(sigs, pcfg_30k, ev, as_of_utc="2026-12-14T08:02:00Z")
        assert res_early_1["settled_executable_trades"] == 0
        assert res_early_1["pending_executable_trades"] == 1
        assert res_early_1["pnl_summary"]["total_mtm_pnl_usdt"] == pytest.approx(
            res_early_1["pnl_summary"]["terminal_curve_mtm_pnl_usdt"], abs=1e-3
        )
        assert res_early_1["pnl_summary"]["unrealized_open_mtm_pnl_usdt"] != 0.0

        # Poison future bars & OB after 08:02Z and verify evaluation at 08:02Z is BIT-FOR-BIT IDENTICAL!
        with _connect_ms_db(ms_db) as conn:
            conn.execute(
                "UPDATE ohlcv_live SET open=1.0, high=200.0, low=1.0, close=1.0 WHERE timestamp_utc >= '2026-12-14T08:03:00Z'"
            )
            conn.commit()
        ev_poisoned = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)
        res_early_2 = simulate_capital_constrained_portfolio(sigs, pcfg_30k, ev_poisoned, as_of_utc="2026-12-14T08:02:00Z")
        assert res_early_2["pnl_summary"] == res_early_1["pnl_summary"]
        assert res_early_2["risk_and_margin_accounting"] == res_early_1["risk_and_margin_accounting"]
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 3. Hypothetical 3x Leveraged Isolated Liquidation Mechanics
# ---------------------------------------------------------------------------


def test_leveraged_3x_liquidation_mechanics_and_isolated_margin_floor() -> None:
    root, cfg = _make_iso_cfg("liq_3x")
    try:
        ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
        t0 = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)
        # Bar 0..2 calm around 100.0; Bar 3 violent flash crash to 60.0 (breaches 3x LONG liq ~67.0 before wide SL 55.0!)
        bars = [
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 100.2, 99.8, 100.0),
            (100.0, 100.1, 99.9, 100.0),
            (95.0, 96.0, 60.0, 62.0),
            (62.0, 65.0, 61.0, 63.0),
        ]
        _seed_synthetic_microstructure(ms_db, t0, 5, {"BTC": bars})
        ev = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)

        sig = NormalizedSignal(
            signal_id="sig_liq_test",
            source_ledger="PHASE10_COHORTS",
            strategy_id="COHORT_C_LONG_LIQ_CASCADE_EXHAUST",
            symbol="BTC",
            horizon="4h",
            side="LONG",
            frozen_at_utc="2026-12-14T01:00:00Z",
            resolve_after_utc="2026-12-14T05:00:00Z",
            reference_price=100.0,
            invalidation_price=55.0,  # Stop-loss wider than 3x liquidation (~67.0)
            take_profit_price=120.0,
            expected_net_return=0.02,
        )
        p_1x = PortfolioConfig("PORTFOLIO_30K_1X", 30_000.0, 1.0, "PRIMARY_VALIDATION_BASELINE_1X")
        p_3x = PortfolioConfig("PORTFOLIO_30K_3X", 30_000.0, 3.0, "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO")

        r1 = simulate_capital_constrained_portfolio([sig], p_1x, ev, as_of_utc="2026-12-14T01:05:00Z")
        r3 = simulate_capital_constrained_portfolio([sig], p_3x, ev, as_of_utc="2026-12-14T01:05:00Z")

        # 1x is NOT liquidated (stays open); 3x IS liquidated on Bar 3 with loss floored at -locked_margin (-10,000)!
        assert r1["risk_and_margin_accounting"]["liquidation_events_count"] == 0
        assert r3["risk_and_margin_accounting"]["liquidation_events_count"] == 1
        assert r3["risk_and_margin_accounting"]["min_observed_liquidation_buffer_pct"] == 0.0
        assert r3["trades"][0]["exit_reason"] == "LIQUIDATED"
        assert r3["pnl_summary"]["realized_net_pnl_usdt"] >= -10_000.01
        assert r3["pnl_summary"]["realized_net_pnl_usdt"] <= -9_500.0
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 4. Append-Only SHA-256 Portfolio Ledger Immutability & Contamination Filter
# ---------------------------------------------------------------------------


def test_phase10b_ledger_immutability_and_test_contamination_filtering() -> None:
    root, cfg = _make_iso_cfg("ledger_immut")
    try:
        # A. Append-only SQLite trigger & hash chain check
        led = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b")
        rec = {
            "admission_key": "PORTFOLIO_30K_1X|V1_12H_SHORT|pred_abc",
            "recorded_at_utc": "2026-12-14T04:00:00Z",
            "portfolio_id": "PORTFOLIO_30K_1X",
            "strategy_id": "V1_12H_SHORT",
            "signal_id": "pred_abc",
            "symbol": "BTC",
            "horizon": "12h",
            "side": "SHORT",
            "frozen_at_utc": "2026-12-14T03:55:00Z",
            "execution_mode_tag": "STRICTLY_PROSPECTIVE_LIVE_PAPER",
            "decision": "ADMITTED_FULL_FILL",
            "rejection_code": None,
            "filled_notional_usdt": 10000.0,
            "locked_margin_usdt": 10000.0,
            "entry_fill_price": 47500.0,
        }
        assert led.record_admission_if_new(rec) is True
        assert led.record_admission_if_new(rec) is False  # Idempotent!
        assert led.verify_integrity()["status"] == "PASS"

        # UPDATE and DELETE must be aborted by triggers
        with sqlite3.connect(str(led.db_path)) as conn:
            with pytest.raises(sqlite3.DatabaseError, match="APPEND_ONLY_IMMUTABLE"):
                conn.execute("UPDATE portfolio_admissions SET decision = 'TAMPERED'")
            with pytest.raises(sqlite3.DatabaseError, match="APPEND_ONLY_IMMUTABLE"):
                conn.execute("DELETE FROM portfolio_admissions")

        # B. Test-contamination (`v1_test` + annotated exclusions) strictly filtered across Phase 10B evaluation!
        p_led = ProspectivePaperLedger(cfg.artifacts_dir / "paper")
        ann = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a")
        now_dt = datetime.now(tz=timezone.utc)
        now_iso = format_utc(now_dt)
        res_iso = format_utc(now_dt + timedelta(hours=12))
        base_pred = {
            "record_type": "PROSPECTIVE_PAPER_ONLY",
            "operation_mode": "PAPER_RESEARCH_ONLY",
            "frozen_at_utc": now_iso,
            "frozen_at_beijing": "2026-12-14 11:36:00 CST (UTC+8)",
            "resolve_after_utc": res_iso,
            "symbol": "BTC",
            "horizon": "12h",
            "model_sha256": "abc",
            "observed_price_okx": 50000.0,
            "verified_price_binance": 50000.0,
            "verified_price_bybit": 50000.0,
            "direction": "SHORT",
            "calibrated_prob": 0.62,
            "net_ev_after_costs": 0.004,
            "entry_zone_low": 49950.0,
            "entry_zone_high": 50050.0,
            "invalidation_price": 51000.0,
            "take_profit_price": 48000.0,
            "external_intel_label_zh": "利空",
            "data_quality_status": "PASS",
            "rationale": {"p_up_calibrated": 0.38},
        }
        p_led.freeze_prediction({**base_pred, "prediction_id": "pred_test_1", "model_version": "v1_test"})
        p_led.freeze_prediction({**base_pred, "prediction_id": "pred_ann_excl", "model_version": "crypto_v1_BTC_12h"})
        p_led.freeze_prediction({**base_pred, "prediction_id": "pred_real_1", "model_version": "crypto_v1_BTC_12h"})
        ann.append_annotation(
            {
                "annotation_id": "ann_excl_pred_ann_excl",
                "annotation_type": "TEST_CONTAMINATION_EXCLUSION",
                "target_prediction_id": "pred_ann_excl",
                "target_seq_id": 2,
                "target_original_record_hash": "hash_dummy",
                "exclude_from_live_metrics": True,
                "audit_note": "Exclude synthetic row in test",
            }
        )

        ev_out = run_phase10b_full_evaluation(
            cfg,
            as_of_utc=now_dt + timedelta(minutes=5),
            write_outputs=True,
        )
        perf = ev_out["portfolio_performance"]
        assert perf["excluded_v1_synthetic_test_predictions"] == 2
        v1_s = perf["rolling_windows"]["full_prospective_lifecycle"]["strategies"]["V1_12H_SHORT"]
        assert v1_s["frozen_predictions"] == 1
        # Small sample NEVER labeled profitable!
        assert v1_s["statistical_inference"]["profitability_label"] == "PROFITABILITY_NOT_PROVEN"
        assert perf["overall_profitability_verdict"] == "PROFITABILITY_NOT_PROVEN"
        # Rolling 5 windows all present & CSV parses cleanly
        assert set(perf["rolling_windows"].keys()) == {
            "rolling_24h",
            "rolling_7d",
            "rolling_14d",
            "rolling_30d",
            "full_prospective_lifecycle",
        }
        csv_text = build_strategy_comparison_csv(perf)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(rows) == 12  # V1_LONG, V1_SHORT, V1_12H_SHORT, PHASE10_ALL_COHORTS + 8 Cohorts A..H
        assert all(r["profitability_status"] == "PROFITABILITY_NOT_PROVEN" for r in rows)

        # Live cycle execution inside isolated workspace appends cycle snapshot and verifies PASS
        live_res = run_phase10b_live_portfolio_and_dashboard_cycle(
            cfg, as_of_utc=now_dt + timedelta(minutes=5)
        )
        assert live_res["status"] == "OK"
        assert live_res["portfolio_ledger_integrity"]["status"] == "PASS"
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 5. Concise 7-Field Research Notification & Isolated SOXL / RWA Research Guards
# ---------------------------------------------------------------------------


def test_concise_research_notification_and_soxl_non_contemporaneous_basis_guard() -> None:
    # A. Concise 7-field research notification contract + calibrated_prob != p_up
    v1_short_pred = {
        "symbol": "BTC",
        "horizon": "12h",
        "observed_price_okx": 47500.0,
        "direction": "SHORT",
        "calibrated_prob": 0.62,  # P(SHORT) = 0.62 -> p_up MUST be 0.38!
        "net_ev_after_costs": 0.0031,
        "rationale": {"p_up_calibrated": 0.38},
    }
    msg = format_phase10b_concise_research_notification(v1_short_pred)
    for field in (
        "Instrument:",
        "Research direction:",
        "Observed price:",
        "Prediction horizon:",
        "Calibrated probability:",
        "Expected net return:",
        "Validation status:",
    ):
        assert field in msg
    assert "NOT AN AUTHORIZED TRADE RECOMMENDATION" in msg
    assert "PROFITABILITY_NOT_PROVEN" in msg
    assert "p_up=38.0%" in msg
    assert "p_down=62.0%" in msg
    assert "P(SHORT)=62.0%" in msg

    # B. SOXL & RWA research guard: prior-close T-1 premium must NEVER be labeled contemporaneous executable basis!
    root, cfg = _make_iso_cfg("soxl_guard")
    try:
        rwa_dir = cfg.artifacts_dir / "rwa"
        rwa_dir.mkdir(parents=True, exist_ok=True)
        fake_rwa = {
            "refreshed_at_utc": "2026-12-14T02:40:00Z",
            "us_exchange_session": {
                "session_status": "WEEKEND_CLOSED",
                "is_regular_trading": False,
                "is_weekend": True,
                "basis_regime_label": "CLOSED_MARKET_DRIFT",
            },
            "separate_soxl_module": {
                "soxl_data": {
                    "underlying_regular_close_usd": 33.73,
                    "underlying_close_date_utc": "2026-12-11",
                    "live_basis_reference_type": "PRIOR_REGULAR_CLOSE_T_MINUS_1",
                    "live_basis_is_contemporaneous": True,  # Intentionally poisoned; evaluator MUST force False!
                    "okx_swap_last_vs_us_close_bps": 249.04,
                    "okx_perp_snapshot": {"instId": "SOXL-USDT-SWAP", "last": 34.57, "funding_rate_current": 0.0},
                    "basis_and_weekend_stats": {"trailing_30d_basis_stats": {}},
                    "underlying_risk_stats": {},
                },
                "leveraged_etf_compounding_risk": {},
            },
            "cybersecurity_rwa_module": {"instruments": {}},
            "nasdaq_and_semiconductor_context": {},
            "external_intelligence": {"status": "FRESH", "fresh_verified_events_count": 10, "stale_or_unverified_events_excluded": 5},
        }
        (rwa_dir / "rwa_live_refresh_report.json").write_text(json.dumps(fake_rwa), encoding="utf-8")
        res = evaluate_phase10b_isolated_soxl_and_rwa_research(
            cfg, as_of_utc=datetime(2026, 12, 14, 3, 0, 0, tzinfo=timezone.utc), write_output=True
        )
        assert res["soxl_perpetual_vs_underlying_etf"]["live_basis_is_contemporaneous"] is False
        assert "NON_CONTEMPORANEOUS" in res["soxl_perpetual_vs_underlying_etf"]["basis_epistemic_verdict"]
        assert res["isolation_and_epistemic_guards"]["soxl_profitability_validated"] is False
        assert res["isolation_and_epistemic_guards"]["strictly_isolated_from_crypto_profitability"] is True
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 6. Read-Only Live Baseline Protection Verification & Wilson CI Sanity
# ---------------------------------------------------------------------------


def test_live_baseline_protection_guard_and_wilson_ci() -> None:
    ci = compute_wilson_ci(3, 5)
    assert ci["valid"] is True
    assert 0.0 < ci["ci_low_pct"] < 60.0 < ci["ci_high_pct"] < 100.0

    # Strictly read-only baseline check against production models/ledgers
    cfg = load_config()
    guard = verify_phase10b_baseline_protection(cfg)
    assert guard["overall_status"] == "PASS", json.dumps(guard, indent=2)
    assert guard["frozen_models_verification"]["all_9_models_unchanged"] is True
    assert guard["strategy_contract_protection"]["cohort_g_180s_4snap_unchanged"] is True
    assert guard["strategy_contract_protection"]["cohort_h_enabled"] is True
    assert guard["ledgers_and_contamination_exclusion"]["synthetic_leaked_into_live_predictions"] == 0
    assert len(PREREGISTERED_PORTFOLIO_CONFIGS) == 9


# ---------------------------------------------------------------------------
# 7. Round-1 Independent Audit Regression Tests (Auditor A B1/M1/M2/M4 + Auditor B B1/M1/M2/M3/m3)
# ---------------------------------------------------------------------------


def test_round1_audit_causal_vol_latency_bounds_overflow_and_sign_flip_repairs() -> None:
    root, cfg = _make_iso_cfg("r1_quant_repairs")
    try:
        ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
        t0 = datetime(2026, 12, 14, 7, 30, 0, tzinfo=timezone.utc)
        # 25 calm 1m bars before 07:55Z + 15 bars after 07:55Z
        bars = [(100.0, 100.02, 99.98, 100.0 + (0.002 if i % 2 == 0 else -0.002)) for i in range(45)]
        # OB snapshots: pre-signal at 07:54:50Z, sub-latency at 07:55:03Z (<5s!), and too-late at 07:55:25Z (>20s!)
        ob_snaps = [
            {
                "symbol": "BTC",
                "snapshot_ts_utc": "2026-12-14T07:54:50Z",
                "bids": [(99.99, 50_000.0), (99.98, 50_000.0)],
                "asks": [(100.01, 50_000.0), (100.02, 50_000.0)],
            },
            {
                "symbol": "BTC",
                "snapshot_ts_utc": "2026-12-14T07:55:03Z",  # 3s < 5s execution latency -> MUST NOT match POST!
                "bids": [(99.99, 50_000.0)],
                "asks": [(100.01, 50_000.0)],
            },
            {
                "symbol": "BTC",
                "snapshot_ts_utc": "2026-12-14T07:55:25Z",  # 25s > 20s window -> MUST NOT match POST!
                "bids": [(99.50, 50_000.0)],
                "asks": [(99.52, 50_000.0)],
            },
        ]
        _seed_synthetic_microstructure(ms_db, t0, 45, {"BTC": bars}, ob_snapshots=ob_snaps)

        sig = NormalizedSignal(
            signal_id="sig_causal_vol",
            source_ledger="V1_PAPER",
            strategy_id="V1_12H_SHORT",
            symbol="BTC",
            horizon="12h",
            side="SHORT",
            frozen_at_utc="2026-12-14T07:55:00Z",
            resolve_after_utc="2026-12-14T19:55:00Z",
            reference_price=100.0,
            invalidation_price=105.0,
            take_profit_price=95.0,
            expected_net_return=0.01,
        )
        pcfg = PortfolioConfig("PORTFOLIO_30K_1X", 30_000.0, 1.0, "PRIMARY_VALIDATION_BASELINE_1X")

        # 1. Verify sub-latency (3s) & too-late (25s) ticks are NOT matched as POST_EVENT_OBSERVED (Auditor A M4)
        ev_clean = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)
        r_clean = simulate_capital_constrained_portfolio([sig], pcfg, ev_clean, as_of_utc="2026-12-14T08:02:00Z")
        tr_clean = r_clean["trades"][0]
        assert tr_clean["entry_evidence_source"] == "OBSERVED_PRE_SIGNAL_L2_BOOK_WITH_LATENCY_MODEL"
        assert "MISSING_POST_SIGNAL_LATENCY_TICK" in tr_clean["missing_evidence_flags"]

        # 2. Poison future bars (> 08:02Z) with violent ±4% swings -> causal vol MUST stay bit-for-bit identical (Auditor A B1!)
        with _connect_ms_db(ms_db) as conn:
            for idx in range(33, 45):
                ts = format_utc(t0 + timedelta(minutes=idx))
                px = 104.0 if idx % 2 == 0 else 96.0
                conn.execute("UPDATE ohlcv_live SET open=?, high=?, low=?, close=? WHERE timestamp_utc=?", (px, px + 1, px - 1, px, ts))
            conn.commit()
        ev_poisoned = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)
        r_poisoned = simulate_capital_constrained_portfolio([sig], pcfg, ev_poisoned, as_of_utc="2026-12-14T08:02:00Z")
        assert r_poisoned["trades"][0]["entry_fill_price"] == tr_clean["entry_fill_price"]
        assert r_poisoned["trades"][0]["latency_cost_usdt"] == tr_clean["latency_cost_usdt"]
        assert r_poisoned["pnl_summary"] == r_clean["pnl_summary"]

        # 3. Verify valid post-execution tick at +10s (in [5s, 20s]) with cancelling favorable latency NEVER flips spread negative (Auditor A M1!)
        with _connect_ms_db(ms_db) as conn:
            # For SHORT entry (SELL), ref_px=100.0; mid=100.01 -> favorable -1.0 bps latency cancelling +1.0 bps half-spread!
            conn.execute(
                """
                INSERT INTO orderbook_snapshots (
                    snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                    best_bid, best_ask, mid_price, spread_bps,
                    bid_notional_top10_usdt, ask_notional_top10_usdt,
                    top5_imbalance, top10_imbalance, top20_imbalance,
                    imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                ) VALUES ('2026-12-14T07:55:10Z', ?, 'BTC', 'BTC-USDT-SWAP', 0.01, 100.00, 100.02, 100.01, 1.9998, 50000.0, 50000.0, 0.0, 0.0, 0.0, 0, 0, ?)
                """,
                (
                    int(datetime(2026, 12, 14, 7, 55, 10, tzinfo=timezone.utc).timestamp() * 1000),
                    json.dumps({"bids": [(100.00, 50_000.0)], "asks": [(100.02, 50_000.0)]}),
                ),
            )
            conn.commit()
        ev_cancel = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)
        r_cancel = simulate_capital_constrained_portfolio([sig], pcfg, ev_cancel, as_of_utc="2026-12-14T08:02:00Z")
        tr_c = r_cancel["trades"][0]
        assert tr_c["entry_evidence_source"] == "OBSERVED_POST_SIGNAL_L2_BOOK"
        assert tr_c["entry_spread_usdt"] > 0.9  # ~+$1.00 spread cost NOT erased or sign-flipped!
        assert tr_c["entry_latency_usdt"] < -0.9  # ~-$1.00 favorable latency drift!

        # 4. Verify forced exit exceeding visible top-20 depth does NOT double-count 1.5 bps base_half_spread_bps (Auditor A M2!)
        with _connect_ms_db(ms_db) as conn:
            conn.execute(
                """
                INSERT INTO orderbook_snapshots (
                    snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                    best_bid, best_ask, mid_price, spread_bps,
                    bid_notional_top10_usdt, ask_notional_top10_usdt,
                    top5_imbalance, top10_imbalance, top20_imbalance,
                    imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                ) VALUES ('2026-12-14T07:59:10Z', ?, 'BTC', 'BTC-USDT-SWAP', 0.01, 99.999, 100.001, 100.00, 0.2, 15000.0, 15000.0, 0.0, 0.0, 0.0, 0, 0, ?)
                """,
                (
                    int(datetime(2026, 12, 14, 7, 59, 10, tzinfo=timezone.utc).timestamp() * 1000),
                    json.dumps({"bids": [(99.999, 15_000.0)], "asks": [(100.001, 15_000.0)]}),
                ),
            )
            conn.commit()
        ev_ov = ObservableMarketEvidence(cfg, symbols=("BTC",), ms_db_path=ms_db)
        ex_fill = simulate_order_execution(
            ev_ov, "BTC", "BUY", 30_000.0, 100.0, pd.Timestamp("2026-12-14T07:59:00Z"), is_entry=False, stress_multiplier=1.0
        )
        assert "EXIT_EXCEEDED_VISIBLE_TOP20_DEPTH" in ex_fill.missing_evidence_flags
        # Observed half-spread is 0.1 bps; pure sqrt impact on $15k overflow vs $300M hourly vol is ~0.1 bps ->
        # book_walk_slippage_bps MUST be << 1.5 bps (proving zero duplicate base_half_spread_bps!).
        assert ex_fill.book_walk_slippage_bps < 0.5
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_round1_audit_live_ledger_no_replay_drift_idempotency_and_tamper_detection() -> None:
    root, cfg = _make_iso_cfg("r1_ops_repairs")
    try:
        ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
        now_dt = datetime.now(tz=timezone.utc).replace(microsecond=0)
        t_start = now_dt - timedelta(minutes=25)
        # Calm bars up to now_dt, then TP drop on bars +2..+6 after now_dt
        bars = [(100.0, 100.1, 99.9, 100.0) for _ in range(26)] + [(98.0, 98.2, 95.0, 95.5) for _ in range(6)]
        pre_ob = [
            {
                "symbol": "BTC",
                "snapshot_ts_utc": format_utc(now_dt - timedelta(seconds=15)),
                "bids": [(99.99, 200_000.0)],
                "asks": [(100.01, 200_000.0)],
            }
        ]
        _seed_synthetic_microstructure(ms_db, t_start, len(bars), {"BTC": bars}, ob_snapshots=pre_ob)

        # Seal protocol BEFORE freezing the live prediction so it is STRICTLY_PROSPECTIVE_LIVE_PAPER
        create_phase10b_preregistration(cfg, overwrite=True)
        p_led = ProspectivePaperLedger(cfg.artifacts_dir / "paper")
        sig_ts = now_dt + timedelta(seconds=2)
        p_led.freeze_prediction(
            {
                "prediction_id": "pred_live_nodrift_1",
                "record_type": "PROSPECTIVE_PAPER_ONLY",
                "operation_mode": "PAPER_RESEARCH_ONLY",
                "frozen_at_utc": format_utc(sig_ts),
                "frozen_at_beijing": "2026-12-14 12:00:00 CST (UTC+8)",
                "resolve_after_utc": format_utc(sig_ts + timedelta(hours=12)),
                "symbol": "BTC",
                "horizon": "12h",
                "model_version": "crypto_v1_BTC_12h_20261213_r2",
                "model_sha256": "abc",
                "observed_price_okx": 100.0,
                "verified_price_binance": 100.0,
                "verified_price_bybit": 100.0,
                "direction": "SHORT",
                "calibrated_prob": 0.61,
                "net_ev_after_costs": 0.004,
                "entry_zone_low": 99.9,
                "entry_zone_high": 100.1,
                "invalidation_price": 105.0,
                "take_profit_price": 96.0,
                "external_intel_label_zh": "利空",
                "data_quality_status": "PASS",
                "rationale": {"p_up_calibrated": 0.39},
            }
        )

        # Cycle 1 at T1 = sig_ts + 3s (only PRE_EVENT OB exists -> commits immutable admission)
        t1 = sig_ts + timedelta(seconds=3)
        c1 = run_phase10b_live_portfolio_and_dashboard_cycle(cfg, as_of_utc=t1, ms_db_path=ms_db)
        assert c1["status"] == "OK"
        assert c1["newly_recorded_prospective_admissions"] > 0
        assert c1["portfolio_ledger_integrity"]["status"] == "PASS"

        # Calling AGAIN with identical as_of_utc MUST be idempotent (NO IntegrityError, NO duplicate snapshot!)
        c1_dup = run_phase10b_live_portfolio_and_dashboard_cycle(cfg, as_of_utc=t1, ms_db_path=ms_db)
        assert c1_dup["cycle_snapshot_newly_recorded"] is False
        assert c1_dup["cycle_snapshot_hash"] == c1["cycle_snapshot_hash"]

        # Record committed entry_fill_price from Cycle 1
        led_ro = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b", read_only=True)
        adm_t1 = led_ro.load_admissions_for("PORTFOLIO_30K_1X", "V1_12H_SHORT")["pred_live_nodrift_1"]
        entry_px_t1 = adm_t1["entry_fill_price"]

        # Now insert a radically different POST_EVENT OB snapshot at sig_ts + 10s AND advance to T2 (+5m, TP hit!)
        with _connect_ms_db(ms_db) as conn:
            post_ts = sig_ts + timedelta(seconds=10)
            conn.execute(
                """
                INSERT INTO orderbook_snapshots (
                    snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                    best_bid, best_ask, mid_price, spread_bps,
                    bid_notional_top10_usdt, ask_notional_top10_usdt,
                    top5_imbalance, top10_imbalance, top20_imbalance,
                    imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                ) VALUES (?, ?, 'BTC', 'BTC-USDT-SWAP', 0.01, 98.00, 98.02, 98.01, 2.04, 200000.0, 200000.0, 0.0, 0.0, 0.0, 0, 0, ?)
                """,
                (
                    format_utc(post_ts),
                    int(post_ts.timestamp() * 1000),
                    json.dumps({"bids": [(98.00, 200_000.0)], "asks": [(98.02, 200_000.0)]}),
                ),
            )
            conn.commit()

        t2 = sig_ts + timedelta(minutes=5)
        c2 = run_phase10b_live_portfolio_and_dashboard_cycle(cfg, as_of_utc=t2, ms_db_path=ms_db)
        assert c2["status"] == "OK"
        assert c2["newly_recorded_prospective_settlements"] > 0
        assert c2["portfolio_ledger_integrity"]["status"] == "PASS"

        # Settlement MUST honor locked Cycle 1 entry_fill_price (ZERO replay drift!)
        with sqlite3.connect(str(led_ro.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            srow = conn.execute(
                "SELECT payload_json FROM portfolio_settlements WHERE portfolio_id='PORTFOLIO_30K_1X' AND strategy_id='V1_12H_SHORT' AND signal_id='pred_live_nodrift_1'"
            ).fetchone()
            assert srow is not None
            spay = json.loads(srow["payload_json"])
            assert spay["entry_fill_price"] == entry_px_t1

            # Verify BEFORE UPDATE/DELETE immutability triggers on ALL 3 tables
            for tbl in ("portfolio_admissions", "portfolio_settlements", "portfolio_cycle_snapshots"):
                with pytest.raises(sqlite3.DatabaseError, match="APPEND_ONLY_IMMUTABLE"):
                    conn.execute(f"DELETE FROM {tbl}")

        # Verify settlement-for-missing/rejected admission is blocked!
        led_rw = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b")
        with pytest.raises(ValueError, match="missing or non-ADMITTED"):
            led_rw.record_settlement_if_new(
                {
                    "settlement_key": "SET|PORTFOLIO_30K_1X|V1_12H_SHORT|nonexistent_sig",
                    "recorded_at_utc": format_utc(t2),
                    "portfolio_id": "PORTFOLIO_30K_1X",
                    "strategy_id": "V1_12H_SHORT",
                    "signal_id": "nonexistent_sig",
                    "symbol": "BTC",
                    "exit_reason": "TAKE_PROFIT",
                    "actual_exit_utc": format_utc(t2),
                    "gross_ref_pnl_usdt": 10.0,
                    "total_friction_usdt": 1.0,
                    "funding_pnl_usdt": 0.0,
                    "net_pnl_usdt": 9.0,
                }
            )

        # Verify tampering/truncating portfolio_events.jsonl causes verify_integrity() == FAIL!
        led_rw.jsonl_path.write_text('{"tampered": true}\n', encoding="utf-8")
        tamper_res = led_ro.verify_integrity()
        assert tamper_res["status"] == "FAIL"
        assert len(tamper_res["errors"]) > 0
    finally:
        if root.exists():
            shutil.rmtree(root)
