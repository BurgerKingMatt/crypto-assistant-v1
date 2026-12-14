"""Comprehensive Phase 10 test suite covering:
1. v4 50-level liquidity wall lifecycle (anti scroll-in) & exact tight-spread liquidity deterioration.
2. Authoritative SQLite-backed causal 24-bar rolling CVD across incremental batches.
3. Fully isolated storage maintenance, incremental vacuum, log rotation, and lock deferral.
4. Separately pre-registered Cohorts A–H immutable ledger, deep tamper detection, sleep 1m catch-up,
   90% path continuity, real 8h perpetual funding cashflows, linked forecast probability, nullable NEUTRAL
   directional accuracy, barrier-consistent EV, and strictly causal 72h rolling Cohort D z-score.
5. Exact multivariate-normal O'Brien-Fleming Type-I error (family <= 0.05, per-cohort <= 0.00625),
   non-pooled primary-horizon 1x portfolio evaluation, Student-t HAC CI, k_eff clamp, and Lo (2002) power.
6. Hard actionable-signal kill-switch, single consolidated daily summary dispatch, Gemini API error vs
   missing-key distinction, Telegram live API failure surfacing, and proxy credential '@' rejection.
7. Fully isolated network failure & sleep recovery tests (zero mutation of live production artifacts).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.formatter import format_phase10_research_notification_zh
from crypto_assistant_v1.notifications.telegram import run_phase6_notifications
from crypto_assistant_v1.paper.runner import _fetch_okx_historical_1m_window
from crypto_assistant_v1.phase9.ops_service import exclusive_ops_lock, run_idempotent_paper_ops_cycle
from crypto_assistant_v1.phase10.gemini_and_telegram import (
    review_chinese_summary_with_gemini,
    run_phase10_gemini_and_telegram_check,
)
from crypto_assistant_v1.phase10.microstructure_extended import (
    _persist_taker_flow_with_authoritative_cvd,
    compute_liquidity_deterioration,
    detect_wall_lifecycle_events,
    init_phase10_microstructure_db,
    run_storage_maintenance,
)
from crypto_assistant_v1.phase10.prospective_cohorts import (
    COHORT_HORIZONS,
    PROSPECTIVE_COHORT_SPECS,
    ProspectiveCohortLedger,
    _evaluate_cohort_signals_for_symbol,
    _reconcile_cohort_outcomes,
    compute_barrier_consistent_expected_net_return,
    create_phase10_cohort_preregistration,
    run_phase10_prospective_cohort_cycle,
)
from crypto_assistant_v1.phase10.prospective_validation import (
    _brownian_correlation_matrix,
    _evaluate_trade_slice,
    compute_effective_sample_size,
    compute_newey_west_ci,
    compute_preregistered_power_and_checkpoints,
    solve_exact_obf_boundaries,
)
from crypto_assistant_v1.safety import PROJECT_ROOT


def _make_isolated_cfg(tmp_root: Path):
    base = load_config()
    arts = tmp_root / "artifacts"
    data = tmp_root / "data"
    arts.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    cfg = base.model_copy(update={"artifacts_dir_override": arts, "data_dir_override": data})
    assert cfg.artifacts_dir == arts and cfg.data_dir == data
    return cfg


def test_wall_lifecycle_v4_no_scroll_in_false_positives_and_exact_btc_spread_ratio() -> None:
    # Build 25 prior ask levels: rank-25 level at 105.0 ALREADY has $150k wall!
    prev_asks_all = [(100.0 + 0.2 * i, 10_000.0) for i in range(25)]
    prev_asks_all[2] = (100.4, 120_000.0)  # will be absorbed
    prev_asks_all[24] = (104.8, 150_000.0)  # pre-existing rank-25 wall
    prev_asks_top20 = prev_asks_all[:20]

    # Next snapshot: 100.4 absorbed, 100.6 genuinely NEW $160k wall, 104.8 scrolled into top-20, 106.0 scrolled in from rank 51+
    curr_asks_top20 = [(100.0 + 0.2 * i, 10_000.0) for i in range(18)]
    curr_asks_top20[2] = (100.4, 2_000.0)
    curr_asks_top20[3] = (100.6, 160_000.0)
    curr_asks_top20.append((104.8, 150_000.0))  # pre-existing at rank 25 -> MUST NOT be WALL_CREATED!
    curr_asks_top20.append((106.0, 200_000.0))  # beyond max_prev_px (104.8) -> rank 51+ scroll-in -> MUST NOT be WALL_CREATED!

    trades_buy = [{"ts": 1500, "px": "100.4", "sz": "1180.0", "side": "buy"}]
    evs = detect_wall_lifecycle_events(
        prev_levels_top20=prev_asks_top20,
        curr_levels_all=curr_asks_top20,
        curr_levels_top20=curr_asks_top20,
        side="ASK",
        recent_trades=trades_buy,
        prev_ts_ms=1000,
        curr_ts_ms=2000,
        ct_val=1.0,
        prev_levels_all=prev_asks_all,
    )
    classes = {e["wall_price"]: e["classification"] for e in evs}
    assert classes[100.4] == "WALL_ABSORBED"
    assert classes[100.6] == "WALL_CREATED"
    assert 104.8 not in classes, "Pre-existing rank-25 wall scrolling into top-20 must NOT trigger WALL_CREATED"
    assert 106.0 not in classes, "Rank-51+ wall outside prior 50-level range must NOT trigger WALL_CREATED"

    # Tight BTC 1-tick spread (~0.0206 bps) MUST yield ~1.0 ratio (no 0.05 bps denominator crush!)
    det_btc = compute_liquidity_deterioration(
        spread_bps=0.0206,
        top10_total_depth_usdt=1_000_000.0,
        prior_spreads=[0.0206, 0.0206, 0.0206, 0.0206],
        prior_depths=[1_000_000.0, 1_000_000.0, 1_000_000.0, 1_000_000.0],
    )
    assert abs(det_btc["spread_widening_ratio"] - 1.0) < 1e-3
    assert det_btc["deterioration_flag"] == 0

    # Spread widens 3x and depth drops 55% -> deterioration_flag == 1
    det_bad = compute_liquidity_deterioration(
        spread_bps=6.0,
        top10_total_depth_usdt=450_000.0,
        prior_spreads=[1.8, 2.0, 2.1, 1.9],
        prior_depths=[1_000_000.0, 980_000.0, 1_020_000.0, 990_000.0],
    )
    assert det_bad["deterioration_flag"] == 1
    assert det_bad["spread_widening_ratio"] >= 2.5


def test_authoritative_sqlite_rolling_24_cvd_zero_drift() -> None:
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_cvd_auth"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        db = init_phase10_microstructure_db(tmp_dir / "ms.db")
        # Insert 30 bars across two overlapping incremental batches (bars 0..24, then bars 15..29)
        all_rows = [
            (1700000000000 + i * 300_000, f"2026-12-13T00:{i:02d}:00Z", 100.0 + i, 90.0, float(10.0 + i))
            for i in range(30)
        ]
        with sqlite3.connect(db) as conn:
            ins1 = _persist_taker_flow_with_authoritative_cvd(conn, "BTC", "perp", "5m", all_rows[:25], "2026-12-13T01:00:00Z")
            ins2 = _persist_taker_flow_with_authoritative_cvd(conn, "BTC", "perp", "5m", all_rows[15:], "2026-12-13T01:30:00Z")
            conn.commit()
            assert ins1 == 25 and ins2 == 5
            stored = conn.execute(
                "SELECT taker_delta, rolling_24_cvd FROM taker_flow_and_cvd ORDER BY ts_ms ASC"
            ).fetchall()
        deltas = [r[0] for r in stored]
        cvds = [r[1] for r in stored]
        for i in range(len(deltas)):
            expected = sum(deltas[max(0, i - 23) : i + 1])
            assert abs(cvds[i] - expected) < 1e-6
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_storage_maintenance_isolated_archives_rotates_and_defers_under_lock() -> None:
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_maint_iso"
    try:
        cfg_iso = _make_isolated_cfg(tmp_dir)
        tmp_db = tmp_dir / "ms.db"
        arch_dir = tmp_dir / "archives"
        out_dir = tmp_dir / "out"
        log_dir = tmp_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        big_log = log_dir / "marketdata.out.log"
        big_log.write_bytes(b"x" * 2048)

        init_phase10_microstructure_db(tmp_db)
        with sqlite3.connect(tmp_db) as conn:
            conn.execute(
                """
                INSERT INTO orderbook_snapshots (
                    snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                    best_bid, best_ask, mid_price, spread_bps,
                    bid_notional_top10_usdt, ask_notional_top10_usdt,
                    top5_imbalance, top10_imbalance, top20_imbalance,
                    imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                ) VALUES ('2025-01-01T00:00:00Z', 1735689600000, 'BTC', 'BTC-USDT-SWAP', 0.01,
                          90000, 90001, 90000.5, 0.11, 500000, 500000, 0.0, 0.0, 0.0, 0, 0, '{"bids":[[90000,100]]}')
                """
            )
            conn.commit()

        # 1. Verify maintenance defers cleanly when marketdata.lock is held!
        lock_p = cfg_iso.artifacts_dir / "phase9" / "ops" / "marketdata.lock"
        with exclusive_ops_lock(lock_p) as acq:
            assert acq is True
            def_rep = run_storage_maintenance(
                cfg=cfg_iso, db_path=tmp_db, out_dir=out_dir, archive_dir=arch_dir, log_dir=log_dir
            )
            assert def_rep["status"] == "DEFERRED_MARKETDATA_ACTIVE"

        # 2. Verify full archive, vacuum, and log rotation when unlocked (zero writes to live artifacts!)
        rep = run_storage_maintenance(
            cfg=cfg_iso,
            db_path=tmp_db,
            out_dir=out_dir,
            archive_dir=arch_dir,
            log_dir=log_dir,
            raw_book_retention_days=14,
            max_log_size_mb=0.001,
        )
        assert rep["status"] == "PASS"
        assert rep["sqlite_integrity_check"] == "ok"
        assert rep["archived_raw_rows"] == 1
        assert len(rep["rotated_log_files"]) == 1
        assert big_log.stat().st_size == 0
        gz_path = PROJECT_ROOT / rep["archive_file"]
        assert gz_path.is_file()
        with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
            assert json.loads(gz.readline())["symbol"] == "BTC"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_prospective_cohorts_funding_sleep_catchup_deep_integrity_and_causality() -> None:
    assert len(PROSPECTIVE_COHORT_SPECS) == 8
    assert {c["letter"] for c in PROSPECTIVE_COHORT_SPECS} == set("ABCDEFGH")
    assert COHORT_HORIZONS == ("15m", "1h", "4h", "8h", "12h", "24h")
    prereg = create_phase10_cohort_preregistration(overwrite=False)
    assert prereg["epistemic_rules"]["subjective_commentary_is_never_a_trading_signal"] is True
    assert len(prereg["preregistration_sha256"]) == 64

    # Barrier-consistent EV MUST reflect asymmetric SL/TP random-walk first-passage probability (NOT directional p_up!)
    ev_neutral = compute_barrier_consistent_expected_net_return(
        p_dir=0.50, sl_pct=0.015, tp_pct=0.030, atr_1h_pct=0.010, horizon_minutes=240, rt_cost=0.0014
    )
    assert abs(ev_neutral - (-0.0014)) < 1e-6, "Zero-edge trade must have EV == -rt_cost under asymmetric barriers"

    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_cohort_full"
    try:
        ledger = ProspectiveCohortLedger(tmp_dir)
        # Freeze 2 forecasts: 1 LONG (p_up=0.61), 1 NEUTRAL (p_up=0.50)
        ledger.freeze_forecast(
            {
                "forecast_id": "fc_long_fund",
                "frozen_at_utc": "2026-12-13T07:50:00Z",
                "resolve_after_utc": "2026-12-13T08:05:00Z",
                "bar_close_utc": "2026-12-13T07:50:00Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                "symbol": "BTC",
                "horizon": "15m",
                "observed_price": 100.0,
                "market_bias": "LONG",
                "p_up_forecast": 0.61,
                "eligible_trade_signal": 1,
                "data_status": "READY",
            }
        )
        ledger.freeze_forecast(
            {
                "forecast_id": "fc_neutral_1",
                "frozen_at_utc": "2026-12-13T07:50:00Z",
                "resolve_after_utc": "2026-12-13T08:05:00Z",
                "bar_close_utc": "2026-12-13T07:50:00Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_F_RESISTANCE_REJECTION",
                "symbol": "BTC",
                "horizon": "15m",
                "observed_price": 100.0,
                "market_bias": "NEUTRAL",
                "p_up_forecast": 0.50,
                "eligible_trade_signal": 0,
                "data_status": "READY",
            }
        )
        # Trade 1 holds across 08:00 UTC funding settlement; Trade 2 stops out at 07:53 UTC BEFORE 08:00 UTC!
        ledger.freeze_simulated_trade(
            {
                "trade_id": "tr_cross_funding",
                "forecast_id": "fc_long_fund",
                "frozen_at_utc": "2026-12-13T07:50:00Z",
                "resolve_after_utc": "2026-12-13T08:05:00Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                "symbol": "BTC",
                "horizon": "15m",
                "side": "LONG",
                "entry_price": 100.0,
                "invalidation_price": 90.0,
                "target_price": 115.0,
                "expected_net_return": 0.002,
                "notional_usdt": 10_000.0,
            }
        )
        ledger.freeze_simulated_trade(
            {
                "trade_id": "tr_early_sl",
                "forecast_id": "fc_long_fund",
                "frozen_at_utc": "2026-12-13T07:50:00Z",
                "resolve_after_utc": "2026-12-13T08:05:00Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
                "symbol": "BTC",
                "horizon": "15m",
                "side": "LONG",
                "entry_price": 100.0,
                "invalidation_price": 98.0,
                "target_price": 103.0,
                "expected_net_return": 0.001,
                "notional_usdt": 10_000.0,
            }
        )

        # Verify immutability triggers block UPDATE & DELETE
        with sqlite3.connect(ledger.db_path) as conn:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("UPDATE cohort_forecasts SET p_up_forecast = 0.99")
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("DELETE FROM cohort_simulated_trades")

        # 1. Incomplete 1m path (<90% coverage) with network disabled MUST refuse to settle trades prematurely!
        ms_tmp = tmp_dir / "ms_test.db"
        init_phase10_microstructure_db(ms_tmp)
        with sqlite3.connect(ms_tmp) as mconn:
            for m_i in range(5):  # only 5/15 bars -> 33% coverage
                ts_bar = pd.Timestamp("2026-12-13T07:50:00Z") + pd.Timedelta(minutes=m_i)
                mconn.execute(
                    """
                    INSERT INTO ohlcv_live (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc)
                    VALUES ('BTC', 'swap', '1m', ?, ?, 100.0, 100.5, 99.5, 100.2, 100.0, 10000.0, '2026-12-13T08:10:00Z')
                    """,
                    (int(ts_bar.timestamp() * 1000), ts_bar.isoformat()),
                )
            mconn.commit()
            rec_incomplete = _reconcile_cohort_outcomes(
                ledger,
                mconn,
                pd.Timestamp("2026-12-13T08:10:00Z"),
                allow_live_network_catchup=False,
                funding_history_override={"BTC": [(pd.Timestamp("2026-12-13T08:00:00Z"), 0.001)]},
            )
            assert rec_incomplete["reconciled_trades"] == 0

            # 2. Fill remaining 10 bars (minute 3 hits both SL=98 and TP=103 -> conservative SL for tr_early_sl!)
            for m_i in range(5, 15):
                ts_bar = pd.Timestamp("2026-12-13T07:50:00Z") + pd.Timedelta(minutes=m_i)
                mconn.execute(
                    """
                    INSERT INTO ohlcv_live (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc)
                    VALUES ('BTC', 'swap', '1m', ?, ?, 100.0, 101.0, 99.5, 100.8, 100.0, 10000.0, '2026-12-13T08:10:00Z')
                    """,
                    (int(ts_bar.timestamp() * 1000), ts_bar.isoformat()),
                )
            # Update bar m_i=3 (07:53 UTC) to breach both SL=98 and TP=103
            ts_m3 = int((pd.Timestamp("2026-12-13T07:53:00Z")).timestamp() * 1000)
            mconn.execute("UPDATE ohlcv_live SET low = 97.0, high = 104.0 WHERE ts_ms = ?", (ts_m3,))
            mconn.commit()

            rec_full = _reconcile_cohort_outcomes(
                ledger,
                mconn,
                pd.Timestamp("2026-12-13T08:10:00Z"),
                allow_live_network_catchup=False,
                funding_history_override={"BTC": [(pd.Timestamp("2026-12-13T08:00:00Z"), 0.001)]},
            )
            assert rec_full["reconciled_forecasts"] == 2
            assert rec_full["reconciled_trades"] == 2

        integ = ledger.verify_integrity()
        assert integ["status"] == "PASS" and integ["immutability_triggers_verified"] == 6

        with sqlite3.connect(ledger.db_path) as conn:
            neut_dc = conn.execute(
                "SELECT directional_correct FROM cohort_outcomes WHERE ref_id='fc_neutral_1'"
            ).fetchone()[0]
            assert neut_dc is None, "NEUTRAL forecast must have NULL directional_correct"

            # tr_cross_funding held through 08:00 UTC (+0.1% funding -> LONG pays -10.0 USDT!) & uses linked p_up=0.61!
            cf = conn.execute(
                "SELECT exit_reason, funding_pnl_usdt, gross_pnl_usdt, execution_cost_usdt, net_pnl_usdt, brier_error "
                "FROM cohort_outcomes WHERE ref_id='tr_cross_funding'"
            ).fetchone()
            assert cf[0] == "HORIZON_EXPIRED"
            assert abs(cf[1] - (-10.0)) < 1e-4
            assert abs(cf[4] - (cf[2] - cf[3] + cf[1])) < 1e-2
            assert abs(cf[5] - (1.0 - 0.61) ** 2) < 1e-4, "Trade outcome must use linked forecast p_up (0.61), not hardcoded 0.56"

            # tr_early_sl exited at 07:53 UTC BEFORE 08:00 UTC -> funding MUST be 0.0 and exit MUST be STOP_LOSS!
            es = conn.execute(
                "SELECT exit_reason, target_before_stop_hit, funding_pnl_usdt FROM cohort_outcomes WHERE ref_id='tr_early_sl'"
            ).fetchone()
            assert es[0] == "STOP_LOSS" and es[1] == 0 and abs(es[2]) < 1e-6

        # 3. Deep verify_integrity() MUST catch JSONL payload tampering!
        orig_lines = ledger.forecasts_jsonl.read_text(encoding="utf-8").splitlines()
        tampered = json.loads(orig_lines[0])
        tampered["payload"]["observed_price"] = 999999.0
        ledger.forecasts_jsonl.write_text("\n".join([json.dumps(tampered)] + orig_lines[1:]) + "\n", encoding="utf-8")
        integ_bad = ledger.verify_integrity()
        assert integ_bad["status"] == "FAIL"
        assert any("payload_mismatch" in e for e in integ_bad["errors"])

        # 4. Cohort D strictly causal rolling 72h z-score invariance under future bar mutation!
        ms_d1 = tmp_dir / "ms_d1.db"
        ms_d2 = tmp_dir / "ms_d2.db"
        for dbp, extra_future in ((ms_d1, False), (ms_d2, True)):
            init_phase10_microstructure_db(dbp)
            with sqlite3.connect(dbp) as dconn:
                # Seed 1 confirmed 15m bar so obs_px is observed
                t15 = pd.Timestamp("2026-12-04T07:45:00Z")
                dconn.execute(
                    """
                    INSERT INTO ohlcv_live (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc)
                    VALUES ('BTC', 'swap', '15m', ?, ?, 100.0, 101.0, 99.0, 100.5, 50.0, 5000.0, '2026-12-04T08:00:00Z')
                    """,
                    (int(t15.timestamp() * 1000), t15.isoformat()),
                )
                rng = np.random.default_rng(123)
                n_bars = 80
                for i in range(n_bars):
                    t_ts = pd.Timestamp("2026-12-01T00:00:00Z") + pd.Timedelta(hours=i)
                    sp_d = float(rng.normal(0.0, 50.0) + (400.0 if i >= 78 else 0.0))
                    pp_d = float(rng.normal(0.0, 50.0))
                    for mtype, dv in (("spot", sp_d), ("perp", pp_d)):
                        dconn.execute(
                            """
                            INSERT INTO taker_flow_and_cvd (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                                taker_buy, taker_sell, taker_delta, rolling_24_cvd, ingested_at_utc)
                            VALUES ('BTC', ?, '1h', ?, ?, 500.0, 500.0, ?, ?, '2026-12-13T00:00:00Z')
                            """,
                            (mtype, int(t_ts.timestamp() * 1000), t_ts.isoformat(), dv, dv),
                        )
                if extra_future:
                    # Append extreme future outlier bars AFTER target timestamp -> causal rolling window at t must not change!
                    for j in range(5):
                        t_ts = pd.Timestamp("2026-12-01T00:00:00Z") + pd.Timedelta(hours=n_bars + j)
                        for mtype, dv in (("spot", 9_999_999.0), ("perp", -9_999_999.0)):
                            dconn.execute(
                                """
                                INSERT INTO taker_flow_and_cvd (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                                    taker_buy, taker_sell, taker_delta, rolling_24_cvd, ingested_at_utc)
                                VALUES ('BTC', ?, '1h', ?, ?, 500.0, 500.0, ?, ?, '2026-12-13T00:00:00Z')
                                """,
                                (mtype, int(t_ts.timestamp() * 1000), t_ts.isoformat(), dv, dv),
                            )
                dconn.commit()
        # Evaluate Cohort D directly on ms_d1 and verify causal rolling 72h z-score invariance under future outlier mutation!
        with sqlite3.connect(ms_d1) as c1:
            _, _, _, res1 = _evaluate_cohort_signals_for_symbol("BTC", c1, pd.Timestamp("2026-12-04T08:00:00Z"))
        assert res1["COHORT_D_SPOT_PERP_DIVERGENCE"]["data_status"] == "READY"
        assert "causal_roll72_div_z_last2=" in res1["COHORT_D_SPOT_PERP_DIVERGENCE"]["note"]
        # Direct causal invariance check on rolling(72, min_periods=24) over ms_d1 vs ms_d2 at bar 79:
        z_at_79 = []
        for dbp in (ms_d1, ms_d2):
            with sqlite3.connect(dbp) as dc:
                sp = pd.read_sql_query("SELECT ts_ms, taker_delta AS sp_d FROM taker_flow_and_cvd WHERE market_type='spot' ORDER BY ts_ms ASC", dc)
                pp = pd.read_sql_query("SELECT ts_ms, taker_delta AS pp_d FROM taker_flow_and_cvd WHERE market_type='perp' ORDER BY ts_ms ASC", dc)
            m = pd.merge(sp, pp, on="ts_ms").sort_values("ts_ms").reset_index(drop=True)
            div = m["sp_d"].rolling(12).sum() - m["pp_d"].rolling(12).sum()
            mu = div.rolling(72, min_periods=24).mean()
            sd = div.rolling(72, min_periods=24).std()
            z = (div - mu) / sd
            z_at_79.append((float(z.iloc[78]), float(z.iloc[79])))
        assert abs(z_at_79[0][0] - z_at_79[1][0]) < 1e-12 and abs(z_at_79[0][1] - z_at_79[1][1]) < 1e-12
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_exact_obf_type1_error_non_pooled_1x_validation_and_student_t_hac() -> None:
    # 1. Exact multivariate normal O'Brien-Fleming Type-I error verification!
    fracs = [1.0 / 3.0, 2.0 / 3.0, 1.0]
    cov = _brownian_correlation_matrix(fracs)
    plan = compute_preregistered_power_and_checkpoints(rho_asset=0.80, n_cohorts=8)
    cps = plan["reporting_checkpoints_obf"]
    assert [c["checkpoint_day"] for c in cps] == [30, 60, 90]
    assert all(c["calendar_duration_alone_sufficient"] is False for c in cps)

    fam_z = np.array([c["obf_family_z_boundary"] for c in cps], dtype=float)
    coh_z = np.array([c["obf_per_cohort_z_boundary"] for c in cps], dtype=float)
    assert fam_z[0] > fam_z[1] > fam_z[2] > 1.70
    assert coh_z[0] > coh_z[1] > coh_z[2] > 2.50

    joint_fam = 1.0 - float(multivariate_normal.cdf(fam_z, mean=np.zeros(3), cov=cov))
    joint_coh = 1.0 - float(multivariate_normal.cdf(coh_z, mean=np.zeros(3), cov=cov))
    assert abs(joint_fam - 0.05) < 2e-4, f"Family joint Type-I error must equal 0.05, got {joint_fam}"
    assert abs(joint_coh - 0.00625) < 1e-4, f"Per-cohort joint Type-I error must equal 0.00625, got {joint_coh}"
    assert 8.0 * joint_coh <= 0.0505, "Bonferroni FWER across 8 cohorts must remain <= 0.05"

    # 2. Effective sample size clamps k_eff <= raw_observations / unique_day_clusters
    neff_clamp = compute_effective_sample_size(raw_observations=5, unique_day_clusters=5, mean_assets_per_cluster=3.0, rho_asset=0.80)
    assert neff_clamp["mean_assets_per_cluster"] == 1.0
    assert neff_clamp["vif_cross_asset"] == 1.0

    # 3. Newey-West HAC uses Student-t for 5 <= n < 30 and normal for n >= 30
    rng = np.random.default_rng(7)
    ci_small = compute_newey_west_ci(rng.normal(0.0, 1.0, size=10))
    ci_large = compute_newey_west_ci(rng.normal(0.0, 1.0, size=40))
    assert ci_small["valid"] is True and ci_small["critical_value_dist"] == "student_t(df=9)"
    assert ci_small["critical_value"] > 2.20
    assert ci_large["valid"] is True and ci_large["critical_value_dist"] == "normal"

    # 4. Non-pooled 1x trade slice evaluator actively invokes bootstrap & DSR when >= 5 daily clusters!
    days = [f"2026-12-{10 + i:02d}" for i in range(8)]
    sub_tr = pd.DataFrame({"trade_id": [f"t{i}" for i in range(8)], "horizon": ["1h"] * 8})
    sub_out = pd.DataFrame(
        {
            "cluster_day_utc": days,
            "symbol": ["BTC"] * 8,
            "gross_pnl_usdt": [120.0, -40.0, 80.0, 50.0, -30.0, 90.0, 40.0, 60.0],
            "execution_cost_usdt": [14.0] * 8,
            "funding_pnl_usdt": [-1.0] * 8,
            "net_pnl_usdt": [105.0, -55.0, 65.0, 35.0, -45.0, 75.0, 25.0, 45.0],
            "target_before_stop_hit": [1, 0, 1, 1, 0, 1, 1, 1],
        }
    )
    sl = _evaluate_trade_slice(sub_tr, sub_out, rho_asset=0.80)
    assert sl["allocated_portfolio_equity_usdt"] == 30_000.0
    assert sl["max_concurrent_leverage"] == 1.0
    assert sl["statistical_tests_status"] == "COMPUTED"
    assert sl["block_bootstrap_one_sided_p_value"] is not None
    assert sl["deflated_sharpe_ratio_prob"] is not None


def test_telegram_kill_switch_single_summary_gemini_error_and_proxy_guard() -> None:
    # 1. Verify 9-field Chinese notification format
    msg = format_phase10_research_notification_zh(
        {
            "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
            "symbol": "BTC",
            "horizon": "15m",
            "observed_price": 48500.0,
            "market_bias": "LONG",
            "invalidation_price": 47900.0,
            "target_price": 49500.0,
            "expected_net_return": 0.0012,
            "external_intel_label_zh": "中性",
        }
    )
    for required_field in (
        "标的 (Instrument):",
        "观测价格 (Observed price):",
        "市场倾向 (Market bias):",
        "研究入场区间 (Research entry):",
        "失效价格 (Invalidation):",
        "目标观察位 (Target):",
        "扣费后预期净收益 (Expected net return):",
        "外界市场情报 (External intelligence):",
        "证据状态 (Evidence status):",
    ):
        assert required_field in msg

    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_tg_kill"
    try:
        cfg_iso = _make_isolated_cfg(tmp_dir)
        # Seed synthetic passing prediction & OOS gate to prove hard kill-switch STILL blocks actionable alerts!
        (cfg_iso.artifacts_dir / "backtest").mkdir(parents=True, exist_ok=True)
        (cfg_iso.artifacts_dir / "backtest" / "phase4_backtest_report.json").write_text(
            json.dumps({"per_horizon_combined_oos_gate": {"1h": {"passed_both_wf_and_untouched_holdout": True}}}),
            encoding="utf-8",
        )
        (cfg_iso.artifacts_dir / "paper").mkdir(parents=True, exist_ok=True)
        (cfg_iso.artifacts_dir / "paper" / "latest_paper_cycle_report.json").write_text(
            json.dumps(
                {
                    "latest_frozen_predictions": [
                        {
                            "prediction_id": "p_syn_1",
                            "symbol": "BTC",
                            "horizon": "1h",
                            "direction": "LONG",
                            "observed_price_okx": 50000.0,
                            "entry_zone_low": 49900.0,
                            "entry_zone_high": 50100.0,
                            "invalidation_price": 49000.0,
                            "take_profit_price": 52000.0,
                            "calibrated_prob": 0.72,
                            "net_ev_after_costs": 0.015,
                            "expected_calibration_error": 0.01,
                            "external_intel_label_zh": "中性",
                            "frozen_at_utc": "2026-12-13T07:00:00Z",
                            "model_version": "V1_TEST",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        # 2. Single consolidated daily summary MUST append EXACTLY 1 line to outbox.jsonl and emit 0 actionable alerts!
        rep_single = run_phase10_gemini_and_telegram_check(cfg_iso, force_dry_run=True, emit_summary=True)
        outbox = cfg_iso.artifacts_dir / "notifications" / "outbox.jsonl"
        lines = outbox.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1, f"Expected strictly 1 consolidated outbox message, got {len(lines)}"
        assert rep_single["telegram_notification"]["actionable_alerts_emitted"] == 0
        assert rep_single["telegram_notification"]["actionable_kill_switch_active"] is True

        # 3. Hard kill-switch blocks actionable alerts EVEN if caller passes allow_actionable_alerts=True under PROFITABILITY_NOT_PROVEN!
        p6_forced = run_phase6_notifications(cfg_iso, dry_run=True, allow_actionable_alerts=True, emit_daily_summary=False)
        assert p6_forced["actionable_alerts_emitted"] == 0
        assert p6_forced["actionable_kill_switch_active"] is True

        # 4. Gemini live API error MUST be reported as FALLBACK_DETERMINISTIC_API_ERROR (NOT CREDENTIAL_MISSING!)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake_test_key_12345"}, clear=False):
            with patch("httpx.Client.post", side_effect=RuntimeError("HTTP 503 Gemini Unavailable")):
                rep_err = run_phase10_gemini_and_telegram_check(cfg_iso, force_dry_run=True, emit_summary=False)
        assert rep_err["gemini_runtime"]["runtime_status"] == "FALLBACK_DETERMINISTIC_API_ERROR"
        assert "503" in str(rep_err["gemini_runtime"]["exact_blocker"])

        # 5. Legacy Telegram live API failure branch MUST surface TELEGRAM_LIVE_API_DELIVERY_FAILED when explicitly enabled!
        cfg_iso_tg = cfg_iso.model_copy(update={"notifications": {**cfg_iso.notifications, "telegram_enabled": True}})
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "12345:fake_tok", "TELEGRAM_CHAT_ID": "99999"}, clear=False):
            with patch("httpx.Client.post", side_effect=RuntimeError("HTTP 401 Unauthorized")):
                rep_tg_err = run_phase10_gemini_and_telegram_check(cfg_iso_tg, force_dry_run=False, emit_summary=True)
        assert rep_tg_err["telegram_notification"]["delivery_mode"] == "TELEGRAM_LIVE_API_DELIVERY_FAILED"
        assert rep_tg_err["telegram_notification"]["delivered"] is False

        # 6. install_launchagents.sh rejects '@' in HTTP_PROXY (never writes proxy credentials to plists!)
        script_txt = (PROJECT_ROOT / "scripts" / "install_launchagents.sh").read_text(encoding="utf-8")
        assert '*"@"*' in script_txt
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_network_failure_recovery_resilience() -> None:
    """Verify network outage returns structured ERROR_EXCHANGE_NETWORK in isolated temp dir, then recovers cleanly."""
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_ops_net_iso"
    try:
        cfg_iso = _make_isolated_cfg(tmp_dir)
        with patch("crypto_assistant_v1.phase9.ops_service.OkxPublicClient.get_orderbook", side_effect=RuntimeError("HTTP 502 Bad Gateway")):
            err_res = run_idempotent_paper_ops_cycle(cfg_iso, allow_live_network=True)
        assert err_res["status"] == "ERROR_EXCHANGE_NETWORK"
        assert "502" in err_res["error"]

        with patch(
            "crypto_assistant_v1.phase9.ops_service.run_paper_cycle",
            return_value={"frozen_count": 0, "reconciled_count": 0, "ledger_integrity": {"status": "PASS"}, "prospective_performance": {}},
        ):
            rec_res = run_idempotent_paper_ops_cycle(cfg_iso, allow_live_network=False)
        assert rec_res["status"].startswith("OK_")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_per_symbol_monotonic_watermark_and_cohort_lock_contention() -> None:
    """Verify cohorts.lock contention skips cleanly and per-symbol watermarks freeze asynchronously without duplicates."""
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_cohort_wm_iso"
    try:
        cfg_iso = _make_isolated_cfg(tmp_dir)
        ms_db = cfg_iso.data_dir / "phase9" / "microstructure_stream.db"
        ms_db.parent.mkdir(parents=True, exist_ok=True)
        init_phase10_microstructure_db(ms_db)

        # Insert 15m bar T0 for BTC & ETH only (SOL absent -> must NOT fabricate wall-clock bar for SOL!)
        t0 = pd.Timestamp("2026-12-13T07:00:00Z")
        t1 = pd.Timestamp("2026-12-13T07:15:00Z")
        with sqlite3.connect(ms_db) as conn:
            for sym in ("BTC", "ETH"):
                conn.execute(
                    """
                    INSERT INTO ohlcv_live (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc)
                    VALUES (?, 'swap', '15m', ?, ?, 100.0, 101.0, 99.0, 100.5, 50.0, 5000.0, '2026-12-13T07:16:00Z')
                    """,
                    (sym, int(t0.timestamp() * 1000), t0.isoformat()),
                )
            conn.commit()

        # 1. Held cohorts.lock MUST return SKIPPED_LOCK_HELD
        lock_p = cfg_iso.artifacts_dir / "phase10" / "cohorts.lock"
        with exclusive_ops_lock(lock_p) as acq:
            assert acq is True
            skip_res = run_phase10_prospective_cohort_cycle(cfg_iso, allow_live_network_catchup=False)
            assert skip_res["status"] == "SKIPPED_LOCK_HELD"

        # 2. Run 1: freezes BTC & ETH (2 * 8 * 6 = 96 forecasts); skips SOL (0 wall-clock fallback!)
        r1 = run_phase10_prospective_cohort_cycle(cfg_iso, allow_live_network_catchup=False)
        assert r1["status"] == "OK"
        assert r1["frozen_forecasts_this_cycle"] == 96
        with sqlite3.connect(cfg_iso.artifacts_dir / "phase10" / "prospective_cohorts.db") as cchk:
            cnt_by_sym = dict(cchk.execute("SELECT symbol, COUNT(*) FROM cohort_forecasts GROUP BY symbol").fetchall())
        assert cnt_by_sym == {"BTC": 48, "ETH": 48}

        # 3. Run 2 on same bars: 0 duplicates!
        r2 = run_phase10_prospective_cohort_cycle(cfg_iso, allow_live_network_catchup=False)
        assert r2["frozen_forecasts_this_cycle"] == 0

        # 4. Only ETH advances to T1 (BTC stays on T0): freezes ONLY ETH (48 forecasts), NOT BTC!
        with sqlite3.connect(ms_db) as conn:
            conn.execute(
                """
                INSERT INTO ohlcv_live (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                    open, high, low, close, volume, vol_quote, ingested_at_utc)
                VALUES ('ETH', 'swap', '15m', ?, ?, 100.5, 101.5, 99.5, 101.0, 50.0, 5000.0, '2026-12-13T07:31:00Z')
                """,
                (int(t1.timestamp() * 1000), t1.isoformat()),
            )
            conn.commit()
        r3 = run_phase10_prospective_cohort_cycle(cfg_iso, allow_live_network_catchup=False)
        assert r3["frozen_forecasts_this_cycle"] == 48
        with sqlite3.connect(cfg_iso.artifacts_dir / "phase10" / "prospective_cohorts.db") as cchk:
            cnt_by_sym2 = dict(cchk.execute("SELECT symbol, COUNT(*) FROM cohort_forecasts GROUP BY symbol").fetchall())
        assert cnt_by_sym2 == {"BTC": 48, "ETH": 96}
        assert r3["ledger_integrity"]["status"] == "PASS"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_verify_integrity_catches_direct_sqlite_numeric_pnl_tampering() -> None:
    """Verify ProspectiveCohortLedger.verify_integrity() catches direct SQLite numeric PnL/column tampering."""
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_num_tamper_iso"
    try:
        ledger = ProspectiveCohortLedger(tmp_dir)
        ledger.freeze_forecast(
            {
                "forecast_id": "fc_num_1",
                "frozen_at_utc": "2026-12-13T07:00:00Z",
                "resolve_after_utc": "2026-12-13T07:15:00Z",
                "bar_close_utc": "2026-12-13T07:00:00Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                "symbol": "BTC",
                "horizon": "15m",
                "observed_price": 50000.0,
                "market_bias": "LONG",
                "p_up_forecast": 0.56,
                "eligible_trade_signal": 1,
                "data_status": "READY",
            }
        )
        ledger.freeze_simulated_trade(
            {
                "trade_id": "tr_num_1",
                "forecast_id": "fc_num_1",
                "frozen_at_utc": "2026-12-13T07:00:00Z",
                "resolve_after_utc": "2026-12-13T07:15:00Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                "symbol": "BTC",
                "horizon": "15m",
                "side": "LONG",
                "entry_price": 50000.0,
                "invalidation_price": 49000.0,
                "target_price": 52000.0,
                "expected_net_return": 0.001,
                "notional_usdt": 10000.0,
            }
        )
        ledger.record_outcome(
            {
                "outcome_id": "out_num_1",
                "record_kind": "SIMULATED_TRADE",
                "ref_id": "tr_num_1",
                "settled_at_utc": "2026-12-13T07:16:00Z",
                "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                "symbol": "BTC",
                "horizon": "15m",
                "cluster_day_utc": "2026-12-13",
                "entry_price": 50000.0,
                "maturity_price": 49500.0,
                "exit_reason": "HORIZON_EXPIRED",
                "directional_correct": 0,
                "brier_error": 0.3136,
                "log_loss_val": 0.820981,
                "target_before_stop_hit": None,
                "gross_pnl_usdt": -100.0,
                "execution_cost_usdt": 14.0,
                "funding_pnl_usdt": 0.0,
                "net_pnl_usdt": -114.0,
            }
        )
        assert ledger.verify_integrity()["status"] == "PASS"

        # Simulate hostile attacker dropping trigger, forging SQLite net_pnl_usdt, and re-creating trigger
        with sqlite3.connect(ledger.db_path) as conn:
            conn.execute("DROP TRIGGER prevent_cohort_outcomes_update")
            conn.execute("UPDATE cohort_outcomes SET net_pnl_usdt = 99999.0 WHERE outcome_id = 'out_num_1'")
            conn.execute(
                """
                CREATE TRIGGER prevent_cohort_outcomes_update
                BEFORE UPDATE ON cohort_outcomes
                BEGIN SELECT RAISE(ABORT, 'cohort_outcomes is immutable'); END;
                """
            )
            conn.commit()
        bad = ledger.verify_integrity()
        assert bad["status"] == "FAIL"
        assert any("column_payload_mismatch:net_pnl_usdt" in e for e in bad["errors"])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_sleep_catchup_15m_final_bar_gap_88s_and_vol_quote_preservation() -> None:
    """Verify allow_live_network_catchup=True recovers 15m missing-final-bar (last_gap=88s > 60s) and preserves OKX vol_quote."""
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase10" / "_pytest_catchup_15m_iso"
    try:
        cfg_iso = _make_isolated_cfg(tmp_dir)
        ledger = ProspectiveCohortLedger(cfg_iso.artifacts_dir / "phase10")
        # Live non-zero seconds timestamp: 08:08:28Z -> resolve_after 08:23:28Z
        ledger.freeze_forecast(
            {
                "forecast_id": "fc_gap_88s",
                "frozen_at_utc": "2026-12-13T08:08:28Z",
                "resolve_after_utc": "2026-12-13T08:23:28Z",
                "bar_close_utc": "2026-12-13T08:00:00Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                "symbol": "BTC",
                "horizon": "15m",
                "observed_price": 50000.0,
                "market_bias": "LONG",
                "p_up_forecast": 0.56,
                "eligible_trade_signal": 1,
                "data_status": "READY",
            }
        )
        ledger.freeze_simulated_trade(
            {
                "trade_id": "tr_gap_88s",
                "forecast_id": "fc_gap_88s",
                "frozen_at_utc": "2026-12-13T08:08:28Z",
                "resolve_after_utc": "2026-12-13T08:23:28Z",
                "cluster_day_utc": "2026-12-13",
                "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                "symbol": "BTC",
                "horizon": "15m",
                "side": "LONG",
                "entry_price": 50000.0,
                "invalidation_price": 49000.0,
                "target_price": 52000.0,
                "expected_net_return": 0.001,
                "notional_usdt": 10000.0,
            }
        )
        ms_tmp = tmp_dir / "ms.db"
        init_phase10_microstructure_db(ms_tmp)
        with sqlite3.connect(ms_tmp) as mconn:
            # Seed 13 bars (08:09..08:21; bar_close up to 08:22:00 -> last_gap = 88s, have_bars=13 >= 12)
            for m_i in range(13):
                ts_b = pd.Timestamp("2026-12-13T08:09:00Z") + pd.Timedelta(minutes=m_i)
                mconn.execute(
                    """
                    INSERT INTO ohlcv_live (symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc)
                    VALUES ('BTC', 'swap', '1m', ?, ?, 50000.0, 50100.0, 49900.0, 50050.0, 2000.0, 1000000.0, '2026-12-13T08:22:05Z')
                    """,
                    (int(ts_b.timestamp() * 1000), ts_b.isoformat()),
                )
            mconn.commit()

            # Mock OKX history-candles response directly to verify BOTH catch-up trigger AND r[7] vol_quote extraction!
            ts_miss = int(pd.Timestamp("2026-12-13T08:22:00Z").timestamp() * 1000)
            fake_batch = [[str(ts_miss), "50050.0", "50200.0", "49950.0", "50150.0", "3000.0", "30.0", "1504500.0", "1"]]
            with patch("crypto_assistant_v1.data.okx_client.OkxPublicClient.get", return_value=fake_batch):
                # Direct unit check of _fetch_okx_historical_1m_window preserving OKX r[7] vol_quote!
                from crypto_assistant_v1.data.okx_client import OkxPublicClient

                with OkxPublicClient(min_interval_seconds=0.0) as okx:
                    df_h = _fetch_okx_historical_1m_window(
                        okx,
                        "BTC-USDT-SWAP",
                        pd.Timestamp("2026-12-13T08:21:00Z"),
                        pd.Timestamp("2026-12-13T08:23:28Z"),
                    )
                assert len(df_h) == 1 and abs(float(df_h["vol_quote"].iloc[0]) - 1_504_500.0) < 1e-6

                # End-to-end _reconcile_cohort_outcomes with allow_live_network_catchup=True after 2h sleep!
                rec = _reconcile_cohort_outcomes(
                    ledger,
                    mconn,
                    pd.Timestamp("2026-12-13T10:30:00Z"),
                    cfg=cfg_iso,
                    allow_live_network_catchup=True,
                    funding_history_override={"BTC": []},
                )
            assert rec["sleep_catchup_bars_fetched"] == 1
            assert rec["reconciled_forecasts"] == 1
            assert rec["reconciled_trades"] == 1
            saved_vq = mconn.execute(
                "SELECT vol_quote FROM ohlcv_live WHERE symbol='BTC' AND timeframe='1m' AND ts_ms=?", (ts_miss,)
            ).fetchone()[0]
            assert abs(float(saved_vq) - 1_504_500.0) < 1e-6
        assert ledger.verify_integrity()["status"] == "PASS"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
