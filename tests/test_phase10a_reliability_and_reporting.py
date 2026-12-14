"""Phase 10A comprehensive isolated regression tests covering all 8 repair workstreams.

Every test operates strictly inside isolated workspace temp directories and NEVER mutates
live production ledgers, models, or LaunchAgents.
"""

from __future__ import annotations

import hashlib
import json
import plistlib
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

from crypto_assistant_v1.config import AppConfig, format_utc, load_config
from crypto_assistant_v1.intelligence.gemini_review import review_intelligence_with_gemini
from crypto_assistant_v1.intelligence.pipeline import (
    check_local_intelligence_freshness,
    classify_freshness,
    deduplicate_and_stamp_events,
    evaluate_intelligence_freshness,
)
from crypto_assistant_v1.notifications.formatter import format_signal_message_zh
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.phase10.microstructure_extended import (
    _check_cohort_g_orderbook_freshness,
    _connect_ms_db,
    collect_synchronized_orderbook_refresh,
    init_phase10_microstructure_db,
)
from crypto_assistant_v1.phase10.prospective_cohorts import (
    PROSPECTIVE_COHORT_SPECS,
    _evaluate_cohort_signals_for_symbol,
)
from crypto_assistant_v1.phase10a.dynamic_reporting import run_dynamic_performance_refresh
from crypto_assistant_v1.phase10a.ops_reconciliation import (
    CRYPTO_LAUNCHAGENT_LABELS,
    reconcile_historical_ops_incidents,
    reconcile_launchagents_and_credentials,
)
from crypto_assistant_v1.phase10a.portfolio_accounting import compute_v1_capital_constrained_accounting
from crypto_assistant_v1.phase10a.probability_contract import (
    PROBABILITY_CONTRACT_VERSION,
    HistoricalCorrectionAnnotationLedger,
    audit_v1_probability_contract,
    build_probability_contract,
    normalize_v1_prediction_record,
)
from crypto_assistant_v1.rwa.cybersecurity import classify_us_equity_session, run_scheduled_rwa_refresh
from crypto_assistant_v1.safety import PROJECT_ROOT


def _make_iso_cfg(name: str) -> tuple[Path, AppConfig]:
    base = load_config()
    root = PROJECT_ROOT / "artifacts" / "phase10a" / f"_pytest_{name}"
    if root.exists():
        shutil.rmtree(root)
    (root / "data").mkdir(parents=True, exist_ok=True)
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


# ---------------------------------------------------------------------------
# 1. External Intelligence Freshness & Stale-Label Suppression
# ---------------------------------------------------------------------------


def test_intelligence_source_specific_thresholds_and_stale_suppression() -> None:
    root, cfg = _make_iso_cfg("intel_fresh")
    try:
        ref_now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)

        # Source-specific thresholds: CoinDesk (breaking=6h, max=12h) vs SEC (breaking=24h, max=168h)
        ts_10h_ago = ref_now - timedelta(hours=10)
        ts_30h_ago = ref_now - timedelta(hours=30)
        ts_future = ref_now + timedelta(hours=2)

        assert classify_freshness(ts_10h_ago, ref_now, feed_id="coindesk")[0] == "RECENT_NEW"
        assert classify_freshness(ts_30h_ago, ref_now, feed_id="coindesk")[0] == "STALE_OLD"
        assert classify_freshness(ts_30h_ago, ref_now, feed_id="sec_press")[0] == "RECENT_NEW"
        assert classify_freshness(ts_future, ref_now, feed_id="coindesk")[0] == "FUTURE_TIMESTAMP_REJECTED"

        raw = [
            {
                "source": "CoinDesk",
                "feed_id": "coindesk",
                "category": "crypto_market",
                "title": "Fresh BTC ETF flow update",
                "summary": "BTC inflows resume",
                "url": "https://example.com/fresh1",
                "published_at_utc": format_utc(ref_now - timedelta(hours=1)),
                "timestamp_verified": True,
            },
            {
                "source": "CoinDesk",
                "feed_id": "coindesk",
                "category": "crypto_market",
                "title": "Old 40h news",
                "summary": "Stale bearish headline",
                "url": "https://example.com/old1",
                "published_at_utc": format_utc(ref_now - timedelta(hours=40)),
                "timestamp_verified": True,
            },
            {
                "source": "CoinDesk",
                "feed_id": "coindesk",
                "category": "crypto_market",
                "title": "Future fabricated timestamp",
                "summary": "Must be rejected",
                "url": "https://example.com/future1",
                "published_at_utc": format_utc(ts_future),
                "timestamp_verified": True,
            },
        ]
        deduped, stats = deduplicate_and_stamp_events(
            raw,
            reference_utc=ref_now,
            seen_index_path=cfg.data_dir / "intelligence" / "seen.json",
            use_source_specific_thresholds=True,
        )
        assert stats["deduped_items"] == 3
        assert stats["unverified_or_future_ts"] == 1
        assert sum(1 for e in deduped if e["freshness"] == "FUTURE_TIMESTAMP_REJECTED") == 1
        assert all("observed_at_utc" in e for e in deduped)
        by_title = {e["title"]: e for e in deduped}
        assert by_title["Fresh BTC ETF flow update"]["freshness"] == "BREAKING_NEW"
        assert by_title["Old 40h news"]["freshness"] == "STALE_OLD"
        assert by_title["Future fabricated timestamp"]["timestamp_verified"] is False

        # Gemini review must NEVER emit 利好/利空 when freshness is STALE or UNKNOWN
        rev_stale = review_intelligence_with_gemini(deduped, {}, overall_freshness_status="STALE")
        assert rev_stale["sentiment_label_zh"] == "STALE"
        assert rev_stale["sentiment_score"] is None

        rev_unk = review_intelligence_with_gemini([], {}, overall_freshness_status="UNKNOWN")
        assert rev_unk["sentiment_label_zh"] == "UNKNOWN"
        assert rev_unk["sentiment_score"] is None

        # Evaluate overall freshness when all feeds failed -> UNKNOWN
        fa_unk = evaluate_intelligence_freshness(
            events=[],
            macro_snapshot={},
            fetch_log=[{"source": "coindesk_rss", "ok": False}],
            reference_utc=ref_now,
        )
        assert fa_unk["overall_status"] == "UNKNOWN"

        # Fail-closed consumer gate: 14-hour-old "利空" MUST degrade to "STALE", never reuse "利空"!
        intel_dir = cfg.data_dir / "intelligence"
        intel_dir.mkdir(parents=True, exist_ok=True)
        (intel_dir / "intelligence_report.json").write_text(
            json.dumps(
                {
                    "collected_at_utc": format_utc(ref_now - timedelta(hours=14)),
                    "freshness_status": "FRESH",
                    "gemini_review": {"sentiment_label_zh": "利空"},
                }
            ),
            encoding="utf-8",
        )
        chk_stale = check_local_intelligence_freshness(cfg, max_report_age_seconds=7200.0, now_utc=ref_now)
        assert chk_stale["intel_status"] == "STALE"
        assert chk_stale["effective_label_zh"] == "STALE"
        assert chk_stale["stale_label_suppressed"] is True

        # Formatter must preserve STALE and UNKNOWN explicitly (never overwrite to 中性!)
        base_pred = {
            "symbol": "BTC",
            "observed_price_okx": 92000.0,
            "direction": "NO_ACTION",
            "entry_zone_low": 91900.0,
            "entry_zone_high": 92100.0,
            "invalidation_price": 90000.0,
            "take_profit_price": 94000.0,
            "horizon": "12h",
            "calibrated_prob": 0.48,
            "net_ev_after_costs": -0.001,
            "external_intel_label_zh": "STALE",
            "frozen_at_utc": "2026-12-14T12:00:00Z",
            "rationale": {"p_up_calibrated": 0.52, "decision_best_side": "SHORT"},
        }
        msg_stale = format_signal_message_zh(base_pred)
        assert "外界消息: STALE" in msg_stale
        assert "外界消息: 中性" not in msg_stale
        msg_unk = format_signal_message_zh({**base_pred, "external_intel_label_zh": "UNKNOWN"})
        assert "外界消息: UNKNOWN" in msg_unk
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 2. Isolated SOXL & RWA US Equity Session Classification & Refresh
# ---------------------------------------------------------------------------


def test_rwa_us_session_classifier_and_isolated_refresh() -> None:
    # Regular session: Mon 2026-12-14 16:00 UTC = 11:00 EST
    s_reg = classify_us_equity_session(datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc))
    assert s_reg["session_status"] == "REGULAR_TRADING"
    assert s_reg["basis_regime_label"] == "CONTEMPORANEOUS_REGULAR_SESSION"

    # Pre-market: Mon 2026-12-14 13:00 UTC = 08:00 EST
    s_pre = classify_us_equity_session(datetime(2026, 12, 14, 13, 0, tzinfo=timezone.utc))
    assert s_pre["session_status"] == "PRE_MARKET_EXTENDED"
    assert s_pre["basis_regime_label"] == "EXTENDED_HOURS_REFERENCE"

    # After-hours: Mon 2026-12-14 22:00 UTC = 17:00 EST
    s_ah = classify_us_equity_session(datetime(2026, 12, 14, 22, 0, tzinfo=timezone.utc))
    assert s_ah["session_status"] == "AFTER_HOURS_EXTENDED"

    # Overnight closed: Tue 2026-12-15 03:00 UTC = Mon 22:00 EST
    s_ov = classify_us_equity_session(datetime(2026, 12, 15, 3, 0, tzinfo=timezone.utc))
    assert s_ov["session_status"] == "WEEKDAY_OVERNIGHT_CLOSED"
    assert s_ov["basis_regime_label"] == "CLOSED_MARKET_DRIFT"

    # Weekend closed: Sun 2026-12-13 15:00 UTC
    s_wk = classify_us_equity_session(datetime(2026, 12, 13, 15, 0, tzinfo=timezone.utc))
    assert s_wk["session_status"] == "WEEKEND_CLOSED"

    # US Holiday closed: Fri 2026-12-25 16:00 UTC (Christmas Day)
    s_hol = classify_us_equity_session(datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc))
    assert s_hol["session_status"] == "US_HOLIDAY_CLOSED"
    assert s_hol["is_us_holiday"] is True

    # End-to-end mocked isolated scheduled refresh for all 5 tickers (SOXL + 4 cyber)
    root, cfg = _make_iso_cfg("rwa_refresh")
    try:
        mock_okx_snap = {
            "inst_id": "SOXL-USDT-SWAP",
            "last": 45.20,
            "bid": 45.18,
            "ask": 45.22,
            "mid": 45.20,
            "spread_bps": 8.85,
            "vol_24h_ccy": 500_000.0,
            "vol_24h_usd_est": 22_600_000.0,
            "mark_price": 45.21,
            "index_price": 45.10,
            "funding_rate_current": 0.0001,
            "open_interest": {"oi_ccy": 120_000.0, "oi_usd": 5_424_000.0},
            "liquidity_top20": {"bid_depth_usd": 450_000.0, "ask_depth_usd": 470_000.0},
            "raw_ticker": {"last": "45.20", "ts": "1797264000000"},
            "observed_at_utc": "2026-12-14T16:00:00Z",
        }
        mock_eq_df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-14"], utc=True),
                "effective_available_utc": pd.to_datetime(
                    ["2026-12-10T21:30:00Z", "2026-12-11T21:30:00Z", "2026-12-14T21:30:00Z"], utc=True
                ),
                "open": [44.0, 44.5, 45.0],
                "high": [45.0, 45.5, 45.5],
                "low": [43.5, 44.0, 44.8],
                "close": [44.2, 44.8, 45.0],
                "volume": [1e7, 1.1e7, 1.2e7],
            }
        )
        with (
            patch("crypto_assistant_v1.rwa.cybersecurity.OkxPublicClient.get_instruments", return_value=[]),
            patch("crypto_assistant_v1.rwa.cybersecurity._fetch_okx_rwa_perp_microstructure", return_value=mock_okx_snap),
            patch("crypto_assistant_v1.rwa.cybersecurity.ExternalIntelligenceFetcher.fetch_yahoo_daily", return_value=mock_eq_df),
            patch("crypto_assistant_v1.rwa.cybersecurity.ExternalIntelligenceFetcher.fetch_rss_feed", return_value=[]),
        ):
            rep = run_scheduled_rwa_refresh(cfg, refresh_1h_bars=False)

        assert rep["status"] == "OK"
        assert rep["isolation_guarantees"]["strictly_isolated_from_core_btc_eth_sol"] is True
        assert rep["isolation_guarantees"]["soxl_profitability_validated"] is False
        assert rep["instruments_refreshed"] == 5
        assert set(rep["cybersecurity_rwa_module"]["instruments"].keys()) == {"CRWD", "PANW", "OKTA", "NET"}
        assert "okx_swap_last_vs_us_close_bps" in rep["separate_soxl_module"]["soxl_data"]
        assert (cfg.artifacts_dir / "rwa" / "rwa_live_refresh_report.json").is_file()
        assert (cfg.data_dir / "rwa" / "rwa_refresh_history.jsonl").is_file()
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 3. Cohort G Timing Repair, Lock Contention, SQLite WAL & 180s Preservation
# ---------------------------------------------------------------------------


def _seed_orderbook_rows(db_path: Path, symbols: tuple[str, ...], base_dt: datetime, n: int = 5) -> None:
    """Insert orderbook snapshots via INSERT OR IGNORE relying strictly on SQLite UNIQUE(symbol, exchange_ts_ms)."""
    with _connect_ms_db(db_path) as conn:
        for sym in symbols:
            for i in range(n):
                ts = base_dt - timedelta(seconds=(n - 1 - i) * 4)
                ts_ms = int(ts.timestamp() * 1000)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO orderbook_snapshots (
                        snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                        best_bid, best_ask, mid_price, spread_bps,
                        bid_notional_top10_usdt, ask_notional_top10_usdt,
                        top5_imbalance, top10_imbalance, top20_imbalance,
                        imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                    ) VALUES (?, ?, ?, ?, 1.0, 100.0, 100.1, 100.05, 10.0, 1e5, 1e5, 0.4, 0.4, 0.4, 1, ?, '{}')
                    """,
                    (format_utc(ts), ts_ms, sym, f"{sym}-USDT-SWAP", i + 1),
                )
        conn.commit()


def test_cohort_g_sync_refresh_contention_and_180s_preservation() -> None:
    # 1. Verify preregistered Cohort G 180s threshold & 4-snapshot rule are UNCHANGED
    cg_spec = next(c for c in PROSPECTIVE_COHORT_SPECS if c["cohort_id"] == "COHORT_G_PERSISTENT_OB_IMBALANCE")
    assert cg_spec["entry_conditions"]["max_snapshot_age_seconds"] == 180
    assert cg_spec["entry_conditions"]["min_consecutive_snapshots"] == 4

    root, cfg = _make_iso_cfg("cohort_g_sync")
    try:
        db_path = cfg.data_dir / "phase9" / "microstructure_stream.db"
        init_phase10_microstructure_db(db_path)
        syms = tuple(cfg.core_instruments.keys())
        now = datetime.now(timezone.utc)

        # Case A: Already fresh (<= 60s, >= 4 snapshots) -> 0 extra HTTP requests!
        _seed_orderbook_rows(db_path, syms, now - timedelta(seconds=10), n=5)
        res_reuse = collect_synchronized_orderbook_refresh(cfg, db_path=db_path)
        assert res_reuse["status"] == "ALREADY_FRESH_REUSED"
        assert res_reuse["telemetry"]["okx_http_requests"] == 0

        # Case B: Stale orderbook (250s old) -> triggers lightweight L2-only burst & Cohort G rejects if >180s
        db_stale = cfg.data_dir / "phase9" / "microstructure_stale.db"
        init_phase10_microstructure_db(db_stale)
        _seed_orderbook_rows(db_stale, syms, now - timedelta(seconds=250), n=5)

        # Confirm Cohort G itself STILL rejects >180s books!
        with _connect_ms_db(db_stale) as conn:
            # Seed minimal 15m OHLCV so _evaluate_cohort_signals_for_symbol reaches Cohort G
            for i in range(5):
                tbar = now - timedelta(minutes=15 * (5 - i))
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ohlcv_live (
                        symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc
                    ) VALUES ('BTC', 'swap', '15m', ?, ?, 90000, 90100, 89900, 90050, 100, 9000000, ?)
                    """,
                    (int(tbar.timestamp() * 1000), format_utc(tbar), format_utc(now)),
                )
            conn.commit()
            _, _, _, evs = _evaluate_cohort_signals_for_symbol("BTC", conn, pd.Timestamp(now))
            assert evs["COHORT_G_PERSISTENT_OB_IMBALANCE"]["data_status"] == "STALE_BOOK_SKIPPED"

        called_kwargs: list[dict[str, Any]] = []

        def _fake_burst(**kwargs: Any) -> dict[str, Any]:
            called_kwargs.append(kwargs)
            _seed_orderbook_rows(kwargs["db_path"], syms, datetime.now(timezone.utc), n=6)
            return {
                "status": "OK",
                "inserted_this_cycle": {"orderbook_snapshots": 18},
                "telemetry": {"wall_seconds": 0.2, "cpu_utilization_pct": 5.0, "okx_http_requests": 18, "okx_rate_limit_429_count": 0},
                "errors": [],
            }

        with patch("crypto_assistant_v1.phase10.microstructure_extended.collect_phase10_full_microstructure_cycle", side_effect=_fake_burst):
            res_sync = collect_synchronized_orderbook_refresh(cfg, db_path=db_stale)

        assert res_sync["status"] == "SYNC_BURST_OK"
        assert res_sync["post_check"]["all_fresh"] is True
        assert called_kwargs[-1]["collect_ohlcv_all_tfs"] is False
        assert called_kwargs[-1]["collect_derivatives_and_liqs"] is False
        assert (cfg.artifacts_dir / "phase10a" / "cohort_g_sync_telemetry.jsonl").is_file()

        # Case C: Lock contention recovery + SQLite concurrent WAL reader/writer stress (0 lock errors, 0 duplicates)
        db_conc = cfg.data_dir / "phase9" / "microstructure_conc.db"
        init_phase10_microstructure_db(db_conc)
        _seed_orderbook_rows(db_conc, syms, now - timedelta(seconds=250), n=5)
        attempt_counter = {"n": 0}

        def _contended_burst(**kwargs: Any) -> dict[str, Any]:
            attempt_counter["n"] += 1
            if attempt_counter["n"] == 1:
                # Simulate marketdata holding lock while committing fresh snapshots
                _seed_orderbook_rows(kwargs["db_path"], syms, datetime.now(timezone.utc), n=6)
                return {"status": "SKIPPED_LOCK_HELD"}
            return {"status": "OK", "inserted_this_cycle": {}, "telemetry": {}, "errors": []}

        with patch("crypto_assistant_v1.phase10.microstructure_extended.collect_phase10_full_microstructure_cycle", side_effect=_contended_burst):
            res_wait = collect_synchronized_orderbook_refresh(cfg, db_path=db_conc, lock_wait_timeout_seconds=5.0)
        assert res_wait["status"] == "ALREADY_FRESH_AFTER_LOCK_WAIT"
        assert res_wait["telemetry"]["okx_http_requests"] == 0

        # Concurrent WAL read/write stress test + duplicate prevention
        sql_errors: list[str] = []

        def _reader() -> None:
            for _ in range(15):
                try:
                    _check_cohort_g_orderbook_freshness(db_conc, syms, max_allowed_age_seconds=180.0)
                except Exception as exc:
                    sql_errors.append(str(exc))

        def _writer() -> None:
            fixed_ts = datetime.now(timezone.utc).replace(microsecond=0)
            for _ in range(5):
                try:
                    # Repeatedly write identical timestamps to prove UNIQUE(symbol, snapshot_ts_ms) deduplication!
                    _seed_orderbook_rows(db_conc, syms, fixed_ts, n=4)
                except Exception as exc:
                    sql_errors.append(str(exc))

        threads = [threading.Thread(target=_reader), threading.Thread(target=_reader), threading.Thread(target=_writer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sql_errors == []
        with _connect_ms_db(db_conc) as conn:
            dups = conn.execute(
                "SELECT COUNT(*) FROM (SELECT symbol, exchange_ts_ms, COUNT(*) c FROM orderbook_snapshots GROUP BY symbol, exchange_ts_ms HAVING c > 1)"
            ).fetchone()[0]
            assert dups == 0
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 4. Probability Reporting Contract v2 & Append-Only Legacy Annotations
# ---------------------------------------------------------------------------


def test_probability_contract_and_immutable_legacy_annotations() -> None:
    root, cfg = _make_iso_cfg("prob_contract")
    try:
        # Explicit separation when best_ev_side contradicts p_up > 0.5
        c = build_probability_contract(
            p_up=0.532,
            best_ev_side="SHORT",
            actionable_decision="NO_ACTION",
            legacy_calibrated_prob=0.468,
        )
        assert c["contract_version"] == PROBABILITY_CONTRACT_VERSION
        assert c["p_up"] == pytest.approx(0.532, abs=1e-6)
        assert c["p_down"] == pytest.approx(0.468, abs=1e-6)
        assert c["probability_implied_direction"] == "UP"
        assert c["best_ev_side"] == "SHORT"
        assert c["best_side_probability"] == pytest.approx(0.468, abs=1e-6)
        assert c["actionable_decision"] == "NO_ACTION"
        assert c["best_ev_side_contradicts_p_up"] is True
        assert c["legacy_calibrated_prob_is_not_p_up"] is True

        # Seed isolated paper ledger with 2 legacy pre-fix rows (no decision_best_side) + 1 native v2 row
        paper_dir = cfg.artifacts_dir / "paper"
        ledger = ProspectivePaperLedger(paper_dir)
        # Legacy row 1: net_ev_short > net_ev_long, calibrated_prob wrongly stored p_up=0.47
        p_leg1 = ledger.freeze_prediction(
            {
                "frozen_at_utc": "2026-12-13T05:23:41Z",
                "resolve_after_utc": "2026-12-13T17:23:41Z",
                "symbol": "BTC",
                "horizon": "12h",
                "model_version": "crypto_v1_sim_iso",
                "model_sha256": "a" * 64,
                "observed_price_okx": 90000.0,
                "verified_price_binance": 90001.0,
                "verified_price_bybit": 89999.0,
                "direction": "NO_ACTION",
                "calibrated_prob": 0.47,
                "net_ev_after_costs": -0.0005,
                "entry_zone_low": 89910.0,
                "entry_zone_high": 90090.0,
                "invalidation_price": 91000.0,
                "take_profit_price": 88000.0,
                "external_intel_label_zh": "利空",
                "data_quality_status": "PASS",
                "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                "rationale": {"p_up_calibrated": 0.47, "net_ev_long": -0.002, "net_ev_short": -0.0005},
            },
            allow_backdated=True,
        )
        # Native v2 row
        v2_contract = build_probability_contract(0.42, "SHORT", "SHORT", 0.58)
        p_v2 = ledger.freeze_prediction(
            {
                "frozen_at_utc": "2026-12-14T05:00:00Z",
                "resolve_after_utc": "2026-12-14T17:00:00Z",
                "symbol": "ETH",
                "horizon": "12h",
                "model_version": "crypto_v1_sim_iso",
                "model_sha256": "a" * 64,
                "observed_price_okx": 3100.0,
                "verified_price_binance": 3100.1,
                "verified_price_bybit": 3099.9,
                "direction": "SHORT",
                "calibrated_prob": 0.58,
                "net_ev_after_costs": 0.0021,
                "entry_zone_low": 3096.9,
                "entry_zone_high": 3103.1,
                "invalidation_price": 3180.0,
                "take_profit_price": 2980.0,
                "external_intel_label_zh": "中性",
                "data_quality_status": "PASS",
                "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                "rationale": {
                    "decision_best_side": "SHORT",
                    "p_up_calibrated": 0.42,
                    "probability_contract": v2_contract,
                    "net_ev_long": -0.004,
                    "net_ev_short": 0.0021,
                },
            },
            allow_backdated=True,
        )
        # Also test synthetic v1_test exclusion annotation without modifying immutable ledger
        ledger.freeze_prediction(
            {
                "frozen_at_utc": "2026-12-14T05:05:00Z",
                "resolve_after_utc": "2026-12-14T17:05:00Z",
                "symbol": "SOL",
                "horizon": "12h",
                "model_version": "v1_test",
                "model_sha256": "c" * 64,
                "observed_price_okx": 100.0,
                "verified_price_binance": 100.0,
                "verified_price_bybit": 100.0,
                "direction": "SHORT",
                "calibrated_prob": 0.6,
                "net_ev_after_costs": 0.003,
                "entry_zone_low": 99.9,
                "entry_zone_high": 100.1,
                "invalidation_price": 104.0,
                "take_profit_price": 96.0,
                "external_intel_label_zh": "中性",
                "data_quality_status": "PASS",
                "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                "rationale": {"decision_best_side": "SHORT", "p_up_calibrated": 0.4},
            },
            allow_backdated=True,
        )

        db_path = paper_dir / "paper_ledger.db"
        sha_before = hashlib.sha256(db_path.read_bytes()).hexdigest()

        # Run audit twice -> idempotent, zero mutation of historical ledger!
        aud1 = audit_v1_probability_contract(cfg)
        aud2 = audit_v1_probability_contract(cfg)
        sha_after = hashlib.sha256(db_path.read_bytes()).hexdigest()

        assert sha_before == sha_after
        assert aud1["historical_records_mutated"] == 0
        assert aud1["calibrated_prob_labeled_as_p_up"] is False
        assert aud1["annotation_ledger"]["status"] == "PASS"
        assert aud1["annotation_ledger"]["legacy_records_detected"] == 1
        assert aud1["annotation_ledger"]["synthetic_test_exclusions_detected"] == 1
        assert aud1["annotation_ledger"]["annotated_total"] == 2
        assert aud1["excluded_synthetic_test_predictions_count"] == 1
        assert aud2["annotation_ledger"]["newly_appended"] == 0
        assert aud1["compatibility_sources"]["APPEND_ONLY_CORRECTION_ANNOTATION"] == 1
        assert aud1["compatibility_sources"]["NATIVE_V2"] == 1
        perf = ledger.summarize_prospective_performance()
        assert perf["total_frozen_predictions"] == 2
        assert perf["excluded_synthetic_test_predictions"] == 1

        # Verify legacy record corrected via overlay to best_ev_side=SHORT, p_down=0.53, best_side_prob=0.53
        ann_ledger = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a")
        norm_leg1 = normalize_v1_prediction_record(p_leg1, ann_ledger.load_by_prediction_id())
        assert norm_leg1["p_up"] == pytest.approx(0.47, abs=1e-4)
        assert norm_leg1["p_down"] == pytest.approx(0.53, abs=1e-4)
        assert norm_leg1["best_ev_side"] == "SHORT"
        assert norm_leg1["best_side_probability"] == pytest.approx(0.53, abs=1e-4)
        assert norm_leg1["probability_contract"]["legacy_mismatch_detected"] is True

        # Tamper detection on annotation JSONL
        ann_txt = ann_ledger.annotations_jsonl.read_text(encoding="utf-8")
        ann_ledger.annotations_jsonl.write_text(ann_txt.replace("0.53", "0.99", 1), encoding="utf-8")
        assert ann_ledger.verify_integrity(paper_db_path=db_path)["status"] == "FAIL"

        # Formatter explicitly distinguishes p_up vs p_down vs best_side_probability
        msg = format_signal_message_zh(p_v2)
        assert "p_up=42.0%" in msg
        assert "p_down=58.0%" in msg
        assert "最高EV侧=SHORT(58.0%)" in msg
        assert "概率偏向=DOWN" in msg
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 5. Capital-Constrained Portfolio Accounting (Overlapping vs Non-Overlapping)
# ---------------------------------------------------------------------------


def test_capital_constrained_portfolio_accounting_overlapping_shorts() -> None:
    root, cfg = _make_iso_cfg("portfolio_acct")
    try:
        paper_dir = cfg.artifacts_dir / "paper"
        ledger = ProspectivePaperLedger(paper_dir)

        # Create 5 overlapping BTC 12h SHORT signals spaced 15m apart starting 00:00Z
        t0 = datetime(2026, 12, 13, 0, 0, 0, tzinfo=timezone.utc)
        for i in range(5):
            f_dt = t0 + timedelta(minutes=15 * i)
            r_dt = f_dt + timedelta(hours=12)
            pred = ledger.freeze_prediction(
                {
                    "frozen_at_utc": format_utc(f_dt),
                    "resolve_after_utc": format_utc(r_dt),
                    "symbol": "BTC",
                    "horizon": "12h",
                    "model_version": "crypto_v1_sim_iso",
                    "model_sha256": "b" * 64,
                    "observed_price_okx": 100.0,
                    "verified_price_binance": 100.0,
                    "verified_price_bybit": 100.0,
                    "direction": "SHORT",
                    "calibrated_prob": 0.56,
                    "net_ev_after_costs": 0.002,
                    "entry_zone_low": 99.9,
                    "entry_zone_high": 100.1,
                    "invalidation_price": 104.0,
                    "take_profit_price": 98.0,
                    "external_intel_label_zh": "中性",
                    "data_quality_status": "PASS",
                    "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                    "rationale": {"decision_best_side": "SHORT", "p_up_calibrated": 0.44},
                },
                allow_backdated=True,
            )
            ledger.record_outcome(
                {
                    "prediction_id": pred["prediction_id"],
                    "reconciled_at_utc": format_utc(r_dt + timedelta(minutes=5)),
                    "exit_price_okx": 98.0,
                    "maturity_price_okx": 98.0,
                    "verified_exit_binance": 98.0,
                    "verified_exit_bybit": 98.0,
                    "cross_exchange_diff_bps": 0.0,
                    "exit_reason": "TAKE_PROFIT_HIT",
                    "simulated_gross_return": 0.02,
                    "simulated_net_return": 0.0186,
                    "simulated_pnl_usdt_per_10k": 186.0,
                    "directional_correct": 1,
                    "notes": "synthetic tp",
                }
            )

        # Build synthetic 1m bars in microstructure DB:
        # 00:00..01:30 price rises to 102.0 (-2% adverse MTM against all 5 open SHORTs!),
        # then drops to 98.0 at 02:00 (hitting TP for all 5 SHORTs simultaneously!)
        ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
        init_phase10_microstructure_db(ms_db)
        with _connect_ms_db(ms_db) as conn:
            for m in range(150):
                bt = t0 + timedelta(minutes=m)
                if m < 90:
                    px = 100.0 + (2.0 * m / 90.0)
                    hi, lo = px + 0.05, px - 0.05
                elif m < 120:
                    px = 102.0 - (4.0 * (m - 90) / 30.0)
                    hi, lo = px + 0.05, px - 0.05
                else:
                    px, hi, lo = 98.0, 98.05, 97.95
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ohlcv_live (
                        symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc
                    ) VALUES ('BTC', 'swap', '1m', ?, ?, ?, ?, ?, ?, 10.0, 1000.0, ?)
                    """,
                    (int(bt.timestamp() * 1000), format_utc(bt), px, hi, lo, px, format_utc(bt)),
                )
            conn.commit()

        db_sha_before = hashlib.sha256((paper_dir / "paper_ledger.db").read_bytes()).hexdigest()
        acct = compute_v1_capital_constrained_accounting(
            cfg,
            as_of_utc=t0 + timedelta(hours=13),
        )
        db_sha_after = hashlib.sha256((paper_dir / "paper_ledger.db").read_bytes()).hexdigest()

        assert db_sha_before == db_sha_after
        assert acct["original_prospective_ledger_preserved_unmodified"] is True
        assert acct["raw_overlapping_signal_ledger"]["total_signals"] == 5
        assert acct["raw_overlapping_signal_ledger"]["settled_trades"] == 5
        assert acct["raw_overlapping_signal_ledger"]["net_pnl_usdt"] == pytest.approx(930.0, abs=0.1)
        assert acct["independent_signal_count_total"] == 1
        assert acct["skipped_overlapping_signals_total"] == 4
        assert acct["overlap_inflation_factor"] == pytest.approx(5.0, abs=0.01)

        fs = acct["full_stack_funded_overlapping_portfolio"]
        assert fs["peak_concurrent_positions"] == 5
        assert fs["peak_concurrent_exposure_usdt"] == pytest.approx(50_000.0, abs=0.1)
        assert fs["actual_required_simulated_capital_usdt"] == pytest.approx(50_000.0, abs=0.1)
        assert fs["mtm_max_drawdown_pct"] > 1.5  # Adverse move to 102.0 caused ~2% MTM drawdown!
        # Capital-constrained ROI is 930 / 50,000 = +1.86%, NOT 930 / 10,000 = +9.3%!
        assert fs["capital_constrained_realized_roi_pct"] == pytest.approx(1.86, abs=0.05)

        ex30 = acct["non_overlapping_portfolio_executable_30k"]
        assert ex30["trade_performance"]["settled_trades"] == 1
        assert ex30["trade_performance"]["net_pnl_usdt"] == pytest.approx(186.0, abs=0.1)
        # On 30k allocated 3-asset equity, 186 / 30,000 = +0.62% ROI
        assert ex30["portfolio_mtm_and_capital"]["capital_constrained_realized_roi_pct"] == pytest.approx(0.62, abs=0.05)
        assert ex30["portfolio_mtm_and_capital"]["mtm_max_drawdown_pct"] > 0.5
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 6. Dynamic Performance Reporting & Governance Guards
# ---------------------------------------------------------------------------


def test_dynamic_performance_reporting_separates_v1_and_phase10_and_blocks_promotion() -> None:
    root, cfg = _make_iso_cfg("dynamic_perf")
    try:
        # Initialize empty ledgers inside isolated workspace
        ProspectivePaperLedger(cfg.artifacts_dir / "paper")
        rep = run_dynamic_performance_refresh(cfg)

        assert rep["governance_guards"]["v1_short_strategy_promoted"] is False
        assert rep["governance_guards"]["cohort_h_disabled"] is False
        assert rep["governance_guards"]["overall_profitability_verdict"] == "PROFITABILITY_NOT_PROVEN"
        assert rep["v1_prospective_performance"]["separated_from_phase10"] is True
        assert rep["phase10_prospective_performance"]["separated_from_v1"] is True
        assert "lifetime" in rep["v1_prospective_performance"]
        assert "last_24h" in rep["v1_prospective_performance"]
        assert "lifetime" in rep["phase10_prospective_performance"]
        assert "last_24h" in rep["phase10_prospective_performance"]
        assert (cfg.artifacts_dir / "phase10a" / "dynamic_performance_report.json").is_file()
        assert (cfg.artifacts_dir / "phase10" / "prospective_validation_report.json").is_file()
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# 7 & 8. LaunchAgent Reconciliation, Secret Guard & Ops Incident Forensics
# ---------------------------------------------------------------------------


def test_launchagents_reconciliation_secret_guard_and_ops_forensics() -> None:
    root, cfg = _make_iso_cfg("ops_reconcile")
    try:
        # 1. Copy all 6 repo templates into mock LaunchAgents dir with safe loopback proxy
        tpl_dir = PROJECT_ROOT / "ops" / "launchd"
        mock_la = root / "mock_la"
        mock_la.mkdir(parents=True, exist_ok=True)
        for lbl in CRYPTO_LAUNCHAGENT_LABELS:
            src = tpl_dir / f"{lbl}.plist"
            assert src.is_file(), f"Missing template {src}"
            with src.open("rb") as fh:
                pl = plistlib.load(fh)
            pl["EnvironmentVariables"]["HTTP_PROXY"] = "http://127.0.0.1:7892"
            pl["EnvironmentVariables"]["HTTPS_PROXY"] = "http://127.0.0.1:7892"
            with (mock_la / f"{lbl}.plist").open("wb") as fh:
                plistlib.dump(pl, fh)

        rec_ok = reconcile_launchagents_and_credentials(cfg, template_dir=tpl_dir, launch_agents_dir=mock_la)
        assert rec_ok["launchagents_audit"]["expected_crypto_labels_count"] == 6
        assert rec_ok["launchagents_audit"]["all_templates_valid"] is True
        assert rec_ok["launchagents_audit"]["all_installed_reconciled"] is True
        assert rec_ok["launchagents_audit"]["zero_secrets_stored_in_plists"] is True
        assert rec_ok["credentials_audit"]["secrets_exposed_or_logged"] is False
        assert rec_ok["credentials_audit"]["copied_from_unrelated_projects"] is False

        # 2. Inject a forbidden secret key into one installed plist -> must be flagged immediately!
        bad_p = mock_la / "com.cryptoassistant.v1.intelligence.plist"
        with bad_p.open("rb") as fh:
            bad_pl = plistlib.load(fh)
        bad_pl["EnvironmentVariables"]["GEMINI_API_KEY"] = "SHOULD_NEVER_BE_IN_PLIST"
        with bad_p.open("wb") as fh:
            plistlib.dump(bad_pl, fh)
        rec_bad = reconcile_launchagents_and_credentials(cfg, template_dir=tpl_dir, launch_agents_dir=mock_la)
        assert rec_bad["launchagents_audit"]["zero_secrets_stored_in_plists"] is False
        assert (
            rec_bad["launchagents_audit"]["per_label"]["com.cryptoassistant.v1.intelligence"]["reconciliation_status"]
            == "SECRET_OR_SAFETY_VIOLATION"
        )

        # 3. Forensic ops_events.jsonl classification: synthetic HTTP 502 fault injection vs genuine failure
        ev_file = root / "ops_events.jsonl"
        sample_lines = [
            {"timestamp_utc": "2026-12-13T07:36:12Z", "event_type": "PAPER_CYCLE_COMPLETED", "details": {"bar_close_utc": "2026-12-13T07:30:00+00:00", "new_predictions": 9}},
            {"timestamp_utc": "2026-12-13T08:01:50Z", "event_type": "EXCHANGE_NETWORK_ERROR", "details": {"error": "RuntimeError: HTTP 502 Bad Gateway"}},
            {"timestamp_utc": "2026-12-13T08:01:50Z", "event_type": "PAPER_CYCLE_COMPLETED", "details": {"bar_close_utc": "2026-12-13T04:30:00+00:00", "new_predictions": 0}},
            {"timestamp_utc": "2026-12-14T02:00:00Z", "event_type": "EXCHANGE_NETWORK_ERROR", "details": {"error": "ConnectTimeout: okx.com timed out"}},
        ]
        ev_file.write_text("\n".join(json.dumps(x) for x in sample_lines) + "\n", encoding="utf-8")
        forensics = reconcile_historical_ops_incidents(cfg, ops_events_path=ev_file)
        assert forensics["synthetic_fault_injection_and_unit_test_events_count"] == 2
        assert forensics["genuine_live_exchange_failures_count"] == 1
        by_cls = {x["line_no"]: x["classification"] for x in forensics["classified_non_routine_events"]}
        assert by_cls[2] == "SYNTHETIC_FAULT_INJECTION_TEST"
        assert by_cls[4] == "GENUINE_LIVE_EXCHANGE_FAILURE"
    finally:
        if root.exists():
            shutil.rmtree(root)


# ---------------------------------------------------------------------------
# Round-1 Audit Regression Tests (Blocking B1 & #1, Major M1-M3 & #2-#5, Minor m1-m5 & #6-#11)
# ---------------------------------------------------------------------------


def test_round1_audit_b1_m3_pending_mtm_no_cliff_and_notional_scaling() -> None:
    """Regression for Auditor B B1 (no end-of-grid MTM cliff on pending trades) and M3 (notional scaling)."""
    root, cfg = _make_iso_cfg("r1_b1_m3")
    try:
        paper_dir = cfg.artifacts_dir / "paper"
        ledger = ProspectivePaperLedger(paper_dir)
        t0 = datetime(2026, 12, 13, 10, 0, 0, tzinfo=timezone.utc)

        # 1 settled profitable SHORT + 1 pending profitable SHORT (monotonically falling price -> 0 real drawdown!)
        p_set = ledger.freeze_prediction(
            {
                "frozen_at_utc": format_utc(t0),
                "resolve_after_utc": format_utc(t0 + timedelta(minutes=30)),
                "symbol": "BTC",
                "horizon": "12h",
                "model_version": "crypto_v1_sim_iso",
                "model_sha256": "d" * 64,
                "observed_price_okx": 100.0,
                "verified_price_binance": 100.0,
                "verified_price_bybit": 100.0,
                "direction": "SHORT",
                "calibrated_prob": 0.60,
                "net_ev_after_costs": 0.002,
                "entry_zone_low": 99.9,
                "entry_zone_high": 100.1,
                "invalidation_price": 105.0,
                "take_profit_price": 98.0,
                "external_intel_label_zh": "中性",
                "data_quality_status": "PASS",
                "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                "rationale": {"decision_best_side": "SHORT", "p_up_calibrated": 0.40},
            },
            allow_backdated=True,
        )
        ledger.record_outcome(
            {
                "prediction_id": p_set["prediction_id"],
                "reconciled_at_utc": format_utc(t0 + timedelta(minutes=35)),
                "exit_price_okx": 98.0,
                "maturity_price_okx": 98.0,
                "verified_exit_binance": 98.0,
                "verified_exit_bybit": 98.0,
                "cross_exchange_diff_bps": 0.0,
                "exit_reason": "TAKE_PROFIT_HIT",
                "simulated_gross_return": 0.02,
                "simulated_net_return": 0.0186,
                "simulated_pnl_usdt_per_10k": 186.0,
                "directional_correct": 1,
                "notes": "tp",
            }
        )
        # Pending SHORT frozen at t0+35m @ 98.0, price drops monotonically to 95.0 at t0+60m -> unrealized profit!
        ledger.freeze_prediction(
            {
                "frozen_at_utc": format_utc(t0 + timedelta(minutes=35)),
                "resolve_after_utc": format_utc(t0 + timedelta(hours=12, minutes=35)),
                "symbol": "BTC",
                "horizon": "12h",
                "model_version": "crypto_v1_sim_iso",
                "model_sha256": "d" * 64,
                "observed_price_okx": 98.0,
                "verified_price_binance": 98.0,
                "verified_price_bybit": 98.0,
                "direction": "SHORT",
                "calibrated_prob": 0.60,
                "net_ev_after_costs": 0.002,
                "entry_zone_low": 97.9,
                "entry_zone_high": 98.1,
                "invalidation_price": 103.0,
                "take_profit_price": 90.0,
                "external_intel_label_zh": "中性",
                "data_quality_status": "PASS",
                "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                "rationale": {"decision_best_side": "SHORT", "p_up_calibrated": 0.40},
            },
            allow_backdated=True,
        )

        ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
        init_phase10_microstructure_db(ms_db)
        with _connect_ms_db(ms_db) as conn:
            for m in range(65):
                bt = t0 + timedelta(minutes=m)
                px = 100.0 - (2.0 * m / 30.0) if m <= 30 else 98.0 - (3.0 * (m - 30) / 30.0)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ohlcv_live (
                        symbol, market_type, timeframe, ts_ms, timestamp_utc,
                        open, high, low, close, volume, vol_quote, ingested_at_utc
                    ) VALUES ('BTC', 'swap', '1m', ?, ?, ?, ?, ?, ?, 10.0, 1000.0, ?)
                    """,
                    (int(bt.timestamp() * 1000), format_utc(bt), px, px + 0.01, px - 0.01, px, format_utc(bt)),
                )
            conn.commit()

        # Non-zero seconds in as_of_ts (previously triggered the guaranteed end-of-grid phantom cliff!)
        as_of = t0 + timedelta(minutes=60, seconds=42)
        acct_10k = compute_v1_capital_constrained_accounting(cfg, as_of_utc=as_of, notional_per_trade=10_000.0)
        fs10 = acct_10k["full_stack_funded_overlapping_portfolio"]
        assert fs10["pending_trades"] == 1
        assert fs10["terminal_open_positions"] == 1
        assert fs10["open_unrealized_mtm_pnl_usdt"] > 250.0
        assert fs10["terminal_curve_mtm_pnl_usdt"] == pytest.approx(fs10["total_mtm_pnl_usdt"], abs=0.05)
        # Only tiny entry-cost dip (~$7), NEVER a ~$300 phantom cliff equal to open unrealized profit!
        assert fs10["mtm_max_drawdown_usdt"] < 20.0

        # M3: Scaling notional_per_trade to 20k must scale realized_net_pnl_usdt by exact 2x!
        acct_20k = compute_v1_capital_constrained_accounting(cfg, as_of_utc=as_of, notional_per_trade=20_000.0)
        assert acct_20k["raw_overlapping_signal_ledger"]["net_pnl_usdt"] == pytest.approx(372.0, abs=0.1)
        assert acct_20k["full_stack_funded_overlapping_portfolio"]["realized_net_pnl_usdt"] == pytest.approx(372.0, abs=0.1)
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_round1_audit_rwa_m1_m2_m1_calendar_and_verified_events() -> None:
    """Regression for Auditor B M1 (RWA intel stats + fresh-only latest_verified_events), M2 (basis label), m1 (US calendar)."""
    # m1: 2027-12-24 is a full-day holiday, NEVER also an early close; 2024-07-03 IS an early close!
    hol_2027 = classify_us_equity_session(datetime(2027, 12, 24, 15, 0, tzinfo=timezone.utc))
    assert hol_2027["session_status"] == "US_HOLIDAY_CLOSED"
    assert hol_2027["is_us_holiday"] is True
    assert hol_2027["is_early_close_day"] is False

    early_2024 = classify_us_equity_session(datetime(2024, 7, 3, 15, 0, tzinfo=timezone.utc))
    assert early_2024["session_status"] == "REGULAR_TRADING"
    assert early_2024["is_early_close_day"] is True

    # M1 & M2: Mocked regular-session RWA refresh must NOT label T-1 close as CONTEMPORANEOUS_REGULAR_SESSION
    # and must NOT leak STALE_OLD or future events into latest_verified_events!
    root, cfg = _make_iso_cfg("r1_rwa_m1_m2")
    try:
        reg_now = datetime(2026, 12, 14, 16, 0, 0, tzinfo=timezone.utc)  # Mon 11:00 EST regular session
        mock_okx_snap = {
            "inst_id": "SOXL-USDT-SWAP",
            "last": 45.20,
            "bid": 45.18,
            "ask": 45.22,
            "mid": 45.20,
            "spread_bps": 8.85,
            "vol_24h_ccy": 500_000.0,
            "vol_24h_usd_est": 22_600_000.0,
            "mark_price": 45.21,
            "index_price": 45.10,
            "funding_rate_current": 0.0001,
            "open_interest": {"oi_ccy": 120_000.0, "oi_usd": 5_424_000.0},
            "liquidity_top20": {"bid_depth_usd": 450_000.0, "ask_depth_usd": 470_000.0},
            "raw_ticker": {"last": "45.20", "ts": "1797264000000"},
            "observed_at_utc": format_utc(reg_now),
        }
        mock_eq_df = pd.DataFrame(
            {
                "trade_date": pd.to_datetime(["2026-12-10", "2026-12-11"], utc=True),
                "effective_available_utc": pd.to_datetime(["2026-12-10T21:30:00Z", "2026-12-11T21:30:00Z"], utc=True),
                "open": [44.0, 44.5],
                "high": [45.0, 45.5],
                "low": [43.5, 44.0],
                "close": [44.2, 44.8],
                "volume": [1e7, 1.1e7],
            }
        )
        mock_rss = [
            {
                "source": "US SEC",
                "feed_id": "sec_press_rwa",
                "category": "regulatory_equities",
                "title": "Fresh SEC advisory 30h ago",
                "summary": "Verified fresh",
                "url": "https://sec.gov/fresh",
                "published_at_utc": format_utc(reg_now - timedelta(hours=30)),
            },
            {
                "source": "BleepingComputer",
                "feed_id": "bleepingcomputer",
                "category": "cybersecurity",
                "title": "Stale cyber story 90h ago",
                "summary": "Must be excluded from latest_verified_events",
                "url": "https://bleepingcomputer.com/old",
                "published_at_utc": format_utc(reg_now - timedelta(hours=90)),
            },
            {
                "source": "BleepingComputer",
                "feed_id": "bleepingcomputer",
                "category": "cybersecurity",
                "title": "Future timestamp cyber story",
                "summary": "Must be rejected",
                "url": "https://bleepingcomputer.com/future",
                "published_at_utc": format_utc(reg_now + timedelta(hours=3)),
            },
        ]
        with (
            patch("crypto_assistant_v1.rwa.cybersecurity.utc_now", return_value=reg_now),
            patch("crypto_assistant_v1.rwa.cybersecurity.OkxPublicClient.get_instruments", return_value=[]),
            patch("crypto_assistant_v1.rwa.cybersecurity._fetch_okx_rwa_perp_microstructure", return_value=mock_okx_snap),
            patch("crypto_assistant_v1.rwa.cybersecurity.ExternalIntelligenceFetcher.fetch_yahoo_daily", return_value=mock_eq_df),
            patch(
                "crypto_assistant_v1.rwa.cybersecurity.ExternalIntelligenceFetcher.fetch_rss_feed",
                side_effect=[mock_rss, [], [], []],
            ),
        ):
            rep = run_scheduled_rwa_refresh(cfg, refresh_1h_bars=False)

        # M2: T-1 close during US regular trading must be explicitly labeled NON_CONTEMPORANEOUS
        soxl_d = rep["separate_soxl_module"]["soxl_data"]
        assert soxl_d["session_status"] == "REGULAR_TRADING"
        assert soxl_d["live_basis_is_contemporaneous"] is False
        assert soxl_d["basis_regime_label"] == "LIVE_OKX_VS_PRIOR_CLOSE_NON_CONTEMPORANEOUS"

        # M1: dedup_stats must match fresh_verified_events_count, and latest_verified_events must hold ONLY fresh verified items
        ext = rep["external_intelligence"]
        assert ext["fresh_verified_events_count"] == 1
        assert ext["stale_or_unverified_events_excluded"] == 2
        assert ext["dedup_stats"]["breaking_new"] + ext["dedup_stats"]["recent_new"] == 1
        assert ext["dedup_stats"]["stale_old"] == 1
        assert ext["dedup_stats"]["unverified_or_future_ts"] == 1
        assert len(ext["latest_verified_events"]) == 1
        assert ext["latest_verified_events"][0]["title"] == "Fresh SEC advisory 30h ago"
        assert ext["latest_verified_events"][0]["source_threshold_profile"] == "rwa_official_rss"
        assert ext["latest_verified_events"][0]["source_max_item_age_hours"] == 168.0
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_round1_audit_v1_test_exclusion_everywhere_and_non_empty_dynamic_report() -> None:
    """Regression for Auditor A Blocking #1, Major #2, Minor #9 & Auditor B m4, m5."""
    from crypto_assistant_v1.notifications.telegram import run_phase6_notifications
    from crypto_assistant_v1.phase10.gemini_and_telegram import run_phase10_gemini_and_telegram_check

    root, cfg = _make_iso_cfg("r1_v1test_excl")
    try:
        paper_dir = cfg.artifacts_dir / "paper"
        ledger = ProspectivePaperLedger(paper_dir)
        t0 = datetime(2026, 12, 13, 6, 0, 0, tzinfo=timezone.utc)
        # 1 real live prediction + 1 matured unreconciled synthetic v1_test prediction
        p_real = ledger.freeze_prediction(
            {
                "frozen_at_utc": format_utc(t0),
                "resolve_after_utc": format_utc(t0 + timedelta(minutes=15)),
                "symbol": "BTC",
                "horizon": "15m",
                "model_version": "crypto_v1_BTC_15m_real",
                "model_sha256": "e" * 64,
                "observed_price_okx": 90000.0,
                "verified_price_binance": 90000.0,
                "verified_price_bybit": 90000.0,
                "direction": "NO_ACTION",
                "calibrated_prob": 0.51,
                "net_ev_after_costs": -0.001,
                "entry_zone_low": 89910.0,
                "entry_zone_high": 90090.0,
                "invalidation_price": 89000.0,
                "take_profit_price": 91000.0,
                "external_intel_label_zh": "STALE",
                "data_quality_status": "PASS",
                "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                "rationale": {"decision_best_side": "LONG", "p_up_calibrated": 0.51},
            },
            allow_backdated=True,
        )
        p_leak = ledger.freeze_prediction(
            {
                "frozen_at_utc": format_utc(t0 - timedelta(hours=2)),
                "resolve_after_utc": format_utc(t0 + timedelta(hours=10)),
                "symbol": "BTC",
                "horizon": "12h",
                "model_version": "v1_test",
                "model_sha256": "f" * 64,
                "observed_price_okx": 100.0,
                "verified_price_binance": 100.0,
                "verified_price_bybit": 100.0,
                "direction": "SHORT",
                "calibrated_prob": 0.60,
                "net_ev_after_costs": 0.005,
                "entry_zone_low": 99.9,
                "entry_zone_high": 100.1,
                "invalidation_price": 105.0,
                "take_profit_price": 95.0,
                "external_intel_label_zh": "利空",
                "data_quality_status": "PASS",
                "calibration_evidence": {"ece": 0.02, "n_samples": 500},
                "rationale": {"decision_best_side": "SHORT", "p_up_calibrated": 0.40},
            },
            allow_backdated=True,
        )

        # Blocking #1: list_unreconciled_matured MUST exclude v1_test by default!
        matured = ledger.list_unreconciled_matured(as_of_utc=format_utc(t0 + timedelta(hours=20)))
        assert [m["prediction_id"] for m in matured] == [p_real["prediction_id"]]
        assert p_leak["prediction_id"] not in [m["prediction_id"] for m in matured]

        # Major #2 & m5: telegram.py & gemini_and_telegram.py must NEVER emit v1_test even without cycle report
        p6 = run_phase6_notifications(cfg, dry_run=True, allow_actionable_alerts=False, emit_daily_summary=False)
        assert p6["signals_evaluated"] == 1
        assert all(x["prediction_id"] != p_leak["prediction_id"] for x in p6["rejected_signal_audit"])

        p10gt = run_phase10_gemini_and_telegram_check(cfg, force_dry_run=True, emit_summary=False)
        for preview in p10gt["telegram_notification"]["sample_phase10_notifications_zh"]:
            assert "v1_test" not in preview

        # Non-empty dynamic report separates annotated legacy records (0) vs synthetic test exclusions (1)
        dyn = run_dynamic_performance_refresh(cfg)
        pc = dyn["v1_prospective_performance"]["probability_contract_audit"]
        assert pc["annotated_legacy_probability_records"] == 0
        assert pc["annotated_synthetic_test_exclusions"] == 1
        assert pc["annotations_total"] == 1
        assert dyn["v1_prospective_performance"]["lifetime"]["total_frozen_predictions"] == 1
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_round1_audit_cohort_g_causal_no_negative_age_continuity_lock_and_proxy_script() -> None:
    """Regression for Auditor A Major #3 (no negative age), Major #4 (lock split), Minor #6 (continuity), #7 (lock_wait), #8 (proxy script)."""
    import subprocess
    from crypto_assistant_v1.phase9.ops_service import exclusive_ops_lock

    root, cfg = _make_iso_cfg("r1_cg_causal")
    try:
        db_path = cfg.data_dir / "phase9" / "microstructure_stream.db"
        init_phase10_microstructure_db(db_path)
        syms = tuple(cfg.core_instruments.keys())
        now = datetime.now(timezone.utc).replace(microsecond=0)

        # Minor #6: Continuity gap > 60s between snapshots inside 180s window must fail all_fresh!
        with _connect_ms_db(db_path) as conn:
            for sym in syms:
                # 3 snapshots at T-150s..-142s, then a 130s gap (>60s!), then 1 snapshot at T-5s -> count=4 but broken continuity!
                for offset_s in (150, 146, 142, 5):
                    ts = now - timedelta(seconds=offset_s)
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO orderbook_snapshots (
                            snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                            best_bid, best_ask, mid_price, spread_bps,
                            bid_notional_top10_usdt, ask_notional_top10_usdt,
                            top5_imbalance, top10_imbalance, top20_imbalance,
                            imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                        ) VALUES (?, ?, ?, ?, 1.0, 100.0, 100.1, 100.05, 10.0, 1e5, 1e5, 0.4, 0.4, 0.4, 1, 1, '{}')
                        """,
                        (format_utc(ts), int(ts.timestamp() * 1000), sym, f"{sym}-USDT-SWAP"),
                    )
            conn.commit()
        chk_gap = _check_cohort_g_orderbook_freshness(db_path, syms, max_allowed_age_seconds=60.0)
        assert chk_gap["all_fresh"] is False
        assert chk_gap["per_symbol"]["BTC"]["continuity_ok"] is False

        # Major #3: Future orderbook tick (+5s after now_dt) MUST NOT be read by _evaluate_cohort_signals_for_symbol (no negative age!)
        with _connect_ms_db(db_path) as conn:
            fut_ts = now + timedelta(seconds=5)
            conn.execute(
                """
                INSERT OR IGNORE INTO orderbook_snapshots (
                    snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                    best_bid, best_ask, mid_price, spread_bps,
                    bid_notional_top10_usdt, ask_notional_top10_usdt,
                    top5_imbalance, top10_imbalance, top20_imbalance,
                    imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                ) VALUES (?, ?, 'BTC', 'BTC-USDT-SWAP', 1.0, 999.0, 999.1, 999.05, 10.0, 1e5, 1e5, 0.5, 0.5, 0.5, 1, 6, '{}')
                """,
                (format_utc(fut_ts), int(fut_ts.timestamp() * 1000)),
            )
            tbar = now - timedelta(minutes=15)
            conn.execute(
                """
                INSERT OR IGNORE INTO ohlcv_live (
                    symbol, market_type, timeframe, ts_ms, timestamp_utc,
                    open, high, low, close, volume, vol_quote, ingested_at_utc
                ) VALUES ('BTC', 'swap', '15m', ?, ?, 100, 101, 99, 100.05, 100, 10000, ?)
                """,
                (int(tbar.timestamp() * 1000), format_utc(tbar), format_utc(now)),
            )
            conn.commit()
            obs_px, _, _, evs = _evaluate_cohort_signals_for_symbol("BTC", conn, pd.Timestamp(now))
            assert obs_px == pytest.approx(100.05, abs=0.01)  # Did NOT read future 999.05 tick!
            cg_note = evs["COHORT_G_PERSISTENT_OB_IMBALANCE"]["note"]
            assert "age=-" not in cg_note

        # Major #4 & Minor #7: Holding ONLY marketdata.lock (Steps 2-5 full lock) MUST NOT block an L2 sync burst
        # on marketdata_orderbook.lock, and uncontended sync burst MUST log lock_wait_seconds == 0.0!
        ops_dir = cfg.artifacts_dir / "phase9" / "ops"
        ops_dir.mkdir(parents=True, exist_ok=True)
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        tick_seq = {"n": 0}

        def _fake_okx_ob(inst_id: str, sz: int = 50) -> dict[str, Any]:
            tick_seq["n"] += 1
            return {
                "ts": str(now_ms + tick_seq["n"] * 1000),
                "bids": [[str(100.0 - i * 0.01), "100"] for i in range(25)],
                "asks": [[str(100.1 + i * 0.01), "50"] for i in range(25)],
            }

        with exclusive_ops_lock(ops_dir / "marketdata.lock") as full_held:
            assert full_held is True
            with (
                patch("crypto_assistant_v1.phase10.microstructure_extended.OkxPublicClient.get_server_time_ms", return_value=now_ms),
                patch("crypto_assistant_v1.phase10.microstructure_extended.OkxPublicClient.get_orderbook", side_effect=_fake_okx_ob),
                patch("crypto_assistant_v1.phase10.microstructure_extended.OkxPublicClient.get_recent_trades", return_value=[]),
            ):
                res_unblocked = collect_synchronized_orderbook_refresh(
                    cfg,
                    db_path=db_path,
                    n_snapshots=4,
                    interval_seconds=0.0,
                    lock_wait_timeout_seconds=2.0,
                )
            assert res_unblocked["status"] == "SYNC_BURST_OK"
            assert res_unblocked["lock_wait_seconds"] == 0.0
            assert res_unblocked["lock_wait_attempts"] == 0
            assert res_unblocked["post_check"]["all_fresh"] is True

        # Separate contention test: holding marketdata_orderbook.lock blocks sync burst cleanly until timeout
        db_stale2 = cfg.data_dir / "phase9" / "microstructure_stale2.db"
        init_phase10_microstructure_db(db_stale2)
        with exclusive_ops_lock(ops_dir / "marketdata_orderbook.lock") as ob_held:
            assert ob_held is True
            res_to = collect_synchronized_orderbook_refresh(cfg, db_path=db_stale2, lock_wait_timeout_seconds=1.1)
            assert res_to["status"] == "SYNC_BURST_SKIPPED_LOCK_HELD"
            assert res_to["lock_wait_seconds"] >= 1.0

        # Round-2 Major #1: raising pre_freeze_hook must NOT raise NameError and must redact secrets
        from crypto_assistant_v1.phase10.prospective_cohorts import run_phase10_prospective_cohort_cycle

        def _boom_hook() -> dict[str, Any]:
            raise RuntimeError("proxy failed with AIzaSyDUMMYSECRETKEY1234567890123456789")

        coh_err = run_phase10_prospective_cohort_cycle(
            cfg,
            freeze_new=True,
            allow_live_network_catchup=False,
            ms_db_path=db_path,
            pre_freeze_hook=_boom_hook,
        )
        assert coh_err["status"] == "OK"
        assert coh_err["pre_freeze_sync_result"]["status"] == "ERROR_PRE_FREEZE_HOOK"
        assert "AIzaSyDUMMYSECRETKEY" not in coh_err["pre_freeze_sync_result"]["error"]

        # Round-2 Major #2 & Minor #8: invoke the REAL scripts/install_launchagents.sh against an isolated fake HOME!
        fake_home = root / "fake_home"
        fake_home.mkdir(parents=True, exist_ok=True)
        env_bad = {
            "HOME": str(fake_home),
            "PATH": "/usr/bin:/bin",
            "HTTP_PROXY": "http://evil-proxy.example.com:8080",
        }
        p_bad = subprocess.run(
            ["bash", str(PROJECT_ROOT / "scripts" / "install_launchagents.sh"), "install-one", "com.cryptoassistant.v1.intelligence"],
            cwd=str(PROJECT_ROOT),
            env=env_bad,
            capture_output=True,
            text=True,
        )
        assert p_bad.returncode == 1
        assert "Refusing to write non-loopback proxy" in p_bad.stderr
        assert not (fake_home / "Library" / "LaunchAgents" / "com.cryptoassistant.v1.intelligence.plist").exists()
    finally:
        if root.exists():
            shutil.rmtree(root)


def test_round2_audit_residual_edge_cases_m1_m2_m3_n1() -> None:
    """Non-tautological regression coverage for Round-2 Quant Minor edge cases (m1, m2, m3, N1)."""
    from crypto_assistant_v1.phase10.prospective_validation import _brownian_joint_cdf_exact
    from crypto_assistant_v1.phase10.gemini_and_telegram import run_phase10_gemini_and_telegram_check
    from crypto_assistant_v1.rwa.cybersecurity import compute_okx_vs_equity_basis_stats

    # N1: _brownian_joint_cdf_exact input validation
    for bad_bounds, bad_t in (
        ([], []),
        ([2.0], [0.0]),
        ([2.0, 2.0], [0.5, 0.5]),
        ([2.0, 2.0], [0.6, 0.4]),
        ([2.0], [0.5, 1.0]),
    ):
        with pytest.raises(ValueError):
            _brownian_joint_cdf_exact(bad_bounds, bad_t)

    # m1: Holiday-aware next_bday skips Christmas 2026-12-25 (Fri) -> Mon 2026-12-28 09:30 EST
    eq_hol = pd.DataFrame(
        {"trade_date": pd.to_datetime(["2026-12-24"], utc=True), "close": [100.0]}
    )
    okx_hol = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-12-25T15:00:00Z", "2026-12-26T15:00:00Z"], utc=True),
            "close": [101.0, 102.0],
        }
    )
    b_stats = compute_okx_vs_equity_basis_stats(okx_hol, eq_hol)
    assert b_stats["trailing_30d_basis_stats"]["full_weekend_holiday_closed_drift_bps"]["bars"] == 2

    # m2: Yahoo/FRED max_fetch_age_hours enforcement + gemini_and_telegram stale caller label override
    ref_now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    fa = evaluate_intelligence_freshness(
        events=[],
        macro_snapshot={"QQQ": {"latest_effective_utc": format_utc(ref_now - timedelta(hours=10))}},
        fetch_log=[{"source": "QQQ", "ok": True, "fetched_at_utc": format_utc(ref_now - timedelta(hours=8))}],
        reference_utc=ref_now,
    )
    assert fa["per_source_freshness"]["yahoo:QQQ"]["status"] == "STALE"

    root, cfg = _make_iso_cfg("r2_m2_override")
    try:
        ProspectivePaperLedger(cfg.artifacts_dir / "paper")
        p10 = run_phase10_gemini_and_telegram_check(
            cfg,
            sample_cohort_records=[
                {
                    "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                    "symbol": "BTC",
                    "horizon": "15m",
                    "observed_price": 90000.0,
                    "market_bias": "LONG",
                    "invalidation_price": 89000.0,
                    "target_price": 91000.0,
                    "expected_net_return": 0.001,
                    "external_intel_label_zh": "利空",  # stale caller label must be overridden to UNKNOWN!
                }
            ],
            force_dry_run=True,
            emit_summary=False,
        )
        assert "外界市场情报 (External intelligence): UNKNOWN" in p10["telegram_notification"]["sample_phase10_notifications_zh"][0]

        # m3: Causal ceil("min") & no leading .bfill() look-ahead in portfolio_accounting
        from crypto_assistant_v1.phase10a.portfolio_accounting import _simulate_mtm_portfolio_metrics

        t_ent = datetime(2026, 12, 14, 1, 0, 30, tzinfo=timezone.utc)
        tr_m3 = [
            {
                "symbol": "BTC",
                "direction": "SHORT",
                "observed_price_okx": 100.0,
                "rt_cost_rate": 0.0,
                "frozen_at_utc": format_utc(t_ent),
                "actual_exit_ts": pd.Timestamp(t_ent + timedelta(minutes=2)),
                "is_settled": False,
                "net_pnl_usdt": 0.0,
            }
        ]
        # Bar closing at 01:00:00Z (30s BEFORE entry) at adverse 120.0 MUST NOT cause pre-entry drawdown!
        bars_m3 = {
            "BTC": pd.DataFrame(
                {
                    "bar_close": pd.to_datetime(["2026-12-14T01:00:00Z", "2026-12-14T01:02:00Z"], utc=True),
                    "close": [120.0, 100.0],
                }
            )
        }
        m3_res = _simulate_mtm_portfolio_metrics(tr_m3, bars_m3, pd.Timestamp(t_ent + timedelta(minutes=2)))
        assert m3_res["mtm_max_drawdown_usdt"] == 0.0
    finally:
        if root.exists():
            shutil.rmtree(root)
