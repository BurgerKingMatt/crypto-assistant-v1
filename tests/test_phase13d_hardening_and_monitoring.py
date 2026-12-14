"""Phase 13D comprehensive tests:
1. V1 ledger concurrency hotfix (concurrent threads + child process writers vs read-only verifiers + crash-prefix healing).
2. All 10 immutable ledger integrity checks (read-only).
3. Complete 8-state recommendation lifecycle (OPEN/HOLD/REDUCE/CLOSE/STOP_LOSS/TAKE_PROFIT/EXPIRED/INVALIDATED),
   DB-level original-parameter immutability trigger, and publication-time tracking.
4. Exact BTC 17:00 (`pred_d5527780e84a4619` / WeChat receipt `pushid=75361078`) reconciliation.
5. Multi-window comparable prospective performance monitor across all 5 strategy groups & 4 windows.
6. Prospective parameter & selection-policy freeze drift detection + causal 2027 fail-closed guard.
7. Confirmed critical system failure -> confirmed system recovery WeChat cycle & concise daily report with system health.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from crypto_assistant_v1.config import AppConfig, load_config
from crypto_assistant_v1.notifications.bilingual_ux import (
    determine_signal_status,
    render_bilingual_profitability_report,
    render_bilingual_system_recovery,
)
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.phase13b.annual_reselection import verify_all_ten_ledgers_readonly
from crypto_assistant_v1.phase13bc.recommendation_lifecycle import (
    UNIFIED_LIFECYCLE_ACTIONS,
    UNIFIED_LIFECYCLE_FAMILIES,
    WeChatRecommendationProspectiveLedger,
    reconcile_dec14_btc_short_recommendation,
)
from crypto_assistant_v1.phase13d.parameter_freeze import (
    seal_prospective_parameter_freeze,
    verify_prospective_parameter_freeze,
)
from crypto_assistant_v1.phase13d.prospective_monitor import build_prospective_performance_monitor
from crypto_assistant_v1.safety import PROJECT_ROOT


def _mp_v1_writer_worker(ledger_dir_str: str, worker_id: int, count: int) -> None:
    """Separate OS process hammering freeze_prediction + record_outcome concurrently."""
    led = ProspectivePaperLedger(Path(ledger_dir_str), read_only=False)
    base = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)
    for i in range(count):
        f_dt = base + timedelta(minutes=worker_id * 100 + i)
        r_dt = f_dt + timedelta(minutes=15)
        pid = f"mp_p_{worker_id}_{i}_{uuid.uuid4().hex[:6]}"
        led.freeze_prediction(
            {
                "prediction_id": pid,
                "frozen_at_utc": f_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "resolve_after_utc": r_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "symbol": "BTC",
                "horizon": "15m",
                "model_version": "v1_test",
                "model_sha256": "abc123",
                "observed_price_okx": 47000.0 + i,
                "direction": "SHORT",
                "calibrated_prob": 0.65,
                "net_ev_after_costs": 0.002,
                "entry_zone_low": 46950.0,
                "entry_zone_high": 47050.0,
                "invalidation_price": 47500.0,
                "take_profit_price": 46500.0,
                "external_intel_label_zh": "中性",
                "data_quality_status": "PASS",
            },
            allow_backdated=True,
        )
        led.record_outcome(
            {
                "prediction_id": pid,
                "reconciled_at_utc": (r_dt + timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_price_okx": 46900.0,
                "exit_reason": "HORIZON_MATURED",
                "simulated_gross_return": 0.0021,
                "simulated_net_return": 0.0012,
                "simulated_pnl_usdt_per_10k": 12.0,
                "directional_correct": 1,
            }
        )


def test_phase13d_v1_ledger_concurrency_multiprocess_threads_and_crash_heal() -> None:
    tmp_dir = PROJECT_ROOT / "artifacts" / "paper" / f"_pytest_p13d_conc_{uuid.uuid4().hex[:8]}"
    try:
        # Initialize WAL + .paper_ledger.lock
        init_led = ProspectivePaperLedger(tmp_dir, read_only=False)
        assert init_led.lock_path.is_file()

        # Launch 2 separate OS processes writing concurrently + 2 in-process writer threads + 2 read-only verifier threads
        ctx = multiprocessing.get_context("spawn")
        p1 = ctx.Process(target=_mp_v1_writer_worker, args=(str(tmp_dir), 1, 10))
        p2 = ctx.Process(target=_mp_v1_writer_worker, args=(str(tmp_dir), 2, 10))

        reader_errors: list[str] = []
        writer_errors: list[str] = []
        stop_flag = threading.Event()
        checks_done = {"count": 0}

        def _ro_verifier_loop() -> None:
            ro = ProspectivePaperLedger(tmp_dir, read_only=True)
            while not stop_flag.is_set():
                try:
                    res = ro.verify_integrity()
                    checks_done["count"] += 1
                    if res["status"] != "PASS" or not res.get("shared_lock_acquired"):
                        reader_errors.append(f"verify_fail:{res}")
                except Exception as exc:
                    reader_errors.append(f"exc:{type(exc).__name__}:{exc}")

        def _thread_writer(wid: int) -> None:
            try:
                _mp_v1_writer_worker(str(tmp_dir), wid, 8)
            except Exception as exc:
                writer_errors.append(f"w{wid}:{type(exc).__name__}:{exc}")

        t_r1 = threading.Thread(target=_ro_verifier_loop, daemon=True)
        t_r2 = threading.Thread(target=_ro_verifier_loop, daemon=True)
        t_w3 = threading.Thread(target=_thread_writer, args=(3,))
        t_w4 = threading.Thread(target=_thread_writer, args=(4,))

        p1.start()
        p2.start()
        t_r1.start()
        t_r2.start()
        t_w3.start()
        t_w4.start()

        p1.join(timeout=30)
        p2.join(timeout=30)
        t_w3.join(timeout=30)
        t_w4.join(timeout=30)
        stop_flag.set()
        t_r1.join(timeout=10)
        t_r2.join(timeout=10)

        assert p1.exitcode == 0
        assert p2.exitcode == 0
        assert not writer_errors, f"Writer errors: {writer_errors}"
        assert not reader_errors, f"Concurrent verify_integrity race errors: {reader_errors}"
        assert checks_done["count"] >= 5

        final_v = ProspectivePaperLedger(tmp_dir, read_only=True).verify_integrity()
        assert final_v["status"] == "PASS"
        assert final_v["predictions_count"] == 36
        assert final_v["outcomes_count"] == 36
        assert final_v["shared_lock_acquired"] is True

        # Crash-prefix recovery test: simulate crash between SQLite COMMIT and JSONL append by dropping last JSONL line
        lines = init_led.pred_jsonl.read_text(encoding="utf-8").splitlines()
        init_led.pred_jsonl.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        assert ProspectivePaperLedger(tmp_dir, read_only=True).verify_integrity()["status"] == "FAIL"
        # Next writer cleanly heals the exact missing committed prefix tail under LOCK_EX before appending!
        _mp_v1_writer_worker(str(tmp_dir), 9, 1)
        healed_v = ProspectivePaperLedger(tmp_dir, read_only=True).verify_integrity()
        assert healed_v["status"] == "PASS"
        assert healed_v["predictions_count"] == 37
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_phase13d_all_ten_ledgers_readonly_pass() -> None:
    cfg = load_config()
    all_ok, checks = verify_all_ten_ledgers_readonly(cfg)
    assert all_ok is True, f"Expected 10/10 PASS, got {checks}"
    assert len(checks) == 10
    assert all(v == "PASS" for v in checks.values())


def test_phase13d_complete_8state_lifecycle_db_immutability_and_bilingual_ux() -> None:
    assert set(UNIFIED_LIFECYCLE_FAMILIES) == {
        "OPEN",
        "HOLD",
        "REDUCE",
        "CLOSE",
        "STOP_LOSS",
        "TAKE_PROFIT",
        "EXPIRED",
        "INVALIDATED",
    }
    for req in ("REDUCE_LONG", "REDUCE_SHORT", "INVALIDATED", "EXPIRED", "STOP_LOSS", "TAKE_PROFIT"):
        assert req in UNIFIED_LIFECYCLE_ACTIONS

    tmp_dir = PROJECT_ROOT / "artifacts" / "phase13bc" / f"_pytest_p13d_lc_{uuid.uuid4().hex[:8]}"
    try:
        led = WeChatRecommendationProspectiveLedger(tmp_dir, read_only=False)
        rid = "REC-BTC-SHORT-20261214T100000Z-11223344"
        op = led.open_recommendation(
            recommendation_id=rid,
            instrument="BTC-USDT",
            side="SHORT",
            owner_strategy_id="V1_12H_SHORT",
            signal_origin="EXISTING_BASELINE",
            source_ref="pred_11223344",
            opened_at_utc="2026-12-14T10:00:00Z",
            expiration_utc="2026-12-14T22:00:00Z",
            entry_reference=[47000.0, 47100.0],
            paper_fill_price=47050.0,
            notional_usdt=3333.33,
            stop_loss=47900.0,
            take_profit=45800.0,
            calibrated_prob=0.71,
            expected_net_return=0.004,
            wechat_receipt_id=101,
            wechat_pushid="push_101",
            wechat_published_at_utc="2026-12-14T10:02:00Z",
        )
        assert op["status"] == "OPENED"

        # DB-level trigger MUST reject ANY mutation of original stop_loss, take_profit, expiration, fill_price, or published_at!
        con = sqlite3.connect(str(led.db_path))
        try:
            for col, val in (
                ("stop_loss", 49000.0),
                ("take_profit", 44000.0),
                ("expiration_utc", "2026-12-15T10:00:00Z"),
                ("paper_fill_price", 48000.0),
                ("entry_ref_json", "[48000.0, 48100.0]"),
                ("wechat_published_at_utc", "2026-12-14T11:00:00Z"),
            ):
                with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_RECOMMENDATION_ORIGINAL_PARAMS_FORBIDDEN"):
                    con.execute(f"UPDATE unified_rec_positions SET {col} = ? WHERE recommendation_id = ?", (val, rid))
        finally:
            con.close()

        # HOLD -> REDUCE (50%) -> TAKE_PROFIT algebraic conservation check
        hold = led.update_or_close_active_recommendation(
            recommendation_id=rid,
            observed_price=46800.0,
            now_utc=datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc),
        )
        assert hold["lifecycle_action"] == "HOLD_SHORT"

        red = led.reduce_active_recommendation(
            recommendation_id=rid,
            reduce_fraction=0.5,
            observed_price=46500.0,
            reason="high_vol_partial_derisk",
            now_utc=datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc),
        )
        assert red["status"] == "REDUCED"
        assert red["lifecycle_action"] == "REDUCE_SHORT"
        assert red["realized_leg_net_pnl_usdt"] > 0.0

        tp_close = led.update_or_close_active_recommendation(
            recommendation_id=rid,
            observed_price=45750.0,
            bar_path_low=45750.0,
            now_utc=datetime(2026, 12, 14, 16, 0, tzinfo=timezone.utc),
        )
        assert tp_close["status"] == "CLOSED"
        assert tp_close["lifecycle_action"] == "TAKE_PROFIT"
        assert tp_close["net_pnl_usdt"] > red["realized_leg_net_pnl_usdt"]

        # Test INVALIDATED transition cleanly on a second recommendation
        rid2 = "REC-ETH-LONG-20261214T170000Z-55667788"
        led.open_recommendation(
            recommendation_id=rid2,
            instrument="ETH-USDT",
            side="LONG",
            owner_strategy_id="P13B_H_VOL_BREAKOUT_BOTH_4H",
            signal_origin="NEW_PHASE13B_CHALLENGER",
            source_ref="p13b_eth_1",
            opened_at_utc="2026-12-14T17:00:00Z",
            expiration_utc="2026-12-14T21:00:00Z",
            entry_reference=1450.0,
            paper_fill_price=1450.0,
            notional_usdt=3333.33,
            stop_loss=1410.0,
            take_profit=1520.0,
            calibrated_prob=None,
            expected_net_return=None,
            wechat_receipt_id=102,
            wechat_pushid="push_102",
            wechat_published_at_utc="2026-12-14T17:01:00Z",
        )
        inv = led.invalidate_active_recommendation(
            recommendation_id=rid2,
            reason="pre_fill_gap_exceeded_entry_band",
            observed_price=1490.0,
            now_utc=datetime(2026, 12, 14, 17, 5, tzinfo=timezone.utc),
        )
        assert inv["status"] == "INVALIDATED"
        assert inv["lifecycle_action"] == "INVALIDATED"

        integ = led.verify_integrity()
        assert integ["status"] == "PASS"
        assert integ["immutability_triggers_verified"] is True
        prof = led.compute_profitability_summary()
        assert prof["settled_recommendations"] == 1
        assert prof["invalidated_recommendations"] == 1

        # Verify bilingual status labels for REDUCE_SHORT & INVALIDATED
        c_red, t_red = determine_signal_status({"action": "REDUCE_SHORT"}, now_utc=datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc))
        assert c_red == "POSITION_REDUCED" and "减仓" in t_red
        c_inv, t_inv = determine_signal_status({"action": "INVALIDATED"}, now_utc=datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc))
        assert c_inv == "INVALIDATED" and "失效" in t_inv
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_phase13d_btc_1700_reconciliation_and_prospective_monitor() -> None:
    cfg = load_config()
    recon = reconcile_dec14_btc_short_recommendation(cfg)
    assert recon["wechat_recommendation_ledger_integrity"]["status"] == "PASS"
    b1700 = recon["btc_1700_recommendation_pushid_75361078"]
    assert b1700["source_prediction_id"] == "pred_d5527780e84a4619"
    assert b1700["wechat_receipt"]["pushid"] == "75361078"
    assert b1700["immutable_original_parameters"]["stop_loss"] == 47827.8344
    assert b1700["immutable_original_parameters"]["take_profit"] == 45793.8733
    assert b1700["actual_publication_time_tracking"]["publication_time_utc"] == "2026-12-14T09:15:03Z"
    assert b1700["capital_accounting_linkage"]["double_counted_in_unified_ledger"] is False
    assert (PROJECT_ROOT / "CRYPTO_PHASE13D_BTC_1700_RECONCILIATION.json").is_file()

    mon = build_prospective_performance_monitor(cfg, write_root_deliverables=False)
    assert mon["overall_profitability_verdict"] == "PROFITABILITY_NOT_PROVEN"
    assert len(mon["groups"]["unified_policy5_recommendations"]) == 1
    assert len(mon["groups"]["phase13b_challenger"]) == 1
    assert len(mon["groups"]["phase13a_strategies"]) == 5
    assert len(mon["groups"]["phase13bc_7sleeve_portfolios"]) == 5
    assert len(mon["groups"]["v1_baseline_strategies"]) == 3
    # Honest disclosure on 7d / 30d windows when observation span < 7 days!
    u_w = mon["groups"]["unified_policy5_recommendations"][0]["windows"]
    assert set(u_w.keys()) == {"last_24h", "last_7d", "last_30d", "since_activation"}
    assert u_w["last_7d"]["window_fully_populated"] is False
    assert u_w["last_30d"]["window_fully_populated"] is False
    assert "INSUFFICIENT_SAMPLE" in u_w["since_activation"]["sample_adequacy"]


def test_phase13d_parameter_freeze_drift_guard_and_watchdog_recovery() -> None:
    cfg = load_config()
    v_live = verify_prospective_parameter_freeze(cfg)
    assert v_live["status"] == "PASS"
    assert v_live["models_verified"] == 9
    assert v_live["contracts_verified"] == 7

    # Test isolated drift detection on a copied preregistration file
    tmp_art = PROJECT_ROOT / "artifacts" / "phase13d" / f"_pytest_freeze_{uuid.uuid4().hex[:8]}"
    try:
        for sub, fname in (
            ("phase10b", "phase10b_preregistration.json"),
            ("phase13a", "phase13a_preregistered_strategies.json"),
            ("phase13b", "phase13b_preregistered_strategies.json"),
            ("phase13bc", "phase13bc_7sleeve_preregistered.json"),
        ):
            dst = tmp_art / sub / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cfg.artifacts_dir / sub / fname, dst)
        iso_cfg = cfg.model_copy(update={"artifacts_dir_override": tmp_art})
        seal_prospective_parameter_freeze(iso_cfg, overwrite=True, write_root_deliverable=False)
        assert verify_prospective_parameter_freeze(iso_cfg)["status"] == "PASS"
        # Tamper a strategy preregistration -> MUST detect drift immediately!
        tamper_p = tmp_art / "phase13b" / "phase13b_preregistered_strategies.json"
        tamper_p.write_text(tamper_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        v_drift = verify_prospective_parameter_freeze(iso_cfg)
        assert v_drift["status"] == "FAIL"
        assert "frozen_contract_drift:phase13b_preregistration" in v_drift["drifts"]

        # Test confirmed failure -> confirmed recovery watchdog state machine & bilingual rendering
        import importlib.util

        spec = importlib.util.spec_from_file_location("wd_mod", PROJECT_ROOT / "scripts" / "run_phase9_ops_watchdog.py")
        assert spec and spec.loader
        wd_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wd_mod)

        inc_p = tmp_art / "ops_incident_state.json"
        t0 = wd_mod.evaluate_watchdog_incident_transition(inc_p, [], now_utc=datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc))
        assert t0["transition"] == "NO_TRANSITION"
        t1 = wd_mod.evaluate_watchdog_incident_transition(
            inc_p, ["v1_paper_ledger_integrity_fail"], now_utc=datetime(2026, 12, 14, 12, 59, tzinfo=timezone.utc)
        )
        assert t1["transition"] == "CONFIRMED_FAILURE_ALERT"
        t2 = wd_mod.evaluate_watchdog_incident_transition(inc_p, [], now_utc=datetime(2026, 12, 14, 13, 15, tzinfo=timezone.utc))
        assert t2["transition"] == "CONFIRMED_SYSTEM_RECOVERY"
        assert t2["resolved_failures"] == ["v1_paper_ledger_integrity_fail"]
        t3 = wd_mod.evaluate_watchdog_incident_transition(inc_p, [], now_utc=datetime(2026, 12, 14, 13, 25, tzinfo=timezone.utc))
        assert t3["transition"] == "NO_TRANSITION"

        r_ttl, r_body = render_bilingual_system_recovery(
            summary_zh="账本并发校验已恢复正常",
            summary_en="Ledger concurrency check restored",
            resolved_areas_bilingual=["主预测账本完整性校验失败 / Primary ledger integrity check failed"],
            incident_started_at_utc="2026-12-14T12:59:29Z",
        )
        assert r_ttl.startswith("✅ 系统恢复 | SYSTEM RECOVERY")
        assert "恢复时间" in r_body and "原告警时间" in r_body

        d_ttl, d_body = render_bilingual_profitability_report(
            prospective_strategies=[],
            live_regime_and_signals={"primary_regime": "HIGH_VOLATILITY", "signals": []},
            system_health={"all_healthy": True, "ledgers_passed": 10, "ledgers_total": 10, "parameter_freeze_status": "PASS", "perp_14_coverage": "14/14"},
        )
        assert "盈利报告 | PROFITABILITY REPORT" in d_ttl
        assert "当前市场状态与在途主推荐" in d_body
        assert "系统健康状态 / System Health" in d_body
        assert "10/10 PASS" in d_body
    finally:
        if tmp_art.exists():
            shutil.rmtree(tmp_art, ignore_errors=True)


def test_phase13d_round1_audit_fixes_p10b_concurrency_algebraic_conservation_rolling_and_ux() -> None:
    """Comprehensive verification of ALL Phase 13D Round-1 Auditor A & Auditor B fixes."""
    from crypto_assistant_v1.notifications.wechat_serverchan import format_wechat_phase12_research_signal_zh
    from crypto_assistant_v1.phase10b.portfolios import Phase10BPortfolioLedger
    from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import Phase13BCSevenSleeveLedger
    from crypto_assistant_v1.phase13d.prospective_monitor import _collect_event_ledger_group_rows

    tmp_root = PROJECT_ROOT / "artifacts" / "phase13d" / f"_pytest_r1_fixes_{uuid.uuid4().hex[:8]}"
    try:
        # 1. A-M1: Phase10BPortfolioLedger blocking LOCK_EX writers + read-only LOCK_SH verifiers
        p10b_dir = tmp_root / "p10b"
        p10b_w = Phase10BPortfolioLedger(p10b_dir, read_only=False)
        # Touch initial admission so .ledger_write.lock exists before concurrent readers begin
        p10b_w.record_admission_if_new(
            {
                "admission_key": "adm_seed",
                "recorded_at_utc": "2026-12-14T10:00:00Z",
                "portfolio_id": "P10B_TEST_10K_1X",
                "strategy_id": "V1_12H_SHORT",
                "signal_id": "sig_seed",
                "symbol": "BTC",
                "horizon": "12h",
                "side": "SHORT",
                "frozen_at_utc": "2026-12-14T10:00:00Z",
                "execution_mode_tag": "STRICTLY_PROSPECTIVE_LIVE_PAPER",
                "decision": "ADMITTED",
                "rejection_code": None,
                "filled_notional_usdt": 1000.0,
                "locked_margin_usdt": 1000.0,
                "entry_fill_price": 47000.0,
            }
        )
        assert p10b_w.write_lock_path.is_file()
        w_errs: list[str] = []
        r_errs: list[str] = []
        stop_ev = threading.Event()
        ro_checks = {"n": 0}

        def _p10b_writer(tid: int) -> None:
            led = Phase10BPortfolioLedger(p10b_dir, read_only=False)
            for i in range(10):
                try:
                    led.record_admission_if_new(
                        {
                            "admission_key": f"adm_{tid}_{i}",
                            "recorded_at_utc": f"2026-12-14T10:{i:02d}:00Z",
                            "portfolio_id": "P10B_TEST_10K_1X",
                            "strategy_id": "V1_12H_SHORT",
                            "signal_id": f"sig_{tid}_{i}",
                            "symbol": "BTC",
                            "horizon": "12h",
                            "side": "SHORT",
                            "frozen_at_utc": f"2026-12-14T10:{i:02d}:00Z",
                            "execution_mode_tag": "STRICTLY_PROSPECTIVE_LIVE_PAPER",
                            "decision": "ADMITTED",
                            "rejection_code": None,
                            "filled_notional_usdt": 1000.0,
                            "locked_margin_usdt": 1000.0,
                            "entry_fill_price": 47000.0 + i,
                        }
                    )
                    led.record_cycle_snapshot_if_new(
                        {
                            "snapshot_id": f"snap_{tid}_{i}",
                            "recorded_at_utc": f"2026-12-14T10:{i:02d}:05Z",
                            "protocol_sha256": "abc123",
                            "newly_recorded_admissions": 1,
                            "newly_recorded_settlements": 0,
                        }
                    )
                except Exception as exc:
                    w_errs.append(f"t{tid}_{i}:{type(exc).__name__}:{exc}")

        def _p10b_reader() -> None:
            ro = Phase10BPortfolioLedger(p10b_dir, read_only=True)
            while not stop_ev.is_set():
                try:
                    v = ro.verify_integrity()
                    ro_checks["n"] += 1
                    if v["status"] != "PASS":
                        r_errs.append(f"ro_fail:{v}")
                except Exception as exc:
                    r_errs.append(f"ro_exc:{type(exc).__name__}:{exc}")

        tw1 = threading.Thread(target=_p10b_writer, args=(1,))
        tw2 = threading.Thread(target=_p10b_writer, args=(2,))
        tr1 = threading.Thread(target=_p10b_reader, daemon=True)
        tr1.start()
        tw1.start()
        tw2.start()
        tw1.join(timeout=20)
        tw2.join(timeout=20)
        stop_ev.set()
        tr1.join(timeout=10)
        assert not w_errs, f"Phase10B writer errors: {w_errs}"
        assert not r_errs, f"Phase10B concurrent reader errors: {r_errs}"
        assert ro_checks["n"] >= 3
        v_p10b = Phase10BPortfolioLedger(p10b_dir, read_only=True).verify_integrity()
        assert v_p10b["status"] == "PASS"
        assert v_p10b["counts"]["portfolio_admissions"] == 21
        assert v_p10b["counts"]["portfolio_cycle_snapshots"] == 20

        # 2. A-B1 & A-M2: 7-Sleeve DAILY_SETTLEMENT rolling window separation + fees_usdt plural + no stale cum_real leak
        s7_dir = tmp_root / "p13bc_7s"
        s7_led = Phase13BCSevenSleeveLedger(s7_dir, read_only=False)
        now_dt = datetime(2026, 12, 16, 12, 0, 0, tzinfo=timezone.utc)
        # Insert 2 DAILY_SETTLEMENT events: one 36h ago (+45 net, 6 costs, -1.5 funding), one 6h ago (-20 net, 5 costs, +0.8 funding)
        s7_led.commit_events_and_state(
            "P13B_PORT_RISK_PARITY_1X",
            events=[
                {
                    "event_id": "7s_day1",
                    "event_type": "DAILY_SETTLEMENT",
                    "bar_close_utc": "2026-12-15T00:00:00Z",
                    "payload": {
                        "net_pnl_usdt": 45.0,
                        "fee_usdt": 4.0,
                        "slippage_usdt": 2.0,
                        "total_friction_usdt": 6.0,
                        "funding_pnl_usdt": -1.5,
                        "post_equity_usdt": 10045.0,
                    },
                },
                {
                    "event_id": "7s_day2",
                    "event_type": "DAILY_SETTLEMENT",
                    "bar_close_utc": "2026-12-16T06:00:00Z",
                    "payload": {
                        "net_pnl_usdt": -20.0,
                        "fees_usdt": 3.5,
                        "slippage_usdt": 1.5,
                        "funding_pnl_usdt": 0.8,
                        "post_equity_usdt": 10025.0,
                    },
                },
            ],
            state={"equity_usdt": 10025.0},
        )
        # Verify rolling windows strictly separate 36h event from last_24h!
        s7_status_p = s7_dir / "phase13bc_7sleeve_live_status.json"
        s7_status_p.write_text(
            json.dumps(
                {
                    "strategies": [
                        {
                            "strategy_id": "P13B_PORT_RISK_PARITY_1X",
                            "realized_net_pnl_usdt": 25.0,
                            "unrealized_net_pnl_usdt": 0.0,
                            "cumulative_fees_usdt": 7.5,
                            "cumulative_slippage_usdt": 3.5,
                            "cumulative_funding_pnl_usdt": -0.7,
                            "max_drawdown_pct": 0.2,
                            "open_positions": 0,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        rows_7s = _collect_event_ledger_group_rows(
            group_name="PHASE13BC_7SLEEVE_PORTFOLIOS",
            strategy_ids=("P13B_PORT_RISK_PARITY_1X",),
            status_path=s7_status_p,
            db_path=s7_led.db_path,
            events_table="p13bc_7s_events",
            now_dt=now_dt,
            close_event_types=("DAILY_SETTLEMENT", "POSITION_CLOSED"),
        )
        wins_7s = rows_7s[0]["windows"]
        assert wins_7s["last_24h"]["settled_trades"] == 1
        assert abs(wins_7s["last_24h"]["realized_net_pnl_usdt"] - (-20.0)) < 1e-4
        assert abs(wins_7s["last_24h"]["trading_costs_usdt"] - 5.0) < 1e-4
        assert abs(wins_7s["last_24h"]["funding_pnl_usdt"] - 0.8) < 1e-4
        assert wins_7s["last_24h"]["win_rate_pct"] == 0.0
        assert wins_7s["since_activation"]["settled_trades"] == 2
        assert abs(wins_7s["since_activation"]["realized_net_pnl_usdt"] - 25.0) < 1e-4
        assert abs(wins_7s["since_activation"]["trading_costs_usdt"] - 11.0) < 1e-4
        assert abs(wins_7s["since_activation"]["funding_pnl_usdt"] - (-0.7)) < 1e-4
        assert wins_7s["since_activation"]["win_rate_pct"] == 50.0
        assert abs(wins_7s["since_activation"]["profit_factor"] - 2.25) < 1e-3

        # 3. A-M3: Parameter freeze fails closed on deleted manifest & stripped key!
        cfg = load_config()
        fz_art = tmp_root / "fz_art"
        for sub, fname in (
            ("phase10b", "phase10b_preregistration.json"),
            ("phase13a", "phase13a_preregistered_strategies.json"),
            ("phase13b", "phase13b_preregistered_strategies.json"),
            ("phase13bc", "phase13bc_7sleeve_preregistered.json"),
        ):
            dst = fz_art / sub / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cfg.artifacts_dir / sub / fname, dst)
        fz_cfg = cfg.model_copy(update={"artifacts_dir_override": fz_art})
        # Missing manifest with require_initialized=True MUST FAIL CLOSED!
        v_missing = verify_prospective_parameter_freeze(fz_cfg, require_initialized=True)
        assert v_missing["status"] == "FAIL"
        assert "missing_freeze_manifest_after_initialization" in v_missing["drifts"]
        # Seal then strip one key from frozen_contracts -> MUST FAIL CLOSED!
        seal_prospective_parameter_freeze(fz_cfg, overwrite=True, write_root_deliverable=False)
        mp = fz_art / "phase13d" / "prospective_freeze_manifest.json"
        mdoc = json.loads(mp.read_text(encoding="utf-8"))
        mdoc["frozen_contracts_sha256"].pop("phase13b_preregistration")
        mp.write_text(json.dumps(mdoc), encoding="utf-8")
        v_stripped = verify_prospective_parameter_freeze(fz_cfg, require_initialized=True)
        assert v_stripped["status"] == "FAIL"
        assert any("freeze_manifest_missing_contracts" in d for d in v_stripped["drifts"])

        # 4. B-MAJOR-2 & B-MINOR-4: Exact algebraic conservation across OPEN -> REDUCE -> CLOSE + BEFORE DELETE trigger!
        lc_dir = tmp_root / "rec_lc"
        rled = WeChatRecommendationProspectiveLedger(lc_dir, read_only=False)
        rid = "REC-BTC-SHORT-20261214T100000Z-aabbccdd"
        rled.open_recommendation(
            recommendation_id=rid,
            instrument="BTC-USDT",
            side="SHORT",
            owner_strategy_id="V1_12H_SHORT",
            signal_origin="EXISTING_BASELINE",
            source_ref="pred_aabbccdd",
            opened_at_utc="2026-12-14T10:00:00Z",
            expiration_utc="2026-12-14T22:00:00Z",
            entry_reference=[47000.0, 47100.0],
            paper_fill_price=47050.0,
            notional_usdt=3333.33,
            stop_loss=47900.0,
            take_profit=45800.0,
            calibrated_prob=0.71,
            expected_net_return=0.004,
            wechat_receipt_id=201,
            wechat_pushid="push_201",
            wechat_published_at_utc="2026-12-14T10:01:00Z",
        )
        # B-MINOR-4: BEFORE DELETE trigger MUST block deletion of unified_rec_positions!
        con_del = sqlite3.connect(str(rled.db_path))
        try:
            with pytest.raises(sqlite3.IntegrityError, match="IMMUTABLE_WECHAT_REC_POSITION_DELETE_FORBIDDEN"):
                con_del.execute("DELETE FROM unified_rec_positions WHERE recommendation_id = ?", (rid,))
        finally:
            con_del.close()
        # Partial reduce with $2.00 pre-reduce settled funding -> $1.00 realized, $1.00 carried on remaining half
        red_res = rled.reduce_active_recommendation(
            recommendation_id=rid,
            reduce_fraction=0.5,
            observed_price=46500.0,
            accrued_funding_usdt=2.0,
            now_utc=datetime(2026, 12, 14, 14, 0, tzinfo=timezone.utc),
        )
        assert red_res["status"] == "REDUCED"
        assert abs(red_res["realized_leg_funding_pnl_usdt"] - 1.0) < 1e-4
        # Remaining half accrues +0.50 post-reduce funding -> total remaining accrued = 1.50 -> closes at TP!
        cls_res = rled.update_or_close_active_recommendation(
            recommendation_id=rid,
            observed_price=45750.0,
            bar_path_low=45750.0,
            accrued_funding_usdt=1.5,
            now_utc=datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc),
        )
        assert cls_res["status"] == "CLOSED"
        assert abs(cls_res["funding_pnl_usdt"] - 2.5) < 1e-4
        # EXACT ALGEBRAIC CONSERVATION: gross_pnl + funding - total_friction == net_pnl!
        assert abs((cls_res["gross_pnl_usdt"] + cls_res["funding_pnl_usdt"] - cls_res["total_friction_usdt"]) - cls_res["net_pnl_usdt"]) < 0.01
        prof_s = rled.compute_profitability_summary()
        assert abs(prof_s["total_trading_costs_usdt"] - cls_res["total_friction_usdt"]) < 0.01
        assert abs(prof_s["total_funding_pnl_usdt"] - 2.5) < 0.01
        assert rled.verify_integrity()["immutability_triggers_verified"] is True

        # 5. B-MAJOR-3 & B-MINOR-1: Primary OPEN_SHORT NEVER mislabeled Existing Position by Phase 10B + REDUCE/INVALIDATED titles
        sol_open_sig = {
            "instrument": "SOL-USDT",
            "exchange": "OKX",
            "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
            "recommendation_id": "REC-SOL-SHORT-20261214T135850Z-5b26916b",
            "action": "OPEN_SHORT",
            "observed_price": 57.69,
            "entry_reference": [57.632, 57.748],
            "take_profit": 56.248,
            "stop_loss": 58.746,
            "calibrated_directional_probability": 0.654,
            "expected_net_return_after_costs": 0.0082,
            "prediction_horizon": "12h",
            "signal_expiration_utc": "2026-12-15T01:58:50Z",
            "risk_level": "HIGH",
            "market_regime": "HIGH_VOLATILITY",
            "strategy_id": "V1_12H_SHORT",
        }
        # Pass an independent Phase 10B open SOL SHORT -> Primary OPEN_SHORT MUST still render NEW_ENTRY!
        t_sol, b_sol = format_wechat_phase12_research_signal_zh(
            [sol_open_sig],
            open_positions=[{"instrument": "SOL-USDT", "side": "SHORT", "entry_fill_price": 57.77}],
            now_utc=datetime(2026, 12, 14, 14, 2, tzinfo=timezone.utc),
        )
        assert "持仓中" not in t_sol
        assert "新开仓研究信号" in b_sol and "非新入场机会" not in b_sol
        # Multi-signal title supports REDUCE_SHORT & INVALIDATED
        t_multi, _ = format_wechat_phase12_research_signal_zh(
            [
                {"instrument": "BTC-USDT", "action": "REDUCE_SHORT", "observed_price": 46500.0},
                {"instrument": "ETH-USDT", "action": "INVALIDATED", "observed_price": 1450.0},
            ],
            now_utc=datetime(2026, 12, 14, 14, 2, tzinfo=timezone.utc),
        )
        assert "BTC-USDT减空" in t_multi and "ETH-USDT失效" in t_multi

        # 6. B-MINOR-2: Watchdog identical-incident NO_TRANSITION + live-status JSON re-check clears transient stale
        import importlib.util

        spec = importlib.util.spec_from_file_location("wd_mod_r1", PROJECT_ROOT / "scripts" / "run_phase9_ops_watchdog.py")
        assert spec and spec.loader
        wd_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wd_mod)
        inc_p2 = tmp_root / "ops_inc2.json"
        r_a = wd_mod.evaluate_watchdog_incident_transition(inc_p2, ["v1_paper_ledger_integrity_fail"], now_utc=now_dt)
        assert r_a["transition"] == "CONFIRMED_FAILURE_ALERT"
        r_b = wd_mod.evaluate_watchdog_incident_transition(inc_p2, ["v1_paper_ledger_integrity_fail"], now_utc=now_dt + timedelta(minutes=5))
        assert r_b["transition"] == "NO_TRANSITION"
        # Fresh phase13a_live_status.json causes _reconfirm_failures_once to clear transient stale alert
        p13a_st = fz_art / "phase13a" / "phase13a_live_status.json"
        p13a_st.write_text(json.dumps({"updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "strategies": []}), encoding="utf-8")
        conf, cleared = wd_mod._reconfirm_failures_once(fz_cfg, ["phase13a_live_status_stale"], delay_seconds=0.0)
        assert conf == [] and cleared == ["phase13a_live_status_stale"]
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def test_phase13d_round2_audit_fixes_wal_ro_no_shm_1m_cache_and_zero_double_count() -> None:
    """Explicit regression proofs for Round-2 Auditor A & B findings:
    - A-R2-B1 / B2-BLOCKING-1: WAL-mode read-only verify_integrity when -shm & -wal are absent.
    - B2-MAJOR-1: _load_post_freeze_ohlcv_bars() 1m cache re-queries when called with earlier frozen_at_utc.
    - A-R2-M1: Quattro 4H round-trip POSITION_CLOSED + POSITION_OPENED zero entry-friction double-counting.
    - A-R2-M2 / B2-MINOR-1: POLICY_5 active partial-REDUCE rolling window zero funding double-counting.
    """
    from crypto_assistant_v1.phase10.prospective_cohorts import ProspectiveCohortLedger
    from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
    from crypto_assistant_v1.phase10b.portfolios import Phase10BPortfolioLedger
    from crypto_assistant_v1.phase12.signal_engine import _load_post_freeze_ohlcv_bars
    from crypto_assistant_v1.phase13a.live_paper_engine import Phase13AProspectiveLedger
    from crypto_assistant_v1.phase13d.prospective_monitor import (
        _collect_event_ledger_group_rows,
        _collect_unified_policy5_row,
    )

    tmp_root = PROJECT_ROOT / "artifacts" / "phase13d" / f"_pytest_r2_fixes_{uuid.uuid4().hex[:8]}"
    try:
        # 1. A-R2-B1 / B2-BLOCKING-1: Cleanly checkpointed WAL DBs with NO -shm and NO -wal MUST PASS read_only=True!
        v1_dir = tmp_root / "v1"
        _mp_v1_writer_worker(str(v1_dir), 1, 2)
        v1_db = v1_dir / "paper_ledger.db"
        c_chk = sqlite3.connect(str(v1_db))
        c_chk.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        c_chk.close()
        for suf in ("-shm", "-wal"):
            p_side = Path(str(v1_db) + suf)
            if p_side.exists():
                p_side.unlink()
        assert not Path(str(v1_db) + "-shm").exists()
        assert ProspectivePaperLedger(v1_dir, read_only=True).verify_integrity()["status"] == "PASS"

        # Phase 10A annotation verifier cross-checking WAL paper_ledger.db with NO -shm!
        p10a_dir = tmp_root / "p10a"
        HistoricalCorrectionAnnotationLedger(p10a_dir, read_only=False)
        assert HistoricalCorrectionAnnotationLedger(p10a_dir, read_only=True).verify_integrity(paper_db_path=v1_db)["status"] == "PASS"

        # Phase 10B portfolio ledger with NO -shm and NO -wal!
        p10b_dir = tmp_root / "p10b"
        p10b = Phase10BPortfolioLedger(p10b_dir, read_only=False)
        p10b.record_admission_if_new(
            {
                "admission_key": "adm_wal_ro",
                "recorded_at_utc": "2026-12-14T10:00:00Z",
                "portfolio_id": "P10B_TEST",
                "strategy_id": "V1_12H_SHORT",
                "signal_id": "sig_wal_ro",
                "symbol": "BTC",
                "horizon": "12h",
                "side": "SHORT",
                "frozen_at_utc": "2026-12-14T10:00:00Z",
                "execution_mode_tag": "STRICTLY_PROSPECTIVE_LIVE_PAPER",
                "decision": "ADMITTED",
                "rejection_code": None,
                "filled_notional_usdt": 1000.0,
                "locked_margin_usdt": 1000.0,
                "entry_fill_price": 47000.0,
            }
        )
        c2 = sqlite3.connect(str(p10b.db_path))
        c2.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        c2.close()
        for suf in ("-shm", "-wal"):
            p_side = Path(str(p10b.db_path) + suf)
            if p_side.exists():
                p_side.unlink()
        assert not Path(str(p10b.db_path) + "-shm").exists()
        assert Phase10BPortfolioLedger(p10b_dir, read_only=True).verify_integrity()["status"] == "PASS"

        # Phase 10 cohort ledger with NO -shm and NO -wal!
        p10_dir = tmp_root / "p10"
        p10 = ProspectiveCohortLedger(p10_dir, read_only=False)
        c3 = sqlite3.connect(str(p10.db_path))
        c3.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        c3.close()
        for suf in ("-shm", "-wal"):
            p_side = Path(str(p10.db_path) + suf)
            if p_side.exists():
                p_side.unlink()
        assert not Path(str(p10.db_path) + "-shm").exists()
        assert ProspectiveCohortLedger(p10_dir, read_only=True).verify_integrity()["status"] == "PASS"

        # 2. B2-MAJOR-1: Shared _cache across later (T-5m) then earlier (T-15m) frozen_at_utc MUST NOT truncate 1m bars!
        data_tmp = tmp_root / "data_iso"
        ms_db = data_tmp / "phase9" / "microstructure_stream.db"
        ms_db.parent.mkdir(parents=True, exist_ok=True)
        con_ms = sqlite3.connect(str(ms_db))
        con_ms.execute(
            """
            CREATE TABLE ohlcv_live (
                symbol TEXT, market_type TEXT, timeframe TEXT, ts_ms INTEGER,
                timestamp_utc TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL
            );
            """
        )
        t0 = datetime(2026, 12, 14, 14, 0, 0, tzinfo=timezone.utc)
        for m in range(20):
            tm = t0 + timedelta(minutes=m)
            hi = 48500.0 if m == 2 else 47050.0  # Early spike at T+2m (inside T-15m window, outside T-5m window!)
            con_ms.execute(
                "INSERT INTO ohlcv_live VALUES ('BTC','swap','1m',?,?,?,?,?,?,100.0)",
                (int(tm.timestamp() * 1000), tm.strftime("%Y-%m-%dT%H:%M:%SZ"), 47000.0, hi, 46950.0, 47010.0),
            )
        con_ms.commit()
        con_ms.close()

        cfg_iso = load_config().model_copy(update={"data_dir_override": data_tmp})
        shared_cache: dict[tuple[str, str], object] = {}
        now_t = t0 + timedelta(minutes=20)
        # First query with LATER frozen_at_utc (T+15m) -> caches narrow [T+15m, T+20m]
        bars_late = _load_post_freeze_ohlcv_bars(cfg_iso, "BTC", (t0 + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ"), now_t, _cache=shared_cache)
        assert len(bars_late) == 5 and float(bars_late["high"].max()) == 47050.0
        # Second query with EARLIER frozen_at_utc (T+0m) sharing _cache -> MUST re-query and capture m==2 spike (48500.0)!
        bars_early = _load_post_freeze_ohlcv_bars(cfg_iso, "BTC", t0.strftime("%Y-%m-%dT%H:%M:%SZ"), now_t, _cache=shared_cache)
        assert len(bars_early) == 20 and float(bars_early["high"].max()) == 48500.0

        # 3. A-R2-M1: Quattro 4H POSITION_OPENED + round-trip POSITION_CLOSED MUST NOT double-count entry friction!
        q_dir = tmp_root / "p13a_q"
        q_led = Phase13AProspectiveLedger(q_dir, read_only=False)
        q_led.commit_events_and_state(
            "P12_UNCOND_QUATTRO_MULTI_1X",
            pending_events=[
                {
                    "event_id": "q_open_1",
                    "strategy_id": "P12_UNCOND_QUATTRO_MULTI_1X",
                    "portfolio_type": "PERP",
                    "timeframe": "4h",
                    "event_type": "POSITION_OPENED",
                    "bar_close_utc": "2026-12-16T04:00:00Z",
                    "next_bar_close_utc": "2026-12-16T08:00:00Z",
                    "payload": {"symbol": "BTC", "fees_usdt": 2.0, "slippage_usdt": 1.0},
                },
                {
                    "event_id": "q_close_1",
                    "strategy_id": "P12_UNCOND_QUATTRO_MULTI_1X",
                    "portfolio_type": "PERP",
                    "timeframe": "4h",
                    "event_type": "POSITION_CLOSED",
                    "bar_close_utc": "2026-12-16T08:00:00Z",
                    "next_bar_close_utc": "2026-12-16T12:00:00Z",
                    "payload": {
                        "symbol": "BTC",
                        "fees_usdt": 4.0,
                        "slippage_usdt": 2.0,
                        "total_friction_usdt": 6.0,
                        "funding_pnl_usdt": 0.5,
                        "net_pnl_usdt": 30.0,
                    },
                },
            ],
            state={"equity_usdt": 10030.0},
        )
        q_st_p = q_dir / "phase13a_live_status.json"
        q_st_p.write_text(
            json.dumps(
                {
                    "strategies": [
                        {
                            "strategy_id": "P12_UNCOND_QUATTRO_MULTI_1X",
                            "realized_net_pnl_usdt": 30.0,
                            "unrealized_net_pnl_usdt": 0.0,
                            "cumulative_fees_usdt": 4.0,
                            "cumulative_slippage_usdt": 2.0,
                            "cumulative_funding_pnl_usdt": 0.5,
                            "max_drawdown_pct": 0.0,
                            "open_positions": 0,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        q_rows = _collect_event_ledger_group_rows(
            group_name="PHASE13A_CANDIDATES",
            strategy_ids=("P12_UNCOND_QUATTRO_MULTI_1X",),
            status_path=q_st_p,
            db_path=q_led.db_path,
            events_table="p13a_ledger_events",
            now_dt=datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc),
            close_event_types=("POSITION_CLOSED",),
        )
        assert abs(q_rows[0]["windows"]["last_24h"]["trading_costs_usdt"] - 6.0) < 1e-4
        assert abs(q_rows[0]["windows"]["since_activation"]["trading_costs_usdt"] - 6.0) < 1e-4

        # 4. A-R2-M2 / B2-MINOR-1: POLICY_5 active partial-REDUCE rolling funding MUST NOT double-count realized_funding_usdt!
        p5_art = tmp_root / "p5_art"
        p5_led = WeChatRecommendationProspectiveLedger(p5_art / "phase13bc", read_only=False)
        p5_rid = "REC-BTC-SHORT-20261216T020000Z-12345678"
        p5_led.open_recommendation(
            recommendation_id=p5_rid,
            instrument="BTC-USDT",
            side="SHORT",
            owner_strategy_id="V1_12H_SHORT",
            signal_origin="EXISTING_BASELINE",
            source_ref="pred_12345678",
            opened_at_utc="2026-12-16T02:00:00Z",
            expiration_utc="2026-12-16T14:00:00Z",
            entry_reference=[47000.0, 47100.0],
            paper_fill_price=47050.0,
            notional_usdt=3333.33,
            stop_loss=47900.0,
            take_profit=45800.0,
            calibrated_prob=0.71,
            expected_net_return=0.004,
            wechat_receipt_id=301,
            wechat_pushid="push_301",
            wechat_published_at_utc="2026-12-16T02:01:00Z",
        )
        p5_led.reduce_active_recommendation(
            recommendation_id=p5_rid,
            reduce_fraction=0.5,
            observed_price=46600.0,
            accrued_funding_usdt=2.0,
            now_utc=datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc),
        )
        p5_cfg = load_config().model_copy(update={"artifacts_dir_override": p5_art})
        p5_row = _collect_unified_policy5_row(p5_cfg, now_dt=datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc))
        # Total funding = $1.00 realized on reduced half + $1.00 accrued on remaining half = $2.00 (NOT $3.00!)
        assert abs(p5_row["windows"]["since_activation"]["funding_pnl_usdt"] - 2.0) < 1e-4
        assert abs(p5_row["windows"]["last_24h"]["funding_pnl_usdt"] - 2.0) < 1e-4
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
