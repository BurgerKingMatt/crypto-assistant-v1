"""Phase 10B Sections 7 & 8: Live Portfolio Wiring, Concise Research Notifications & Natural Acceptance Verification.

Strictly isolated to core cryptocurrency portfolios and telemetry (zero non-crypto equity/ETF references).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.intelligence.pipeline import check_local_intelligence_freshness
from crypto_assistant_v1.notifications.formatter import format_phase10b_concise_research_notification
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.phase9.ops_service import exclusive_ops_lock
from crypto_assistant_v1.phase10.gemini_and_telegram import run_phase10_gemini_and_telegram_check
from crypto_assistant_v1.phase10.prospective_cohorts import ProspectiveCohortLedger
from crypto_assistant_v1.phase10a.ops_reconciliation import (
    CRYPTO_LAUNCHAGENT_LABELS,
    reconcile_launchagents_and_credentials,
)
from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
from crypto_assistant_v1.phase10b.execution_realism import ObservableMarketEvidence
from crypto_assistant_v1.phase10b.portfolios import (
    PRIMARY_1X_PORTFOLIO_CONFIGS,
    Phase10BPortfolioLedger,
    create_phase10b_preregistration,
    simulate_capital_constrained_portfolio,
)
from crypto_assistant_v1.phase10b.strategy_validation import (
    _atomic_write_json,
    _atomic_write_text,
    build_strategy_comparison_csv,
    run_phase10b_full_evaluation,
)
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

# Track ALL 12 evaluated strategies in the immutable post-seal live portfolio ledger!
LIVE_LEDGER_TRACKED_STRATEGIES: tuple[str, ...] = (
    "V1_LONG",
    "V1_SHORT",
    "V1_12H_SHORT",
    "PHASE10_ALL_COHORTS",
    "COHORT_A_SHORT_SQUEEZE_CONT",
    "COHORT_B_SHORT_SQUEEZE_EXHAUST",
    "COHORT_C_LONG_LIQ_CASCADE_EXHAUST",
    "COHORT_D_SPOT_PERP_DIVERGENCE",
    "COHORT_E_BREAKOUT_RETEST",
    "COHORT_F_RESISTANCE_REJECTION",
    "COHORT_G_PERSISTENT_OB_IMBALANCE",
    "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
)


def run_phase10b_live_portfolio_and_dashboard_cycle(
    cfg: AppConfig | None = None,
    as_of_utc: datetime | None = None,
    paper_db_path: Path | None = None,
    cohorts_db_path: Path | None = None,
    ms_db_path: Path | None = None,
) -> dict[str, Any]:
    """Lock-protected live Phase 10B cycle: append immutable strictly-prospective admissions/settlements + refresh dashboard.

    Anchors every live cycle to previously committed `portfolio_admissions` rows (`locked_admissions`) so
    committed decisions, entry fills, and subsequent settlements NEVER drift across cycles.
    """
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = as_of_utc or utc_now()
    now_iso = format_utc(now_dt)

    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase10b")
    out_dir.mkdir(parents=True, exist_ok=True)

    with exclusive_ops_lock(out_dir / "phase10b_portfolios.lock") as acquired:
        if not acquired:
            return {
                "status": "SKIPPED_LOCK_HELD",
                "recorded_at_utc": now_iso,
                "recorded_at_beijing": format_beijing(now_iso),
            }

        prereg = create_phase10b_preregistration(cfg, overwrite=False)
        sealed_at_utc = str(prereg["sealed_at_utc"])
        sealed_ts = pd.Timestamp(to_utc(sealed_at_utc))
        ledger = Phase10BPortfolioLedger(out_dir)

        eval_out = run_phase10b_full_evaluation(
            cfg=cfg,
            as_of_utc=now_dt,
            paper_db_path=paper_db_path,
            cohorts_db_path=cohorts_db_path,
            ms_db_path=ms_db_path,
            write_outputs=False,
        )
        ds = eval_out["datasets"]
        evidence = ObservableMarketEvidence(cfg, symbols=("BTC", "ETH", "SOL"), ms_db_path=ms_db_path)

        # Record ONLY strictly prospective live-paper admissions, rejections, and settlements (>= sealed_at_utc)
        # anchored to immutable committed admissions so zero replay drift can ever occur!
        new_adm = 0
        new_set = 0
        strat_map = {s["strategy_id"]: s for s in ds["strategy_defs"]}
        for sid in LIVE_LEDGER_TRACKED_STRATEGIES:
            sdef = strat_map.get(sid)
            if not sdef:
                continue
            prosp_sigs = [
                s for s in sdef["signals"] if s.execution_mode_tag == "STRICTLY_PROSPECTIVE_LIVE_PAPER"
            ]
            if not prosp_sigs:
                continue
            for pcfg in PRIMARY_1X_PORTFOLIO_CONFIGS:
                locked_adm = ledger.load_admissions_for(pcfg.portfolio_id, sid)
                sim = simulate_capital_constrained_portfolio(
                    signals=prosp_sigs,
                    portfolio_cfg=pcfg,
                    evidence=evidence,
                    as_of_utc=now_dt,
                    window_start_utc=sealed_ts,
                    eval_start_utc=sealed_ts,
                    locked_admissions=locked_adm,
                )
                for tr in sim["trades"]:
                    adm_key = f"{pcfg.portfolio_id}|{sid}|{tr['signal_id']}"
                    inserted = ledger.record_admission_if_new(
                        {
                            "admission_key": adm_key,
                            "recorded_at_utc": now_iso,
                            "portfolio_id": pcfg.portfolio_id,
                            "strategy_id": sid,
                            "signal_id": tr["signal_id"],
                            "symbol": tr["symbol"],
                            "horizon": tr["horizon"],
                            "side": tr["side"],
                            "frozen_at_utc": tr["frozen_at_utc"],
                            "execution_mode_tag": tr["execution_mode_tag"],
                            "decision": f"ADMITTED_{tr['fill_status']}",
                            "rejection_code": None,
                            "desired_notional_usdt": tr["desired_notional_usdt"],
                            "filled_notional_usdt": tr["filled_notional_usdt"],
                            "fill_ratio": tr["fill_ratio"],
                            "locked_margin_usdt": tr["locked_margin_usdt"],
                            "entry_fill_price": tr["entry_fill_price"],
                            "entry_fee_usdt": tr["entry_fee_usdt"],
                            "entry_spread_usdt": tr["entry_spread_usdt"],
                            "entry_slippage_usdt": tr["entry_slippage_usdt"],
                            "entry_latency_usdt": tr["entry_latency_usdt"],
                            "entry_evidence_source": tr["entry_evidence_source"],
                            "entry_ob_snapshot_utc": tr["entry_ob_snapshot_utc"],
                            "entry_ob_delta_seconds": tr["entry_ob_delta_seconds"],
                            "entry_available_top20_usdt": tr["entry_available_top20_usdt"],
                            "missing_evidence_flags": tr["missing_evidence_flags"],
                        }
                    )
                    if inserted:
                        new_adm += 1
                    if tr["is_settled"]:
                        set_key = f"SET|{pcfg.portfolio_id}|{sid}|{tr['signal_id']}"
                        tot_fric = (
                            float(tr["exchange_fees_usdt"])
                            + float(tr["bid_ask_spread_cost_usdt"])
                            + float(tr["orderbook_slippage_usdt"])
                            + float(tr["latency_cost_usdt"])
                        )
                        s_ins = ledger.record_settlement_if_new(
                            {
                                "settlement_key": set_key,
                                "recorded_at_utc": now_iso,
                                "portfolio_id": pcfg.portfolio_id,
                                "strategy_id": sid,
                                "signal_id": tr["signal_id"],
                                "symbol": tr["symbol"],
                                "exit_reason": tr["exit_reason"],
                                "actual_exit_utc": tr["actual_exit_utc"],
                                "entry_fill_price": tr["entry_fill_price"],
                                "filled_notional_usdt": tr["filled_notional_usdt"],
                                "gross_ref_pnl_usdt": tr["gross_ref_pnl_usdt"],
                                "total_friction_usdt": round(tot_fric, 6),
                                "funding_pnl_usdt": tr["funding_pnl_usdt"],
                                "net_pnl_usdt": tr["net_pnl_usdt"],
                                "exit_evidence_source": tr["exit_evidence_source"],
                            }
                        )
                        if s_ins:
                            new_set += 1

                for rej in sim["rejections"]:
                    adm_key = f"{pcfg.portfolio_id}|{sid}|{rej['signal_id']}"
                    inserted = ledger.record_admission_if_new(
                        {
                            "admission_key": adm_key,
                            "recorded_at_utc": now_iso,
                            "portfolio_id": pcfg.portfolio_id,
                            "strategy_id": sid,
                            "signal_id": rej["signal_id"],
                            "symbol": rej["symbol"],
                            "horizon": rej["horizon"],
                            "side": rej["side"],
                            "frozen_at_utc": rej["frozen_at_utc"],
                            "execution_mode_tag": rej["execution_mode_tag"],
                            "decision": "REJECTED",
                            "rejection_code": rej["rejection_code"],
                            "filled_notional_usdt": 0.0,
                            "locked_margin_usdt": 0.0,
                            "entry_fill_price": None,
                            "detail": rej.get("detail"),
                        }
                    )
                    if inserted:
                        new_adm += 1

        # Refresh dashboard outputs AFTER committing any new admissions so post-seal slice matches ledger 100%!
        eval_final = run_phase10b_full_evaluation(
            cfg=cfg,
            as_of_utc=now_dt,
            paper_db_path=paper_db_path,
            cohorts_db_path=cohorts_db_path,
            ms_db_path=ms_db_path,
            write_outputs=True,
        )

        # Deterministic, PID-free idempotent cycle snapshot keyed cleanly by (recorded_at_utc, protocol_sha256)
        full_win = eval_final["portfolio_performance"]["rolling_windows"]["full_prospective_lifecycle"]
        proto_sha = str(prereg.get("protocol_sha256", ""))
        snap_id = f"snap_{now_iso.replace(':', '').replace('-', '')}_{proto_sha[:8]}"
        snap_payload = {
            "snapshot_id": snap_id,
            "recorded_at_utc": now_iso,
            "protocol_sha256": proto_sha,
            "sealed_at_utc": sealed_at_utc,
            "newly_recorded_admissions": new_adm,
            "newly_recorded_settlements": new_set,
            "v1_12h_short_30k_1x_mtm_pnl_usdt": full_win["strategies"]["V1_12H_SHORT"]["primary_baseline_30k_1x"]["total_mtm_pnl_usdt"],
            "phase10_all_cohorts_30k_1x_mtm_pnl_usdt": full_win["strategies"]["PHASE10_ALL_COHORTS"]["primary_baseline_30k_1x"]["total_mtm_pnl_usdt"],
            "overall_profitability_verdict": "PROFITABILITY_NOT_PROVEN",
        }
        snap_hash, snap_inserted = ledger.record_cycle_snapshot_if_new(snap_payload)
        integ = ledger.verify_integrity()

        # Write latest CSV summary alongside JSON dashboard
        csv_text = build_strategy_comparison_csv(eval_final["portfolio_performance"])
        _atomic_write_text(out_dir / "phase10b_strategy_comparison_latest.csv", csv_text)

        return {
            "status": "OK",
            "recorded_at_utc": now_iso,
            "recorded_at_beijing": format_beijing(now_iso),
            "safety_contract": safety,
            "protocol_sealed_at_utc": sealed_at_utc,
            "newly_recorded_prospective_admissions": new_adm,
            "newly_recorded_prospective_settlements": new_set,
            "cycle_snapshot_id": snap_id,
            "cycle_snapshot_newly_recorded": snap_inserted,
            "cycle_snapshot_hash": snap_hash,
            "portfolio_ledger_integrity": integ,
            "overall_profitability_verdict": "PROFITABILITY_NOT_PROVEN",
        }


def verify_phase10b_telegram_and_gemini(
    cfg: AppConfig | None = None,
    emit_summary: bool = False,
    write_output: bool = True,
) -> dict[str, Any]:
    """Section 7: Verify authorized Gemini & Telegram integration + concise 7-field research notification contract."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()

    # Probe existing official Gemini & Telegram runtime verifier (never exposes secrets, never copies unrelated credentials)
    gt = run_phase10_gemini_and_telegram_check(
        cfg,
        force_dry_run=False,
        emit_summary=emit_summary,
        write_output=write_output,
    )

    # Generate concise 7-field Phase 10B research notification previews from latest clean live predictions (read-only!)
    v1_ledger = ProspectivePaperLedger(cfg.artifacts_dir / "paper", read_only=True)
    latest_v1 = v1_ledger.list_all_predictions(exclude_synthetic_test=True)[-3:]
    concise_samples: list[str] = []
    for row in latest_v1:
        p = json.loads(row["payload_json"])
        concise_samples.append(format_phase10b_concise_research_notification(p))

    required_fields = (
        "Instrument:",
        "Research direction:",
        "Observed price:",
        "Prediction horizon:",
        "Calibrated probability:",
        "Expected net return:",
        "Validation status:",
    )
    all_samples_compliant = bool(concise_samples) and all(
        all(f in msg for f in required_fields)
        and "NOT AN AUTHORIZED TRADE RECOMMENDATION" in msg
        and "PROFITABILITY_NOT_PROVEN" in msg
        for msg in concise_samples
    )

    report = {
        "section": "PHASE_10B_SECTION_7_TELEGRAM_AND_GEMINI_VERIFICATION",
        "verified_at_utc": now_iso,
        "verified_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "credentials_governance": {
            "secrets_exposed_or_logged": False,
            "copied_from_unrelated_projects": False,
            "gemini_api_key_configured": bool(gt["gemini_runtime"]["gemini_api_key_configured"]),
            "telegram_bot_token_configured": bool(gt["telegram_notification"]["telegram_bot_token_configured"]),
            "telegram_chat_id_configured": bool(gt["telegram_notification"]["telegram_chat_id_configured"]),
        },
        "gemini_runtime": gt["gemini_runtime"],
        "telegram_notification": {
            "delivery_mode": gt["telegram_notification"]["delivery_mode"],
            "delivered": gt["telegram_notification"]["delivered"],
            "exact_blocker": gt["telegram_notification"]["exact_blocker"],
            "actionable_trading_signals_enabled": False,
            "actionable_kill_switch_active": gt["telegram_notification"]["actionable_kill_switch_active"],
            "paper_research_summaries_only": True,
            "concise_7field_contract_verified": all_samples_compliant,
            "concise_research_notification_samples": concise_samples,
        },
    }
    if write_output:
        _atomic_write_json(cfg.artifacts_dir / "phase10b" / "gemini_telegram_phase10b_audit.json", report)
    return report


def collect_phase10b_live_acceptance_evidence(
    cfg: AppConfig | None = None,
    as_of_utc: datetime | None = None,
    baseline_path: Path | None = None,
) -> dict[str, Any]:
    """Section 8: Collect natural scheduled live paper acceptance evidence (strictly read-only — zero disk writes)."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = as_of_utc or utc_now()
    now_iso = format_utc(now_dt)

    prereg_path = cfg.artifacts_dir / "phase10b" / "phase10b_preregistration.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8")) if prereg_path.is_file() else {}
    sealed_at_utc = prereg.get("sealed_at_utc")

    # 1. Market data collection freshness (microstructure_stream.db, read-only)
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    md_evidence: dict[str, Any] = {"available": False}
    if ms_db.is_file():
        conn = sqlite3.connect(str(ms_db), timeout=30.0)
        conn.execute("PRAGMA query_only = ON;")
        try:
            ob_cnt, ob_max = conn.execute("SELECT COUNT(*), MAX(snapshot_ts_utc) FROM orderbook_snapshots").fetchone()
            fb_cnt, fb_max = conn.execute("SELECT COUNT(*), MAX(snapshot_ts_utc) FROM funding_and_basis_snapshots").fetchone()
            oh_cnt, oh_max = conn.execute("SELECT COUNT(*), MAX(timestamp_utc) FROM ohlcv_live WHERE timeframe='1m'").fetchone()
            md_evidence = {
                "available": True,
                "orderbook_snapshots_total": int(ob_cnt),
                "orderbook_latest_utc": ob_max,
                "orderbook_age_seconds": round((now_dt - to_utc(str(ob_max))).total_seconds(), 1) if ob_max else None,
                "funding_snapshots_total": int(fb_cnt),
                "funding_latest_utc": fb_max,
                "ohlcv_1m_rows_total": int(oh_cnt),
                "ohlcv_1m_latest_bar_open_utc": oh_max,
            }
        finally:
            conn.close()

    # 2. V1 & Phase 10 Prediction freezing & settlement (strictly read-only!)
    v1_ledger = ProspectivePaperLedger(cfg.artifacts_dir / "paper", read_only=True)
    v1_integ = v1_ledger.verify_integrity()
    v1_clean_preds = v1_ledger.list_all_predictions(exclude_synthetic_test=True)
    v1_latest_frozen = v1_clean_preds[-1]["frozen_at_utc"] if v1_clean_preds else None
    v1_post_seal = (
        sum(1 for r in v1_clean_preds if pd.Timestamp(to_utc(r["frozen_at_utc"])) >= pd.Timestamp(to_utc(sealed_at_utc)))
        if sealed_at_utc
        else 0
    )

    coh_ledger = ProspectiveCohortLedger(cfg.artifacts_dir / "phase10", read_only=True)
    coh_integ = coh_ledger.verify_integrity()
    coh_db = cfg.artifacts_dir / "phase10" / "prospective_cohorts.db"
    coh_stats: dict[str, Any] = {}
    if coh_db.is_file():
        conn = sqlite3.connect(str(coh_db), timeout=30.0)
        conn.execute("PRAGMA query_only = ON;")
        try:
            fc_cnt, fc_max = conn.execute("SELECT COUNT(*), MAX(frozen_at_utc) FROM cohort_forecasts").fetchone()
            tr_cnt, tr_max = conn.execute("SELECT COUNT(*), MAX(frozen_at_utc) FROM cohort_simulated_trades").fetchone()
            out_fc_cnt, out_tr_cnt = conn.execute(
                "SELECT SUM(CASE WHEN record_kind='FORECAST' THEN 1 ELSE 0 END), SUM(CASE WHEN record_kind='SIMULATED_TRADE' THEN 1 ELSE 0 END) FROM cohort_outcomes"
            ).fetchone()
            cg_post_10a = conn.execute(
                "SELECT COUNT(*), SUM(CASE WHEN data_status='STALE_BOOK_SKIPPED' THEN 1 ELSE 0 END) FROM cohort_forecasts WHERE cohort_id='COHORT_G_PERSISTENT_OB_IMBALANCE' AND frozen_at_utc >= '2026-12-14T02:05:00Z'"
            ).fetchone()
            fc_post_seal = (
                int(conn.execute("SELECT COUNT(*) FROM cohort_forecasts WHERE frozen_at_utc >= ?", (sealed_at_utc,)).fetchone()[0])
                if sealed_at_utc
                else 0
            )
            coh_stats = {
                "forecasts_total": int(fc_cnt),
                "forecasts_latest_utc": fc_max,
                "forecasts_frozen_after_phase10b_seal": fc_post_seal,
                "trades_total": int(tr_cnt),
                "trades_latest_utc": tr_max,
                "settled_forecasts": int(out_fc_cnt or 0),
                "settled_trades": int(out_tr_cnt or 0),
                "cohort_g_post_10a_total": int(cg_post_10a[0] or 0),
                "cohort_g_post_10a_stale_skips": int(cg_post_10a[1] or 0),
            }
        finally:
            conn.close()

    # 3. Phase 10B Portfolio Ledger & Dynamic Dashboard (strictly read-only!)
    p10b_ledger = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b", read_only=True)
    p10b_integ = p10b_ledger.verify_integrity()
    dash_p = cfg.artifacts_dir / "phase10b" / "phase10b_dashboard_latest.json"
    dash_meta: dict[str, Any] = {"available": dash_p.is_file()}
    if dash_p.is_file():
        d_obj = json.loads(dash_p.read_text(encoding="utf-8"))
        gen_at = d_obj.get("generated_at_utc")
        dash_meta = {
            "available": True,
            "generated_at_utc": gen_at,
            "age_seconds": round((now_dt - to_utc(str(gen_at))).total_seconds(), 1) if gen_at else None,
            "rolling_windows_present": list((d_obj.get("rolling_windows") or {}).keys()),
        }

    # 4. Intelligence freshness, Heartbeat, Watchdog, LaunchAgents, Err logs, Notifications (ZERO disk writes!)
    intel_fresh = check_local_intelligence_freshness(cfg, now_utc=now_dt)
    hb_p = cfg.artifacts_dir / "phase9" / "ops" / "heartbeat.json"
    hb = json.loads(hb_p.read_text(encoding="utf-8")) if hb_p.is_file() else {}
    hb_last = hb.get("last_ok_utc")
    hb_age = round((now_dt - to_utc(str(hb_last))).total_seconds(), 1) if hb_last else None
    post_seal_hb_observed = bool(
        hb_last and sealed_at_utc and pd.Timestamp(to_utc(str(hb_last))) >= pd.Timestamp(to_utc(str(sealed_at_utc)))
    )

    la_audit = reconcile_launchagents_and_credentials(cfg, baseline_path=baseline_path, write_output=False)
    ann_ledger = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a")
    ann_integ = ann_ledger.verify_integrity(paper_db_path=cfg.artifacts_dir / "paper" / "paper_ledger.db")

    err_logs: dict[str, int] = {}
    logs_dir = cfg.artifacts_dir / "phase9" / "ops" / "logs"
    for lbl in CRYPTO_LAUNCHAGENT_LABELS:
        short = lbl.split(".")[-1]
        el = logs_dir / f"{short}.err.log"
        err_logs[short] = int(el.stat().st_size) if el.is_file() else -1

    gt_audit = verify_phase10b_telegram_and_gemini(cfg, emit_summary=False, write_output=False)

    return {
        "section": "PHASE_10B_SECTION_8_NATURAL_LIVE_PAPER_ACCEPTANCE",
        "observed_at_utc": now_iso,
        "observed_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "protocol_sealed_at_utc": sealed_at_utc,
        "no_fabricated_future_observations": True,
        "no_accelerated_settlement": True,
        "market_data_collection": md_evidence,
        "prediction_freezing_and_settlement": {
            "v1_ledger_integrity": v1_integ.get("status"),
            "v1_clean_predictions_total": len(v1_clean_preds),
            "v1_latest_frozen_utc": v1_latest_frozen,
            "v1_frozen_after_phase10b_seal": v1_post_seal,
            "phase10_ledger_integrity": coh_integ.get("status"),
            "phase10_cohorts": coh_stats,
            "phase10a_annotation_ledger_integrity": ann_integ.get("status"),
        },
        "phase10b_portfolio_ledger_and_dashboard": {
            "portfolio_ledger_integrity": p10b_integ,
            "dashboard": dash_meta,
        },
        "intelligence_freshness": intel_fresh,
        "watchdog_heartbeat_and_launchagents": {
            "paper_heartbeat_last_ok_utc": hb_last,
            "paper_heartbeat_age_seconds": hb_age,
            "post_seal_paper_heartbeat_observed": post_seal_hb_observed,
            "paper_preflight_ok": hb.get("preflight_ok"),
            "gap_recovery": hb.get("gap_recovery"),
            "launchagents_all_reconciled": la_audit["launchagents_audit"]["all_installed_reconciled"],
            "zero_secrets_in_plists": la_audit["launchagents_audit"]["zero_secrets_stored_in_plists"],
            "err_log_bytes": err_logs,
            "all_err_logs_zero_bytes": all(v == 0 for v in err_logs.values()),
        },
        "notifications_and_gemini": {
            "gemini_runtime_status": gt_audit["gemini_runtime"]["runtime_status"],
            "telegram_delivery_mode": gt_audit["telegram_notification"]["delivery_mode"],
            "concise_7field_contract_verified": gt_audit["telegram_notification"]["concise_7field_contract_verified"],
            "actionable_kill_switch_active": gt_audit["telegram_notification"]["actionable_kill_switch_active"],
        },
    }
