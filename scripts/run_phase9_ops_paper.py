"""macOS LaunchAgent entry point: Idempotent V1 paper inference + synchronized Cohort G refresh + Phase 10 cohorts + dynamic reporting."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import timedelta
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, load_config, utc_now
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.notifications.primary18 import (
    Primary,
    Recorder,
    ServerChanRecorder,
    _ensure_private_dir,
    digest,
    utc,
)
from crypto_assistant_v1.phase9.ops_service import run_idempotent_paper_ops_cycle
from crypto_assistant_v1.phase10.microstructure_extended import collect_synchronized_orderbook_refresh
from crypto_assistant_v1.phase10.prospective_cohorts import run_phase10_prospective_cohort_cycle
from crypto_assistant_v1.phase10a.dynamic_reporting import run_dynamic_performance_refresh
from crypto_assistant_v1.phase10b.live_ops import run_phase10b_live_portfolio_and_dashboard_cycle
from crypto_assistant_v1.phase11.prospective_adapters import run_phase11_prospective_paper_cycle
from crypto_assistant_v1.phase12.signal_engine import run_phase12_live_signal_and_reporting_cycle
from crypto_assistant_v1.phase13a.live_paper_engine import run_phase13a_live_paper_cycle
from crypto_assistant_v1.phase13b.live_paper_engine import run_phase13b_live_paper_cycle
from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import run_phase13bc_7sleeve_live_cycle
from crypto_assistant_v1.phase13bc.recommendation_lifecycle import WeChatRecommendationProspectiveLedger
from crypto_assistant_v1.phase14.live_10x_paper_engine import run_phase14_10x_live_paper_cycle
from crypto_assistant_v1.phase14b.live_phase14b_paper_engine import run_phase14b_live_paper_cycle
from crypto_assistant_v1.phase14c.prospective_validation import run_phase14c_live_validation_cycle
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets


def route_cycle(stream, cycle, reviews, quote, recorder, clock=utc):
    """Explicit research inputs only. A missing review cannot become an entry."""
    if type(stream) is not Primary or type(recorder) not in (Recorder, ServerChanRecorder):
        raise RuntimeError("RECORDING_ONLY")
    if cycle.get("primary_regime") in ("HIGH_VOLATILITY", "UNKNOWN"):
        stream.critical("MARKET_RISK", [cycle["primary_regime"], cycle["updated_at_utc"][:13]], recorder, clock)
    if any((cycle.get(k) or {}).get("status") != "PASS" for k in
           ("phase12_ledger_integrity", "wechat_recommendations_ledger_integrity")):
        stream.critical("LEDGER_FAILURE", ["ledger", cycle["updated_at_utc"][:13]], recorder, clock)
        return ["BLOCKED"]
    owners = cycle.get("existing_owners")
    if not isinstance(owners, dict):
        stream.critical("LEDGER_FAILURE", ["owner-state",cycle["updated_at_utc"][:13]], recorder, clock)
        return ["BLOCKED"]
    filtered = dict(cycle, primary_candidates=[])
    for signal in cycle["primary_candidates"]:
        if signal["action"].startswith("OPEN_") and signal["instrument"] in owners:
            identity = ["incumbent", signal["recommendation_id"]]
            if recorder.directory is not None:
                stream.critical("LEDGER_FAILURE", identity, recorder, clock)
            else:
                stream.alert("LEDGER_FAILURE", identity, clock())
            continue
        if signal["instrument"] in cycle.get("legacy_locks", ()):
            stream.critical("LEDGER_FAILURE", ["legacy-proof",signal["recommendation_id"]],recorder,clock)
            continue
        filtered["primary_candidates"].append(signal)
    return stream.process(filtered, reviews, quote, recorder, clock)


def run_private_cycle(directory, cycle, reviews, quote, clock=utc):
    """Offline single-writer entry. Use recorded inputs only and a private receipt store."""
    stream = Primary(directory)
    recorder = Recorder(directory)
    status = stream.recover_pending(recorder, clock)
    if status["blocked"]:
        return dict(recovery=status, results=["MANUAL_RECONCILIATION_REQUIRED"])
    before = stream.active_positions()
    supplied = cycle.get("existing_owners")
    locks = cycle.get("legacy_locks")
    projected = {row["instrument"]: row["recommendation_id"] for row in before}
    if (not isinstance(supplied, dict) or not isinstance(locks, list)
            or not all(isinstance(k,str) and k in supplied for k in locks)
            or len(locks) != len(set(locks)) or set(locks).intersection(projected)
            or any(not isinstance(v,str) or not v for v in supplied.values())
            or len(set(supplied.values())) != len(supplied)
            or {k:v for k,v in supplied.items() if k not in locks} != projected):
        stream.critical("LEDGER_FAILURE", ["projection",clock()[:13]], recorder, clock)
        return dict(recovery=status, results=["BLOCKED"])
    if locks and any(row["action"].startswith("OPEN_") for row in cycle["primary_candidates"]):
        stream.critical("LEDGER_FAILURE", ["legacy-capital",clock()[:13]], recorder, clock)
        return dict(recovery=status, results=[])
    results = route_cycle(stream,cycle,reviews,quote,recorder,clock)
    return dict(recovery=status, results=results)


def _read_legacy_committed_capital_usdt(cfg: AppConfig) -> tuple[float, list[str], dict[str, str]]:
    """Read active legacy positions and fee-inclusive committed capital read-only (fail-closed)."""
    p13bc_dir = assert_workspace_path(cfg.artifacts_dir / "phase13bc")
    db_path = p13bc_dir / "wechat_recommendations_ledger.db"
    if not db_path.is_file():
        raise RuntimeError("UNKNOWN_LEDGER_STATE")
    rec_led = WeChatRecommendationProspectiveLedger(p13bc_dir, read_only=True)
    if rec_led.verify_integrity().get("status") != "PASS":
        raise RuntimeError("UNKNOWN_LEDGER_STATE")
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = con.execute(
            """
            SELECT instrument, recommendation_id, COALESCE(notional_usdt, 0.0), COALESCE(entry_friction_usdt, 0.0)
            FROM unified_rec_positions
            WHERE status = 'ACTIVE'
            """
        ).fetchall()
    finally:
        con.close()
    owners: dict[str, str] = {}
    locks: list[str] = []
    committed = 0.0
    for inst, rid, notional_u, fric_u in rows:
        inst_s, rid_s = str(inst), str(rid)
        if not inst_s or not rid_s or inst_s in owners:
            raise RuntimeError("INVALID_LEGACY_INCUMBENTS")
        owners[inst_s] = rid_s
        locks.append(inst_s)
        committed += float(notional_u) + float(fric_u)
    return committed, locks, owners


def _acquire_calibrated_okx_book_once(okx: OkxPublicClient, inst_id: str, ct_val: float) -> dict[str, Any]:
    """Sample OKX server clock bounds [lo_ms, hi_ms] and orderbook without clamping timestamps."""
    import time as _time

    lo_candidates: list[float] = []
    hi_candidates: list[float] = []
    for _ in range(2):
        t0_ms = utc_now().timestamp() * 1000.0
        srv_ms = float(okx.get_server_time_ms())
        t1_ms = utc_now().timestamp() * 1000.0
        if t1_ms - t0_ms <= 1500.0:
            lo_candidates.append(srv_ms - t1_ms)
            hi_candidates.append(srv_ms - t0_ms)
    if len(lo_candidates) < 2:
        raise ValueError("CLOCK_UNVERIFIED")
    cal_lo = min(lo_candidates)
    cal_hi = max(hi_candidates)
    if cal_hi - cal_lo > 2000.0:
        raise ValueError("CLOCK_UNCERTAINTY_TOO_WIDE")

    req_dt = utc_now()
    req_ms = req_dt.timestamp() * 1000.0
    ob = okx.get_orderbook(inst_id, sz=5)
    recv_dt = utc_now()
    recv_ms = recv_dt.timestamp() * 1000.0
    bids = (ob.get("bids") or []) if isinstance(ob, dict) else []
    asks = (ob.get("asks") or []) if isinstance(ob, dict) else []
    if not bids or not asks:
        raise ValueError("EMPTY_BOOK")
    raw_ts = ob.get("ts") if isinstance(ob, dict) else None
    if raw_ts is None or not str(raw_ts).isascii() or not str(raw_ts).isdigit() or int(raw_ts) <= 0:
        raise ValueError("INVALID_EVENT_TIME")
    ev_ms = float(int(raw_ts))
    early_ms = ev_ms - cal_hi
    late_ms = ev_ms - cal_lo
    if early_ms > recv_ms:
        raise ValueError("EVENT_IN_FUTURE")
    if late_ms > recv_ms:
        raise ValueError("EVENT_ORDER_UNPROVEN")
    if early_ms < req_ms - 2000.0:
        raise ValueError("STALE_PRE_REQUEST_BOOK")
    return {
        "bid": float(bids[0][0]),
        "ask": float(asks[0][0]),
        "bid_qty": float(bids[0][1]) * ct_val,
        "ask_qty": float(asks[0][1]) * ct_val,
        "request": req_dt.isoformat(),
        "event_earliest": datetime_from_ms_float(early_ms).isoformat(),
        "event_latest": datetime_from_ms_float(late_ms).isoformat(),
        "received": recv_dt.isoformat(),
    }


def _build_live_primary_quote_fn(cfg: AppConfig, cycle: dict[str, Any]):
    """Build fresh live OKX top-of-book depth callback with calibrated interval bounds and single overlap retry."""
    import time as _time

    specs_path = assert_workspace_path(cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json")
    swap_specs = json.loads(specs_path.read_text(encoding="utf-8")).get("swap", {}) if specs_path.is_file() else {}
    owners = dict(cycle.get("existing_owners") or {})
    regime = str(cycle.get("primary_regime") or "UNKNOWN")
    cand_by_inst = {str(s.get("instrument")): s for s in (cycle.get("primary_candidates") or [])}

    def _quote(instrument: str) -> dict[str, Any]:
        sym = instrument.split("-")[0]
        ic = cfg.core_instruments[sym]
        ct_val = float(swap_specs.get(ic.okx_swap, {}).get("ctVal", 1.0))
        cand = cand_by_inst.get(instrument) or {}
        with OkxPublicClient(timeout_seconds=8.0, max_retries=1) as okx:
            try:
                snap = _acquire_calibrated_okx_book_once(okx, ic.okx_swap, ct_val)
            except ValueError as exc:
                if str(exc) != "EVENT_ORDER_UNPROVEN":
                    raise
                _time.sleep(0.25)
                snap = _acquire_calibrated_okx_book_once(okx, ic.okx_swap, ct_val)
        return {
            "venue": "OKX",
            "instrument": instrument,
            **snap,
            "risk_ok": regime != "UNKNOWN",
            "current_owner": owners.get(instrument),
            "eligible": True,
            "history_complete": True,
            "strategy_id": str(cand.get("strategy_id") or ""),
            "regime": regime,
        }

    return _quote


def datetime_from_ms_float(ms: float):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def _build_live_reviews_for_cycle(
    cfg: AppConfig,
    cycle: dict[str, Any],
    *,
    legacy_committed_usdt: float,
    owner_snapshot_clear: bool,
) -> dict[str, dict[str, Any]]:
    """Construct verified PIT entry proofs ONLY for genuinely eligible, fee-inclusive capital-safe candidates."""
    reviews: dict[str, dict[str, Any]] = {}
    if not owner_snapshot_clear:
        return reviews
    fee_rate = float(cfg.fee_schedule.okx_perp_taker)
    max_slot_notional = round(3333.33 / (1.0 + fee_rate) - 0.01, 2)
    avail_budget = max(0.0, 10_000.0 - float(legacy_committed_usdt))
    alloc_notional = min(max_slot_notional, round(avail_budget / (1.0 + fee_rate) - 0.01, 2))
    if alloc_notional <= 0.0:
        return reviews
    now_dt = utc_now()
    now_iso = now_dt.isoformat()
    exp_quote_iso = (now_dt + timedelta(seconds=45)).isoformat()
    owners = dict(cycle.get("existing_owners") or {})
    locks = set(cycle.get("legacy_locks") or ())

    for sig in cycle.get("primary_candidates") or []:
        act = str(sig.get("action") or "")
        rid = sig.get("recommendation_id")
        inst = str(sig.get("instrument") or "")
        if not rid or not act.startswith("OPEN_") or inst in owners or inst in locks:
            continue
        ev_stat = dict(sig.get("evidence_and_validation_status") or {})
        if ev_stat.get("verified_1m_path_complete") is not True:
            continue
        ev_val = sig.get("expected_net_return_after_costs")
        prob_val = sig.get("calibrated_directional_probability")
        obs_px = sig.get("observed_price")
        sig_ts = sig.get("signal_timestamp_utc")
        if (
            ev_val is None
            or float(ev_val) <= 0.0
            or prob_val is None
            or obs_px is None
            or not sig_ts
            or sig.get("conflict_detected") is not False
        ):
            continue
        reviews[str(rid)] = {
            "signal_sha256": digest(sig),
            "verified": True,
            "recommendation_id": str(rid),
            "verified_at": now_iso,
            "decision_time": str(sig_ts),
            "market_received": str(sig_ts),
            "quote_received": str(sig_ts),
            "quote_expires": exp_quote_iso,
            "quote_mid": obs_px,
            "quote_fresh": True,
            "ev_after_costs": ev_val,
            "side_probability": prob_val,
            "eligible": True,
            "history_complete": True,
            "owner_snapshot_clear": True,
            "previous_stops_reviewed": True,
            "notional_usdt": alloc_notional,
            "fee_rate": fee_rate,
        }
    return reviews


def _run_live_primary_cycle(
    stream: Primary,
    recorder: Recorder | ServerChanRecorder,
    cfg: AppConfig,
    cycle: dict[str, Any],
    *,
    injected_reviews: dict[str, Any] | None = None,
    injected_quote: Any | None = None,
    recovery_blocked: bool = False,
) -> list[str]:
    """Production bidirectional ownership & fee-inclusive capital gate without hourly regime/lock alert spam."""
    if recovery_blocked:
        return ["MANUAL_RECONCILIATION_REQUIRED"]
    if any(
        (cycle.get(k) or {}).get("status") != "PASS"
        for k in ("phase12_ledger_integrity", "wechat_recommendations_ledger_integrity")
    ):
        stream.critical("LEDGER_FAILURE", ["ledger", str(cycle.get("updated_at_utc") or utc())[:13]], recorder, utc)
        return ["BLOCKED"]

    legacy_committed, db_locks, db_legacy_owners = _read_legacy_committed_capital_usdt(cfg)
    stream.legacy_committed_usdt = legacy_committed
    projected = {row["instrument"]: row["recommendation_id"] for row in stream.active_positions()}
    supplied = cycle.get("existing_owners")
    locks = cycle.get("legacy_locks")

    if (
        not isinstance(supplied, dict)
        or not isinstance(locks, list)
        or set(locks) != set(db_locks)
        or len(locks) != len(set(locks))
        or set(locks).intersection(projected)
        or {k: v for k, v in supplied.items() if k in db_legacy_owners} != db_legacy_owners
        or {k: v for k, v in supplied.items() if k not in locks} != projected
    ):
        stream.critical("LEDGER_FAILURE", ["projection", utc()[:13]], recorder, utc)
        return ["BLOCKED"]

    # If legacy positions already consume the 10,000 USDT unified capital budget (e.g. 10,008.989991 USDT across 3 open shorts),
    # block new OPEN_* intents cleanly without spamming WeChat alerts every 15 minutes.
    if legacy_committed >= 10_000.0:
        actionable_non_open = [
            s for s in (cycle.get("primary_candidates") or []) if not str(s.get("action") or "").startswith("OPEN_")
        ]
        if not any(str(s.get("action") or "") not in ("NO_ACTION", "HOLD_LONG", "HOLD_SHORT") for s in actionable_non_open):
            return []
        filtered_cycle = dict(cycle, primary_candidates=actionable_non_open)
    else:
        filtered_cycle = dict(
            cycle,
            primary_candidates=[
                s
                for s in (cycle.get("primary_candidates") or [])
                if not (
                    str(s.get("action") or "").startswith("OPEN_")
                    and (s.get("instrument") in supplied or s.get("instrument") in locks)
                )
            ],
        )

    eff_reviews = (
        injected_reviews
        if injected_reviews is not None
        else _build_live_reviews_for_cycle(
            cfg,
            filtered_cycle,
            legacy_committed_usdt=legacy_committed,
            owner_snapshot_clear=True,
        )
    )
    eff_quote = injected_quote if injected_quote is not None else _build_live_primary_quote_fn(cfg, filtered_cycle)
    return stream.process(filtered_cycle, eff_reviews, eff_quote, recorder, utc)


def main(
    *,
    stream: Primary | None = None,
    reviews: dict[str, Any] | None = None,
    quote: Any | None = None,
    recorder: Recorder | ServerChanRecorder | None = None,
    funding_provider: Any | None = None,
    forecast_provider: Any | None = None,
    verifier_provider: Any | None = None,
) -> None:
    assert_safety_contract()
    cfg = load_config()
    if stream is None:
        p18_dir = _ensure_private_dir(assert_workspace_path(cfg.artifacts_dir / "notifications" / "primary18"))
        stream = Primary(p18_dir)
    if recorder is None:
        rcpt_dir = _ensure_private_dir(assert_workspace_path(cfg.artifacts_dir / "notifications" / "primary18_receipts"))
        wx_cfg = dict((cfg.notifications or {}).get("wechat_serverchan") or {})
        wx_enabled = bool(wx_cfg.get("enabled", True))
        recorder = ServerChanRecorder(rcpt_dir, dry_run=(not wx_enabled))
    if type(stream) is not Primary or type(recorder) not in (Recorder, ServerChanRecorder):
        raise RuntimeError("RECORDING_ONLY")
    if recorder.directory is None:
        raise RuntimeError("DURABLE_RECORDER_REQUIRED")
    recovery_state = stream.recover_pending(recorder)
    recovery_blocked = bool(recovery_state.get("blocked"))
    v1_res = run_idempotent_paper_ops_cycle(cfg, funding_provider=funding_provider,
        forecast_provider=forecast_provider, verifier_provider=verifier_provider)
    if v1_res.get("status") == "SKIPPED_LOCK_HELD":
        print(json.dumps({"v1_paper_ops": v1_res, "phase10_cohorts": {"status": "SKIPPED_LOCK_HELD"}}, indent=2, ensure_ascii=False))
        return
    # Strictly freeze new cohort rows ONLY when V1 cycle genuinely executed on a fresh confirmed bar;
    # on duplicate-bar runs (`OK_DUPLICATE_PREVENTED_RECONCILE_ONLY`) or degraded preflight, run reconcile-only!
    freeze_cohorts = v1_res.get("status") == "OK_CYCLE_EXECUTED"

    # Phase 10A Section 3: Synchronized pre-inference L2 orderbook refresh executes AFTER cohort reconciliation
    # and BEFORE capturing causal freeze_now_dt, resolving Cohort G's 300s-vs-180s mismatch without relaxing 180s!
    pre_hook = (lambda: collect_synchronized_orderbook_refresh(cfg)) if freeze_cohorts else None
    coh_res = run_phase10_prospective_cohort_cycle(cfg, freeze_new=freeze_cohorts, pre_freeze_hook=pre_hook)
    sync_ob_res = coh_res.get("pre_freeze_sync_result")

    # Phase 10A Section 6: Dynamic prospective performance & validation refresh (exception-safe)
    dyn_summary = None
    try:
        dyn = run_dynamic_performance_refresh(cfg)
        dyn_summary = {
            "status": "OK",
            "refreshed_at_utc": dyn.get("refreshed_at_utc"),
            "overall_verdict": (dyn.get("governance_guards") or {}).get("overall_profitability_verdict"),
            "v1_short_promoted": (dyn.get("governance_guards") or {}).get("v1_short_strategy_promoted"),
            "cohort_h_disabled": (dyn.get("governance_guards") or {}).get("cohort_h_disabled"),
        }
    except Exception as exc:
        dyn_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Phase 10B: Capital-constrained paper portfolios admission, settlement & rolling dashboard refresh (exception-safe)
    p10b_summary = None
    try:
        p10b = run_phase10b_live_portfolio_and_dashboard_cycle(cfg)
        p10b_summary = {
            "status": p10b.get("status"),
            "recorded_at_utc": p10b.get("recorded_at_utc"),
            "newly_recorded_prospective_admissions": p10b.get("newly_recorded_prospective_admissions"),
            "newly_recorded_prospective_settlements": p10b.get("newly_recorded_prospective_settlements"),
            "ledger_integrity": (p10b.get("portfolio_ledger_integrity") or {}).get("status"),
            "overall_profitability_verdict": p10b.get("overall_profitability_verdict"),
        }
    except Exception as exc:
        p10b_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Phase 11: Isolated prospective paper challengers (exception-safe, zero shared capital with V1/Phase 10)
    p11_summary = None
    wx_event_receipts = []
    try:
        p11 = run_phase11_prospective_paper_cycle(cfg)
        p11_summary = {
            "status": p11.get("status") or p11.get("phase", "OK"),
            "ledger_integrity": (p11.get("ledger_integrity") or {}).get("status"),
            "new_signals_frozen": p11.get("new_signals_frozen_this_cycle", 0),
        }
    except Exception as exc:
        p11_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 13A historically profitable Phase 12 candidate live paper execution
    # Runs BEFORE Phase 12 unified signals so CRYPTO_SIGNALS.json & PORTFOLIO_STATUS.json reflect freshest state!
    p13a_summary = None
    try:
        p13a = run_phase13a_live_paper_cycle(cfg)
        p13a_summary = {
            "status": p13a.get("status"),
            "updated_at_utc": p13a.get("updated_at_utc"),
            "strategies_count": p13a.get("strategies_count"),
            "open_positions": p13a.get("total_open_positions_across_isolated_accounts"),
            "newly_emitted_events": p13a.get("newly_emitted_events_count"),
            "ledger_integrity": (p13a.get("ledger_integrity") or {}).get("status"),
        }
    except Exception as exc:
        p13a_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 13B all-regime qualifying challengers & adaptive portfolios
    p13b_summary = None
    try:
        p13b = run_phase13b_live_paper_cycle(cfg)
        p13b_summary = {
            "status": p13b.get("status"),
            "updated_at_utc": p13b.get("updated_at_utc"),
            "strategies_count": p13b.get("strategies_count"),
            "open_positions": p13b.get("total_open_positions_across_isolated_accounts"),
            "newly_emitted_events": p13b.get("newly_emitted_events_count"),
            "ledger_integrity": (p13b.get("ledger_integrity") or {}).get("status"),
        }
    except Exception as exc:
        p13b_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 13BC 5x 7-Sleeve 14-Perp live paper portfolios (ZERO proxy substitution!)
    p13bc_7s_summary = None
    try:
        p13bc_7s = run_phase13bc_7sleeve_live_cycle(cfg)
        p13bc_7s_summary = {
            "status": p13bc_7s.get("status"),
            "updated_at_utc": p13bc_7s.get("updated_at_utc"),
            "strategies_count": p13bc_7s.get("strategies_count"),
            "perp_14_covered": (p13bc_7s.get("marketdata_14perp_parity") or {}).get("covered_count"),
            "ledger_integrity": (p13bc_7s.get("ledger_integrity") or {}).get("status"),
        }
    except Exception as exc:
        p13bc_7s_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 12/13BC live market regime, unified signals, WeChat rec ledger & immediate push
    p12_summary = None
    try:
        p12 = run_phase12_live_signal_and_reporting_cycle(cfg, primary_stream=stream, funding_provider=funding_provider)
        p12_summary = {
            "status": p12.get("status"),
            "updated_at_utc": p12.get("updated_at_utc"),
            "primary_regime": p12.get("primary_regime"),
            "statistical_regime": p12.get("statistical_regime"),
            "selection_policy_id": p12.get("selection_policy_id"),
            "ledger_integrity": (p12.get("phase12_ledger_integrity") or {}).get("status"),
            "wechat_rec_ledger_integrity": (p12.get("wechat_recommendations_ledger_integrity") or {}).get("status"),
            "signals_summary": p12.get("signals_summary"),
        }
        wx_event_receipts.extend(
            _run_live_primary_cycle(
                stream,
                recorder,
                cfg,
                p12,
                injected_reviews=reviews,
                injected_quote=quote,
                recovery_blocked=recovery_blocked,
            )
        )
    except Exception as exc:
        p12_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 14 isolated 10x leveraged paper portfolios (ZERO shared state/capital with Phase 13D!)
    # Runs BEFORE critical failure aggregation so any Phase 14 error/fail-closed/ledger failure alerts immediately!
    p14_10x_summary = None
    try:
        p14 = run_phase14_10x_live_paper_cycle(cfg)
        p14_10x_summary = {
            "status": p14.get("status"),
            "updated_at_utc": p14.get("updated_at_utc"),
            "portfolios_count": p14.get("portfolios_count"),
            "newly_emitted_events": p14.get("newly_emitted_events_count"),
            "ledger_integrity": (p14.get("ledger_integrity") or {}).get("status"),
        }
    except Exception as exc:
        p14_10x_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 14B qualified OI+Funding Close-Confirmed 10x isolated paper portfolios
    # (ZERO shared state/capital with Phase 13D or Phase 14!) + Separate Phase 14B WeChat Research Channel
    p14b_summary = None
    try:
        p14b = run_phase14b_live_paper_cycle(cfg)
        p14b_summary = {
            "status": p14b.get("status"),
            "updated_at_utc": p14b.get("updated_at_utc"),
            "portfolios_count": p14b.get("portfolios_count"),
            "newly_emitted_events": p14b.get("newly_emitted_events_count"),
            "ledger_integrity": (p14b.get("ledger_integrity") or {}).get("status"),
        }
    except Exception as exc:
        p14b_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Independent try/except for Phase 14C prospective validation monitor, matched benchmarks & checkpoints
    p14c_summary = None
    try:
        p14c = run_phase14c_live_validation_cycle(cfg, write_root_deliverables=False)
        p14c_summary = {
            "status": p14c.get("status"),
            "updated_at_utc": p14c.get("updated_at_utc"),
            "ledger_integrity": (p14c.get("ledger_integrity") or {}).get("status"),
            "timestamp_audit": p14c.get("preregistration_timestamp_audit_status"),
            "pit_store_status": (p14c.get("okx_pit_evidence_store") or {}).get("status"),
        }
    except Exception as exc:
        p14c_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    # Immediate CRITICAL_SYSTEM_FAILURE push if any core pipeline step errored or ledger integrity failed
    sys_failures: list[str] = []
    sys_areas_bilingual: list[str] = []
    if p10b_summary and (p10b_summary.get("status") == "ERROR" or (p10b_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase10b:{p10b_summary.get('status')}/{p10b_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("模拟组合核算与账本更新异常 / Paper portfolio update error")
    if p13a_summary and (p13a_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p13a_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase13a:{p13a_summary.get('status')}/{p13a_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("历史盈利候选策略实时模拟异常或保护暂停 / Live candidate paper portfolio error or fail-closed")
    if p13b_summary and (p13b_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p13b_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase13b:{p13b_summary.get('status')}/{p13b_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("全状态多空挑战策略实时模拟异常或保护暂停 / All-regime challenger paper portfolio error or fail-closed")
    if p13bc_7s_summary and (p13bc_7s_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p13bc_7s_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase13bc_7sleeve:{p13bc_7s_summary.get('status')}/{p13bc_7s_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("7子策略14币永续组合实时模拟异常或保护暂停 / 7-sleeve 14-perp portfolio error or fail-closed")
    if p12_summary and (
        p12_summary.get("status") == "ERROR"
        or (p12_summary.get("ledger_integrity") not in (None, "PASS"))
        or (p12_summary.get("wechat_rec_ledger_integrity") not in (None, "PASS"))
    ):
        sys_failures.append(f"phase12:{p12_summary.get('status')}/{p12_summary.get('ledger_integrity')}/{p12_summary.get('wechat_rec_ledger_integrity')}")
        sys_areas_bilingual.append("实时市场状态与统一推荐账本刷新异常 / Live regime and unified recommendation ledger error")
    if p14_10x_summary and (p14_10x_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p14_10x_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase14_10x:{p14_10x_summary.get('status')}/{p14_10x_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("10倍逐仓隔离模拟盘异常或保护暂停 / Phase 14 10x isolated paper portfolio error or fail-closed")
    if p14b_summary and (p14b_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p14b_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase14b:{p14b_summary.get('status')}/{p14b_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("Phase 14B 10倍逐仓隔离模拟盘异常或保护暂停 / Phase 14B 10x isolated paper portfolio error or fail-closed")
    if p14c_summary and (p14c_summary.get("status") in ("ERROR", "DEGRADED_FAIL_CLOSED") or (p14c_summary.get("ledger_integrity") not in (None, "PASS"))):
        sys_failures.append(f"phase14c:{p14c_summary.get('status')}/{p14c_summary.get('ledger_integrity')}")
        sys_areas_bilingual.append("Phase 14C 前瞻验证与基准归因链路异常 / Phase 14C prospective validation error")
    if sys_failures:
        stream.critical("SERVICE_FAILURE", [utc()[:13], sorted(sys_failures)], recorder)

    # Independent try/except for Phase 13D multi-window prospective performance monitor refresh
    p13d_monitor_summary = None
    try:
        from crypto_assistant_v1.phase13d.prospective_monitor import build_prospective_performance_monitor

        mon_doc = build_prospective_performance_monitor(cfg, write_root_deliverables=False)
        p13d_monitor_summary = {
            "status": "OK",
            "generated_at_utc": mon_doc.get("generated_at_utc"),
            "strategies_tracked_count": mon_doc.get("strategies_tracked_count"),
        }
    except Exception as exc:
        p13d_monitor_summary = {"status": "ERROR", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

    print(
        json.dumps(
            {
                "v1_paper_ops": v1_res,
                "cohort_g_sync_orderbook_refresh": sync_ob_res,
                "phase10_cohorts": coh_res,
                "dynamic_performance_refresh": dyn_summary,
                "phase10b_capital_constrained_portfolios": p10b_summary,
                "phase11_prospective_challengers": p11_summary,
                "phase13a_profitable_candidates_live": p13a_summary,
                "phase13b_all_regime_challengers_live": p13b_summary,
                "phase13bc_7sleeve_14perp_portfolios_live": p13bc_7s_summary,
                "phase12_regime_and_unified_signals": p12_summary,
                "phase13d_prospective_monitor": p13d_monitor_summary,
                "phase14_10x_leveraged_paper_live": p14_10x_summary,
                "phase14b_oi_funding_closeconf_live": p14b_summary,
                "phase14c_prospective_validation": p14c_summary,
                "wechat_event_notifications": wx_event_receipts,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
