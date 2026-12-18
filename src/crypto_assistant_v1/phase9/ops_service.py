"""Phase 9 Section 7: Continuous Paper Research Operational Service (macOS LaunchAgent Ready).

Provides:
- Exclusive advisory lock (`fcntl.flock`) preventing concurrent duplicate cycles.
- Bar-close idempotency gate preventing duplicate prediction freezing while STILL reconciling matured rows!
- Fail-closed stale-data & cross-exchange discrepancy rejection (`<= 120s` book age, `< 50 bps`, >=1 verifier).
- Sleep/restart gap detection via atomic `heartbeat.json` + genuine catch-up reconciliation (including >24h gaps).
- Resilient structured error handling (never crashes LaunchAgents on 5xx/proxy glitches or corrupt JSON).
- Append-only operational event log (`artifacts/phase9/ops/ops_events.jsonl`).
- Daily Chinese research summary delivery (surfaces HTTP delivery errors; retains DRY_RUN_OUTBOX if unconfigured).
- Watchdog health audit (checks BOTH paper heartbeat AND microstructure stream freshness + ledger integrity).
"""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.data.verifiers import BinancePublicVerifier, BybitPublicVerifier
from crypto_assistant_v1.intelligence.pipeline import check_local_intelligence_freshness
from crypto_assistant_v1.notifications.telegram import run_phase6_notifications
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.paper.runner import run_paper_cycle
from crypto_assistant_v1.safety import (
    PROJECT_ROOT,
    SafetyViolationError,
    assert_safety_contract,
    assert_workspace_path,
    redact_secrets,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _safe_load_json(path: Path) -> tuple[dict[str, Any], str | None]:
    if not path.is_file():
        return {}, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (data if isinstance(data, dict) else {}), None
    except Exception as exc:
        return {}, f"corrupt_json:{path.name}:{type(exc).__name__}"


def _append_ops_event(ops_dir: Path, event_type: str, details: dict[str, Any]) -> None:
    ops_dir = assert_workspace_path(ops_dir)
    ops_dir.mkdir(parents=True, exist_ok=True)
    now_iso = utc_now_iso()
    rec = {
        "timestamp_utc": now_iso,
        "timestamp_beijing": format_beijing(now_iso),
        "event_type": event_type,
        "details": details,
    }
    with (ops_dir / "ops_events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@contextmanager
def exclusive_ops_lock(lock_path: Path) -> Iterator[bool]:
    """Acquire non-blocking exclusive process lock; yields True if acquired, False if held."""
    lock_path = assert_workspace_path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    acquired = False
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps({"pid": os.getpid(), "locked_at_utc": utc_now_iso()}))
            fh.flush()
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


def check_stale_data_and_discrepancy(
    quote_ts_ms: int,
    now_utc: datetime,
    okx_mid: float,
    verifier_mids: list[float],
    max_quote_age_seconds: float = 120.0,
    max_discrepancy_bps: float = 50.0,
    require_verifier: bool = True,
) -> dict[str, Any]:
    """Fail-closed deterministic stale-quote & cross-exchange discrepancy rejection check."""
    quote_dt = datetime.fromtimestamp(quote_ts_ms / 1000.0, tz=timezone.utc)
    age_sec = (now_utc - quote_dt).total_seconds()
    reasons: list[str] = []
    if age_sec > max_quote_age_seconds:
        reasons.append(f"stale_quote_age_{round(age_sec, 1)}s_exceeds_{max_quote_age_seconds}s")
    if age_sec < -30.0:
        reasons.append(f"future_quote_timestamp_skew_{round(age_sec, 1)}s")
    if okx_mid <= 0:
        reasons.append("non_positive_okx_mid")

    valid_mids = [float(vm) for vm in verifier_mids if vm is not None and pd.notna(vm) and float(vm) > 0]
    max_bps: float | None = None
    if okx_mid > 0 and valid_mids:
        max_bps = max(abs(okx_mid - vm) / okx_mid * 10_000.0 for vm in valid_mids)
        if max_bps >= max_discrepancy_bps:
            reasons.append(f"cross_exchange_discrepancy_{round(max_bps, 2)}bps_exceeds_{max_discrepancy_bps}bps")
    elif require_verifier:
        reasons.append("no_cross_exchange_verifier_available")

    return {
        "accepted": len(reasons) == 0,
        "quote_age_seconds": round(age_sec, 2),
        "valid_verifier_count": len(valid_mids),
        "max_cross_exchange_bps": round(max_bps, 2) if max_bps is not None else None,
        "rejection_reasons": reasons,
    }


def detect_sleep_or_restart_gap(
    heartbeat_path: Path,
    now_utc: datetime,
    expected_interval_seconds: float = 900.0,
) -> dict[str, Any]:
    """Detect macOS sleep / reboot interruption from prior heartbeat timestamp."""
    if not heartbeat_path.is_file():
        return {"gap_detected": False, "reason": "initial_run_no_prior_heartbeat", "elapsed_seconds": None}
    hb, err = _safe_load_json(heartbeat_path)
    if err:
        return {
            "gap_detected": True,
            "reason": f"corrupted_heartbeat_recovered:{err}",
            "elapsed_seconds": None,
            "action_required": "RUN_CATCHUP_RECONCILIATION",
        }
    prev_str = hb.get("last_ok_utc")
    if not prev_str:
        return {"gap_detected": False, "reason": "no_last_ok_utc_field", "elapsed_seconds": None}
    try:
        prev_dt = to_utc(prev_str)
    except Exception as exc:
        return {
            "gap_detected": True,
            "reason": f"invalid_heartbeat_timestamp:{exc}",
            "elapsed_seconds": None,
            "action_required": "RUN_CATCHUP_RECONCILIATION",
        }
    elapsed = (now_utc - prev_dt).total_seconds()
    threshold = 2.0 * expected_interval_seconds
    return {
        "gap_detected": elapsed > threshold,
        "elapsed_seconds": round(elapsed, 1),
        "threshold_seconds": threshold,
        "previous_heartbeat_utc": prev_str,
        "action_required": "RUN_CATCHUP_RECONCILIATION" if elapsed > threshold else "NORMAL_SCHEDULE",
    }


def run_idempotent_paper_ops_cycle(
    cfg: AppConfig | None = None,
    expected_interval_seconds: float = 900.0,
    allow_live_network: bool = True,
    *, forecast_provider=None, funding_provider=None, verifier_provider=None,
) -> dict[str, Any]:
    """Operational wrapper around Phase 5 live paper cycle with lock, stale-gate, dedupe+reconcile, and recovery."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    ops_dir.mkdir(parents=True, exist_ok=True)
    lock_path = ops_dir / "paper_cycle.lock"
    heartbeat_path = ops_dir / "heartbeat.json"
    state_path = ops_dir / "ops_state.json"

    with exclusive_ops_lock(lock_path) as acquired:
        if not acquired:
            now_iso = utc_now_iso()
            res = {"status": "SKIPPED_LOCK_HELD", "timestamp_utc": now_iso, "timestamp_beijing": format_beijing(now_iso)}
            _append_ops_event(ops_dir, "LOCK_CONTENTION_SKIP", res)
            return res

        now = utc_now()
        gap_info = detect_sleep_or_restart_gap(heartbeat_path, now, expected_interval_seconds)
        if gap_info.get("gap_detected"):
            _append_ops_event(ops_dir, "SLEEP_OR_RESTART_GAP_RECOVERY", gap_info)

        # Safely load prior bar-close idempotency watermark
        state, state_err = _safe_load_json(state_path)
        if state_err:
            _append_ops_event(ops_dir, "CORRUPT_STATE_RECOVERED", {"error": state_err})
        prev_bar_key = state.get("last_frozen_15m_bar_close_utc")

        # Live stale-data + fail-closed cross-exchange preflight gate (exception-safe)
        preflight: dict[str, Any] = {}
        preflight_ok = True
        latest_15m_bar_key: str | None = None

        if allow_live_network:
            try:
                with OkxPublicClient(min_interval_seconds=0.10) as okx, BinancePublicVerifier() as bn, BybitPublicVerifier() as byb:
                    for sym, spec in cfg.core_instruments.items():
                        bk = okx.get_orderbook(spec.okx_swap, sz=5)
                        if not bk or not bk.get("bids") or not bk.get("asks"):
                            preflight[sym] = {"accepted": False, "rejection_reasons": ["empty_okx_orderbook"]}
                            preflight_ok = False
                            continue
                        mid = 0.5 * (float(bk["bids"][0][0]) + float(bk["asks"][0][0]))
                        q_ts = int(bk.get("ts", int(now.timestamp() * 1000)))
                        vmids: list[float] = []
                        bsnap = bn.get_perp_snapshot(spec.binance_perp)
                        if bsnap and bsnap.get("mid") is not None and pd.notna(bsnap["mid"]):
                            vmids.append(float(bsnap["mid"]))
                        ysnap = byb.get_ticker_snapshot("linear", spec.bybit_perp)
                        if ysnap and ysnap.get("mid") is not None and pd.notna(ysnap["mid"]):
                            vmids.append(float(ysnap["mid"]))
                        chk = check_stale_data_and_discrepancy(q_ts, utc_now(), mid, vmids, require_verifier=True)
                        preflight[sym] = chk
                        if not chk["accepted"]:
                            preflight_ok = False

                    c15 = okx.get_candles_paginated(cfg.core_instruments["BTC"].okx_swap, "15m", target_bars=3, confirmed_only=True)
                    if not c15.empty:
                        latest_15m_bar_key = (c15["timestamp"].max() + pd.Timedelta(minutes=15)).isoformat()
            except SafetyViolationError:
                raise
            except Exception as exc:
                now_iso = utc_now_iso()
                err_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
                res = {
                    "status": "ERROR_EXCHANGE_NETWORK",
                    "timestamp_utc": now_iso,
                    "timestamp_beijing": format_beijing(now_iso),
                    "error": err_msg,
                    "gap_recovery": gap_info,
                }
                _append_ops_event(ops_dir, "EXCHANGE_NETWORK_ERROR", {"error": err_msg})
                return res
        else:
            # Offline replay safety: derive idempotency watermark from local cached 15m parquet
            local_15m = cfg.data_dir / "core" / "ohlcv" / "BTC_swap_15m.parquet"
            if local_15m.is_file():
                df15 = pd.read_parquet(local_15m)
                if not df15.empty:
                    latest_15m_bar_key = (pd.to_datetime(df15["timestamp"], utc=True).max() + pd.Timedelta(minutes=15)).isoformat()

        if not preflight_ok:
            now_iso = utc_now_iso()
            res = {
                "status": "REJECTED_STALE_OR_DISCREPANCY_GATE",
                "timestamp_utc": now_iso,
                "timestamp_beijing": format_beijing(now_iso),
                "preflight": preflight,
                "gap_recovery": gap_info,
            }
            _append_ops_event(ops_dir, "STALE_DATA_REJECTED", res)
            return res

        # Duplicate prevention: if same 15m confirmed bar already frozen, STILL execute genuine RECONCILE-ONLY
        # (`freeze_new_predictions=False`) so mid-bar matured predictions & sleep-gap rows are reconciled immediately!
        duplicate_bar_detected = bool(latest_15m_bar_key and prev_bar_key and latest_15m_bar_key == prev_bar_key)
        try:
            cycle_report = run_paper_cycle(
                cfg,
                offline_replay_safe=(not allow_live_network),
                freeze_new_predictions=(not duplicate_bar_detected),
                **{key: fn for key, fn in dict(forecast_provider=forecast_provider,
                    funding_provider=funding_provider, verifier_provider=verifier_provider).items()
                    if fn is not None},
            )
        except SafetyViolationError:
            raise
        except Exception as exc:
            now_iso = utc_now_iso()
            err_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
            res = {
                "status": "ERROR_PAPER_CYCLE_FAILED",
                "timestamp_utc": now_iso,
                "timestamp_beijing": format_beijing(now_iso),
                "error": err_msg,
                "gap_recovery": gap_info,
            }
            _append_ops_event(ops_dir, "PAPER_CYCLE_FAILED", {"error": err_msg})
            return res

        now_ok = utc_now_iso()
        if duplicate_bar_detected:
            _append_ops_event(
                ops_dir,
                "DUPLICATE_BAR_RECONCILE_ONLY",
                {
                    "bar_close_utc": latest_15m_bar_key,
                    "reconciled_this_cycle": int(cycle_report.get("reconciled_count", 0)),
                },
            )
        else:
            if latest_15m_bar_key:
                state["last_frozen_15m_bar_close_utc"] = latest_15m_bar_key
            state["last_cycle_utc"] = now_ok
            _atomic_write_json(state_path, state)
            _append_ops_event(
                ops_dir,
                "PAPER_CYCLE_COMPLETED",
                {
                    "bar_close_utc": latest_15m_bar_key,
                    "new_predictions": int(cycle_report.get("frozen_count", 0)),
                    "reconciled_this_cycle": int(cycle_report.get("reconciled_count", 0)),
                    "catchup_after_gap": bool(gap_info.get("gap_detected", False)),
                },
            )

        hb_payload = {
            "service": "CRYPTO_ASSISTANT_V1_PAPER_OPS",
            "safety_contract": safety,
            "last_ok_utc": now_ok,
            "last_ok_beijing": format_beijing(now_ok),
            "last_bar_close_utc": latest_15m_bar_key,
            "duplicate_bar_skipped": duplicate_bar_detected,
            "gap_recovery": gap_info,
            "preflight_ok": preflight_ok,
        }
        _atomic_write_json(heartbeat_path, hb_payload)

        return {
            "status": "OK_DUPLICATE_PREVENTED_RECONCILE_ONLY" if duplicate_bar_detected else "OK_CYCLE_EXECUTED",
            "timestamp_utc": now_ok,
            "timestamp_beijing": format_beijing(now_ok),
            "gap_recovery": gap_info,
            "preflight": preflight,
            "duplicate_bar_detected": duplicate_bar_detected,
            "cycle_report_summary": {
                "frozen_new_predictions": int(cycle_report.get("frozen_count", 0)),
                "reconciled_this_cycle": int(cycle_report.get("reconciled_count", 0)),
                "ledger_integrity": cycle_report.get("ledger_integrity", {}).get("status", "UNKNOWN"),
                "prospective_summary": cycle_report.get("prospective_performance", {}),
            },
        }


def run_daily_chinese_summary_ops(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Generate and deliver (or DRY_RUN_OUTBOX) the daily Chinese paper research summary."""
    assert_safety_contract()
    cfg = cfg or load_config()
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    ops_dir.mkdir(parents=True, exist_ok=True)

    has_token = bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip())
    has_chat = bool(os.environ.get("TELEGRAM_CHAT_ID", "").strip())

    p6_res = run_phase6_notifications(cfg, dry_run=(not (has_token and has_chat)), allow_actionable_alerts=False)
    ledger = ProspectivePaperLedger(cfg.artifacts_dir / "paper", read_only=(cfg.artifacts_dir / "paper" / "paper_ledger.db").is_file())
    perf = ledger.summarize_prospective_performance()

    now_iso = utc_now_iso()
    delivery_mode = str(p6_res.get("delivery_mode", "DRY_RUN_OUTBOX"))
    delivered = bool(p6_res.get("daily_summary_delivered", False))
    delivery_err = p6_res.get("daily_summary_error")
    if delivery_mode == "TELEGRAM_LIVE_API" and not delivered:
        delivery_mode = "TELEGRAM_LIVE_API_DELIVERY_FAILED"

    out = {
        "executed_at_utc": now_iso,
        "executed_at_beijing": format_beijing(now_iso),
        "telegram_bot_token_configured": has_token,
        "telegram_chat_id_configured": has_chat,
        "delivery_mode": delivery_mode,
        "daily_summary_delivered": delivered,
        "daily_summary_error": delivery_err,
        "exact_blocker_if_dry_run": (
            None
            if (has_token and has_chat)
            else "Missing ENV vars TELEGRAM_BOT_TOKEN and/or TELEGRAM_CHAT_ID; retained DRY_RUN_OUTBOX cleanly without faking delivery."
        ),
        "actionable_alerts_emitted": int(p6_res.get("actionable_alerts_emitted", 0)),
        "signals_rejected_by_gate": int(p6_res.get("signals_rejected_by_gate", 0)),
        "ledger_integrity": p6_res.get("ledger_integrity_status", "UNKNOWN"),
        "prospective_summary": perf,
        "daily_summary_zh_preview": p6_res.get("daily_summary_zh", ""),
    }
    _append_ops_event(
        ops_dir,
        "DAILY_CHINESE_SUMMARY",
        {"delivery_mode": delivery_mode, "delivered": delivered, "alerts": out["actionable_alerts_emitted"]},
    )
    return out


def run_watchdog_health_check(
    cfg: AppConfig | None = None,
    max_paper_hb_age_seconds: float = 1800.0,
    max_microstructure_age_seconds: float = 900.0,
) -> dict[str, Any]:
    """Inspect paper heartbeat, microstructure stream freshness, ledger integrity, and credential readiness."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    hb_path = ops_dir / "heartbeat.json"

    now = utc_now()
    now_iso = format_beijing(now)
    now_utc_str = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    hb_status = "MISSING"
    hb_age_sec: float | None = None
    hb_error: str | None = None
    if hb_path.is_file():
        hb, err = _safe_load_json(hb_path)
        if err:
            hb_status = "CORRUPT"
            hb_error = err
        elif hb.get("last_ok_utc"):
            try:
                hb_age_sec = round((now - to_utc(hb["last_ok_utc"])).total_seconds(), 1)
                hb_status = "FRESH" if hb_age_sec <= max_paper_hb_age_seconds else "STALE"
            except Exception as exc:
                hb_status = "CORRUPT"
                hb_error = str(exc)

    ledger = ProspectivePaperLedger(cfg.artifacts_dir / "paper", read_only=(cfg.artifacts_dir / "paper" / "paper_ledger.db").is_file())
    integ = ledger.verify_integrity()
    perf = ledger.summarize_prospective_performance()

    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    ms_counts = {"orderbook_snapshots": 0, "liquidity_wall_events": 0, "liquidation_records": 0}
    ms_stream_status = "MISSING"
    ms_age_sec: float | None = None
    ms_error: str | None = None
    if ms_db.is_file():
        try:
            with sqlite3.connect(ms_db, timeout=30.0) as conn:
                conn.execute("PRAGMA busy_timeout=30000")
                for tbl in ms_counts:
                    ms_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                max_ts_row = conn.execute("SELECT MAX(snapshot_ts_utc) FROM orderbook_snapshots").fetchone()
                if max_ts_row and max_ts_row[0]:
                    ms_age_sec = round((now - to_utc(str(max_ts_row[0]))).total_seconds(), 1)
                    ms_stream_status = "FRESH" if ms_age_sec <= max_microstructure_age_seconds else "STALE"
                else:
                    ms_stream_status = "EMPTY"
        except Exception as exc:
            ms_stream_status = "ERROR"
            ms_error = f"{type(exc).__name__}: {exc}"

    plists = sorted((PROJECT_ROOT / "ops" / "launchd").glob("*.plist"))
    all_healthy = (hb_status == "FRESH") and (ms_stream_status == "FRESH") and (integ["status"] == "PASS")
    overall = "HEALTHY_PAPER_ONLY" if all_healthy else "DEGRADED_OR_INITIALIZING"

    # Phase 10A auxiliary freshness telemetry (non-breaking; intelligence + isolated RWA + dynamic summary)
    intel_fresh = check_local_intelligence_freshness(cfg, max_report_age_seconds=7200.0, now_utc=now)
    rwa_rep_path = cfg.artifacts_dir / "rwa" / "rwa_live_refresh_report.json"
    rwa_fresh: dict[str, Any] = {"status": "MISSING", "age_seconds": None, "isolated_from_crypto_models": True}
    if rwa_rep_path.is_file():
        rwa_data, rwa_err = _safe_load_json(rwa_rep_path)
        if rwa_err:
            rwa_fresh = {"status": "CORRUPT", "error": rwa_err, "isolated_from_crypto_models": True}
        elif rwa_data.get("refreshed_at_utc"):
            rwa_age = round((now - to_utc(str(rwa_data["refreshed_at_utc"]))).total_seconds(), 1)
            rwa_fresh = {
                "status": "FRESH" if rwa_age <= 7200.0 else "STALE",
                "age_seconds": rwa_age,
                "refreshed_at_utc": rwa_data.get("refreshed_at_utc"),
                "us_exchange_session": (rwa_data.get("us_exchange_session") or {}).get("session_status"),
                "instruments_refreshed": rwa_data.get("instruments_refreshed"),
                "isolated_from_crypto_models": True,
            }

    dyn_rep_path = cfg.artifacts_dir / "phase10a" / "dynamic_performance_report.json"
    dyn_fresh: dict[str, Any] = {"status": "MISSING", "age_seconds": None}
    if dyn_rep_path.is_file():
        dyn_data, dyn_err = _safe_load_json(dyn_rep_path)
        if dyn_err:
            dyn_fresh = {"status": "CORRUPT", "error": dyn_err}
        elif dyn_data.get("refreshed_at_utc"):
            dyn_age = round((now - to_utc(str(dyn_data["refreshed_at_utc"]))).total_seconds(), 1)
            dyn_fresh = {
                "status": "FRESH" if dyn_age <= 3600.0 else "STALE",
                "age_seconds": dyn_age,
                "refreshed_at_utc": dyn_data.get("refreshed_at_utc"),
            }

    if not all_healthy:
        _append_ops_event(
            ops_dir,
            "WATCHDOG_DEGRADED_ALERT",
            {
                "overall": overall,
                "heartbeat_status": hb_status,
                "microstructure_stream_status": ms_stream_status,
                "ledger_integrity": integ["status"],
            },
        )

    return {
        "checked_at_utc": now_utc_str,
        "checked_at_beijing": now_iso,
        "safety_contract": safety,
        "heartbeat_status": hb_status,
        "heartbeat_age_seconds": hb_age_sec,
        "heartbeat_error": hb_error,
        "microstructure_stream_status": ms_stream_status,
        "microstructure_stream_age_seconds": ms_age_sec,
        "microstructure_stream_error": ms_error,
        "intelligence_freshness": intel_fresh,
        "isolated_rwa_refresh_freshness": rwa_fresh,
        "dynamic_performance_freshness": dyn_fresh,
        "ledger_integrity": integ,
        "prospective_ledger_counts": {
            "total_predictions": int(perf.get("total_frozen_predictions", 0)),
            "reconciled_outcomes": int(perf.get("reconciled_total", 0)),
            "pending_predictions": int(perf.get("pending_maturity", 0)),
            "actionable_predictions": int(perf.get("actionable_predictions", 0)),
            "reconciled_actionable": int(perf.get("reconciled_actionable", 0)),
        },
        "microstructure_stream_counts": ms_counts,
        "launchd_plists_present": [p.name for p in plists],
        "credential_blockers": {
            "GEMINI_API_KEY": "CONFIGURED" if os.environ.get("GEMINI_API_KEY", "").strip() else "NOT_CONFIGURED (deterministic fallback active)",
            "TELEGRAM_BOT_TOKEN": "CONFIGURED" if os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() else "NOT_CONFIGURED (DRY_RUN_OUTBOX active)",
            "TELEGRAM_CHAT_ID": "CONFIGURED" if os.environ.get("TELEGRAM_CHAT_ID", "").strip() else "NOT_CONFIGURED (DRY_RUN_OUTBOX active)",
        },
        "overall_ops_health": overall,
    }
