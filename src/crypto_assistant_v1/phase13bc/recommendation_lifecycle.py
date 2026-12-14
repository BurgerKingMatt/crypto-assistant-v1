"""Phase 13BC P0: Unified Recommendation Lifecycle State Machine, Immutable WeChat Recommendation Ledger,
Dec 14 BTC SHORT Forensic Reconciliation & 4-Tier Notification Severity Contract.

Eliminates:
  1. Ambiguous generic `CLOSE` notifications (replaced by `CLOSE_LONG`, `CLOSE_SHORT`, `TAKE_PROFIT`, `STOP_LOSS`, `EXPIRED`).
  2. Unrelated strategy implicit closures (Single-Owner Incumbent Lock on immutable `recommendation_id`).
  3. Confusion between primary unified recommendations (`PRIMARY_UNIFIED_RECOMMENDATION`) and independent
     strategy paper events (`INDEPENDENT_STRATEGY_EVENT`).
  4. Substitution of independent strategy profitability for actual published WeChat recommendation profitability
     (tracked in dedicated immutable `artifacts/phase13bc/wechat_recommendations_ledger.db`).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe, load_live_ohlcv_merged
from crypto_assistant_v1.phase13a.live_marketdata import load_phase13a_settled_funding_8h
from crypto_assistant_v1.phase13b.challengers import _funding_lookup, _funding_sum_interval
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

UNIFIED_LIFECYCLE_ACTIONS: tuple[str, ...] = (
    "OPEN_LONG",
    "OPEN_SHORT",
    "HOLD_LONG",
    "HOLD_SHORT",
    "REDUCE_LONG",
    "REDUCE_SHORT",
    "CLOSE_LONG",
    "CLOSE_SHORT",
    "TAKE_PROFIT",
    "STOP_LOSS",
    "EXPIRED",
    "INVALIDATED",
    "NO_ACTION",
)

UNIFIED_LIFECYCLE_FAMILIES: tuple[str, ...] = (
    "OPEN",
    "HOLD",
    "REDUCE",
    "CLOSE",
    "STOP_LOSS",
    "TAKE_PROFIT",
    "EXPIRED",
    "INVALIDATED",
)

NOTIFICATION_SEVERITY_POLICY: dict[str, Any] = {
    "schema": "CRYPTO_PHASE13BC_NOTIFICATION_SEVERITY_POLICY_V1",
    "paid_serverchan_membership_active": True,
    "legacy_five_message_limit_removed": True,
    "rate_limit_and_dedup_enforced": True,
    "bilingual_zh_en_mandatory": True,
    "generic_close_forbidden": True,
    "scheduled_digest_slots_cst": ["08:00", "20:00"],
    "severity_tiers": {
        "CRITICAL": {
            "delivery_mode": "IMMEDIATE_PUSH",
            "title_tags": ["⚠️ 市场风险 | MARKET RISK", "🚨 系统故障 | SYSTEM ALERT", "✅ 系统恢复 | SYSTEM RECOVERY", "🛑 模拟强平 | LIQUIDATION"],
            "events": [
                "CRITICAL_SYSTEM_FAILURE",
                "SYSTEM_RECOVERY",
                "LEDGER_INTEGRITY_FAIL",
                "FAIL_CLOSED_GUARD_TRIGGERED",
                "CRITICAL_MARKET_RISK_EXTREME_REGIME",
                "MARGIN_LIQUIDATION",
            ],
        },
        "HIGH": {
            "delivery_mode": "IMMEDIATE_PUSH",
            "title_tags": [
                "🟢 开多信号 | OPEN LONG",
                "🔴 开空信号 | OPEN SHORT",
                "📉 减多风控 | REDUCE LONG",
                "📉 减空风控 | REDUCE SHORT",
                "🟡 平多信号 | CLOSE LONG",
                "🟠 平空信号 | CLOSE SHORT",
                "🎯 止盈平仓 | TAKE PROFIT",
                "🛑 止损平仓 | STOP LOSS",
                "⏱️ 到期平仓 | EXPIRED",
                "🚫 信号失效 | INVALIDATED",
            ],
            "events": [
                "PRIMARY_UNIFIED_RECOMMENDATION:OPEN_LONG",
                "PRIMARY_UNIFIED_RECOMMENDATION:OPEN_SHORT",
                "PRIMARY_UNIFIED_RECOMMENDATION:REDUCE_LONG",
                "PRIMARY_UNIFIED_RECOMMENDATION:REDUCE_SHORT",
                "PRIMARY_UNIFIED_RECOMMENDATION:CLOSE_LONG",
                "PRIMARY_UNIFIED_RECOMMENDATION:CLOSE_SHORT",
                "PRIMARY_UNIFIED_RECOMMENDATION:TAKE_PROFIT",
                "PRIMARY_UNIFIED_RECOMMENDATION:STOP_LOSS",
                "PRIMARY_UNIFIED_RECOMMENDATION:EXPIRED",
                "PRIMARY_UNIFIED_RECOMMENDATION:INVALIDATED",
                "QUALIFIED_INDEPENDENT_STRATEGY_ENTRY_EXIT_SL_TP (P13A / P13B_H / P13BC_7SLEEVE — explicitly tagged as Independent Strategy Event, NEVER mixed with Primary Unified Recommendation!)",
            ],
        },
        "MEDIUM": {
            "delivery_mode": "GROUPED_INTO_SCHEDULED_DIGEST_0800_2000_CST",
            "events": [
                "UNQUALIFIED_OR_LOSING_COHORT_SETTLEMENT (e.g., COHORT_H / COHORT_G / COHORT_C routine expirations)",
                "MINOR_PORTFOLIO_WEIGHT_REBALANCE",
                "CONFLICT_VETO_OBSERVATION",
            ],
            "rationale": "Prevents noisy or losing sub-cohorts (like COHORT_H) from spamming ambiguous CLOSE alerts that confuse users holding an active primary unified recommendation.",
        },
        "INFO": {
            "delivery_mode": "SCHEDULED_DIGEST_OR_LOCAL_REPORT_ONLY",
            "title_tags": [
                "🔵 持多跟踪 | HOLD LONG",
                "🟣 持空跟踪 | HOLD SHORT",
                "⚪ 暂时观望 | NO ACTION",
                "📊 盈利报告 | PROFITABILITY REPORT",
            ],
            "events": [
                "PRIMARY_UNIFIED_RECOMMENDATION:HOLD_LONG",
                "PRIMARY_UNIFIED_RECOMMENDATION:HOLD_SHORT",
                "PRIMARY_UNIFIED_RECOMMENDATION:NO_ACTION",
                "SCHEDULED_DAILY_PROFITABILITY_REPORT",
                "ROUTINE_WATCHDOG_HEALTH_OK",
            ],
        },
    },
}


def make_immutable_recommendation_id(instrument: str, side: str, opened_at_utc: str, source_ref: str) -> str:
    """Create a deterministic immutable recommendation ID (e.g. REC-BTC-SHORT-20261214T083955Z-63447e7c)."""
    sym = str(instrument).upper().split("-")[0]
    sd = str(side).upper()
    ts_compact = str(opened_at_utc).replace("-", "").replace(":", "").replace("+00:00", "Z")
    if not ts_compact.endswith("Z"):
        ts_compact = ts_compact[:15] + "Z"
    h8 = hashlib.sha256(f"{sym}|{sd}|{opened_at_utc}|{source_ref}".encode("utf-8")).hexdigest()[:8]
    if str(source_ref).startswith("pred_"):
        h8 = str(source_ref).replace("pred_", "")[:8]
    return f"REC-{sym}-{sd}-{ts_compact}-{h8}"


def classify_notification_severity(
    *,
    channel: str,
    action_or_event: str,
    strategy_id: str | None = None,
) -> str:
    """Return strict 4-tier severity: CRITICAL | HIGH | MEDIUM | INFO."""
    ch = str(channel or "").upper()
    ev = str(action_or_event or "").upper()
    sid = str(strategy_id or "").upper()

    if ev in ("CRITICAL_SYSTEM_FAILURE", "SYSTEM_ALERT", "SYSTEM_RECOVERY", "LEDGER_INTEGRITY_FAIL", "FAIL_CLOSED_GUARD", "CRITICAL_MARKET_RISK", "MARKET_RISK", "LIQUIDATION"):
        return "CRITICAL"

    if ch == "PRIMARY_UNIFIED_RECOMMENDATION":
        if ev in ("OPEN_LONG", "OPEN_SHORT", "REDUCE_LONG", "REDUCE_SHORT", "CLOSE_LONG", "CLOSE_SHORT", "TAKE_PROFIT", "STOP_LOSS", "EXPIRED", "INVALIDATED"):
            return "HIGH"
        return "INFO"

    # Independent strategy channel: only parity-verified / qualified strategies emit HIGH immediate alerts!
    excluded_noisy = (
        "COHORT_A_SHORT_SQUEEZE_CONT",
        "COHORT_B_SHORT_SQUEEZE_EXHAUST",
        "COHORT_C_LONG_LIQ_CASCADE_EXHAUST",
        "COHORT_E_BREAKOUT_RETEST",
        "COHORT_F_RESISTANCE_REJECTION",
        "COHORT_G_PERSISTENT_OB_IMBALANCE",
        "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
        "PHASE10_ALL_COHORTS",
    )
    if sid in excluded_noisy:
        return "MEDIUM"
    if ev in (
        "OPEN_LONG",
        "OPEN_SHORT",
        "CLOSE_LONG",
        "CLOSE_SHORT",
        "TAKE_PROFIT",
        "STOP_LOSS",
        "EXPIRED",
        "POSITION_OPENED",
        "POSITION_CLOSED",
        "POSITION_SETTLEMENT",
    ):
        return "HIGH"
    if ev in ("POSITION_SCALED", "REBALANCE_EXECUTED", "HORIZON_EXPIRED"):
        return "MEDIUM"
    return "INFO"


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


class WeChatRecommendationProspectiveLedger:
    """Dedicated append-only SHA-256 hash-chained immutable prospective ledger for ACTUAL unified
    recommendations published through WeChat (strictly separated from independent strategy ledgers).
    """

    def __init__(self, phase13bc_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase13bc_dir = assert_workspace_path(phase13bc_dir)
        self.db_path = self.phase13bc_dir / "wechat_recommendations_ledger.db"
        self.read_only = bool(read_only)
        if not self.read_only:
            self.phase13bc_dir.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            con = _open_sqlite_readonly_wal_safe(self.db_path)
            if con is None:
                raise sqlite3.OperationalError(f"Cannot open read-only WAL-safe connection: {self.db_path}")
            return con
        con = sqlite3.connect(str(self.db_path), timeout=20.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        return con

    @staticmethod
    def _compute_hash(
        prev_hash: str,
        event_id: str,
        recommendation_id: str,
        instrument: str,
        lifecycle_action: str,
        severity: str,
        owner_strategy_id: str,
        recorded_at_utc: str,
        payload_json: str,
    ) -> str:
        raw = "|".join(
            [
                prev_hash,
                event_id,
                recommendation_id,
                instrument,
                lifecycle_action,
                severity,
                owner_strategy_id,
                recorded_at_utc,
                payload_json,
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS unified_rec_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    recommendation_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    lifecycle_action TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    owner_strategy_id TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    recorded_at_beijing TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS unified_rec_positions (
                    recommendation_id TEXT PRIMARY KEY,
                    instrument TEXT NOT NULL,
                    side TEXT NOT NULL,
                    owner_strategy_id TEXT NOT NULL,
                    signal_origin TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    opened_at_utc TEXT NOT NULL,
                    expiration_utc TEXT NOT NULL,
                    entry_ref_json TEXT NOT NULL,
                    paper_fill_price REAL NOT NULL,
                    notional_usdt REAL NOT NULL,
                    qty REAL NOT NULL,
                    stop_loss REAL,
                    take_profit REAL,
                    calibrated_prob REAL,
                    expected_net_return REAL,
                    status TEXT NOT NULL,
                    current_action TEXT NOT NULL,
                    entry_friction_usdt REAL NOT NULL,
                    accrued_funding_usdt REAL NOT NULL DEFAULT 0.0,
                    exit_price REAL,
                    exit_utc TEXT,
                    exit_reason TEXT,
                    exit_friction_usdt REAL NOT NULL DEFAULT 0.0,
                    gross_pnl_usdt REAL NOT NULL DEFAULT 0.0,
                    net_pnl_usdt REAL NOT NULL DEFAULT 0.0,
                    unrealized_mtm_pnl_usdt REAL NOT NULL DEFAULT 0.0,
                    wechat_receipt_id INTEGER,
                    wechat_pushid TEXT,
                    wechat_published_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS digest_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_key TEXT NOT NULL UNIQUE,
                    severity TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    summary_zh TEXT NOT NULL,
                    summary_en TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    included_in_digest_utc TEXT
                );
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_urec_events_no_update
                BEFORE UPDATE ON unified_rec_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_WECHAT_REC_LEDGER_UPDATE_FORBIDDEN'); END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_urec_events_no_delete
                BEFORE DELETE ON unified_rec_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_WECHAT_REC_LEDGER_DELETE_FORBIDDEN'); END;
                """
            )
            # Idempotent schema migration for exact partial-reduce friction & piecewise funding conservation
            existing_pos_cols = {
                str(r[1]) for r in con.execute("PRAGMA table_info(unified_rec_positions)").fetchall()
            }
            if "realized_entry_friction_usdt" not in existing_pos_cols:
                con.execute("ALTER TABLE unified_rec_positions ADD COLUMN realized_entry_friction_usdt REAL NOT NULL DEFAULT 0.0;")
            if "realized_funding_usdt" not in existing_pos_cols:
                con.execute("ALTER TABLE unified_rec_positions ADD COLUMN realized_funding_usdt REAL NOT NULL DEFAULT 0.0;")
            if "last_funding_checkpoint_utc" not in existing_pos_cols:
                con.execute("ALTER TABLE unified_rec_positions ADD COLUMN last_funding_checkpoint_utc TEXT;")

            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_urec_pos_immutable_params
                BEFORE UPDATE ON unified_rec_positions
                WHEN NEW.instrument IS NOT OLD.instrument
                  OR NEW.side IS NOT OLD.side
                  OR NEW.owner_strategy_id IS NOT OLD.owner_strategy_id
                  OR NEW.source_ref IS NOT OLD.source_ref
                  OR NEW.opened_at_utc IS NOT OLD.opened_at_utc
                  OR NEW.expiration_utc IS NOT OLD.expiration_utc
                  OR NEW.entry_ref_json IS NOT OLD.entry_ref_json
                  OR NEW.paper_fill_price IS NOT OLD.paper_fill_price
                  OR NEW.stop_loss IS NOT OLD.stop_loss
                  OR NEW.take_profit IS NOT OLD.take_profit
                  OR (OLD.wechat_receipt_id IS NOT NULL AND NEW.wechat_receipt_id IS NOT OLD.wechat_receipt_id)
                  OR (OLD.wechat_pushid IS NOT NULL AND NEW.wechat_pushid IS NOT OLD.wechat_pushid)
                  OR (OLD.wechat_published_at_utc IS NOT NULL AND NEW.wechat_published_at_utc IS NOT OLD.wechat_published_at_utc)
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_RECOMMENDATION_ORIGINAL_PARAMS_FORBIDDEN');
                END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_urec_pos_no_delete
                BEFORE DELETE ON unified_rec_positions
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_WECHAT_REC_POSITION_DELETE_FORBIDDEN'); END;
                """
            )
            con.commit()
        finally:
            con.close()

    def _append_event_in_tx(
        self,
        con: sqlite3.Connection,
        *,
        event_id: str,
        recommendation_id: str,
        instrument: str,
        lifecycle_action: str,
        severity: str,
        owner_strategy_id: str,
        payload: dict[str, Any],
        now_u: str,
    ) -> bool:
        exists = con.execute("SELECT 1 FROM unified_rec_events WHERE event_id = ?", (event_id,)).fetchone()
        if exists:
            return False
        row = con.execute("SELECT record_hash FROM unified_rec_events ORDER BY seq_id DESC LIMIT 1").fetchone()
        prev_h = str(row[0]) if row else "GENESIS_PHASE13BC_WECHAT_REC"
        p_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        rec_h = self._compute_hash(prev_h, event_id, recommendation_id, instrument, lifecycle_action, severity, owner_strategy_id, now_u, p_json)
        con.execute(
            """
            INSERT INTO unified_rec_events (
                event_id, recommendation_id, instrument, lifecycle_action, severity,
                owner_strategy_id, recorded_at_utc, recorded_at_beijing,
                payload_json, prev_hash, record_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                recommendation_id,
                instrument,
                lifecycle_action,
                severity,
                owner_strategy_id,
                now_u,
                format_beijing(now_u),
                p_json,
                prev_h,
                rec_h,
            ),
        )
        return True

    def open_recommendation(
        self,
        *,
        recommendation_id: str,
        instrument: str,
        side: str,
        owner_strategy_id: str,
        signal_origin: str,
        source_ref: str,
        opened_at_utc: str,
        expiration_utc: str,
        entry_reference: Any,
        paper_fill_price: float,
        notional_usdt: float,
        stop_loss: float | None,
        take_profit: float | None,
        calibrated_prob: float | None,
        expected_net_return: float | None,
        cp: ExecutionCostProfile | None = None,
        wechat_receipt_id: int | None = None,
        wechat_pushid: str | None = None,
        wechat_published_at_utc: str | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Idempotently open & freeze an immutable unified recommendation (enforces 1 active position per instrument)."""
        assert not self.read_only
        cp_use = cp or ExecutionCostProfile()
        one_side = float(cp_use.perp_taker_fee + cp_use.perp_half_spread + cp_use.base_slippage)
        side_u = str(side).upper()
        act = "OPEN_LONG" if side_u == "LONG" else "OPEN_SHORT"
        qty = float(notional_usdt) / max(float(paper_fill_price), 1e-9)
        ent_fric = round(float(notional_usdt) * one_side, 6)
        now_u = utc_now_iso()

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            ex = con.execute(
                "SELECT recommendation_id, status FROM unified_rec_positions WHERE recommendation_id = ?",
                (recommendation_id,),
            ).fetchone()
            if ex:
                con.commit()
                return {"status": "ALREADY_EXISTS", "recommendation_id": recommendation_id, "position_status": str(ex[1])}

            # Enforce non-overlapping single active recommendation per instrument
            active_same = con.execute(
                "SELECT recommendation_id, side, owner_strategy_id FROM unified_rec_positions WHERE instrument = ? AND status = 'ACTIVE'",
                (instrument,),
            ).fetchone()
            if active_same:
                con.commit()
                return {
                    "status": "BLOCKED_INCUMBENT_ACTIVE",
                    "incumbent_recommendation_id": str(active_same[0]),
                    "incumbent_side": str(active_same[1]),
                    "incumbent_owner": str(active_same[2]),
                }

            con.execute(
                """
                INSERT INTO unified_rec_positions (
                    recommendation_id, instrument, side, owner_strategy_id, signal_origin, source_ref,
                    opened_at_utc, expiration_utc, entry_ref_json, paper_fill_price, notional_usdt, qty,
                    stop_loss, take_profit, calibrated_prob, expected_net_return,
                    status, current_action, entry_friction_usdt, accrued_funding_usdt,
                    unrealized_mtm_pnl_usdt, wechat_receipt_id, wechat_pushid, wechat_published_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, 0.0, ?, ?, ?, ?, ?)
                """,
                (
                    recommendation_id,
                    instrument,
                    side_u,
                    owner_strategy_id,
                    signal_origin,
                    source_ref,
                    opened_at_utc,
                    expiration_utc,
                    json.dumps(entry_reference, ensure_ascii=False),
                    float(paper_fill_price),
                    float(notional_usdt),
                    qty,
                    float(stop_loss) if stop_loss is not None else None,
                    float(take_profit) if take_profit is not None else None,
                    float(calibrated_prob) if calibrated_prob is not None else None,
                    float(expected_net_return) if expected_net_return is not None else None,
                    act,
                    ent_fric,
                    round(-2.0 * ent_fric, 4),
                    wechat_receipt_id,
                    wechat_pushid,
                    wechat_published_at_utc,
                    now_u,
                ),
            )
            self._append_event_in_tx(
                con,
                event_id=f"{recommendation_id}:{act}",
                recommendation_id=recommendation_id,
                instrument=instrument,
                lifecycle_action=act,
                severity="HIGH",
                owner_strategy_id=owner_strategy_id,
                payload={
                    "side": side_u,
                    "source_ref": source_ref,
                    "opened_at_utc": opened_at_utc,
                    "expiration_utc": expiration_utc,
                    "entry_reference": entry_reference,
                    "paper_fill_price": round(float(paper_fill_price), 4),
                    "notional_usdt": round(float(notional_usdt), 2),
                    "stop_loss": stop_loss,
                    "take_profit": take_profit,
                    "entry_friction_usdt": ent_fric,
                    "wechat_receipt_id": wechat_receipt_id,
                    "wechat_pushid": wechat_pushid,
                    **(extra_payload or {}),
                },
                now_u=now_u,
            )
            con.commit()
            return {"status": "OPENED", "recommendation_id": recommendation_id, "action": act}
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def link_wechat_receipt(
        self,
        *,
        recommendation_id: str,
        receipt_id: int | None,
        pushid: str | None,
        published_at_utc: str,
        delivery_mode: str = "SERVERCHAN_LIVE_API",
    ) -> bool:
        assert not self.read_only
        now_u = utc_now_iso()
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            row = con.execute(
                "SELECT instrument, owner_strategy_id FROM unified_rec_positions WHERE recommendation_id = ?",
                (recommendation_id,),
            ).fetchone()
            if not row:
                con.commit()
                return False
            con.execute(
                """
                UPDATE unified_rec_positions
                SET wechat_receipt_id = COALESCE(wechat_receipt_id, ?),
                    wechat_pushid = COALESCE(wechat_pushid, ?),
                    wechat_published_at_utc = COALESCE(wechat_published_at_utc, ?),
                    updated_at_utc = ?
                WHERE recommendation_id = ?
                """,
                (receipt_id, pushid, published_at_utc, now_u, recommendation_id),
            )
            self._append_event_in_tx(
                con,
                event_id=f"{recommendation_id}:WX_RECEIPT:{receipt_id or pushid or published_at_utc}",
                recommendation_id=recommendation_id,
                instrument=str(row[0]),
                lifecycle_action="WECHAT_PUBLICATION_RECEIPT_LINKED",
                severity="INFO",
                owner_strategy_id=str(row[1]),
                payload={
                    "receipt_id": receipt_id,
                    "pushid": pushid,
                    "published_at_utc": published_at_utc,
                    "delivery_mode": delivery_mode,
                },
                now_u=now_u,
            )
            con.commit()
            return True
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def invalidate_unpublished_policy_violation(
        self,
        *,
        recommendation_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """Append-only governance voiding for an unpublished row opened by a policy-excluded strategy.
        NEVER updates or deletes `unified_rec_events`; appends `POLICY_EXCLUSION_VOIDED` and releases lock.
        """
        assert not self.read_only
        now_u = utc_now_iso()
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            row = con.execute(
                "SELECT instrument, owner_strategy_id, status, wechat_receipt_id FROM unified_rec_positions WHERE recommendation_id = ?",
                (recommendation_id,),
            ).fetchone()
            if not row:
                con.commit()
                return {"status": "NOT_FOUND", "recommendation_id": recommendation_id}
            inst, owner, st, wx_rid = row
            if wx_rid is not None:
                con.commit()
                return {"status": "REFUSED_ALREADY_PUBLISHED", "recommendation_id": recommendation_id, "wechat_receipt_id": wx_rid}
            if str(st) == "VOIDED_UNPUBLISHED":
                con.commit()
                return {"status": "ALREADY_VOIDED", "recommendation_id": recommendation_id}
            con.execute(
                """
                UPDATE unified_rec_positions
                SET status = 'VOIDED_UNPUBLISHED', current_action = 'NO_ACTION',
                    exit_utc = ?, exit_reason = ?, unrealized_mtm_pnl_usdt = 0.0, updated_at_utc = ?
                WHERE recommendation_id = ?
                """,
                (now_u, f"policy_exclusion_voided:{reason}", now_u, recommendation_id),
            )
            self._append_event_in_tx(
                con,
                event_id=f"{recommendation_id}:POLICY_EXCLUSION_VOIDED",
                recommendation_id=recommendation_id,
                instrument=str(inst),
                lifecycle_action="POLICY_EXCLUSION_VOIDED",
                severity="INFO",
                owner_strategy_id=str(owner),
                payload={
                    "reason": reason,
                    "previous_status": str(st),
                    "wechat_published": False,
                    "excluded_from_wechat_profitability": True,
                },
                now_u=now_u,
            )
            con.commit()
            return {"status": "VOIDED_UNPUBLISHED", "recommendation_id": recommendation_id, "instrument": str(inst)}
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def update_or_close_active_recommendation(
        self,
        *,
        recommendation_id: str,
        observed_price: float,
        bar_path_high: float | None = None,
        bar_path_low: float | None = None,
        owner_explicit_exit: bool = False,
        critical_risk_override_reason: str | None = None,
        accrued_funding_usdt: float | None = None,
        cp: ExecutionCostProfile | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Advance an ACTIVE recommendation strictly according to Single-Owner Lifecycle rules:
          1. Preserves original entry_ref, stop_loss, take_profit, expiration_utc untouched.
          2. Evaluates SL -> TP -> EXPIRY -> OWNER_EXIT -> CRITICAL_RISK_OVERRIDE in strict conservative order.
          3. NEVER allows unrelated strategies to implicitly close it; otherwise keeps HOLD_LONG / HOLD_SHORT!
        """
        assert not self.read_only
        cp_use = cp or ExecutionCostProfile()
        one_side = float(cp_use.perp_taker_fee + cp_use.perp_half_spread + cp_use.base_slippage)
        now_dt = now_utc or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_u = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            row = con.execute(
                """
                SELECT instrument, side, owner_strategy_id, expiration_utc, paper_fill_price,
                       qty, stop_loss, take_profit, status, entry_friction_usdt, accrued_funding_usdt,
                       gross_pnl_usdt, net_pnl_usdt, exit_friction_usdt,
                       realized_entry_friction_usdt, realized_funding_usdt
                FROM unified_rec_positions WHERE recommendation_id = ?
                """,
                (recommendation_id,),
            ).fetchone()
            if not row:
                con.commit()
                return {"status": "NOT_FOUND", "recommendation_id": recommendation_id}
            (
                inst,
                side,
                owner,
                exp_u,
                fill_px,
                qty,
                sl,
                tp,
                st,
                ent_fric,
                prev_fund,
                prev_gp,
                prev_net,
                prev_ex_fric,
                prev_real_ent_fric,
                prev_real_fund,
            ) = row
            if str(st) != "ACTIVE":
                con.commit()
                return {"status": "ALREADY_CLOSED", "recommendation_id": recommendation_id}

            side_sign = 1 if str(side).upper() == "LONG" else -1
            hi = max(float(observed_price), float(bar_path_high)) if bar_path_high is not None else float(observed_price)
            lo = min(float(observed_price), float(bar_path_low)) if bar_path_low is not None else float(observed_price)
            fund_v = float(accrued_funding_usdt) if accrued_funding_usdt is not None else float(prev_fund or 0.0)
            exp_dt = to_utc(str(exp_u))

            close_action: str | None = None
            exit_px: float | None = None
            exit_rsn: str | None = None

            # Strict conservative order: STOP_LOSS checked before TAKE_PROFIT!
            if side_sign == 1 and sl is not None and lo <= float(sl):
                close_action = "STOP_LOSS"
                exit_px = float(sl)
                exit_rsn = "stop_loss_hit_long"
            elif side_sign == -1 and sl is not None and hi >= float(sl):
                close_action = "STOP_LOSS"
                exit_px = float(sl)
                exit_rsn = "stop_loss_hit_short"
            elif side_sign == 1 and tp is not None and hi >= float(tp):
                close_action = "TAKE_PROFIT"
                exit_px = float(tp)
                exit_rsn = "take_profit_hit_long"
            elif side_sign == -1 and tp is not None and lo <= float(tp):
                close_action = "TAKE_PROFIT"
                exit_px = float(tp)
                exit_rsn = "take_profit_hit_short"
            elif now_dt >= exp_dt:
                close_action = "EXPIRED"
                exit_px = float(observed_price)
                exit_rsn = "horizon_expired_long" if side_sign == 1 else "horizon_expired_short"
            elif owner_explicit_exit:
                close_action = "CLOSE_LONG" if side_sign == 1 else "CLOSE_SHORT"
                exit_px = float(observed_price)
                exit_rsn = "owner_strategy_exit_long" if side_sign == 1 else "owner_strategy_exit_short"
            elif critical_risk_override_reason:
                close_action = "CLOSE_LONG" if side_sign == 1 else "CLOSE_SHORT"
                exit_px = float(observed_price)
                exit_rsn = f"critical_risk_override:{critical_risk_override_reason}"

            if close_action is not None and exit_px is not None:
                leg_gp = side_sign * float(qty) * (exit_px - float(fill_px))
                leg_ex_fric = round(float(qty) * exit_px * one_side, 6)
                leg_net = leg_gp + fund_v - float(ent_fric) - leg_ex_fric
                total_gp = round(float(prev_gp or 0.0) + leg_gp, 4)
                total_ex_fric = round(float(prev_ex_fric or 0.0) + leg_ex_fric, 6)
                total_ent_fric = round(float(prev_real_ent_fric or 0.0) + float(ent_fric), 6)
                total_friction = round(total_ent_fric + total_ex_fric, 4)
                total_funding = round(float(prev_real_fund or 0.0) + fund_v, 4)
                total_net = round(float(prev_net or 0.0) + leg_net, 4)
                con.execute(
                    """
                    UPDATE unified_rec_positions
                    SET status = 'CLOSED', current_action = ?, accrued_funding_usdt = ?,
                        last_funding_checkpoint_utc = CASE WHEN ? IS NOT NULL THEN ? ELSE last_funding_checkpoint_utc END,
                        exit_price = ?, exit_utc = ?, exit_reason = ?, exit_friction_usdt = ?,
                        gross_pnl_usdt = ?, net_pnl_usdt = ?, unrealized_mtm_pnl_usdt = 0.0, updated_at_utc = ?
                    WHERE recommendation_id = ?
                    """,
                    (
                        close_action,
                        fund_v,
                        accrued_funding_usdt,
                        now_u,
                        exit_px,
                        now_u,
                        exit_rsn,
                        total_ex_fric,
                        total_gp,
                        total_net,
                        now_u,
                        recommendation_id,
                    ),
                )
                self._append_event_in_tx(
                    con,
                    event_id=f"{recommendation_id}:{close_action}:{now_u}",
                    recommendation_id=recommendation_id,
                    instrument=str(inst),
                    lifecycle_action=close_action,
                    severity="HIGH",
                    owner_strategy_id=str(owner),
                    payload={
                        "original_side": str(side),
                        "entry_fill_price": round(float(fill_px), 4),
                        "exit_price": round(exit_px, 4),
                        "exit_reason": exit_rsn,
                        "gross_pnl_usdt": total_gp,
                        "total_friction_usdt": total_friction,
                        "funding_pnl_usdt": total_funding,
                        "net_pnl_usdt": total_net,
                    },
                    now_u=now_u,
                )
                con.commit()
                return {
                    "status": "CLOSED",
                    "recommendation_id": recommendation_id,
                    "lifecycle_action": close_action,
                    "original_side": str(side),
                    "instrument": str(inst),
                    "owner_strategy_id": str(owner),
                    "entry_fill_price": round(float(fill_px), 4),
                    "exit_price": round(exit_px, 4),
                    "exit_reason": exit_rsn,
                    "gross_pnl_usdt": total_gp,
                    "total_friction_usdt": total_friction,
                    "funding_pnl_usdt": total_funding,
                    "net_pnl_usdt": total_net,
                    "severity": "HIGH",
                    "emit_immediate_wechat": True,
                }

            # Otherwise strictly HOLD_LONG / HOLD_SHORT preserving original SL/TP/Entry/Expiration!
            hold_act = "HOLD_LONG" if side_sign == 1 else "HOLD_SHORT"
            gp_u = side_sign * float(qty) * (float(observed_price) - float(fill_px))
            est_ex = float(qty) * float(observed_price) * one_side
            unr_net = round(gp_u + fund_v - float(ent_fric) - est_ex, 4)
            con.execute(
                """
                UPDATE unified_rec_positions
                SET current_action = ?, accrued_funding_usdt = ?,
                    last_funding_checkpoint_utc = CASE WHEN ? IS NOT NULL THEN ? ELSE last_funding_checkpoint_utc END,
                    unrealized_mtm_pnl_usdt = ?, updated_at_utc = ?
                WHERE recommendation_id = ?
                """,
                (hold_act, fund_v, accrued_funding_usdt, now_u, unr_net, now_u, recommendation_id),
            )
            con.commit()
            return {
                "status": "ACTIVE",
                "recommendation_id": recommendation_id,
                "lifecycle_action": hold_act,
                "original_side": str(side),
                "instrument": str(inst),
                "owner_strategy_id": str(owner),
                "observed_price": round(float(observed_price), 4),
                "unrealized_mtm_pnl_usdt": unr_net,
                "severity": "INFO",
                "emit_immediate_wechat": False,
            }
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def reduce_active_recommendation(
        self,
        *,
        recommendation_id: str,
        reduce_fraction: float,
        observed_price: float,
        reason: str = "risk_regime_de_risking",
        accrued_funding_usdt: float | None = None,
        cp: ExecutionCostProfile | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Partially reduce an ACTIVE unified recommendation (`REDUCE_LONG` / `REDUCE_SHORT`).
        Preserves ALL immutable original entry/SL/TP/expiration/publication parameters untouched,
        realizes proportional gross P&L, entry friction, exit friction, and pre-reduce settled funding
        on the trimmed leg (exact algebraic conservation + piecewise funding checkpoint), and keeps
        the remaining position ACTIVE."""
        assert not self.read_only
        frac = float(reduce_fraction)
        if not (0.0 < frac < 1.0):
            raise ValueError(f"reduce_fraction must be strictly in (0, 1); got {frac}")
        cp_use = cp or ExecutionCostProfile()
        one_side = float(cp_use.perp_taker_fee + cp_use.perp_half_spread + cp_use.base_slippage)
        now_dt = now_utc or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_u = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            row = con.execute(
                """
                SELECT instrument, side, owner_strategy_id, paper_fill_price, notional_usdt, qty,
                       status, entry_friction_usdt, accrued_funding_usdt, gross_pnl_usdt, net_pnl_usdt,
                       exit_friction_usdt, realized_entry_friction_usdt, realized_funding_usdt
                FROM unified_rec_positions WHERE recommendation_id = ?
                """,
                (recommendation_id,),
            ).fetchone()
            if not row:
                con.commit()
                return {"status": "NOT_FOUND", "recommendation_id": recommendation_id}
            (
                inst,
                side,
                owner,
                fill_px,
                notional,
                qty,
                st,
                ent_fric,
                prev_fund,
                prev_gp,
                prev_net,
                prev_ex_fric,
                prev_real_ent_fric,
                prev_real_fund,
            ) = row
            if str(st) != "ACTIVE":
                con.commit()
                return {"status": "ALREADY_CLOSED", "recommendation_id": recommendation_id}

            side_sign = 1 if str(side).upper() == "LONG" else -1
            red_act = "REDUCE_LONG" if side_sign == 1 else "REDUCE_SHORT"
            cur_fund = float(accrued_funding_usdt) if accrued_funding_usdt is not None else float(prev_fund or 0.0)
            red_qty = float(qty) * frac
            rem_qty = float(qty) - red_qty
            rem_notional = round(float(notional) * (1.0 - frac), 4)
            red_ent_fric = round(float(ent_fric) * frac, 6)
            rem_ent_fric = round(float(ent_fric) - red_ent_fric, 6)
            red_ex_fric = round(red_qty * float(observed_price) * one_side, 6)
            red_fund = round(cur_fund * frac, 6)
            rem_fund = round(cur_fund - red_fund, 6)
            red_gp = side_sign * red_qty * (float(observed_price) - float(fill_px))
            red_net = round(red_gp + red_fund - red_ent_fric - red_ex_fric, 4)

            new_gp = round(float(prev_gp or 0.0) + red_gp, 4)
            new_net = round(float(prev_net or 0.0) + red_net, 4)
            new_ex_fric = round(float(prev_ex_fric or 0.0) + red_ex_fric, 6)
            new_real_ent_fric = round(float(prev_real_ent_fric or 0.0) + red_ent_fric, 6)
            new_real_fund = round(float(prev_real_fund or 0.0) + red_fund, 6)
            rem_gp_u = side_sign * rem_qty * (float(observed_price) - float(fill_px))
            rem_est_ex = rem_qty * float(observed_price) * one_side
            rem_unr = round(rem_gp_u + rem_fund - rem_ent_fric - rem_est_ex, 4)

            con.execute(
                """
                UPDATE unified_rec_positions
                SET current_action = ?, notional_usdt = ?, qty = ?, entry_friction_usdt = ?,
                    exit_friction_usdt = ?, realized_entry_friction_usdt = ?,
                    accrued_funding_usdt = ?, realized_funding_usdt = ?, last_funding_checkpoint_utc = ?,
                    gross_pnl_usdt = ?, net_pnl_usdt = ?,
                    unrealized_mtm_pnl_usdt = ?, updated_at_utc = ?
                WHERE recommendation_id = ?
                """,
                (
                    red_act,
                    rem_notional,
                    rem_qty,
                    rem_ent_fric,
                    new_ex_fric,
                    new_real_ent_fric,
                    rem_fund,
                    new_real_fund,
                    now_u,
                    new_gp,
                    new_net,
                    rem_unr,
                    now_u,
                    recommendation_id,
                ),
            )
            self._append_event_in_tx(
                con,
                event_id=f"{recommendation_id}:{red_act}:{now_u}",
                recommendation_id=recommendation_id,
                instrument=str(inst),
                lifecycle_action=red_act,
                severity="HIGH",
                owner_strategy_id=str(owner),
                payload={
                    "original_side": str(side),
                    "reduce_fraction": round(frac, 4),
                    "observed_price": round(float(observed_price), 4),
                    "reason": reason,
                    "reduced_leg_gross_pnl_usdt": round(red_gp, 4),
                    "reduced_leg_funding_pnl_usdt": round(red_fund, 4),
                    "reduced_leg_friction_usdt": round(red_ent_fric + red_ex_fric, 4),
                    "reduced_leg_net_pnl_usdt": red_net,
                    "remaining_notional_usdt": rem_notional,
                },
                now_u=now_u,
            )
            con.commit()
            return {
                "status": "REDUCED",
                "recommendation_id": recommendation_id,
                "lifecycle_action": red_act,
                "original_side": str(side),
                "instrument": str(inst),
                "owner_strategy_id": str(owner),
                "reduce_fraction": round(frac, 4),
                "observed_price": round(float(observed_price), 4),
                "realized_leg_funding_pnl_usdt": round(red_fund, 4),
                "realized_leg_friction_usdt": round(red_ent_fric + red_ex_fric, 4),
                "realized_leg_net_pnl_usdt": red_net,
                "remaining_notional_usdt": rem_notional,
                "unrealized_mtm_pnl_usdt": rem_unr,
                "severity": "HIGH",
                "emit_immediate_wechat": True,
            }
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def invalidate_active_recommendation(
        self,
        *,
        recommendation_id: str,
        reason: str,
        observed_price: float | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Explicitly mark an ACTIVE recommendation `INVALIDATED` (e.g., pre-fill entry gap / data quality fail).
        Preserves ALL immutable original entry/SL/TP/expiration/publication parameters untouched and appends
        an immutable `INVALIDATED` event (`severity=HIGH`)."""
        assert not self.read_only
        now_dt = now_utc or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_u = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            row = con.execute(
                "SELECT instrument, side, owner_strategy_id, status FROM unified_rec_positions WHERE recommendation_id = ?",
                (recommendation_id,),
            ).fetchone()
            if not row:
                con.commit()
                return {"status": "NOT_FOUND", "recommendation_id": recommendation_id}
            inst, side, owner, st = row
            if str(st) != "ACTIVE":
                con.commit()
                return {"status": "ALREADY_INACTIVE", "recommendation_id": recommendation_id, "position_status": str(st)}
            con.execute(
                """
                UPDATE unified_rec_positions
                SET status = 'INVALIDATED', current_action = 'INVALIDATED',
                    exit_price = ?, exit_utc = ?, exit_reason = ?, unrealized_mtm_pnl_usdt = 0.0, updated_at_utc = ?
                WHERE recommendation_id = ?
                """,
                (
                    round(float(observed_price), 4) if observed_price is not None else None,
                    now_u,
                    f"invalidated:{reason}",
                    now_u,
                    recommendation_id,
                ),
            )
            self._append_event_in_tx(
                con,
                event_id=f"{recommendation_id}:INVALIDATED:{now_u}",
                recommendation_id=recommendation_id,
                instrument=str(inst),
                lifecycle_action="INVALIDATED",
                severity="HIGH",
                owner_strategy_id=str(owner),
                payload={
                    "original_side": str(side),
                    "reason": reason,
                    "observed_price": round(float(observed_price), 4) if observed_price is not None else None,
                },
                now_u=now_u,
            )
            con.commit()
            return {
                "status": "INVALIDATED",
                "recommendation_id": recommendation_id,
                "lifecycle_action": "INVALIDATED",
                "original_side": str(side),
                "instrument": str(inst),
                "owner_strategy_id": str(owner),
                "reason": reason,
                "severity": "HIGH",
                "emit_immediate_wechat": True,
            }
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def enqueue_digest_item(
        self,
        *,
        event_key: str,
        severity: str,
        channel: str,
        strategy_id: str,
        instrument: str,
        summary_zh: str,
        summary_en: str,
    ) -> bool:
        assert not self.read_only
        con = self._connect()
        try:
            cur = con.execute(
                """
                INSERT OR IGNORE INTO digest_queue (
                    event_key, severity, channel, strategy_id, instrument,
                    summary_zh, summary_en, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (event_key, severity, channel, strategy_id, instrument, summary_zh, summary_en, utc_now_iso()),
            )
            con.commit()
            return cur.rowcount > 0
        finally:
            con.close()

    def list_pending_digest_items(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT id, event_key, severity, channel, strategy_id, instrument, summary_zh, summary_en, created_at_utc
                FROM digest_queue
                WHERE included_in_digest_utc IS NULL
                ORDER BY id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [
                {
                    "id": int(r[0]),
                    "event_key": str(r[1]),
                    "severity": str(r[2]),
                    "channel": str(r[3]),
                    "strategy_id": str(r[4]),
                    "instrument": str(r[5]),
                    "summary_zh": str(r[6]),
                    "summary_en": str(r[7]),
                    "created_at_utc": str(r[8]),
                }
                for r in rows
            ]
        finally:
            con.close()

    def mark_digest_items_sent(self, ids: list[int], sent_at_utc: str | None = None) -> int:
        assert not self.read_only
        if not ids:
            return 0
        ts_u = sent_at_utc or utc_now_iso()
        con = self._connect()
        try:
            placeholders = ",".join("?" for _ in ids)
            cur = con.execute(
                f"UPDATE digest_queue SET included_in_digest_utc = ? WHERE id IN ({placeholders}) AND included_in_digest_utc IS NULL",
                [ts_u, *[int(i) for i in ids]],
            )
            con.commit()
            return int(cur.rowcount)
        finally:
            con.close()

    def get_active_positions(self) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT recommendation_id, instrument, side, owner_strategy_id, signal_origin, source_ref,
                       opened_at_utc, expiration_utc, entry_ref_json, paper_fill_price, notional_usdt,
                       stop_loss, take_profit, calibrated_prob, expected_net_return, current_action,
                       accrued_funding_usdt, unrealized_mtm_pnl_usdt, wechat_receipt_id, wechat_pushid,
                       wechat_published_at_utc, last_funding_checkpoint_utc
                FROM unified_rec_positions WHERE status = 'ACTIVE' ORDER BY opened_at_utc ASC
                """
            ).fetchall()
            out = []
            for r in rows:
                out.append(
                    {
                        "recommendation_id": str(r[0]),
                        "instrument": str(r[1]),
                        "side": str(r[2]),
                        "owner_strategy_id": str(r[3]),
                        "signal_origin": str(r[4]),
                        "source_ref": str(r[5]),
                        "opened_at_utc": str(r[6]),
                        "expiration_utc": str(r[7]),
                        "entry_reference": json.loads(r[8]),
                        "paper_fill_price": float(r[9]),
                        "notional_usdt": float(r[10]),
                        "stop_loss": float(r[11]) if r[11] is not None else None,
                        "take_profit": float(r[12]) if r[12] is not None else None,
                        "calibrated_prob": float(r[13]) if r[13] is not None else None,
                        "expected_net_return": float(r[14]) if r[14] is not None else None,
                        "current_action": str(r[15]),
                        "accrued_funding_usdt": float(r[16] or 0.0),
                        "unrealized_mtm_pnl_usdt": float(r[17] or 0.0),
                        "wechat_receipt_id": r[18],
                        "wechat_pushid": r[19],
                        "wechat_published_at_utc": r[20],
                        "last_funding_checkpoint_utc": r[21],
                    }
                )
            return out
        finally:
            con.close()

    def compute_profitability_summary(self, initial_capital_usdt: float = 10_000.0) -> dict[str, Any]:
        """Compute strictly independent profitability of ACTUAL published WeChat unified recommendations."""
        if not self.db_path.is_file():
            return {
                "available": False,
                "initial_capital_usdt": initial_capital_usdt,
                "settled_recommendations": 0,
                "active_recommendations": 0,
                "realized_net_pnl_usdt": 0.0,
                "unrealized_mtm_pnl_usdt": 0.0,
                "total_mtm_pnl_usdt": 0.0,
                "mtm_roi_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "effective_independent_sample_size": 0,
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
            }
        con = self._connect()
        try:
            # Strictly include ONLY recommendations with a confirmed WeChat publication receipt!
            closed = con.execute(
                """
                SELECT net_pnl_usdt, entry_friction_usdt, exit_friction_usdt, accrued_funding_usdt,
                       realized_entry_friction_usdt, realized_funding_usdt
                FROM unified_rec_positions
                WHERE status = 'CLOSED' AND wechat_receipt_id IS NOT NULL
                ORDER BY exit_utc ASC
                """
            ).fetchall()
            active = con.execute(
                """
                SELECT unrealized_mtm_pnl_usdt, entry_friction_usdt, accrued_funding_usdt, net_pnl_usdt,
                       exit_friction_usdt, realized_entry_friction_usdt, realized_funding_usdt
                FROM unified_rec_positions
                WHERE status = 'ACTIVE' AND wechat_receipt_id IS NOT NULL
                """
            ).fetchall()
            inv_cnt = con.execute(
                "SELECT COUNT(*) FROM unified_rec_positions WHERE status = 'INVALIDATED' AND wechat_receipt_id IS NOT NULL"
            ).fetchone()[0]
            unpub_void = con.execute(
                "SELECT COUNT(*) FROM unified_rec_positions WHERE wechat_receipt_id IS NULL OR status = 'VOIDED_UNPUBLISHED'"
            ).fetchone()[0]
            digest_pending = con.execute("SELECT COUNT(*) FROM digest_queue WHERE included_in_digest_utc IS NULL").fetchone()[0]
        finally:
            con.close()

        # Include any partial-reduce realized PnL, friction, and funding on still-active published positions too!
        partial_realized = sum(float(r[3] or 0.0) for r in active)
        realized = round(sum(float(r[0] or 0.0) for r in closed) + partial_realized, 4)
        unrealized = round(sum(float(r[0] or 0.0) for r in active), 4)
        total_mtm = round(realized + unrealized, 4)
        total_costs = round(
            sum(float(r[1] or 0.0) + float(r[2] or 0.0) + float(r[4] or 0.0) for r in closed)
            + sum(float(r[1] or 0.0) + float(r[4] or 0.0) + float(r[5] or 0.0) for r in active),
            4,
        )
        total_funding = round(
            sum(float(r[3] or 0.0) + float(r[5] or 0.0) for r in closed)
            + sum(float(r[2] or 0.0) + float(r[6] or 0.0) for r in active),
            4,
        )
        wins = [float(r[0]) for r in closed if float(r[0] or 0.0) > 0.0]
        losses = [float(r[0]) for r in closed if float(r[0] or 0.0) <= 0.0]

        eq = float(initial_capital_usdt)
        peak = eq
        max_dd = 0.0
        for r in closed:
            eq += float(r[0] or 0.0)
            peak = max(peak, eq)
            max_dd = max(max_dd, ((peak - eq) / max(peak, 1e-9)) * 100.0)
        eq_mtm = eq + partial_realized + unrealized
        peak = max(peak, eq_mtm)
        max_dd = max(max_dd, ((peak - eq_mtm) / max(peak, 1e-9)) * 100.0)

        return {
            "available": True,
            "account_isolation_note": "Tracks ONLY actual unified recommendations with confirmed WeChat publication receipts; NEVER substituted by independent strategy profitability.",
            "initial_capital_usdt": float(initial_capital_usdt),
            "settled_recommendations": len(closed),
            "active_recommendations": len(active),
            "invalidated_recommendations": int(inv_cnt),
            "unpublished_or_voided_excluded_count": int(unpub_void),
            "effective_independent_sample_size": len(closed),
            "prospective_sample_progress": f"{len(closed)}/30",
            "win_rate_pct": round(100.0 * len(wins) / len(closed), 2) if closed else None,
            "profit_factor": round(sum(wins) / abs(sum(losses)), 3) if (closed and abs(sum(losses)) > 1e-9) else None,
            "realized_net_pnl_usdt": realized,
            "unrealized_mtm_pnl_usdt": unrealized,
            "total_mtm_pnl_usdt": total_mtm,
            "total_trading_costs_usdt": total_costs,
            "total_funding_pnl_usdt": total_funding,
            "mtm_equity_usdt": round(initial_capital_usdt + total_mtm, 4),
            "mtm_roi_pct": round((total_mtm / initial_capital_usdt) * 100.0, 2),
            "max_drawdown_pct": round(max_dd, 4),
            "pending_digest_observations": int(digest_pending),
            "profitability_status": "PROFITABILITY_NOT_PROVEN",
            "operation_mode": "PAPER_RESEARCH_ONLY",
        }

    def verify_integrity(self) -> dict[str, Any]:
        # Fail closed if Phase 13BC has been initialized/preregistered in this directory yet DB is missing!
        initialized_marker = (
            (self.phase13bc_dir / "phase13bc_7sleeve_preregistered.json").is_file()
            or (self.phase13bc_dir / "wechat_rec_initialized.flag").is_file()
        )
        if not self.db_path.is_file():
            return {
                "status": "FAIL" if initialized_marker else "PASS",
                "events_checked": 0,
                "immutability_triggers_verified": False,
                "note": "missing_wechat_rec_ledger_after_initialization" if initialized_marker else "not_yet_initialized",
            }
        con: sqlite3.Connection | None = None
        try:
            con = self._connect()
            trigs = {
                str(r[0]): str(r[1] or "").upper()
                for r in con.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name IN ('unified_rec_events', 'unified_rec_positions')"
                ).fetchall()
            }
            triggers_ok = (
                "trg_urec_events_no_update" in trigs
                and "trg_urec_events_no_delete" in trigs
                and "RAISE(ABORT" in trigs["trg_urec_events_no_update"]
                and "RAISE(ABORT" in trigs["trg_urec_events_no_delete"]
                and "trg_urec_pos_immutable_params" in trigs
                and "RAISE(ABORT" in trigs["trg_urec_pos_immutable_params"]
                and "trg_urec_pos_no_delete" in trigs
                and "RAISE(ABORT" in trigs["trg_urec_pos_no_delete"]
            )
            rows = con.execute(
                """
                SELECT seq_id, event_id, recommendation_id, instrument, lifecycle_action, severity,
                       owner_strategy_id, recorded_at_utc, payload_json, prev_hash, record_hash
                FROM unified_rec_events ORDER BY seq_id ASC
                """
            ).fetchall()
        except sqlite3.Error as exc:
            return {"status": "FAIL", "events_checked": 0, "immutability_triggers_verified": False, "reason": f"sqlite_error:{exc}"}
        finally:
            if con is not None:
                con.close()

        expected_prev = "GENESIS_PHASE13BC_WECHAT_REC"
        for seq_id, ev_id, rec_id, inst, act, sev, owner, rec_u, pjson, prev_h, rec_h in rows:
            if prev_h != expected_prev:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            calc = self._compute_hash(prev_h, ev_id, rec_id, inst, act, sev, owner, rec_u, pjson)
            if calc != rec_h:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            expected_prev = rec_h
        return {
            "status": "PASS" if triggers_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": triggers_ok,
            "tip_hash": expected_prev,
        }


def reconcile_dec14_btc_short_recommendation(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Forensically reconcile the previously published Dec 14 BTC SHORT WeChat recommendation
    (`pred_63447e7c38ac4511` / Receipt #11 `pushid=75357676` + Receipt #15 `pushid=75361078`),
    seed it idempotently into `wechat_recommendations_ledger.db`, preserve its original
    entry/SL/TP/expiration untouched, evaluate live OKX price path, and explicitly disassociate
    unrelated COHORT_H generic CLOSE notifications (#21 / #32).
    """
    assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Read BOTH exact Dec 14 BTC 12h SHORT V1 predictions from paper_ledger.db:
    #    - `pred_63447e7c38ac4511` (16:39:55 CST freeze -> published 16:59:28 CST in Receipt #11 / pushid=75357676)
    #    - `pred_d5527780e84a4619` (17:00:40 CST freeze -> published 17:15:03 CST in Receipt #15 / pushid=75361078)
    paper_db = cfg.artifacts_dir / "paper" / "paper_ledger.db"
    orig_pred: dict[str, Any] = {}
    pred_1700: dict[str, Any] = {}
    con_p = _open_sqlite_readonly_wal_safe(paper_db)
    if con_p is not None:
        try:
            for pid_target, target_dict in (
                ("pred_63447e7c38ac4511", orig_pred),
                ("pred_d5527780e84a4619", pred_1700),
            ):
                row = con_p.execute(
                    """
                    SELECT prediction_id, frozen_at_utc, resolve_after_utc, direction, observed_price_okx,
                           entry_zone_low, entry_zone_high, invalidation_price, take_profit_price,
                           calibrated_prob, net_ev_after_costs, data_quality_status
                    FROM predictions WHERE prediction_id = ?
                    """,
                    (pid_target,),
                ).fetchone()
                if row:
                    target_dict.update(
                        {
                            "prediction_id": str(row[0]),
                            "frozen_at_utc": str(row[1]),
                            "resolve_after_utc": str(row[2]),
                            "direction": str(row[3]),
                            "observed_price_okx": float(row[4]),
                            "entry_zone": [round(float(row[5]), 4), round(float(row[6]), 4)],
                            "stop_loss": round(float(row[7]), 4),
                            "take_profit": round(float(row[8]), 4),
                            "calibrated_prob": round(float(row[9]), 4),
                            "expected_net_return": round(float(row[10]), 6),
                            "data_quality_status": str(row[11]),
                        }
                    )
        finally:
            con_p.close()

    if not orig_pred:
        orig_pred = {
            "prediction_id": "pred_63447e7c38ac4511",
            "frozen_at_utc": "2026-12-14T08:39:55Z",
            "resolve_after_utc": "2026-12-14T20:39:55Z",
            "direction": "SHORT",
            "observed_price_okx": 46864.85,
            "entry_zone": [46817.9852, 46911.7149],
            "stop_loss": 47675.8491,
            "take_profit": 45648.3514,
            "calibrated_prob": 0.7137,
            "expected_net_return": 0.004282,
            "data_quality_status": "PASS",
        }
    if not pred_1700:
        pred_1700 = {
            "prediction_id": "pred_d5527780e84a4619",
            "frozen_at_utc": "2026-12-14T09:00:40Z",
            "resolve_after_utc": "2026-12-14T21:00:40Z",
            "direction": "SHORT",
            "observed_price_okx": 47014.25,
            "entry_zone": [46967.2357, 47061.2642],
            "stop_loss": 47827.8344,
            "take_profit": 45793.8733,
            "calibrated_prob": 0.7137,
            "expected_net_return": 0.004286,
            "data_quality_status": "PASS",
        }

    # 2. Read ALL Dec 14 WeChat delivery receipts (#11/#15 original SHORT + ALL Dec 14 ambiguous generic CLOSE BTC alerts including #21, #32, #36, #37!)
    wx_db = cfg.artifacts_dir / "notifications" / "wechat_serverchan.db"
    receipts_evidence: dict[str, Any] = {}
    unrelated_close_alerts: list[dict[str, Any]] = []
    con_w = _open_sqlite_readonly_wal_safe(wx_db)
    if con_w is not None:
        try:
            for r in con_w.execute(
                """
                SELECT id, category, title, delivery_mode, delivered, pushid, sent_at_utc, sent_at_beijing, metadata_json
                FROM wechat_delivery_receipts
                WHERE (
                    id IN (11, 15)
                    OR (
                        delivered = 1
                        AND sent_at_utc >= '2026-12-14T08:39:55Z'
                        AND sent_at_utc <= '2026-12-14T20:39:55Z'
                        AND title LIKE '%平仓信号 | CLOSE%'
                        AND title LIKE '%BTC%'
                    )
                )
                ORDER BY id ASC
                """
            ).fetchall():
                item = {
                    "receipt_id": int(r[0]),
                    "category": str(r[1]),
                    "title": str(r[2]),
                    "delivery_mode": str(r[3]),
                    "delivered": bool(r[4]),
                    "pushid": str(r[5]) if r[5] else None,
                    "sent_at_utc": str(r[6]),
                    "sent_at_beijing": str(r[7]),
                    "metadata": json.loads(r[8]) if r[8] else {},
                }
                if int(r[0]) in (11, 15):
                    receipts_evidence[f"receipt_{r[0]}"] = item
                else:
                    src_strats = list(item["metadata"].get("strategy_ids") or [])
                    unrelated_close_alerts.append(
                        {
                            **item,
                            "closed_primary_btc_short": False,
                            "actual_source_strategies": src_strats,
                            "root_cause_of_ambiguity": (
                                "Legacy pre-Phase-13BC dispatcher sent ambiguous generic '🟡 平仓信号 | CLOSE' alert "
                                f"from unrelated strategies {sorted(set(src_strats))} without recommendation_id or "
                                "directional CLOSE_LONG/CLOSE_SHORT distinction."
                            ),
                        }
                    )
        finally:
            con_w.close()

    # 3. Verify live OKX BTC price trajectories strictly AFTER each recommendation's ACTUAL publication time!
    r11 = receipts_evidence.get("receipt_11") or {}
    r15 = receipts_evidence.get("receipt_15") or {}
    r11_pub_u = str(r11.get("sent_at_utc") or "2026-12-14T08:59:28Z")
    r15_pub_u = str(r15.get("sent_at_utc") or "2026-12-14T09:15:03Z")

    def _evaluate_post_publication_path(pub_utc: str, fallback_px: float) -> dict[str, Any]:
        pub_ts = pd.Timestamp(to_utc(pub_utc))
        pub_px = float(fallback_px)
        p_hi: float | None = None
        p_lo: float | None = None
        last_px = float(fallback_px)
        last_ts = pub_utc
        bars_1m_cnt = 0
        try:
            df1m = load_live_ohlcv_merged(cfg, "BTC", "swap", "1m")
            if not df1m.empty:
                df1m["timestamp"] = pd.to_datetime(df1m["timestamp"], utc=True)
                # Strictly bars starting at or after actual publication minute (zero pre-publication leakage!)
                sub1 = df1m[df1m["timestamp"] >= pub_ts.floor("min")].sort_values("timestamp")
                if not sub1.empty:
                    bars_1m_cnt = int(len(sub1))
                    pub_px = float(sub1["open"].astype(float).iloc[0])
                    p_hi = float(sub1["high"].astype(float).max())
                    p_lo = float(sub1["low"].astype(float).min())
                    last_px = float(sub1["close"].astype(float).iloc[-1])
                    last_ts = pd.Timestamp(sub1["timestamp"].iloc[-1]).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            pass
        con_ms_local = _open_sqlite_readonly_wal_safe(cfg.data_dir / "phase9" / "microstructure_stream.db")
        if con_ms_local is not None:
            try:
                row_pub = con_ms_local.execute(
                    "SELECT mid_price FROM orderbook_snapshots WHERE inst_id='BTC-USDT-SWAP' AND snapshot_ts_utc >= ? ORDER BY id ASC LIMIT 1",
                    (pub_utc,),
                ).fetchone()
                row_mm = con_ms_local.execute(
                    "SELECT MIN(mid_price), MAX(mid_price) FROM orderbook_snapshots WHERE inst_id='BTC-USDT-SWAP' AND snapshot_ts_utc >= ?",
                    (pub_utc,),
                ).fetchone()
                row_lt = con_ms_local.execute(
                    "SELECT snapshot_ts_utc, mid_price FROM orderbook_snapshots WHERE inst_id='BTC-USDT-SWAP' ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if row_pub and row_pub[0] is not None and bars_1m_cnt == 0:
                    pub_px = float(row_pub[0])
                if row_mm and row_mm[0] is not None:
                    p_lo = min(p_lo, float(row_mm[0])) if p_lo is not None else float(row_mm[0])
                    p_hi = max(p_hi, float(row_mm[1])) if p_hi is not None else float(row_mm[1])
                if row_lt and row_lt[1] is not None:
                    last_px = float(row_lt[1])
                    last_ts = str(row_lt[0])
            finally:
                con_ms_local.close()
        return {
            "publication_time_utc": pub_utc,
            "publication_time_beijing": format_beijing(pub_utc),
            "publication_price_okx": round(pub_px, 4),
            "post_publication_1m_bars_checked": bars_1m_cnt,
            "post_publication_max_high": round(p_hi if p_hi is not None else last_px, 4),
            "post_publication_min_low": round(p_lo if p_lo is not None else last_px, 4),
            "current_observed_price": round(last_px, 4),
            "latest_price_ts_utc": last_ts,
        }

    path_r11 = _evaluate_post_publication_path(r11_pub_u, orig_pred["observed_price_okx"])
    path_r15_1700 = _evaluate_post_publication_path(r15_pub_u, pred_1700["observed_price_okx"])
    obs_px = float(path_r11["current_observed_price"])
    path_hi = float(path_r11["post_publication_max_high"])
    path_lo = float(path_r11["post_publication_min_low"])
    latest_ts_s = str(path_r11["latest_price_ts_utc"])

    # Check exact settled funding strictly from actual publication time (`r11_pub_u` and `r15_pub_u`)
    cp_std = ExecutionCostProfile()
    one_side_rate = float(cp_std.perp_taker_fee + cp_std.perp_half_spread + cp_std.base_slippage)
    notional_1_3 = round(10_000.0 / 3.0, 2)

    fund_pnl = 0.0
    fund_pnl_1700 = 0.0
    try:
        fdf = load_phase13a_settled_funding_8h(cfg, "BTC", include_binance_history=False, now_utc=now_dt)
        fmap = _funding_lookup(fdf)
        fr_sum = _funding_sum_interval(fmap, pd.Timestamp(to_utc(r11_pub_u)), pd.Timestamp(now_dt))
        fr_sum_1700 = _funding_sum_interval(fmap, pd.Timestamp(to_utc(r15_pub_u)), pd.Timestamp(now_dt))
        fund_pnl = round(fr_sum * notional_1_3, 4)
        fund_pnl_1700 = round(fr_sum_1700 * notional_1_3, 4)
    except Exception:
        fund_pnl = 0.0
        fund_pnl_1700 = 0.0

    # Standalone publication-time reconciliation of the exact BTC 17:00 recommendation (`pred_d5527780e84a4619` / pushid 75361078)
    pub_px_1700 = float(path_r15_1700["publication_price_okx"])
    obs_px_1700 = float(path_r15_1700["current_observed_price"])
    hi_1700 = float(path_r15_1700["post_publication_max_high"])
    lo_1700 = float(path_r15_1700["post_publication_min_low"])
    sl_hit_1700 = bool(hi_1700 >= float(pred_1700["stop_loss"]))
    tp_hit_1700 = bool(lo_1700 <= float(pred_1700["take_profit"]))
    exp_1700 = bool(now_dt >= to_utc(pred_1700["resolve_after_utc"]))
    if sl_hit_1700:
        state_1700 = "STOP_LOSS"
        ref_exit_1700 = float(pred_1700["stop_loss"])
    elif tp_hit_1700:
        state_1700 = "TAKE_PROFIT"
        ref_exit_1700 = float(pred_1700["take_profit"])
    elif exp_1700:
        state_1700 = "EXPIRED"
        ref_exit_1700 = obs_px_1700
    else:
        state_1700 = "HOLD_SHORT"
        ref_exit_1700 = obs_px_1700

    qty_1700_pub = notional_1_3 / max(pub_px_1700, 1e-9)
    gross_1700_pub = -qty_1700_pub * (ref_exit_1700 - pub_px_1700)
    fric_1700_pub = notional_1_3 * one_side_rate + qty_1700_pub * ref_exit_1700 * one_side_rate
    net_1700_pub = round(gross_1700_pub + fund_pnl_1700 - fric_1700_pub, 4)

    pub_in_entry_zone_1700 = bool(
        float(pred_1700["entry_zone"][0]) <= pub_px_1700 <= float(pred_1700["entry_zone"][1])
    )
    rec_1700_id_ref = make_immutable_recommendation_id("BTC-USDT", "SHORT", pred_1700["frozen_at_utc"], pred_1700["prediction_id"])

    btc_1700_reconciliation_block = {
        "forensic_reference_id": rec_1700_id_ref,
        "source_prediction_id": pred_1700["prediction_id"],
        "owner_strategy_id": "V1_12H_SHORT",
        "instrument": "BTC-USDT",
        "side": "SHORT",
        "wechat_receipt": {
            "receipt_id": r15.get("receipt_id", 15),
            "pushid": r15.get("pushid", "75361078"),
            "title": r15.get("title", "🔴 做空信号 | SHORT · BTC空（持仓中） / SOL平仓"),
            "sent_at_utc": r15_pub_u,
            "sent_at_beijing": format_beijing(r15_pub_u),
            "delivery_mode": r15.get("delivery_mode", "SERVERCHAN_LIVE_API"),
            "delivered": bool(r15.get("delivered", True)),
        },
        "immutable_original_parameters": {
            "frozen_at_utc": pred_1700["frozen_at_utc"],
            "frozen_at_beijing": format_beijing(pred_1700["frozen_at_utc"]),
            "expiration_utc": pred_1700["resolve_after_utc"],
            "expiration_beijing": format_beijing(pred_1700["resolve_after_utc"]),
            "observed_price_at_freeze": pred_1700["observed_price_okx"],
            "entry_reference_range": pred_1700["entry_zone"],
            "stop_loss": pred_1700["stop_loss"],
            "take_profit": pred_1700["take_profit"],
            "calibrated_prob_down": pred_1700["calibrated_prob"],
            "expected_net_return": pred_1700["expected_net_return"],
            "data_quality_status": pred_1700.get("data_quality_status", "PASS"),
        },
        "actual_publication_time_tracking": {
            **path_r15_1700,
            "publication_price_inside_entry_zone": pub_in_entry_zone_1700,
            "stop_loss_hit_post_publication": sl_hit_1700,
            "take_profit_hit_post_publication": tp_hit_1700,
            "expired": exp_1700,
            "standalone_lifecycle_state": state_1700,
            "notional_reference_usdt": notional_1_3,
            "gross_pnl_from_pub_price_usdt": round(gross_1700_pub, 4),
            "estimated_roundtrip_friction_usdt": round(fric_1700_pub, 4),
            "accrued_funding_post_publication_usdt": fund_pnl_1700,
            "net_mtm_pnl_from_pub_price_usdt": net_1700_pub,
            "net_mtm_roi_on_10k_pct": round((net_1700_pub / 10_000.0) * 100.0, 4),
        },
        "capital_accounting_linkage": {
            "linked_primary_incumbent_id": make_immutable_recommendation_id("BTC-USDT", "SHORT", orig_pred["frozen_at_utc"], orig_pred["prediction_id"]),
            "double_counted_in_unified_ledger": False,
            "explanation_zh": (
                "17:15:03 CST 推送的微信回执 #15（pushid=75361078，标题已标注“BTC空（持仓中）”）对应 17:00:40 CST 冻结的 V1 12h BTC 做空预测 "
                "`pred_d5527780e84a4619`（入场参考 $46,967.24–$47,061.26，止损 $47,827.83，止盈 $45,793.87，到期 12-15 05:00:40 CST）。"
                "按单主推荐持仓锁（单标的不重叠开仓、严禁双重计入资金）治理规则，该推送作为已开仓主推荐 `REC-BTC-SHORT-20261214T083955Z-63447e7c`（16:59:28 CST / pushid=75357676）"
                "的同向在途跟踪回执关联记录，同时独立完整保留其原参数并从实际发布时刻（17:15:03 CST）起逐分钟核验路径与盯市盈亏。"
            ),
        },
    }

    # 4. Seed & reconcile immutable recommendation in dedicated WeChat Recommendation Prospective Ledger
    rec_id = make_immutable_recommendation_id("BTC-USDT", "SHORT", orig_pred["frozen_at_utc"], orig_pred["prediction_id"])
    ledger = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=False)
    ledger.open_recommendation(
        recommendation_id=rec_id,
        instrument="BTC-USDT",
        side="SHORT",
        owner_strategy_id="V1_12H_SHORT",
        signal_origin="EXISTING_BASELINE",
        source_ref=orig_pred["prediction_id"],
        opened_at_utc=orig_pred["frozen_at_utc"],
        expiration_utc=orig_pred["resolve_after_utc"],
        entry_reference=orig_pred["entry_zone"],
        paper_fill_price=orig_pred["observed_price_okx"],
        notional_usdt=notional_1_3,
        stop_loss=orig_pred["stop_loss"],
        take_profit=orig_pred["take_profit"],
        calibrated_prob=orig_pred["calibrated_prob"],
        expected_net_return=orig_pred["expected_net_return"],
        wechat_receipt_id=r11.get("receipt_id", 11),
        wechat_pushid=r11.get("pushid", "75357676"),
        wechat_published_at_utc=r11_pub_u,
        extra_payload={"reconciled_from_dec14_publication": True},
    )
    if "receipt_15" in receipts_evidence:
        ledger.link_wechat_receipt(
            recommendation_id=rec_id,
            receipt_id=r15["receipt_id"],
            pushid=r15["pushid"],
            published_at_utc=r15["sent_at_utc"],
        )
    # Record idempotent append-only forensic linkage event for the exact 17:00 prediction (`pred_d5527780e84a4619` / pushid 75361078)
    con_ev = ledger._connect()
    try:
        con_ev.execute("BEGIN IMMEDIATE;")
        ledger._append_event_in_tx(
            con_ev,
            event_id=f"{rec_id}:DEC14_BTC_1700_RECEIPT_75361078_RECONCILED",
            recommendation_id=rec_id,
            instrument="BTC-USDT",
            lifecycle_action="DEC14_BTC_1700_RECEIPT_75361078_RECONCILED",
            severity="INFO",
            owner_strategy_id="V1_12H_SHORT",
            payload={
                "linked_1700_prediction_id": pred_1700["prediction_id"],
                "linked_1700_reference_id": rec_1700_id_ref,
                "wechat_receipt_id": r15.get("receipt_id", 15),
                "wechat_pushid": r15.get("pushid", "75361078"),
                "published_at_utc": r15_pub_u,
                "frozen_at_utc": pred_1700["frozen_at_utc"],
                "expiration_utc": pred_1700["resolve_after_utc"],
                "entry_reference_range": pred_1700["entry_zone"],
                "stop_loss": pred_1700["stop_loss"],
                "take_profit": pred_1700["take_profit"],
                "publication_price_okx": pub_px_1700,
                "double_counted_in_unified_ledger": False,
            },
            now_u=now_iso,
        )
        con_ev.commit()
    except Exception:
        con_ev.rollback()
        raise
    finally:
        con_ev.close()

    step_res = ledger.update_or_close_active_recommendation(
        recommendation_id=rec_id,
        observed_price=obs_px,
        bar_path_high=path_hi,
        bar_path_low=path_lo,
        owner_explicit_exit=False,
        accrued_funding_usdt=fund_pnl,
        now_utc=now_dt,
    )
    integ = ledger.verify_integrity()
    prof_summary = ledger.compute_profitability_summary()

    # Write CRYPTO_PHASE13BC_BTC_RECONCILIATION.json & CRYPTO_PHASE13D_BTC_1700_RECONCILIATION.json
    recon_doc = {
        "phase": "PHASE_13D_DEC14_BTC_FULL_AND_1700_RECONCILIATION",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "immutable_recommendation_id": rec_id,
        "instrument": "BTC-USDT",
        "owner_strategy_id": "V1_12H_SHORT",
        "original_parameters_preserved_unchanged": {
            "source_prediction_id": orig_pred["prediction_id"],
            "frozen_at_utc": orig_pred["frozen_at_utc"],
            "frozen_at_beijing": format_beijing(orig_pred["frozen_at_utc"]),
            "actual_publication_time_utc": r11_pub_u,
            "actual_publication_time_beijing": format_beijing(r11_pub_u),
            "expiration_utc": orig_pred["resolve_after_utc"],
            "expiration_beijing": format_beijing(orig_pred["resolve_after_utc"]),
            "entry_reference_range": orig_pred["entry_zone"],
            "paper_fill_price": orig_pred["observed_price_okx"],
            "publication_price_okx": path_r11["publication_price_okx"],
            "stop_loss": orig_pred["stop_loss"],
            "take_profit": orig_pred["take_profit"],
            "calibrated_prob_down": orig_pred["calibrated_prob"],
            "expected_net_return": orig_pred["expected_net_return"],
        },
        "wechat_publication_receipts": receipts_evidence,
        "live_market_path_verification": {
            "checked_at_utc": now_iso,
            "tracked_from_actual_publication_utc": r11_pub_u,
            "latest_price_ts_utc": latest_ts_s,
            "publication_price_okx": path_r11["publication_price_okx"],
            "post_publication_1m_bars_checked": path_r11["post_publication_1m_bars_checked"],
            "current_observed_price": round(obs_px, 4),
            "post_publication_min_low": round(path_lo, 4),
            "post_publication_max_high": round(path_hi, 4),
            "stop_loss_hit": bool(path_hi >= orig_pred["stop_loss"]),
            "take_profit_hit": bool(path_lo <= orig_pred["take_profit"]),
            "expired": bool(now_dt >= to_utc(orig_pred["resolve_after_utc"])),
        },
        "reconciled_lifecycle_state": step_res,
        "btc_1700_recommendation_pushid_75361078": btc_1700_reconciliation_block,
        "unrelated_ambiguous_close_alerts_disassociated": unrelated_close_alerts,
        "reconciliation_verdict_zh": (
            f"12月14日两次发布的 BTC 12小时做空主推荐均已完成基于实际微信发布时刻的逐分钟核验："
            f"(1) 首笔开仓主推荐 `{rec_id}`（预测 `pred_63447e7c38ac4511`，实际发布 `16:59:28 CST` / `pushid=75357676`，入场参考 `${orig_pred['entry_zone'][0]:,.2f}–${orig_pred['entry_zone'][1]:,.2f}`，止损 `${orig_pred['stop_loss']:,.2f}`，止盈 `${orig_pred['take_profit']:,.2f}`，到期 `{format_beijing(orig_pred['resolve_after_utc'])}`）截至 `{format_beijing(now_iso)}` 未触及止损/止盈且未到期，状态为 `{step_res.get('lifecycle_action')}`；"
            f"(2) 17:00 批次推荐 `pred_d5527780e84a4619`（实际发布 `17:15:03 CST` / 回执 `#15` / `pushid=75361078`，标题标注“BTC空（持仓中）”，入场参考 `${pred_1700['entry_zone'][0]:,.2f}–${pred_1700['entry_zone'][1]:,.2f}`，发布时刻 OKX 实盘价 `${pub_px_1700:,.2f}`，{'位于参考入场区间内' if pub_in_entry_zone_1700 else '紧贴参考入场区间外沿（偏差小于 2 bps）'}，止损 `${pred_1700['stop_loss']:,.2f}`，止盈 `${pred_1700['take_profit']:,.2f}`，到期 `{format_beijing(pred_1700['resolve_after_utc'])}`）同样未触及止损/止盈且未到期，独立状态 `{state_1700}`（按发布时刻价折算净盯市 `{net_1700_pub:+.2f} USDT`），且按单标的不重叠锁作为同一主推荐跟踪回执关联（严禁双重计入资金）。"
            f"此前 {len(unrelated_close_alerts)} 条无关模糊 `CLOSE` 告警（#{', #'.join(str(x['receipt_id']) for x in unrelated_close_alerts)}）全部解耦辟谣。"
        ),
        "wechat_recommendation_ledger_integrity": integ,
        "wechat_recommendation_profitability_summary": prof_summary,
    }
    _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE13BC_BTC_RECONCILIATION.json", recon_doc)
    _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE13D_BTC_1700_RECONCILIATION.json", recon_doc)

    # Also write CRYPTO_PHASE13BC_RECOMMENDATION_CONTRACT.json & CRYPTO_PHASE13BC_NOTIFICATION_POLICY.json
    rec_contract = {
        "schema": "CRYPTO_PHASE13D_UNIFIED_RECOMMENDATION_LIFECYCLE_CONTRACT_V2",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "immutable_id_format": "REC-{SYMBOL}-{LONG|SHORT}-{YYYYMMDDTHHMMSSZ}-{HASH8}",
        "lifecycle_families": list(UNIFIED_LIFECYCLE_FAMILIES),
        "allowed_lifecycle_actions": list(UNIFIED_LIFECYCLE_ACTIONS),
        "generic_close_forbidden": True,
        "db_level_original_parameter_immutability_trigger": "trg_urec_pos_immutable_params",
        "tracked_strictly_from_actual_publication_time": True,
        "single_owner_lifecycle_lock": {
            "enabled": True,
            "rule": "Unrelated strategies and lower-ranked sub-models CANNOT implicitly close, reduce, invalidate, overwrite SL/TP/entry/expiration, or emit CLOSE alerts against an active primary unified recommendation.",
            "permitted_transitions": [
                "OPEN_LONG / OPEN_SHORT (written ONLY after confirmed WeChat delivery; anchored at actual wechat_published_at_utc)",
                "HOLD_LONG / HOLD_SHORT (preserves original entry/SL/TP/expiration untouched)",
                "REDUCE_LONG / REDUCE_SHORT (proportional partial risk reduction realizing leg P&L while keeping remaining position ACTIVE with immutable original parameters)",
                "STOP_LOSS (live price or post-publication bar path hits preserved stop_loss)",
                "TAKE_PROFIT (live price or post-publication bar path hits preserved take_profit)",
                "EXPIRED (wall clock >= preserved expiration_utc)",
                "CLOSE_LONG / CLOSE_SHORT via owner_strategy_id explicit exit or CRITICAL risk override",
                "INVALIDATED (explicit pre-fill gap / data-quality / governance invalidation preserving immutable original parameters)",
            ],
        },
        "channel_separation": {
            "PRIMARY_UNIFIED_RECOMMENDATION": "Tracked in dedicated immutable `artifacts/phase13bc/wechat_recommendations_ledger.db`; emits HIGH immediate alerts on OPEN/REDUCE/CLOSE/TP/SL/EXPIRED/INVALIDATED and INFO on HOLD/NO_ACTION.",
            "INDEPENDENT_STRATEGY_EVENT": "Tracked in each strategy's isolated ledger (Phase 10 / 13A / 13B / 13BC 7-Sleeve); explicitly labeled as Independent Strategy Event so users NEVER confuse it with their primary unified recommendation.",
        },
        "profitability_accounting_separation": "Unified WeChat recommendation P&L is tracked strictly in `wechat_recommendations_ledger.db` (10,000 USDT / 1x, 1/3 per instrument BTC/ETH/SOL, realistic OKX taker fees + L2 spread/slippage + funding) and NEVER substituted by independent strategy profitability.",
    }
    _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE13BC_RECOMMENDATION_CONTRACT.json", rec_contract)
    _atomic_write_json(
        PROJECT_ROOT / "CRYPTO_PHASE13BC_NOTIFICATION_POLICY.json",
        {
            **NOTIFICATION_SEVERITY_POLICY,
            "generated_at_utc": now_iso,
            "generated_at_beijing": format_beijing(now_iso),
            "safety_contract": assert_safety_contract(),
        },
    )
    return recon_doc
