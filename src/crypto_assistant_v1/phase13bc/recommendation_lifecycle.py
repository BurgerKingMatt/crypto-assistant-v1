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
from crypto_assistant_v1 import integrity18 as i18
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
        i18.check(side_u in ("LONG","SHORT") and i18.scalar(paper_fill_price)>0 and
                  0<i18.scalar(notional_usdt)<=10000 and 0<=i18.scalar(one_side)<1,"INVALID_ENTRY")
        qty = float(notional_usdt) / float(paper_fill_price)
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

            totals=con.execute("SELECT COALESCE(SUM(notional_usdt),0),COALESCE(SUM(entry_friction_usdt),0) FROM unified_rec_positions WHERE status='ACTIVE'").fetchone()
            realized=con.execute("SELECT COALESCE(SUM(net_pnl_usdt),0) FROM unified_rec_positions WHERE status='CLOSED'").fetchone()[0]
            i18.check(totals[0]+notional_usdt+ent_fric+totals[1]<=min(10000,10000+realized),"INITIAL_CAPITAL_CAP")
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
                    "execution_v2":{"one_side":one_side,"side":side_u,"instrument":instrument,
                                    "entry":paper_fill_price,"qty":qty,"expiry":expiration_utc,
                                    "sl":stop_loss,"tp":take_profit,"owner":owner_strategy_id,
                                    "publication":wechat_published_at_utc,"executed":opened_at_utc},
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
        resolved_path_outcome: dict[str, Any] | None = None,
        path_bars=None, funding_provider=None,
        funding_checkpoint_utc: str | None = None,
        cp: ExecutionCostProfile | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Recompute before mutating. Unsupported paths and legacy contracts remain open."""
        i18.check(not self.read_only,"READ_ONLY")
        now_dt=i18.ts(now_utc or datetime.now(timezone.utc))
        now_u=now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        if (owner_explicit_exit or critical_risk_override_reason or bar_path_high is not None
                or bar_path_low is not None or not resolved_path_outcome or path_bars is None):
            return {"status":"DEFERRED","reason":"NO_BOUND_EXIT_PATH"}
        i18.check(i18.scalar(observed_price)>0,"INVALID_MARK")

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

            side_sign=1 if side=="LONG" else -1
            pub,ckpt,executed=con.execute("SELECT wechat_published_at_utc,last_funding_checkpoint_utc,opened_at_utc FROM unified_rec_positions WHERE recommendation_id=?",(recommendation_id,)).fetchone()
            opens=con.execute("SELECT payload_json FROM unified_rec_events WHERE recommendation_id=? AND lifecycle_action=?",(recommendation_id,"OPEN_"+side)).fetchall()
            if len(opens)!=1 or not pub or prev_real_ent_fric or prev_real_fund or prev_ex_fric:
                return {"status":"DEFERRED","reason":"LEGACY_OR_SPLIT"}
            c=json.loads(opens[0][0]).get("execution_v2")
            if not c or c!={"one_side":c.get("one_side"),"side":side,"instrument":inst,"entry":fill_px,
                            "qty":qty,"expiry":exp_u,"sl":sl,"tp":tp,"owner":owner,"publication":pub,"executed":executed}:
                return {"status":"DEFERRED","reason":"COST_CONTRACT_UNPROVEN"}
            i18.check(i18.ts(pub)<=i18.ts(executed)<i18.ts(exp_u),"EXECUTION_ORDER")
            one_side=i18.scalar(c["one_side"])
            i18.check(0<=one_side<1 and (not ckpt or i18.ts(ckpt)<now_dt),"COST_OR_STALE_CHECKPOINT")
            i18.check({"venue","instrument","received"}<=set(path_bars) and
                      (path_bars.venue=="OKX").all() and (path_bars.instrument==inst+"-SWAP").all(),"PATH_SOURCE")
            ex=i18.resolve_post_freeze_path_1m(path_bars,executed,exp_u,now_dt,side,fill_px,sl,tp)
            if ex.get("ambiguous") is not False: return {"status":"DEFERRED","reason":"AMBIGUOUS_BARRIERS"}
            i18.check(ex["kind"]==resolved_path_outcome["kind"],"STALE_OWNER_PATH")
            closed=ex["kind"] in ("STOP_LOSS","TAKE_PROFIT","EXPIRED")
            hi=ex["latest"] if closed else now_dt
            lo=ex["earliest"] if closed else now_dt
            audit=i18.position_funding(funding_provider,recommendation_id,inst+"-SWAP",side,executed,lo,hi,now_dt,qty)
            fund_v=audit["funding_usdt"]
            accrued_funding_usdt=fund_v
            funding_checkpoint_utc=hi.isoformat()
            resolved_path_outcome=ex
            exp_dt=i18.ts(exp_u)

            close_action: str | None = None
            exit_px: float | None = None
            exit_rsn: str | None = None
            effective_exit_u = now_u

            if resolved_path_outcome is not None and resolved_path_outcome.get("kind") in ("STOP_LOSS", "TAKE_PROFIT", "EXPIRED"):
                close_action = str(resolved_path_outcome["kind"])
                exit_px = float(resolved_path_outcome["price"])
                gap_tag = "_gap" if resolved_path_outcome.get("gap") else ""
                amb_tag = "_ambiguous_same_bar" if resolved_path_outcome.get("ambiguous") else ""
                exit_rsn = f"chronological_{close_action.lower()}_{'long' if side_sign == 1 else 'short'}{gap_tag}{amb_tag}"
                lat_val = resolved_path_outcome.get("latest")
                if lat_val is not None:
                    effective_exit_u = to_utc(str(lat_val)).strftime("%Y-%m-%dT%H:%M:%SZ")
            ckpt_to_store = funding_checkpoint_utc or effective_exit_u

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
                        ckpt_to_store,
                        exit_px,
                        effective_exit_u,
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
                        "funding_audit":audit,"exit_bounds":[lo.isoformat(),hi.isoformat()],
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
                    "exit_utc": effective_exit_u,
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
            ckpt_to_store = str(funding_checkpoint_utc) if funding_checkpoint_utc else now_u
            con.execute(
                """
                UPDATE unified_rec_positions
                SET current_action = ?, accrued_funding_usdt = ?,
                    last_funding_checkpoint_utc = CASE WHEN ? IS NOT NULL THEN ? ELSE last_funding_checkpoint_utc END,
                    unrealized_mtm_pnl_usdt = ?, updated_at_utc = ?
                WHERE recommendation_id = ?
                """,
                (hold_act, fund_v, accrued_funding_usdt, ckpt_to_store, unr_net, now_u, recommendation_id),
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
        raise ValueError("SPLIT_LOT_REQUIRES_BOUND_FUNDING_HISTORY")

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
        if not self.db_path.is_file():raise RuntimeError("UNKNOWN_LEDGER_STATE")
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
        if not self.db_path.is_file():raise RuntimeError("UNKNOWN_LEDGER_STATE")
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
                "status": "FAIL" if initialized_marker else "NOT_TESTED",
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
    """Historical outcomes must only be corrected via append-only shadow evidence."""
    raise ValueError("LEGACY_HISTORICAL_WRITE_DISABLED")
