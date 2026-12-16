"""Phase 14C Requirements #2, #3, #7, #8, #10, #11 & #12 — Prospective Validation, Matched Benchmarks,
Separate-Channel Dispatch Audit, 7/30/60/90-Day Checkpoints, and Isolated Failure/Recovery Drills.

Built directly on top of Phase 14B-R remediated execution realism:
- Strictly separates `ACTUAL_FORWARD_PAPER_FILL` from `MISSED_SIGNAL` and `HISTORICAL_RECONSTRUCTION`.
- Never fabricates trades, fills, future checkpoint observations, or premature profitability claims.
- Stores all Phase 14C validation & separate-channel dispatch events in its own immutable SHA-256 SQLite ledger
  `artifacts/phase14c/phase14c_prospective_validation.db`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe, load_live_ohlcv_merged
from crypto_assistant_v1.phase13a.live_marketdata import load_phase13a_settled_funding_8h
from crypto_assistant_v1.phase13b.challengers import _funding_lookup, _funding_sum_interval
from crypto_assistant_v1.phase14.entry_and_exit_models import CORE_PERP_SYMBOLS
from crypto_assistant_v1.phase14b.live_phase14b_paper_engine import (
    Phase14BLivePaperLedger,
    ensure_phase14b_preregistration,
    run_phase14b_live_paper_cycle,
)
from crypto_assistant_v1.phase14b_r.timestamp_and_parity_audit import (
    PRIORITY_P14B_PORTFOLIOS,
    run_preregistration_timestamp_audit,
)
from crypto_assistant_v1.phase14b_r.wechat_fill_audit_v2 import (
    lookup_executable_l2_quote_post_time,
    run_wechat_fill_audit_v2_remediated,
)
from crypto_assistant_v1.phase14c.okx_point_in_time_collector import (
    collect_okx_point_in_time_evidence,
    verify_okx_pit_evidence_store,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

PROSPECTIVE_CHECKPOINT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "checkpoint_id": "CHECKPOINT_7D",
        "target_days": 7,
        "purpose": "Operational stability, native OKX PIT freshness, feature parity, and post-pub execution hygiene",
        "min_closed_4h_bars": 42,
        "min_independent_settled_trades": 0,
        "min_distinct_market_regimes": 1,
        "max_liquidations": 0,
        "max_drawdown_pct": 25.0,
        "profitability_claim_allowed": False,
    },
    {
        "checkpoint_id": "CHECKPOINT_30D",
        "target_days": 30,
        "purpose": "Preliminary forward sample & execution tracking (insufficient for promotion)",
        "min_closed_4h_bars": 180,
        "min_independent_settled_trades": 15,
        "min_distinct_market_regimes": 2,
        "max_liquidations": 0,
        "max_drawdown_pct": 25.0,
        "require_positive_net_pnl": True,
        "profitability_claim_allowed": False,
    },
    {
        "checkpoint_id": "CHECKPOINT_60D",
        "target_days": 60,
        "purpose": "Multi-regime prospective robustness & matched-benchmark excess return evaluation",
        "min_closed_4h_bars": 360,
        "min_independent_settled_trades": 30,
        "min_distinct_market_regimes": 3,
        "max_liquidations": 0,
        "max_drawdown_pct": 25.0,
        "require_positive_net_pnl": True,
        "require_positive_excess_vs_matched_benchmark": True,
        "profitability_claim_allowed": False,
    },
    {
        "checkpoint_id": "CHECKPOINT_90D",
        "target_days": 90,
        "purpose": "Formal 90-day prospective profitability & timing-alpha review gate (requires human governance sign-off)",
        "min_closed_4h_bars": 540,
        "min_independent_settled_trades": 45,
        "min_distinct_market_regimes": 3,
        "max_liquidations": 0,
        "max_drawdown_pct": 25.0,
        "require_positive_net_pnl": True,
        "require_positive_excess_vs_matched_benchmark": True,
        "profitability_claim_allowed": True,
    },
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _atomic_write_text(path: Path, text: str) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, p)


class Phase14CValidationLedger:
    """Immutable SHA-256 hash-chained SQLite ledger dedicated to Phase 14C validation & separate-channel dispatches."""

    GENESIS_EVENTS = "GENESIS_PHASE14C_VALIDATION_EVENTS"
    GENESIS_DISPATCHES = "GENESIS_PHASE14C_RESEARCH_DISPATCHES"

    def __init__(self, phase14c_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase14c_dir = assert_workspace_path(phase14c_dir)
        self.db_path = self.phase14c_dir / "phase14c_prospective_validation.db"
        self.lock_path = self.phase14c_dir / "phase14c_validation.lock"
        self.read_only = bool(read_only)
        if not self.read_only:
            self.phase14c_dir.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            con = _open_sqlite_readonly_wal_safe(self.db_path)
            if con is None:
                raise sqlite3.OperationalError(f"Cannot open WAL-safe read-only DB: {self.db_path}")
            return con
        con = sqlite3.connect(str(self.db_path), timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=30000;")
        con.execute("PRAGMA synchronous=FULL;")
        return con

    @staticmethod
    def _hash_event(prev_h: str, event_id: str, event_type: str, recorded_at_utc: str, payload_json: str) -> str:
        raw = "|".join([prev_h, event_id, event_type, recorded_at_utc, payload_json]).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _hash_dispatch(
        prev_h: str, dispatch_id: str, channel: str, portfolio_id: str, instrument: str,
        action: str, bar_close_utc: str, published_at_utc: str, payload_json: str,
    ) -> str:
        raw = "|".join([prev_h, dispatch_id, channel, portfolio_id, instrument, action, bar_close_utc, published_at_utc, payload_json]).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p14c_validation_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    event_type TEXT NOT NULL,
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
                CREATE TABLE IF NOT EXISTS p14c_research_signal_dispatches (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dispatch_id TEXT NOT NULL UNIQUE,
                    channel TEXT NOT NULL,
                    wechat_category TEXT NOT NULL,
                    portfolio_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    action TEXT NOT NULL,
                    bar_close_utc TEXT NOT NULL,
                    signal_expiration_utc TEXT NOT NULL,
                    observed_price REAL,
                    entry_range_json TEXT NOT NULL,
                    stop_loss_rule_json TEXT NOT NULL,
                    exit_rule_text TEXT NOT NULL,
                    exchange_leverage_x REAL NOT NULL,
                    allocated_margin_usdt REAL,
                    allocated_margin_pct REAL NOT NULL,
                    effective_exposure_x REAL NOT NULL,
                    estimated_liq_price REAL,
                    delivery_mode TEXT NOT NULL,
                    delivered INTEGER NOT NULL,
                    wechat_pushid TEXT,
                    published_at_utc TEXT NOT NULL,
                    published_at_beijing TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                );
                """
            )
            con.execute("CREATE TRIGGER IF NOT EXISTS trg_p14c_ev_no_upd BEFORE UPDATE ON p14c_validation_events BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_P14C_EVENTS_UPDATE_FORBIDDEN'); END;")
            con.execute("CREATE TRIGGER IF NOT EXISTS trg_p14c_ev_no_del BEFORE DELETE ON p14c_validation_events BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_P14C_EVENTS_DELETE_FORBIDDEN'); END;")
            con.execute("CREATE TRIGGER IF NOT EXISTS trg_p14c_dp_no_upd BEFORE UPDATE ON p14c_research_signal_dispatches BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_P14C_DISPATCH_UPDATE_FORBIDDEN'); END;")
            con.execute("CREATE TRIGGER IF NOT EXISTS trg_p14c_dp_no_del BEFORE DELETE ON p14c_research_signal_dispatches BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_P14C_DISPATCH_DELETE_FORBIDDEN'); END;")
            con.commit()
        finally:
            con.close()

    def append_validation_event(self, event_id: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert not self.read_only
        with open(self.lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                now_u = utc_now_iso()
                now_bj = format_beijing(now_u)
                pjson = json.dumps(payload, sort_keys=True, ensure_ascii=False)
                con = self._connect()
                try:
                    con.execute("BEGIN IMMEDIATE;")
                    ex = con.execute("SELECT seq_id, record_hash FROM p14c_validation_events WHERE event_id = ?", (event_id,)).fetchone()
                    if ex:
                        con.commit()
                        return {"status": "ALREADY_EXISTS", "seq_id": int(ex[0]), "record_hash": str(ex[1])}
                    last = con.execute("SELECT record_hash FROM p14c_validation_events ORDER BY seq_id DESC LIMIT 1").fetchone()
                    prev_h = str(last[0]) if last else self.GENESIS_EVENTS
                    rec_h = self._hash_event(prev_h, event_id, event_type, now_u, pjson)
                    cur = con.execute(
                        "INSERT INTO p14c_validation_events (event_id, event_type, recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (event_id, event_type, now_u, now_bj, pjson, prev_h, rec_h),
                    )
                    con.commit()
                    return {"status": "APPENDED", "seq_id": int(cur.lastrowid), "record_hash": rec_h}
                except Exception:
                    con.rollback()
                    raise
                finally:
                    con.close()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def append_research_dispatch(self, record: dict[str, Any]) -> dict[str, Any]:
        assert not self.read_only
        with open(self.lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                did = str(record["dispatch_id"])
                pub_u = str(record.get("published_at_utc") or utc_now_iso())
                pub_bj = format_beijing(pub_u)
                pjson = json.dumps(record.get("payload") or {}, sort_keys=True, ensure_ascii=False)
                con = self._connect()
                try:
                    con.execute("BEGIN IMMEDIATE;")
                    ex = con.execute("SELECT seq_id, record_hash FROM p14c_research_signal_dispatches WHERE dispatch_id = ?", (did,)).fetchone()
                    if ex:
                        con.commit()
                        return {"status": "ALREADY_EXISTS", "seq_id": int(ex[0]), "record_hash": str(ex[1])}
                    last = con.execute("SELECT record_hash FROM p14c_research_signal_dispatches ORDER BY seq_id DESC LIMIT 1").fetchone()
                    prev_h = str(last[0]) if last else self.GENESIS_DISPATCHES
                    rec_h = self._hash_dispatch(
                        prev_h, did, str(record["channel"]), str(record["portfolio_id"]), str(record["instrument"]),
                        str(record["action"]), str(record["bar_close_utc"]), pub_u, pjson,
                    )
                    cur = con.execute(
                        """
                        INSERT INTO p14c_research_signal_dispatches (
                            dispatch_id, channel, wechat_category, portfolio_id, strategy_id,
                            instrument, action, bar_close_utc, signal_expiration_utc,
                            observed_price, entry_range_json, stop_loss_rule_json, exit_rule_text,
                            exchange_leverage_x, allocated_margin_usdt, allocated_margin_pct,
                            effective_exposure_x, estimated_liq_price, delivery_mode, delivered,
                            wechat_pushid, published_at_utc, published_at_beijing, payload_json,
                            prev_hash, record_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            did, str(record["channel"]), str(record["wechat_category"]), str(record["portfolio_id"]), str(record["strategy_id"]),
                            str(record["instrument"]), str(record["action"]), str(record["bar_close_utc"]), str(record["signal_expiration_utc"]),
                            float(record["observed_price"]) if record.get("observed_price") is not None else None,
                            json.dumps(record.get("entry_range"), ensure_ascii=False),
                            json.dumps(record.get("stop_loss_rule"), ensure_ascii=False),
                            str(record.get("exit_rule_text") or ""),
                            float(record["exchange_leverage_x"]),
                            float(record["allocated_margin_usdt"]) if record.get("allocated_margin_usdt") is not None else None,
                            float(record["allocated_margin_pct"]),
                            float(record["effective_exposure_x"]),
                            float(record["estimated_liq_price"]) if record.get("estimated_liq_price") is not None else None,
                            str(record["delivery_mode"]), 1 if record.get("delivered") else 0,
                            str(record["wechat_pushid"]) if record.get("wechat_pushid") else None,
                            pub_u, pub_bj, pjson, prev_h, rec_h,
                        ),
                    )
                    con.commit()
                    return {"status": "APPENDED", "seq_id": int(cur.lastrowid), "record_hash": rec_h}
                except Exception:
                    con.rollback()
                    raise
                finally:
                    con.close()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def list_research_dispatches(self) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        con = self._connect()
        try:
            con.row_factory = sqlite3.Row
            rows = con.execute("SELECT * FROM p14c_research_signal_dispatches ORDER BY seq_id ASC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["entry_range"] = json.loads(d.get("entry_range_json") or "null")
                d["stop_loss_rule"] = json.loads(d.get("stop_loss_rule_json") or "{}")
                d["payload"] = json.loads(d.get("payload_json") or "{}")
                out.append(d)
            return out
        finally:
            con.close()

    def verify_integrity(self, *, require_initialized: bool = False) -> dict[str, Any]:
        if not self.db_path.is_file():
            st_exists = (self.phase14c_dir / "phase14c_live_status.json").is_file()
            if require_initialized or st_exists:
                return {"status": "FAIL", "events_checked": 0, "dispatches_checked": 0, "immutability_triggers_verified": False, "reason": "missing_db_after_init"}
            return {"status": "PASS", "events_checked": 0, "dispatches_checked": 0, "immutability_triggers_verified": True}
        con: sqlite3.Connection | None = None
        try:
            con = self._connect()
            trgs = con.execute("SELECT name, tbl_name, sql FROM sqlite_master WHERE type='trigger'").fetchall()
            ve = {str(r[0]) for r in trgs if str(r[1]) == "p14c_validation_events" and "RAISE(ABORT" in str(r[2] or "").upper()}
            vd = {str(r[0]) for r in trgs if str(r[1]) == "p14c_research_signal_dispatches" and "RAISE(ABORT" in str(r[2] or "").upper()}
            trgs_ok = {"trg_p14c_ev_no_upd", "trg_p14c_ev_no_del"}.issubset(ve) and {"trg_p14c_dp_no_upd", "trg_p14c_dp_no_del"}.issubset(vd)
            ev_rows = con.execute("SELECT seq_id, event_id, event_type, recorded_at_utc, payload_json, prev_hash, record_hash FROM p14c_validation_events ORDER BY seq_id ASC").fetchall()
            dp_rows = con.execute("SELECT seq_id, dispatch_id, channel, portfolio_id, instrument, action, bar_close_utc, published_at_utc, payload_json, prev_hash, record_hash FROM p14c_research_signal_dispatches ORDER BY seq_id ASC").fetchall()
        except Exception as exc:
            return {"status": "FAIL", "events_checked": 0, "dispatches_checked": 0, "immutability_triggers_verified": False, "reason": f"sqlite_error:{exc}"}
        finally:
            if con is not None:
                con.close()
        exp_e = self.GENESIS_EVENTS
        for seq_id, eid, et, rec_u, pj, ph, rh in ev_rows:
            if str(ph) != exp_e or self._hash_event(exp_e, str(eid), str(et), str(rec_u), str(pj)) != str(rh):
                return {"status": "FAIL", "table": "p14c_validation_events", "failed_seq_id": int(seq_id)}
            exp_e = str(rh)
        exp_d = self.GENESIS_DISPATCHES
        for seq_id, did, ch, pid, inst, act, bcl, pub_u, pj, ph, rh in dp_rows:
            if str(ph) != exp_d or self._hash_dispatch(exp_d, str(did), str(ch), str(pid), str(inst), str(act), str(bcl), str(pub_u), str(pj)) != str(rh):
                return {"status": "FAIL", "table": "p14c_research_signal_dispatches", "failed_seq_id": int(seq_id)}
            exp_d = str(rh)
        return {
            "status": "PASS" if trgs_ok else "FAIL",
            "events_checked": len(ev_rows),
            "dispatches_checked": len(dp_rows),
            "immutability_triggers_verified": trgs_ok,
            "events_tip_hash": exp_e,
            "dispatches_tip_hash": exp_d,
        }


def _compute_passive_window_returns(cfg: AppConfig, start_bar_close_utc: str, end_bar_close_utc: str) -> dict[str, Any]:
    t0 = pd.Timestamp(to_utc(start_bar_close_utc))
    t1 = pd.Timestamp(to_utc(end_bar_close_utc))
    per_sym: dict[str, Any] = {}
    l_rets, s_rets = [], []
    for sym in CORE_PERP_SYMBOLS:
        df4 = load_live_ohlcv_merged(cfg, sym, "swap", "4h")
        f_df = load_phase13a_settled_funding_8h(cfg, sym)
        fmap = _funding_lookup(f_df) if (f_df is not None and not f_df.empty) else {}
        if df4 is None or df4.empty:
            continue
        d = df4.copy()
        d["bar_open"] = pd.to_datetime(d["timestamp"], utc=True)
        d["bar_close"] = d["bar_open"] + pd.Timedelta(hours=4)
        r0 = d[d["bar_close"] <= t0].tail(1)
        r1 = d[d["bar_close"] <= t1].tail(1)
        if r0.empty or r1.empty:
            continue
        p0, p1 = float(r0["close"].iloc[0]), float(r1["close"].iloc[0])
        px_r = (p1 - p0) / max(p0, 1e-12)
        f_s = _funding_sum_interval(fmap, t0, t1) if t1 > t0 else 0.0
        lr, sr = px_r - f_s, -px_r + f_s
        per_sym[sym] = {
            "start_close": round(p0, 4), "end_close": round(p1, 4),
            "price_return_pct": round(px_r * 100.0, 4), "settled_funding_sum_pct": round(f_s * 100.0, 5),
            "passive_1x_long_pnl_10k_usdt": round(lr * 10_000.0, 2),
            "passive_1x_short_pnl_10k_usdt": round(sr * 10_000.0, 2),
        }
        l_rets.append(lr)
        s_rets.append(sr)
    ew_l = float(np.mean(l_rets)) if l_rets else 0.0
    ew_s = float(np.mean(s_rets)) if s_rets else 0.0
    btc_l = (per_sym.get("BTC") or {}).get("passive_1x_long_pnl_10k_usdt", 0.0) / 10_000.0
    return {
        "window_start_utc": start_bar_close_utc, "window_end_utc": end_bar_close_utc,
        "btc_1x_long_pnl_10k_usdt": round(btc_l * 10_000.0, 2),
        "btc_1x_long_return_pct": round(btc_l * 100.0, 4),
        "ew3_1x_long_pnl_10k_usdt": round(ew_l * 10_000.0, 2),
        "ew3_1x_long_return_pct": round(ew_l * 100.0, 4),
        "ew3_1x_short_pnl_10k_usdt": round(ew_s * 10_000.0, 2),
        "ew3_1x_short_return_pct": round(ew_s * 100.0, 4),
        "per_symbol": per_sym,
    }


def compute_prospective_benchmarks_and_attribution(
    cfg: AppConfig | None = None,
    *,
    write_deliverables: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Phase 14C Req #2 & #7: Isolated matched-exposure benchmarks & timing-alpha vs market-beta attribution."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    dt_now = now_utc or utc_now()
    if dt_now.tzinfo is None:
        dt_now = dt_now.replace(tzinfo=timezone.utc)

    db_path = cfg.artifacts_dir / "phase14b" / "phase14b_paper_ledger.db"
    if not db_path.is_file():
        return {"status": "NOT_INITIALIZED", "portfolios": []}
    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is None:
        return {"status": "ERROR", "portfolios": []}

    results, csv_rows = [], []
    try:
        for pid in PRIORITY_P14B_PORTFOLIOS:
            cols = [r[1] for r in con.execute("PRAGMA table_info(p14b_portfolio_state)").fetchall()]
            st_r = con.execute("SELECT * FROM p14b_portfolio_state WHERE portfolio_id = ?", (pid,)).fetchone()
            if not st_r:
                continue
            st = dict(zip(cols, st_r))
            positions = json.loads(st.get("positions_json") or "{}")
            evs = con.execute(
                "SELECT seq_id, event_type, bar_close_utc, recorded_at_utc, payload_json "
                "FROM p14b_paper_events WHERE portfolio_id = ? ORDER BY seq_id ASC",
                (pid,),
            ).fetchall()
            act_ev = next((e for e in evs if str(e[1]) == "PORTFOLIO_ACTIVATED"), None)
            act_wm = str(act_ev[2]) if act_ev else str(st.get("last_bar_close_utc") or dt_now.strftime("%Y-%m-%dT%H:%M:%SZ"))
            act_rec = str(act_ev[3]) if act_ev else act_wm
            last_wm = str(st.get("last_bar_close_utc") or act_wm)
            win_bm = _compute_passive_window_returns(cfg, act_wm, last_wm)

            t_act, t_end = pd.Timestamp(to_utc(act_wm)), pd.Timestamp(to_utc(last_wm))
            tot_h = max(0.0, (t_end - t_act).total_seconds() / 3600.0)
            elig_bars = max(0, int(round(tot_h / 4.0)))
            missed_cnt = sum(1 for e in evs if str(e[1]) == "MISSED_SIGNAL")

            open_map: dict[str, dict[str, Any]] = {}
            intervals: list[dict[str, Any]] = []
            for _, etype, bcl_iso, _, pjson in evs:
                et, pl = str(etype), json.loads(pjson)
                if et in ("OPEN_LONG", "OPEN_SHORT") and pl.get("fill_classification", "ACTUAL_FORWARD_PAPER_FILL") != "HISTORICAL_RECONSTRUCTION":
                    open_map[str(pl["symbol"])] = {
                        "symbol": str(pl["symbol"]), "side": "LONG" if et == "OPEN_LONG" else "SHORT",
                        "open_bar_utc": str(bcl_iso), "notional_usdt": float(pl.get("notional_usdt") or 0.0),
                    }
                elif et not in ("PORTFOLIO_ACTIVATED", "MISSED_SIGNAL"):
                    sym = str(pl.get("symbol") or "")
                    if sym in open_map:
                        op = open_map.pop(sym)
                        op["close_bar_utc"] = str(pl.get("exit_observed_utc") or bcl_iso)
                        intervals.append(op)
            for sym, pos in positions.items():
                op = open_map.pop(sym, None)
                intervals.append({
                    "symbol": sym, "side": str(pos["side"]),
                    "open_bar_utc": str(pos.get("bar_close_utc") or (op["open_bar_utc"] if op else last_wm)),
                    "close_bar_utc": last_wm, "notional_usdt": float(pos.get("notional_usdt") or 0.0),
                })

            init_c = float(st["initial_capital_usdt"])
            g_hrs = n_hrs = ideal_same_trade_beta = 0.0
            for iv in intervals:
                dur = max(0.0, (pd.Timestamp(to_utc(iv["close_bar_utc"])) - pd.Timestamp(to_utc(iv["open_bar_utc"]))).total_seconds() / 3600.0)
                not_u = float(iv["notional_usdt"])
                sgn = 1.0 if iv["side"] == "LONG" else -1.0
                g_hrs += (not_u / init_c) * dur
                n_hrs += sgn * (not_u / init_c) * dur
                sbm = _compute_passive_window_returns(cfg, iv["open_bar_utc"], iv["close_bar_utc"])
                s_info = (sbm.get("per_symbol") or {}).get(iv["symbol"])
                if s_info:
                    ret_f = (s_info["passive_1x_long_pnl_10k_usdt"] if sgn > 0 else s_info["passive_1x_short_pnl_10k_usdt"]) / 10_000.0
                    ideal_same_trade_beta += not_u * ret_f

            avg_g = (g_hrs / tot_h) if tot_h > 0 else 0.0
            avg_n = (n_hrs / tot_h) if tot_h > 0 else 0.0
            real_p, unr_p, tot_p = float(st["realized_net_pnl_usdt"]), float(st["unrealized_mtm_pnl_usdt"]), float(st["total_mtm_pnl_usdt"])
            fees_u, slip_u, fund_u = float(st["total_fees_usdt"]), float(st["total_slippage_usdt"]), float(st["total_funding_pnl_usdt"])
            settled_n, wins_n = int(st["settled_trades"]), int(st["winning_trades"])
            wr = round((wins_n / settled_n) * 100.0, 2) if settled_n > 0 else None
            # MAJOR-A1 FIX: True timing alpha = strategy total MTM PnL minus passive constant-window
            # net-exposure-matched market beta (`avg_n * EW3_1x_long`). Same-side same-interval benchmark
            # is reported separately as an execution-friction / intrabar-exit diagnostic!
            raw_mb = avg_n * win_bm["ew3_1x_long_pnl_10k_usdt"]
            ew3_net_matched_beta = 0.0 if abs(raw_mb) < 1e-12 else round(raw_mb, 4)
            net_alpha = 0.0 if abs(tot_p - ew3_net_matched_beta) < 1e-12 else (tot_p - ew3_net_matched_beta)
            exec_friction_diag = 0.0 if abs(tot_p - ideal_same_trade_beta) < 1e-12 else (tot_p - ideal_same_trade_beta)
            attr_st = "NO_TRADES_YET_CASH_PRESERVATION" if (settled_n == 0 and not positions) else ("PRELIMINARY_INSUFFICIENT_SAMPLE" if settled_n < 30 else "MULTI_TRADE_PENDING_CHECKPOINT")

            item = {
                "portfolio_id": pid,
                "strategy_id": str(st["strategy_id"]),
                "exchange_leverage_x": float(st["exchange_leverage_x"]),
                "margin_allocation_pct": round(float(st["margin_allocation_fraction"]) * 100.0, 1),
                "activation_wallclock_utc": act_rec,
                "activation_bar_watermark_utc": act_wm,
                "last_processed_bar_close_utc": last_wm,
                "eligible_4h_bars_evaluated": elig_bars,
                "missed_signals_count": missed_cnt,
                "performance": {
                    "realized_net_pnl_usdt": round(real_p, 4), "unrealized_mtm_pnl_usdt": round(unr_p, 4),
                    "total_mtm_pnl_usdt": round(tot_p, 4), "total_mtm_roi_pct": round((tot_p / init_c) * 100.0, 4),
                    "win_rate_pct": wr, "max_drawdown_pct": float(st["max_drawdown_pct"]),
                    "fees_usdt": round(fees_u, 4), "slippage_usdt": round(slip_u, 4), "funding_pnl_usdt": round(fund_u, 4),
                    "settled_trades": settled_n, "open_positions_count": len(positions),
                    "liquidation_count": int(st["liquidation_count"]),
                    "current_effective_exposure_x": float(st["effective_exposure_x"]),
                    "avg_gross_exposure_x": round(avg_g, 4), "avg_net_exposure_x": round(avg_n, 4),
                },
                "isolated_matched_benchmarks": {
                    "cash_0x_pnl_usdt": 0.0,
                    "btc_1x_passive_long_pnl_usdt": win_bm["btc_1x_long_pnl_10k_usdt"],
                    "ew3_1x_passive_long_pnl_usdt": win_bm["ew3_1x_long_pnl_10k_usdt"],
                    "ew3_1x_passive_short_pnl_usdt": win_bm["ew3_1x_short_pnl_10k_usdt"],
                    "ew3_net_exposure_matched_pnl_usdt": ew3_net_matched_beta,
                    "ideal_same_trade_window_beta_pnl_usdt": round(ideal_same_trade_beta, 4),
                },
                "attribution": {
                    "matched_market_beta_usdt": ew3_net_matched_beta,
                    "net_timing_alpha_usdt": round(net_alpha, 4),
                    "execution_friction_vs_ideal_same_trade_usdt": round(exec_friction_diag, 4),
                    "excess_vs_ew3_1x_long_usdt": round(tot_p - win_bm["ew3_1x_long_pnl_10k_usdt"], 4),
                    "excess_vs_btc_1x_long_usdt": round(tot_p - win_bm["btc_1x_long_pnl_10k_usdt"], 4),
                    "attribution_status": attr_st,
                    "timing_alpha_proven": False,
                },
            }
            results.append(item)
            csv_rows.append({
                "portfolio_id": pid, "eligible_4h_bars": elig_bars, "settled_trades": settled_n,
                "open_positions": len(positions), "missed_signals": missed_cnt,
                "realized_net_pnl_usdt": round(real_p, 4), "unrealized_mtm_pnl_usdt": round(unr_p, 4),
                "total_mtm_pnl_usdt": round(tot_p, 4), "win_rate_pct": wr, "max_drawdown_pct": float(st["max_drawdown_pct"]),
                "fees_usdt": round(fees_u, 4), "funding_pnl_usdt": round(fund_u, 4), "liquidations": int(st["liquidation_count"]),
                "matched_beta_usdt": ew3_net_matched_beta, "net_timing_alpha_usdt": round(net_alpha, 4),
                "execution_friction_vs_ideal_same_trade_usdt": round(exec_friction_diag, 4),
                "ew3_1x_long_pnl_usdt": win_bm["ew3_1x_long_pnl_10k_usdt"], "btc_1x_long_pnl_usdt": win_bm["btc_1x_long_pnl_10k_usdt"],
                "attribution_status": attr_st,
            })
    finally:
        con.close()

    now_u = dt_now.strftime("%Y-%m-%dT%H:%M:%SZ")
    report = {"schema": "CRYPTO_PHASE14C_BENCHMARK_ATTRIBUTION_V1", "generated_at_utc": now_u, "generated_at_beijing": format_beijing(now_u), "safety_contract": safety, "portfolios": results}
    if write_deliverables:
        _atomic_write_json(cfg.artifacts_dir / "phase14c" / "benchmark_attribution.json", report)
        if cfg.artifacts_dir.resolve() == (PROJECT_ROOT / "artifacts").resolve():
            _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14C_BENCHMARK_ATTRIBUTION.json", report)
            _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14C_BENCHMARK_ATTRIBUTION.csv", csv_rows)
    return report


def _observed_regimes_since(cfg: AppConfig, since_utc: str) -> list[str]:
    """MAJOR-B3 / MAJOR-A1 FIX: Accumulate ALL distinct non-UNKNOWN market regimes observed since `since_utc`
    across persisted `phase12_paper_ledger.db`, `phase14c_prospective_validation.db`, AND current `MARKET_REGIME.json`."""
    regs: set[str] = set()
    since_iso = to_utc(str(since_utc)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Historical immutable Phase 12 signal-regime ledger
    p12_db = cfg.artifacts_dir / "phase12" / "phase12_paper_ledger.db"
    if p12_db.is_file():
        con12 = _open_sqlite_readonly_wal_safe(p12_db)
        if con12 is not None:
            try:
                for (rg,) in con12.execute(
                    "SELECT DISTINCT market_regime FROM phase12_events WHERE recorded_at_utc >= ? AND market_regime IS NOT NULL",
                    (since_iso,),
                ).fetchall():
                    if rg and str(rg).upper() != "UNKNOWN":
                        regs.add(str(rg).upper())
            except Exception:
                pass
            finally:
                con12.close()

    # 2. Historical immutable Phase 14C validation snapshots
    p14c_db = cfg.artifacts_dir / "phase14c" / "phase14c_prospective_validation.db"
    if p14c_db.is_file():
        con14 = _open_sqlite_readonly_wal_safe(p14c_db)
        if con14 is not None:
            try:
                for (pjson,) in con14.execute(
                    "SELECT payload_json FROM p14c_validation_events WHERE event_type = 'PROSPECTIVE_MONITOR_SNAPSHOT' AND recorded_at_utc >= ?",
                    (since_iso,),
                ).fetchall():
                    try:
                        pl = json.loads(pjson or "{}")
                        rg = pl.get("primary_regime")
                        if rg and str(rg).upper() != "UNKNOWN":
                            regs.add(str(rg).upper())
                    except Exception:
                        pass
            except Exception:
                pass
            finally:
                con14.close()

    # 3. Current latest MARKET_REGIME.json snapshot
    mr_p = cfg.artifacts_dir / "latest" / "MARKET_REGIME.json"
    if mr_p.is_file():
        try:
            d = json.loads(mr_p.read_text(encoding="utf-8"))
            if d.get("primary_regime") and str(d["primary_regime"]).upper() != "UNKNOWN":
                regs.add(str(d["primary_regime"]).upper())
        except Exception:
            pass
    return sorted(regs)


def evaluate_prospective_checkpoints(
    cfg: AppConfig | None = None,
    *,
    benchmark_report: dict[str, Any] | None = None,
    write_deliverables: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Phase 14C Req #12: Evaluate 7, 30, 60, and 90-day prospective checkpoints strictly without fabrication."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    dt_now = now_utc or utc_now()
    if dt_now.tzinfo is None:
        dt_now = dt_now.replace(tzinfo=timezone.utc)
    bm = benchmark_report or compute_prospective_benchmarks_and_attribution(cfg, write_deliverables=False, now_utc=dt_now)

    out_ports: list[dict[str, Any]] = []
    for p in bm.get("portfolios") or []:
        act_rec = str(p["activation_wallclock_utc"])
        elapsed_d = round(max(0.0, (dt_now - to_utc(act_rec)).total_seconds() / 86400.0), 3)
        bars_ev = int(p["eligible_4h_bars_evaluated"])
        perf = p["performance"]
        attr = p["attribution"]
        settled_n = int(perf["settled_trades"])
        liqs = int(perf["liquidation_count"])
        mdd = float(perf["max_drawdown_pct"])
        tot_p = float(perf["total_mtm_pnl_usdt"])
        net_a = float(attr["net_timing_alpha_usdt"])
        regimes = _observed_regimes_since(cfg, act_rec)

        cps = []
        for sp in PROSPECTIVE_CHECKPOINT_SPECS:
            td, mb, mt, mr = float(sp["target_days"]), int(sp["min_closed_4h_bars"]), int(sp["min_independent_settled_trades"]), int(sp["min_distinct_market_regimes"])
            unmet = []
            if elapsed_d < td or bars_ev < mb:
                unmet.append(f"elapsed={elapsed_d:.2f}d<{td:.0f}d_or_bars={bars_ev}<{mb}")
            if settled_n < mt:
                unmet.append(f"settled_trades={settled_n}<{mt}")
            if len(regimes) < mr:
                unmet.append(f"distinct_regimes={len(regimes)}<{mr}")
            if liqs > int(sp["max_liquidations"]):
                unmet.append(f"liqs={liqs}>{sp['max_liquidations']}")
            if mdd > float(sp["max_drawdown_pct"]):
                unmet.append(f"max_dd={mdd:.2f}%>{sp['max_drawdown_pct']}%")
            if sp.get("require_positive_net_pnl") and tot_p <= 0.0:
                unmet.append(f"total_mtm_pnl={tot_p:.2f}<=0")
            if sp.get("require_positive_excess_vs_matched_benchmark") and net_a <= 0.0:
                unmet.append(f"net_timing_alpha={net_a:.2f}<=0")
            if elapsed_d < td or bars_ev < mb:
                st_lbl = "INSUFFICIENT_OBSERVATION_WINDOW"
            elif settled_n < mt or len(regimes) < mr:
                st_lbl = "INSUFFICIENT_SAMPLES_OR_REGIMES"
            elif unmet:
                st_lbl = "FAIL"
            else:
                st_lbl = "PASS_GATE_MET"
            cps.append({
                "checkpoint_id": sp["checkpoint_id"], "target_days": int(td), "status": st_lbl,
                "remaining_days": round(max(0.0, td - elapsed_d), 2),
                "remaining_4h_bars": max(0, mb - bars_ev), "remaining_min_trades": max(0, mt - settled_n),
                "observed_regimes": regimes, "required_regimes": mr, "unmet_requirements": unmet,
                "profitability_claim_allowed": bool(sp["profitability_claim_allowed"] and st_lbl == "PASS_GATE_MET"),
            })
        out_ports.append({
            "portfolio_id": p["portfolio_id"],
            "activation_wallclock_utc": act_rec,
            "elapsed_days_wallclock": elapsed_d,
            "eligible_4h_bars_evaluated": bars_ev,
            "cumulative_settled_trades": settled_n,
            "observed_distinct_regimes": regimes,
            "checkpoints": cps,
            "profitability_status": "PROFITABILITY_NOT_PROVEN",
        })

    now_u = dt_now.strftime("%Y-%m-%dT%H:%M:%SZ")
    report = {
        "schema": "CRYPTO_PHASE14C_CHECKPOINTS_V1", "evaluated_at_utc": now_u, "evaluated_at_beijing": format_beijing(now_u),
        "safety_contract": safety, "any_profitability_claim_authorized": False, "portfolios": out_ports,
    }
    if write_deliverables:
        _atomic_write_json(cfg.artifacts_dir / "phase14c" / "checkpoints.json", report)
        if cfg.artifacts_dir.resolve() == (PROJECT_ROOT / "artifacts").resolve():
            _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14C_CHECKPOINTS.json", report)
    return report


def run_isolated_failure_and_recovery_drills(
    cfg: AppConfig | None = None,
    *,
    write_deliverables: bool = True,
) -> dict[str, Any]:
    """Phase 14C Req #11: Run 4 genuine fault-injection & recovery drills strictly inside an ephemeral temp directory
    (ZERO mutation or pollution to production ledgers, production marketdata, or production WeChat DB!)."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    tmp_root = assert_workspace_path(cfg.artifacts_dir / "phase14c" / f".recovery_drill_tmp_{os.getpid()}")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    drills: list[dict[str, Any]] = []

    try:
        # Drill 1: OKX Network Outage & Recovery on `collect_okx_point_in_time_evidence`
        tmp_cfg = AppConfig(artifacts_dir_override=tmp_root / "artifacts", data_dir_override=tmp_root / "data")

        class _FailingClient:
            def get_instruments(self, *_a: Any, **_k: Any) -> list[Any]:
                raise ConnectionError("Simulated OKX TLS/network timeout")
            def get_open_interest_snapshot(self, *_a: Any, **_k: Any) -> dict[str, Any]:
                raise ConnectionError("Simulated OKX TLS/network timeout")

        class _HealthyClient:
            def get_instruments(self, *_a: Any, **_k: Any) -> list[dict[str, Any]]:
                return [{"instId": "BTC-USDT-SWAP", "ctVal": "0.01"}, {"instId": "ETH-USDT-SWAP", "ctVal": "0.1"}, {"instId": "SOL-USDT-SWAP", "ctVal": "1.0"}]
            def get_open_interest_snapshot(self, _it: str, inst: str) -> dict[str, Any]:
                return {"instId": inst, "oi": "50000", "oiCcy": "500.0", "oiUsd": "25000000", "ts": str(int(utc_now().timestamp() * 1000))}
            def get_funding_rate_current(self, inst: str) -> dict[str, Any]:
                return {"instId": inst, "fundingRate": "0.0001", "nextFundingRate": "0.0001", "fundingTime": str(int(utc_now().timestamp() * 1000))}
            def get(self, ep: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
                ts_s = str(int(utc_now().timestamp() * 1000))
                if "mark-price" in ep:
                    return [{"markPx": "50000.0", "ts": ts_s}]
                return [{"idxPx": "49995.0", "ts": ts_s}]
            def get_ticker(self, _inst: str) -> dict[str, Any]:
                return {"last": "50001.0", "bidPx": "49999.0", "askPx": "50001.0", "ts": str(int(utc_now().timestamp() * 1000))}
            def get_orderbook(self, _inst: str, sz: int = 20) -> dict[str, Any]:
                return {"bids": [["49999.0", "100"]], "asks": [["50001.0", "100"]], "ts": str(int(utc_now().timestamp() * 1000))}
            def get_recent_trades(self, inst: str, limit: int = 100) -> list[dict[str, Any]]:
                return [{"instId": inst, "tradeId": f"drill_{inst}_1", "px": "50000.5", "sz": "5", "side": "buy", "ts": str(int(utc_now().timestamp() * 1000))}]

        outage_res = collect_okx_point_in_time_evidence(tmp_cfg, client=_FailingClient())
        recov_res = collect_okx_point_in_time_evidence(tmp_cfg, client=_HealthyClient())
        verify_res = verify_okx_pit_evidence_store(tmp_cfg)
        d1_ok = outage_res["status"] == "ERROR_NETWORK_FAILED" and recov_res["status"] == "OK" and verify_res["status"] == "PASS"
        drills.append({
            "drill_id": "DRILL_1_OKX_NETWORK_OUTAGE_AND_RECOVERY",
            "status": "PASS" if d1_ok else "FAIL",
            "outage_status": outage_res["status"],
            "recovery_status": recov_res["status"],
            "post_recovery_store_verify": verify_res["status"],
            "trades_recovered": recov_res["public_trades_new_inserted"],
        })

        # Drill 2: ServerChan HTTP 503 Transient Outage -> Automatic Retry Recovery + Dedup + Secret Redaction
        from crypto_assistant_v1.notifications.wechat_serverchan import ServerChanWeChatNotifier

        fake_key = tmp_root / "fake_sc.key"
        fake_key.write_text("SCT_FAKE_DRILL_KEY_14C_99999\n", encoding="utf-8")
        attempts = {"n": 0}

        def _flaky_sc(request: httpx.Request) -> httpx.Response:
            attempts["n"] += 1
            if attempts["n"] == 1:
                return httpx.Response(503, text="Upstream 503 outage")
            return httpx.Response(200, json={"code": 0, "data": {"pushid": "88814001"}})

        notifier = ServerChanWeChatNotifier(
            notif_dir=tmp_root / "artifacts" / "notifications",
            key_file=fake_key,
            dry_run=False,
            transport=httpx.MockTransport(_flaky_sc),
            min_interval_seconds=0.0,
            max_retries=2,
            retry_backoff_seconds=0.01,
        )
        r_rec = notifier.send_markdown("Drill Title", "Drill Body", category="phase14b_research_signal", dedup_key="drill_14c_503")
        r_dup = notifier.send_markdown("Drill Title", "Drill Body", category="phase14b_research_signal", dedup_key="drill_14c_503")
        d2_ok = (
            attempts["n"] == 2
            and r_rec["delivered"] is True
            and r_rec["pushid"] == "88814001"
            and r_dup["delivery_mode"] == "SKIPPED_DUPLICATE"
            and "SCT_FAKE_DRILL_KEY_14C_99999" not in json.dumps(r_rec)
        )
        drills.append({
            "drill_id": "DRILL_2_WECHAT_503_RETRY_RECOVERY_AND_DEDUP",
            "status": "PASS" if d2_ok else "FAIL",
            "http_attempts": attempts["n"],
            "recovered_pushid": r_rec.get("pushid"),
            "duplicate_blocked": r_dup.get("delivery_mode") == "SKIPPED_DUPLICATE",
            "secret_redacted": "SCT_FAKE_DRILL_KEY_14C_99999" not in json.dumps(r_rec),
        })

        # Drill 3: Watchdog Confirmed Failure -> Confirmed System Recovery State-Machine Drill
        from scripts.run_phase9_ops_watchdog import evaluate_watchdog_incident_transition

        inc_p = tmp_root / "artifacts" / "watchdog_drill_incident.json"
        t0 = evaluate_watchdog_incident_transition(inc_p, [])
        t1 = evaluate_watchdog_incident_transition(inc_p, ["phase14b_live_status_stale"])
        t2 = evaluate_watchdog_incident_transition(inc_p, ["phase14b_live_status_stale"])
        t3 = evaluate_watchdog_incident_transition(inc_p, [])
        d3_ok = (
            t0["transition"] == "NO_TRANSITION"
            and t1["transition"] == "CONFIRMED_FAILURE_ALERT"
            and t2["transition"] == "NO_TRANSITION"
            and t3["transition"] == "CONFIRMED_SYSTEM_RECOVERY"
        )
        drills.append({
            "drill_id": "DRILL_3_WATCHDOG_FAILURE_AND_RECOVERY_TRANSITION",
            "status": "PASS" if d3_ok else "FAIL",
            "transitions": [t0["transition"], t1["transition"], t2["transition"], t3["transition"]],
        })

        # Drill 4: Phase 14C Immutable Ledger Tamper & Deleted-DB Detection Drill
        ld = Phase14CValidationLedger(tmp_root / "artifacts" / "phase14c", read_only=False)
        ld.append_validation_event("DRILL_EV_1", "RECOVERY_DRILL", {"ok": True})
        integ_ok = Phase14CValidationLedger(tmp_root / "artifacts" / "phase14c", read_only=True).verify_integrity(require_initialized=True)
        update_blocked = False
        con_t = sqlite3.connect(str(ld.db_path))
        try:
            try:
                con_t.execute("UPDATE p14c_validation_events SET event_type='TAMPER' WHERE seq_id=1")
            except sqlite3.DatabaseError:
                update_blocked = True
        finally:
            con_t.close()
        ld.db_path.unlink()
        del_det = Phase14CValidationLedger(tmp_root / "artifacts" / "phase14c", read_only=True).verify_integrity(require_initialized=True)
        d4_ok = integ_ok["status"] == "PASS" and update_blocked and del_det["status"] == "FAIL"
        drills.append({
            "drill_id": "DRILL_4_PHASE14C_LEDGER_IMMUTABILITY_AND_DELETED_DB_DETECTION",
            "status": "PASS" if d4_ok else "FAIL",
            "initial_verify": integ_ok["status"],
            "update_trigger_blocked": update_blocked,
            "deleted_db_detected": del_det["status"] == "FAIL",
        })
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root)

    all_pass = all(d["status"] == "PASS" for d in drills)
    now_u = utc_now_iso()
    report = {
        "schema": "CRYPTO_PHASE14C_RECOVERY_DRILLS_V1",
        "executed_at_utc": now_u,
        "executed_at_beijing": format_beijing(now_u),
        "overall_status": "PASS" if all_pass else "FAIL",
        "production_databases_polluted": False,
        "drills": drills,
        "safety_contract": safety,
    }
    if write_deliverables:
        _atomic_write_json(cfg.artifacts_dir / "phase14c" / "recovery_drills.json", report)
        if cfg.artifacts_dir.resolve() == (PROJECT_ROOT / "artifacts").resolve():
            _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14C_RECOVERY_DRILLS.json", report)
    return report


def run_phase14c_live_validation_cycle(
    cfg: AppConfig | None = None,
    *,
    write_root_deliverables: bool = False,
) -> dict[str, Any]:
    """Refresh Phase 14C prospective validation ledger, live status JSON, and local Chinese prospective report."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = utc_now()
    now_u = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    ts_audit = run_preregistration_timestamp_audit(cfg, write_deliverables=write_root_deliverables, now_utc=now_dt)
    bm_rep = compute_prospective_benchmarks_and_attribution(cfg, write_deliverables=write_root_deliverables, now_utc=now_dt)
    cp_rep = evaluate_prospective_checkpoints(cfg, benchmark_report=bm_rep, write_deliverables=write_root_deliverables, now_utc=now_dt)
    wx_v2 = run_wechat_fill_audit_v2_remediated(cfg, write_deliverables=True)
    pit_chk = verify_okx_pit_evidence_store(cfg)

    p14c_dir = assert_workspace_path(cfg.artifacts_dir / "phase14c")
    ledger = Phase14CValidationLedger(p14c_dir, read_only=False)
    cur_primary_regime = "UNKNOWN"
    mr_p = cfg.artifacts_dir / "latest" / "MARKET_REGIME.json"
    if mr_p.is_file():
        try:
            cur_primary_regime = str(json.loads(mr_p.read_text(encoding="utf-8")).get("primary_regime") or "UNKNOWN").upper()
        except Exception:
            pass
    hour_tag = now_u[:13].replace("-", "").replace(":", "")
    ledger.append_validation_event(
        event_id=f"P14C:CYCLE_SNAPSHOT:{hour_tag}",
        event_type="PROSPECTIVE_MONITOR_SNAPSHOT",
        payload={
            "timestamp_audit_status": ts_audit.get("status"),
            "pit_store_status": pit_chk.get("status"),
            "primary_regime": cur_primary_regime,
            "portfolios": [
                {
                    "portfolio_id": p["portfolio_id"],
                    "eligible_4h_bars": p["eligible_4h_bars_evaluated"],
                    "settled_trades": p["performance"]["settled_trades"],
                    "total_mtm_pnl_usdt": p["performance"]["total_mtm_pnl_usdt"],
                    "max_drawdown_pct": p["performance"]["max_drawdown_pct"],
                    "liquidations": p["performance"]["liquidation_count"],
                }
                for p in (bm_rep.get("portfolios") or [])
            ],
        },
    )
    dispatches = ledger.list_research_dispatches()
    # Audit any delivered Phase 14B separate-channel dispatches against post-pub OKX L2 bid/ask!
    p14b_dispatch_audits = []
    for dp in dispatches:
        if not dp.get("delivered"):
            continue
        pub_dt = to_utc(str(dp["published_at_utc"]))
        sym = str(dp["instrument"]).split("-")[0].upper()
        q0 = lookup_executable_l2_quote_post_time(cfg, sym if sym in CORE_PERP_SYMBOLS else "BTC", pub_dt)
        p14b_dispatch_audits.append({
            "dispatch_id": dp["dispatch_id"], "portfolio_id": dp["portfolio_id"],
            "instrument": dp["instrument"], "action": dp["action"],
            "wechat_pushid": dp["wechat_pushid"], "published_at_utc": dp["published_at_utc"],
            "post_pub_l2_quote": q0,
        })

    integ = Phase14CValidationLedger(p14c_dir, read_only=True).verify_integrity(require_initialized=True)
    status_lbl = (
        "OK"
        if (integ.get("status") == "PASS" and ts_audit.get("status") == "PASS" and pit_chk.get("status") == "PASS")
        else "DEGRADED_FAIL_CLOSED"
    )

    status_doc = {
        "schema": "CRYPTO_PHASE14C_LIVE_STATUS_V1",
        "status": status_lbl,
        "updated_at_utc": now_u,
        "updated_at_beijing": format_beijing(now_u),
        "safety_contract": safety,
        "ledger_integrity": integ,
        "preregistration_timestamp_audit_status": ts_audit.get("status"),
        "okx_pit_evidence_store": pit_chk,
        "wechat_fill_audit_v2_summary": wx_v2.get("primary_summary"),
        "phase14b_separate_channel_dispatches_count": len(p14b_dispatch_audits),
        "phase14b_separate_channel_dispatch_audits": p14b_dispatch_audits,
        "portfolios_benchmark_attribution": bm_rep.get("portfolios") or [],
        "checkpoints_evaluation": cp_rep.get("portfolios") or [],
    }
    _atomic_write_json(p14c_dir / "phase14c_live_status.json", status_doc)
    _atomic_write_json(cfg.artifacts_dir / "latest" / "PHASE14C_PROSPECTIVE_STATUS.json", status_doc)

    # Render concise continuously updated local Chinese prospective report!
    md_lines = [
        "# Phase 14C — 前瞻模拟盈利与执行验证实时报告",
        "",
        f"- **更新时间**：`{format_beijing(now_u)}` (`{now_u}`)",
        "- **安全声明**：`REAL_MONEY=NO` | `AUTO_TRADING=NO` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        f"- **预注册与激活时间戳校验**：`{ts_audit.get('status')}` | **Phase 14C 账本完整性**：`{integ.get('status')}` | **原生 OKX PIT 数据库**：`{pit_chk.get('status')}`",
        "",
        "## 重点前瞻监控组合（vs 敞口匹配与被动市场基准）",
        "",
        "| 组合 | 已评 4H 柱 | 已平仓/持仓/漏单 | 已实现净利 | 未实现浮盈 | 总 MTM 净利 | 胜率 | 最大回撤 | 手续费 | 资金费率 | 强平 | 匹配 Beta | 净择时 Alpha | EW3 1x 同窗 |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in bm_rep.get("portfolios") or []:
        pf = p["performance"]
        at = p["attribution"]
        ib = p["isolated_matched_benchmarks"]
        wr_s = f"{pf['win_rate_pct']:.1f}%" if pf["win_rate_pct"] is not None else "N/A (0笔)"
        md_lines.append(
            f"| `{p['portfolio_id']}` | {p['eligible_4h_bars_evaluated']} | {pf['settled_trades']}/{pf['open_positions_count']}/{p['missed_signals_count']} | "
            f"{pf['realized_net_pnl_usdt']:+.2f} | {pf['unrealized_mtm_pnl_usdt']:+.2f} | {pf['total_mtm_pnl_usdt']:+.2f} | {wr_s} | "
            f"{pf['max_drawdown_pct']:.2f}% | {pf['fees_usdt']:.2f} | {pf['funding_pnl_usdt']:+.2f} | {pf['liquidation_count']} | "
            f"{at['matched_market_beta_usdt']:+.2f} | {at['net_timing_alpha_usdt']:+.2f} | {ib['ew3_1x_passive_long_pnl_usdt']:+.2f} |"
        )
    md_lines.extend(["", "## 7 / 30 / 60 / 90 天前瞻检查点状态", ""])
    for cp_p in cp_rep.get("portfolios") or []:
        md_lines.append(f"- **`{cp_p['portfolio_id']}`**（已运行 `{cp_p['elapsed_days_wallclock']}` 天，已平仓 `{cp_p['cumulative_settled_trades']}` 笔，观测状态 `{cp_p['observed_distinct_regimes']}`）：")
        for c in cp_p["checkpoints"]:
            md_lines.append(f"  - `{c['checkpoint_id']}`（{c['target_days']}天）：**`{c['status']}`**（剩余 {c['remaining_days']} 天 / 剩余 {c['remaining_min_trades']} 笔）")
    _atomic_write_text(cfg.artifacts_dir / "latest" / "PHASE14C_PROSPECTIVE_REPORT_ZH.md", "\n".join(md_lines) + "\n")
    return status_doc
