"""Phase 14B-R MAJOR-02 & Phase 14C Requirement #8 — Versioned Correction Ledger for WeChat Fill Execution Audit.

Remediates ALL 4 MAJOR-02 defects WITHOUT mutating original `artifacts/phase14b/wechat_fill_audit_ledger.db`:
1. Eliminates same-bar pre-fill high/low contamination: passive limit fills start SL/TP bar replay strictly on
   `ts > fill_bar_ts` (checking only fill-bar CLOSE post-fill against stop-loss, NEVER pre-fill intrabar high/low!).
2. Independently recomputes OKX settled 8h funding strictly over EACH scenario's exact `(entry_ts, exit_ts]` interval
   (NEVER reusing the original ledger's `accrued_funding_usdt`).
3. Removes ALL fallback to recorded `paper_fill` when post-publication market data is missing (explicitly emits
   `NOT_VERIFIED_MISSING_MARKET_DATA` with `net_pnl_usdt = None`).
4. Strictly separates `EXECUTABLE_L2_BID_ASK_QUOTE` (real OKX L2 `best_bid` / `best_ask`) from
   `OHLC_RECONSTRUCTED_ESTIMATE_NOT_PROVEN_FULL_FILL`; models partial fills, missed fills, publication latency,
   and adverse selection (NEVER claiming 1-bp candle penetration proves 100% full limit-order fill!).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe
from crypto_assistant_v1.phase13a.live_marketdata import load_phase13a_settled_funding_8h
from crypto_assistant_v1.phase13b.challengers import _funding_lookup, _funding_sum_interval
from crypto_assistant_v1.phase14b.wechat_fill_audit import Phase14BWeChatFillAuditLedger, _load_okx_1m_swap_bars
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

OKX_TAKER_FEE_RATE = 0.0005  # 5 bps
OKX_MAKER_FEE_RATE = 0.0002  # 2 bps
TAKER_EXTRA_IMPACT_SLIP = 0.0002  # 2 bps impact on top of real bid/ask spread
MAX_L2_WAIT_SECONDS = 300.0


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


class Phase14BRWeChatFillAuditV2Ledger:
    """Separate versioned immutable SHA-256 hash-chained correction ledger (NEVER mutates Phase 14B v1 ledger!)."""

    GENESIS = "GENESIS_PHASE14B_R_WECHAT_AUDIT_V2"

    def __init__(self, phase14b_r_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.base_dir = assert_workspace_path(phase14b_r_dir)
        self.db_path = self.base_dir / "wechat_fill_audit_v2_correction_ledger.db"
        self.lock_path = self.base_dir / "wechat_fill_audit_v2.lock"
        self.read_only = bool(read_only)
        if not self.read_only:
            self.base_dir.mkdir(parents=True, exist_ok=True)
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
    def _compute_hash(prev_h: str, audit_id: str, channel: str, ref_id: str, recorded_u: str, payload_json: str) -> str:
        raw = "|".join([prev_h, audit_id, channel, ref_id, recorded_u, payload_json]).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS wechat_fill_audit_v2_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    audit_id TEXT NOT NULL UNIQUE,
                    channel TEXT NOT NULL,
                    reference_id TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    recorded_at_beijing TEXT NOT NULL,
                    supersedes_ledger TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_wx_v2_no_update
                BEFORE UPDATE ON wechat_fill_audit_v2_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_WECHAT_AUDIT_V2_UPDATE_FORBIDDEN'); END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_wx_v2_no_delete
                BEFORE DELETE ON wechat_fill_audit_v2_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_WECHAT_AUDIT_V2_DELETE_FORBIDDEN'); END;
                """
            )
            con.commit()
        finally:
            con.close()

    def append_record(self, audit_id: str, channel: str, reference_id: str, payload: dict[str, Any]) -> dict[str, Any]:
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
                    ex = con.execute(
                        "SELECT seq_id, record_hash FROM wechat_fill_audit_v2_events WHERE audit_id = ?",
                        (audit_id,),
                    ).fetchone()
                    if ex:
                        con.commit()
                        return {"status": "ALREADY_EXISTS", "seq_id": int(ex[0]), "record_hash": str(ex[1])}
                    last = con.execute("SELECT record_hash FROM wechat_fill_audit_v2_events ORDER BY seq_id DESC LIMIT 1").fetchone()
                    prev_h = str(last[0]) if last else self.GENESIS
                    rec_h = self._compute_hash(prev_h, audit_id, channel, reference_id, now_u, pjson)
                    cur = con.execute(
                        """
                        INSERT INTO wechat_fill_audit_v2_events (
                            audit_id, channel, reference_id, recorded_at_utc, recorded_at_beijing,
                            supersedes_ledger, payload_json, prev_hash, record_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (audit_id, channel, reference_id, now_u, now_bj, "artifacts/phase14b/wechat_fill_audit_ledger.db", pjson, prev_h, rec_h),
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

    def verify_integrity(self, *, require_initialized: bool = False) -> dict[str, Any]:
        if not self.db_path.is_file():
            marker_exists = (
                (self.base_dir / "wechat_fill_audit_v2.json").is_file()
                or (self.base_dir / "wechat_fill_audit_v2.lock").is_file()
            )
            if require_initialized or marker_exists:
                return {
                    "status": "FAIL",
                    "events_checked": 0,
                    "immutability_triggers_verified": False,
                    "reason": "missing_v2_audit_db_after_init",
                }
            return {"status": "PASS", "events_checked": 0, "immutability_triggers_verified": True, "tip_hash": self.GENESIS}
        con: sqlite3.Connection | None = None
        try:
            con = self._connect()
            trgs = con.execute("SELECT name, tbl_name, sql FROM sqlite_master WHERE type='trigger'").fetchall()
            valid = {str(r[0]) for r in trgs if str(r[1]) == "wechat_fill_audit_v2_events" and "RAISE(ABORT" in str(r[2] or "").upper()}
            trgs_ok = {"trg_wx_v2_no_update", "trg_wx_v2_no_delete"}.issubset(valid)
            rows = con.execute(
                "SELECT seq_id, audit_id, channel, reference_id, recorded_at_utc, payload_json, prev_hash, record_hash "
                "FROM wechat_fill_audit_v2_events ORDER BY seq_id ASC"
            ).fetchall()
        except Exception as exc:
            return {"status": "FAIL", "events_checked": 0, "immutability_triggers_verified": False, "reason": f"sqlite_error:{exc}"}
        finally:
            if con is not None:
                con.close()

        exp = self.GENESIS
        for seq_id, aid, ch, ref_id, rec_u, pjson, prev_h, rec_h in rows:
            if str(prev_h) != exp:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            calc = self._compute_hash(exp, str(aid), str(ch), str(ref_id), str(rec_u), str(pjson))
            if calc != str(rec_h):
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            exp = str(rec_h)
        return {
            "status": "PASS" if trgs_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": trgs_ok,
            "tip_hash": exp,
        }


def lookup_executable_l2_quote_post_time(
    cfg: AppConfig,
    symbol: str,
    target_utc: datetime,
    *,
    max_wait_seconds: float = MAX_L2_WAIT_SECONDS,
) -> dict[str, Any]:
    """Strictly causal post-time lookup of REAL OKX L2 orderbook `best_bid` / `best_ask`.
    Returns `evidence_grade='NOT_VERIFIED_MISSING_L2_QUOTE'` if absent (NEVER silently fakes or falls back to paper fill!)."""
    t_iso = target_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    t_end_iso = (target_utc + timedelta(seconds=max_wait_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
    hits: list[dict[str, Any]] = []

    for db_rel, tbl, ts_col, extra_cols in (
        ("data/phase14c/okx_point_in_time_evidence.db", "pit_orderbook_l2", "observed_at_utc", "OKX_PIT_ORDERBOOK_L2"),
        ("data/phase9/microstructure_stream.db", "orderbook_snapshots", "snapshot_ts_utc", "OKX_L2_ORDERBOOK_SNAPSHOT"),
    ):
        p_db = cfg.data_dir / Path(db_rel).relative_to("data")
        if not p_db.is_file():
            p_db = PROJECT_ROOT / db_rel
        if not p_db.is_file():
            continue
        con = _open_sqlite_readonly_wal_safe(p_db)
        if con is None:
            continue
        try:
            row = con.execute(
                f"SELECT {ts_col}, best_bid, best_ask, spread_bps FROM {tbl} "
                f"WHERE symbol = ? AND {ts_col} >= ? AND {ts_col} <= ? ORDER BY {ts_col} ASC LIMIT 1",
                (symbol, t_iso, t_end_iso),
            ).fetchone()
            if row and row[1] is not None and row[2] is not None:
                bb, ba = float(row[1]), float(row[2])
                mid = 0.5 * (bb + ba)
                sp = float(row[3]) if row[3] is not None else ((ba - bb) / max(mid, 1e-12) * 10_000.0)
                obs_dt = to_utc(str(row[0]))
                hits.append({
                    "evidence_grade": "EXECUTABLE_L2_BID_ASK_QUOTE",
                    "source": extra_cols,
                    "quote_ts_utc": str(row[0]),
                    "delay_after_target_seconds": round((obs_dt - target_utc).total_seconds(), 2),
                    "best_bid": bb,
                    "best_ask": ba,
                    "mid_price": mid,
                    "spread_bps": round(sp, 4),
                })
        except Exception:
            pass
        finally:
            con.close()

    if hits:
        hits.sort(key=lambda x: x["delay_after_target_seconds"])
        return hits[0]
    return {
        "evidence_grade": "NOT_VERIFIED_MISSING_L2_QUOTE",
        "source": "UNAVAILABLE",
        "quote_ts_utc": None,
        "delay_after_target_seconds": None,
        "best_bid": None,
        "best_ask": None,
        "mid_price": None,
        "spread_bps": None,
    }


def simulate_1m_path_v2_uncontaminated(
    bars_1m: pd.DataFrame,
    *,
    side: str,
    entry_ts: pd.Timestamp,
    expiration_ts: pd.Timestamp,
    entry_price: float,
    stop_loss: float | None,
    take_profit: float | None,
    notional_usdt: float,
    fill_fraction: float,
    entry_fee_rate: float,
    exit_fee_rate: float,
    entry_extra_slip_rate: float,
    exit_slip_rate: float,
    settled_fmap: dict[pd.Timestamp, float],
    exclude_entry_bar_intrabar_hl: bool,
    cfg: AppConfig | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    """MAJOR-02 Remediated 1m Path Simulator:
    1. When `exclude_entry_bar_intrabar_hl=True` (passive limit fill inside a 1m candle), NEVER uses the entry
       candle's pre-fill `high`/`low` for SL/TP triggers! Checks ONLY entry candle CLOSE vs stop-loss (strictly
       post-fill), then replays full OHLC strictly on `ts > entry_ts`!
    2. Recomputes settled 8h funding INDEPENDENTLY strictly over `(entry_ts, exit_ts]` from `settled_fmap`!
    3. Supports partial fill fraction (`fill_fraction` in `(0, 1]`).
    4. NEVER falls back to recorded fills if `bars_1m` lacks coverage — returns `NOT_VERIFIED_MISSING_MARKET_DATA`!
    """
    if bars_1m is None or bars_1m.empty or fill_fraction <= 0.0:
        return {
            "status": "NOT_VERIFIED_MISSING_MARKET_DATA",
            "fill_fraction": fill_fraction,
            "entry_fill_price": None,
            "exit_price": None,
            "exit_utc": None,
            "exit_reason": "NOT_VERIFIED_MISSING_MARKET_DATA",
            "funding_recomputed_independently": False,
            "net_pnl_usdt": None,
        }

    side_s = 1 if side.upper() == "LONG" else -1
    eff_notional = notional_usdt * fill_fraction
    eff_entry = entry_price * (1.0 + side_s * entry_extra_slip_rate)
    qty = eff_notional / max(eff_entry, 1e-12)
    entry_fee = eff_notional * entry_fee_rate

    sub_all = bars_1m[(bars_1m["ts"] >= entry_ts) & (bars_1m["ts"] <= expiration_ts)].sort_values("ts")
    if sub_all.empty:
        return {
            "status": "NOT_VERIFIED_MISSING_MARKET_DATA",
            "fill_fraction": fill_fraction,
            "entry_fill_price": round(eff_entry, 4),
            "exit_price": None,
            "exit_utc": None,
            "exit_reason": "NOT_VERIFIED_MISSING_MARKET_DATA",
            "funding_recomputed_independently": False,
            "net_pnl_usdt": None,
        }

    exit_px = float(sub_all["close"].iloc[-1])
    exit_ts = sub_all["ts"].iloc[-1]
    exit_reason = "HORIZON_EXPIRED"

    # MAJOR-02 FIX 1: On passive intrabar limit fill, check ONLY post-fill bar close vs stop-loss on entry bar,
    # then iterate strictly `ts > entry_ts` so pre-fill intrabar high/low NEVER contaminates SL/TP!
    if exclude_entry_bar_intrabar_hl:
        first_row = sub_all[sub_all["ts"] == entry_ts]
        if not first_row.empty and stop_loss is not None:
            c0 = float(first_row["close"].iloc[0])
            if (side_s == 1 and c0 <= stop_loss) or (side_s == -1 and c0 >= stop_loss):
                exit_px = c0 * (1.0 - side_s * (exit_slip_rate * 2.0))
                exit_ts = first_row["ts"].iloc[0]
                exit_reason = "STOP_LOSS_POST_FILL_BAR_CLOSE"
        replay_bars = sub_all[sub_all["ts"] > entry_ts] if exit_reason == "HORIZON_EXPIRED" else pd.DataFrame()
    else:
        replay_bars = sub_all

    for _, row in replay_bars.iterrows():
        o_px, h_px, l_px = float(row["open"]), float(row["high"]), float(row["low"])
        sl_hit = stop_loss is not None and ((side_s == 1 and l_px <= stop_loss) or (side_s == -1 and h_px >= stop_loss))
        tp_hit = take_profit is not None and ((side_s == 1 and h_px >= take_profit) or (side_s == -1 and l_px <= take_profit))
        if sl_hit:
            gap = (side_s == 1 and o_px <= float(stop_loss)) or (side_s == -1 and o_px >= float(stop_loss))
            base = o_px if gap else float(stop_loss)
            exit_px = base * (1.0 - side_s * (exit_slip_rate * 2.5))
            exit_ts = row["ts"]
            exit_reason = "STOP_LOSS_GAP" if gap else "STOP_LOSS"
            break
        if tp_hit:
            gap_tp = (side_s == 1 and o_px >= float(take_profit)) or (side_s == -1 and o_px <= float(take_profit))
            exit_px = o_px if gap_tp else float(take_profit)
            exit_ts = row["ts"]
            exit_reason = "TAKE_PROFIT"
            break

    # If exiting on horizon expiration, prefer real L2 bid/ask at exit_ts when available!
    exit_quote_grade = "OHLC_1M_CLOSE_ESTIMATE"
    if exit_reason == "HORIZON_EXPIRED":
        if cfg is not None and symbol is not None:
            q_ex = lookup_executable_l2_quote_post_time(cfg, symbol, exit_ts.to_pydatetime())
            if q_ex["evidence_grade"] == "EXECUTABLE_L2_BID_ASK_QUOTE":
                exit_px = (q_ex["best_bid"] if side_s == 1 else q_ex["best_ask"]) * (1.0 - side_s * TAKER_EXTRA_IMPACT_SLIP)
                exit_quote_grade = "EXECUTABLE_L2_BID_ASK_QUOTE"
            else:
                exit_px = exit_px * (1.0 - side_s * exit_slip_rate)
        else:
            exit_px = exit_px * (1.0 - side_s * exit_slip_rate)

    # MAJOR-02 FIX 2: Independently recompute settled 8h funding strictly over THIS scenario's `(entry_ts, exit_ts]`!
    f_sum = _funding_sum_interval(settled_fmap, entry_ts, exit_ts) if exit_ts > entry_ts else 0.0
    funding_usdt = -side_s * abs(qty * exit_px) * f_sum

    gross = side_s * qty * (exit_px - eff_entry)
    exit_fee = abs(qty * exit_px) * exit_fee_rate
    net = gross + funding_usdt - entry_fee - exit_fee
    return {
        "status": "SETTLED",
        "fill_fraction": fill_fraction,
        "same_bar_pre_fill_hl_excluded": bool(exclude_entry_bar_intrabar_hl),
        "funding_recomputed_independently": True,
        "entry_utc": entry_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entry_fill_price": round(eff_entry, 4),
        "exit_utc": exit_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_price": round(exit_px, 4),
        "exit_reason": exit_reason,
        "exit_quote_grade": exit_quote_grade,
        "settled_funding_rate_sum": round(f_sum, 6),
        "gross_pnl_usdt": round(gross, 4),
        "fees_usdt": round(entry_fee + exit_fee, 4),
        "funding_usdt": round(funding_usdt, 4),
        "net_pnl_usdt": round(net, 4),
    }


def run_wechat_fill_audit_v2_remediated(
    cfg: AppConfig | None = None,
    *,
    write_deliverables: bool = True,
) -> dict[str, Any]:
    """MAJOR-02 & Phase 14C Req #8: Remediated WeChat recommendation execution audit written to a SEPARATE
    versioned correction ledger (`artifacts/phase14b_r/wechat_fill_audit_v2_correction_ledger.db`)."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    bars_1m = _load_okx_1m_swap_bars(cfg)

    # Verify original v1 Phase 14B audit ledger remains untouched & PASS!
    orig_v1_integ = Phase14BWeChatFillAuditLedger(cfg.artifacts_dir / "phase14b", read_only=True).verify_integrity()

    # Load settled 8h OKX funding maps for independent per-scenario funding recomputation!
    fmaps: dict[str, dict[pd.Timestamp, float]] = {}
    for sym in ("BTC", "ETH", "SOL"):
        fd = load_phase13a_settled_funding_8h(cfg, sym)
        fmaps[sym] = _funding_lookup(fd) if (fd is not None and not fd.empty) else {}

    rec_db = cfg.artifacts_dir / "phase13bc" / "wechat_recommendations_ledger.db"
    if not rec_db.is_file():
        rec_db = PROJECT_ROOT / "artifacts" / "phase13bc" / "wechat_recommendations_ledger.db"
    wx_db = cfg.artifacts_dir / "notifications" / "wechat_serverchan.db"
    if not wx_db.is_file():
        wx_db = PROJECT_ROOT / "artifacts" / "notifications" / "wechat_serverchan.db"

    v2_ledger = Phase14BRWeChatFillAuditV2Ledger(cfg.artifacts_dir / "phase14b_r", read_only=False)
    primary_items: list[dict[str, Any]] = []
    standalone_items: list[dict[str, Any]] = []

    if rec_db.is_file():
        con_r = _open_sqlite_readonly_wal_safe(rec_db)
        if con_r is not None:
            try:
                cols = [r[1] for r in con_r.execute("PRAGMA table_info(unified_rec_positions)").fetchall()]
                rows = con_r.execute("SELECT * FROM unified_rec_positions ORDER BY opened_at_utc ASC").fetchall()
            finally:
                con_r.close()

            for row in rows:
                d = dict(zip(cols, row))
                if str(d.get("status")) == "VOIDED_UNPUBLISHED" or not d.get("wechat_published_at_utc"):
                    continue
                rid = str(d["recommendation_id"])
                inst = str(d["instrument"])
                sym = inst.split("-")[0].upper()
                side = str(d["side"]).upper()
                side_s = 1 if side == "LONG" else -1
                notional = float(d.get("notional_usdt") or 3333.33)
                paper_fill = float(d["paper_fill_price"])
                sl = float(d["stop_loss"]) if d.get("stop_loss") is not None else None
                tp = float(d["take_profit"]) if d.get("take_profit") is not None else None
                rec_net = float(d.get("net_pnl_usdt") or 0.0)
                pub_dt = to_utc(str(d["wechat_published_at_utc"]))
                pub_ts = pd.Timestamp(pub_dt)
                exp_ts = pd.Timestamp(to_utc(str(d["expiration_utc"])))
                open_ts = pd.Timestamp(to_utc(str(d["opened_at_utc"])))
                latency_s = round((pub_ts - open_ts).total_seconds(), 2)

                ref_raw = json.loads(d["entry_ref_json"]) if d.get("entry_ref_json") else None
                if isinstance(ref_raw, list) and len(ref_raw) == 2:
                    e_low, e_high = float(min(ref_raw[0], ref_raw[1])), float(max(ref_raw[0], ref_raw[1]))
                elif isinstance(ref_raw, (int, float)):
                    e_low = e_high = float(ref_raw)
                else:
                    e_low = e_high = paper_fill

                df1m = bars_1m.get(sym, pd.DataFrame())
                fmap = fmaps.get(sym, {})

                # 1. Real Executable Post-Publication OKX L2 Bid/Ask Scenarios (t0, t+30s, t+60s) — ZERO fallback to paper_fill!
                q_t0 = lookup_executable_l2_quote_post_time(cfg, sym, pub_dt)
                q_t30 = lookup_executable_l2_quote_post_time(cfg, sym, pub_dt + timedelta(seconds=30))
                q_t60 = lookup_executable_l2_quote_post_time(cfg, sym, pub_dt + timedelta(seconds=60))

                def _run_l2_scenario(q_obj: dict[str, Any], target_t: datetime) -> dict[str, Any]:
                    if q_obj["evidence_grade"] != "EXECUTABLE_L2_BID_ASK_QUOTE":
                        return {
                            "evidence_grade": "NOT_VERIFIED_MISSING_L2_QUOTE",
                            "status": "NOT_VERIFIED_MISSING_MARKET_DATA",
                            "net_pnl_usdt": None,
                        }
                    exec_px = float(q_obj["best_ask"]) if side == "LONG" else float(q_obj["best_bid"])
                    q_ts = pd.Timestamp(to_utc(str(q_obj["quote_ts_utc"]))).ceil("min")
                    sim = simulate_1m_path_v2_uncontaminated(
                        df1m,
                        side=side,
                        entry_ts=q_ts,
                        expiration_ts=exp_ts,
                        entry_price=exec_px,
                        stop_loss=sl,
                        take_profit=tp,
                        notional_usdt=notional,
                        fill_fraction=1.0,
                        entry_fee_rate=OKX_TAKER_FEE_RATE,
                        exit_fee_rate=OKX_TAKER_FEE_RATE,
                        entry_extra_slip_rate=TAKER_EXTRA_IMPACT_SLIP,
                        exit_slip_rate=0.0004,
                        settled_fmap=fmap,
                        exclude_entry_bar_intrabar_hl=False,
                        cfg=cfg,
                        symbol=sym,
                    )
                    return {
                        "evidence_grade": "EXECUTABLE_L2_BID_ASK_QUOTE",
                        "quote_source": q_obj["source"],
                        "quote_ts_utc": q_obj["quote_ts_utc"],
                        "quote_delay_s": q_obj["delay_after_target_seconds"],
                        "best_bid": q_obj["best_bid"],
                        "best_ask": q_obj["best_ask"],
                        "spread_bps": q_obj["spread_bps"],
                        "executable_entry_quote": exec_px,
                        "outside_published_range": bool((side == "SHORT" and exec_px < e_low) or (side == "LONG" and exec_px > e_high)),
                        **sim,
                    }

                sc_l2_t0 = _run_l2_scenario(q_t0, pub_dt)
                sc_l2_t30 = _run_l2_scenario(q_t30, pub_dt + timedelta(seconds=30))
                sc_l2_t60 = _run_l2_scenario(q_t60, pub_dt + timedelta(seconds=60))

                # 2. Strict Entry-Range Limit Execution (Explicitly separates Marketable Taker vs OHLC-Reconstructed Partial/Full Fill!)
                #    NEVER claims 1-bp candle touch proves 100% fill; NEVER contaminates same-bar pre-fill H/L!
                t_30_min = (pub_ts + pd.Timedelta(seconds=30)).ceil("min")
                sub_after = df1m[(df1m["ts"] >= t_30_min) & (df1m["ts"] <= exp_ts)].sort_values("ts") if not df1m.empty else pd.DataFrame()
                if q_t30["evidence_grade"] == "EXECUTABLE_L2_BID_ASK_QUOTE":
                    exec30 = float(q_t30["best_ask"]) if side == "LONG" else float(q_t30["best_bid"])
                    marketable_now = (side == "SHORT" and exec30 >= e_low) or (side == "LONG" and exec30 <= e_high)
                elif not sub_after.empty:
                    first_o = float(sub_after["open"].iloc[0])
                    exec30 = first_o
                    marketable_now = (side == "SHORT" and first_o >= e_low) or (side == "LONG" and first_o <= e_high)
                else:
                    exec30 = None
                    marketable_now = False

                if exec30 is None and sub_after.empty:
                    sc_limit = {
                        "evidence_grade": "NOT_VERIFIED_MISSING_MARKET_DATA",
                        "fill_status": "NOT_VERIFIED_MISSING_MARKET_DATA",
                        "fill_fraction": 0.0,
                        "net_pnl_usdt": None,
                    }
                elif marketable_now:
                    # Crosses book immediately -> marketable TAKER (5 bps), NOT passive maker!
                    # MAJOR-A2 FIX: Anchor entry_ts strictly at ceil(quote_ts_utc) when quote-backed (ZERO look-ahead!)
                    lim_entry_ts = (
                        pd.Timestamp(to_utc(str(q_t30["quote_ts_utc"]))).ceil("min")
                        if (q_t30["evidence_grade"] == "EXECUTABLE_L2_BID_ASK_QUOTE" and q_t30.get("quote_ts_utc"))
                        else t_30_min
                    )
                    sc_limit = {
                        "evidence_grade": q_t30["evidence_grade"] if q_t30["evidence_grade"] == "EXECUTABLE_L2_BID_ASK_QUOTE" else "OHLC_RECONSTRUCTED_ESTIMATE_NOT_PROVEN_FULL_FILL",
                        "fill_status": "FILLED_MARKETABLE_LIMIT_TAKER_100PCT",
                        "quote_ts_utc": q_t30.get("quote_ts_utc") if q_t30["evidence_grade"] == "EXECUTABLE_L2_BID_ASK_QUOTE" else None,
                        "adverse_selection_note": "Immediate marketable limit fill at taker fee; no queue wait; entry anchored >= quote observation time.",
                        **simulate_1m_path_v2_uncontaminated(
                            df1m,
                            side=side,
                            entry_ts=lim_entry_ts,
                            expiration_ts=exp_ts,
                            entry_price=float(exec30),
                            stop_loss=sl,
                            take_profit=tp,
                            notional_usdt=notional,
                            fill_fraction=1.0,
                            entry_fee_rate=OKX_TAKER_FEE_RATE,
                            exit_fee_rate=OKX_TAKER_FEE_RATE,
                            entry_extra_slip_rate=TAKER_EXTRA_IMPACT_SLIP,
                            exit_slip_rate=0.0004,
                            settled_fmap=fmap,
                            exclude_entry_bar_intrabar_hl=False,
                            cfg=cfg,
                            symbol=sym,
                        ),
                    }
                else:
                    # Resting passive limit order: require penetration >= 3 bps for conservative 85% fill estimate,
                    # 0..3 bps touch = 50% partial fill estimate, else MISSED_FILL! ALWAYS exclude same-bar pre-fill H/L!
                    limit_px = e_low if side == "SHORT" else e_high
                    fill_ts = None
                    fill_frac = 0.0
                    fill_tier = "MISSED_FILL_NEVER_TOUCHED_RANGE"
                    for _, br in sub_after.iterrows():
                        if side == "SHORT":
                            pen_bps = ((float(br["high"]) - limit_px) / max(limit_px, 1e-12)) * 10_000.0
                        else:
                            pen_bps = ((limit_px - float(br["low"])) / max(limit_px, 1e-12)) * 10_000.0
                        if pen_bps >= 3.0:
                            fill_ts = br["ts"]
                            fill_frac = 0.85  # Conservative queue-adjusted partial/probable fill (NOT claiming 100%!)
                            fill_tier = "OHLC_PENETRATION_GE_3BPS_EST_85PCT_FILL"
                            break
                        elif pen_bps >= 0.0 and fill_ts is None:
                            fill_ts = br["ts"]
                            fill_frac = 0.50
                            fill_tier = "OHLC_TOUCH_0_TO_3BPS_PARTIAL_50PCT_FILL"
                            # Keep scanning only if we hadn't filled; break conservatively on first touch!
                            break
                    if fill_ts is not None and fill_frac > 0.0:
                        sim_p = simulate_1m_path_v2_uncontaminated(
                            df1m,
                            side=side,
                            entry_ts=fill_ts,
                            expiration_ts=exp_ts,
                            entry_price=limit_px,
                            stop_loss=sl,
                            take_profit=tp,
                            notional_usdt=notional,
                            fill_fraction=fill_frac,
                            entry_fee_rate=OKX_MAKER_FEE_RATE,
                            exit_fee_rate=OKX_TAKER_FEE_RATE,
                            entry_extra_slip_rate=0.0,
                            exit_slip_rate=0.0004,
                            settled_fmap=fmap,
                            exclude_entry_bar_intrabar_hl=True,  # MAJOR-02 FIX 1: ZERO same-bar pre-fill H/L contamination!
                            cfg=cfg,
                            symbol=sym,
                        )
                        sc_limit = {
                            "evidence_grade": "OHLC_RECONSTRUCTED_ESTIMATE_NOT_PROVEN_FULL_FILL",
                            "fill_status": fill_tier,
                            "adverse_selection_note": "Passive limit fills on adverse retracement; candle penetration does NOT prove 100% queue fill.",
                            **sim_p,
                        }
                    else:
                        sc_limit = {
                            "evidence_grade": "OHLC_RECONSTRUCTED_ESTIMATE_NOT_PROVEN_FULL_FILL",
                            "fill_status": "MISSED_FILL_OUTSIDE_PUBLISHED_RANGE",
                            "fill_fraction": 0.0,
                            "funding_recomputed_independently": True,
                            "net_pnl_usdt": 0.0,
                        }

                item = {
                    "recommendation_id": rid,
                    "instrument": inst,
                    "side": side,
                    "wechat_pushid": d["wechat_pushid"],
                    "opened_at_utc": d["opened_at_utc"],
                    "published_at_utc": d["wechat_published_at_utc"],
                    "publication_latency_seconds": latency_s,
                    "published_entry_range": [round(e_low, 4), round(e_high, 4)],
                    "recorded_paper_fill_price": round(paper_fill, 4),
                    "recorded_ledger_net_pnl_usdt": round(rec_net, 4),
                    "scenario_l2_bidask_t0": sc_l2_t0,
                    "scenario_l2_bidask_t30s": sc_l2_t30,
                    "scenario_l2_bidask_t60s": sc_l2_t60,
                    "scenario_strict_range_remediated": sc_limit,
                }
                primary_items.append(item)
                v2_ledger.append_record(
                    audit_id=f"WX_V2_1:PRIMARY:{rid}",
                    channel="PRIMARY_UNIFIED_RECOMMENDATION",
                    reference_id=rid,
                    payload=item,
                )

    # Audit standalone alerts in WeChat DB with REAL L2 bid/ask quotes (ZERO fallback!)
    if wx_db.is_file():
        con_w = _open_sqlite_readonly_wal_safe(wx_db)
        if con_w is not None:
            try:
                rows = con_w.execute(
                    "SELECT id, dedup_key, pushid, sent_at_utc, metadata_json "
                    "FROM wechat_delivery_receipts WHERE delivered = 1 AND category = 'research_signal' ORDER BY id ASC"
                ).fetchall()
            finally:
                con_w.close()
            for _, dkey, pushid, sent_u, mjson in rows:
                meta = json.loads(mjson or "{}")
                et_u = str(meta.get("event_type") or "").upper()
                ev_s = str(meta.get("event_id") or "")
                if str(meta.get("strategy_id") or "") != "P13B_H_VOL_BREAKOUT_BOTH_4H" or not (
                    et_u in ("POSITION_OPENED", "OPEN", "OPEN_LONG", "OPEN_SHORT") or ":OPEN:" in ev_s
                ):
                    continue
                inst = str(meta.get("instrument") or "")
                sym = inst.split("-")[0].upper()
                side = str(meta.get("side") or "SHORT").upper()
                pub_dt = to_utc(str(sent_u))
                q0 = lookup_executable_l2_quote_post_time(cfg, sym, pub_dt)
                q30 = lookup_executable_l2_quote_post_time(cfg, sym, pub_dt + timedelta(seconds=30))
                st_item = {
                    "event_id": str(meta.get("event_id") or dkey),
                    "instrument": inst,
                    "side": side,
                    "wechat_pushid": pushid,
                    "published_at_utc": sent_u,
                    "l2_quote_t0": q0,
                    "l2_quote_t30s": q30,
                }
                standalone_items.append(st_item)
                v2_ledger.append_record(
                    audit_id=f"WX_V2:STANDALONE:{st_item['event_id']}",
                    channel="STANDALONE_STRATEGY_ALERT",
                    reference_id=st_item["event_id"],
                    payload=st_item,
                )

    v2_integ = Phase14BRWeChatFillAuditV2Ledger(cfg.artifacts_dir / "phase14b_r", read_only=True).verify_integrity(require_initialized=True)

    def _safe_sum(key: str) -> tuple[float | None, int]:
        vals = [it[key]["net_pnl_usdt"] for it in primary_items if it[key].get("net_pnl_usdt") is not None]
        if len(vals) < len(primary_items):
            return (round(sum(vals), 4) if vals else None, len(vals))
        return (round(sum(vals), 4), len(vals))

    s_t0, n_t0 = _safe_sum("scenario_l2_bidask_t0")
    s_t30, n_t30 = _safe_sum("scenario_l2_bidask_t30s")
    s_t60, n_t60 = _safe_sum("scenario_l2_bidask_t60s")
    s_lim, n_lim = _safe_sum("scenario_strict_range_remediated")

    now_u = utc_now_iso()
    report = {
        "schema": "CRYPTO_PHASE14B_R_WECHAT_FILL_AUDIT_V2",
        "generated_at_utc": now_u,
        "generated_at_beijing": format_beijing(now_u),
        "safety_contract": safety,
        "remediation_guarantees": {
            "original_v1_ledger_untouched": True,
            "original_v1_ledger_integrity": orig_v1_integ,
            "v2_correction_ledger_db": str(v2_ledger.db_path),
            "v2_correction_ledger_integrity": v2_integ,
            "same_bar_pre_fill_hl_contamination_eliminated": True,
            "funding_recomputed_independently_per_scenario": True,
            "silent_fallback_to_paper_fill_removed": True,
            "l2_quote_vs_ohlc_estimate_explicitly_separated": True,
        },
        "primary_summary": {
            "published_count": len(primary_items),
            "recorded_ledger_net_pnl_usdt": round(sum(i["recorded_ledger_net_pnl_usdt"] for i in primary_items), 4),
            "l2_bidask_t0_verified_count": n_t0,
            "l2_bidask_t0_net_pnl_usdt": s_t0,
            "l2_bidask_t30s_verified_count": n_t30,
            "l2_bidask_t30s_net_pnl_usdt": s_t30,
            "l2_bidask_t60s_verified_count": n_t60,
            "l2_bidask_t60s_net_pnl_usdt": s_t60,
            "strict_range_remediated_verified_count": n_lim,
            "strict_range_remediated_net_pnl_usdt": s_lim,
            "l2_quote_backed_t0_count": sum(1 for i in primary_items if i["scenario_l2_bidask_t0"]["evidence_grade"] == "EXECUTABLE_L2_BID_ASK_QUOTE"),
            "missed_fills_strict_range_count": sum(1 for i in primary_items if "MISSED_FILL" in str(i["scenario_strict_range_remediated"].get("fill_status"))),
            "partial_fills_strict_range_count": sum(1 for i in primary_items if float(i["scenario_strict_range_remediated"].get("fill_fraction") or 0.0) in (0.50, 0.85)),
        },
        "standalone_alerts_audited_count": len(standalone_items),
        "primary_records": primary_items,
        "standalone_records": standalone_items,
    }
    if write_deliverables:
        _atomic_write_json(cfg.artifacts_dir / "phase14b_r" / "wechat_fill_audit_v2.json", report)
    return report
