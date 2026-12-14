"""Immutable append-only SQLite + JSONL hash-chained prospective paper research ledger."""

from __future__ import annotations

from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator

from crypto_assistant_v1.config import format_beijing, format_utc, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.safety import ALLOWED_OPERATION_MODE, assert_safety_contract, assert_workspace_path

GENESIS_HASH = "0" * 64
REQUIRED_TRIGGERS = (
    "prevent_prediction_update",
    "prevent_prediction_delete",
    "prevent_outcome_update",
    "prevent_outcome_delete",
)

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


def _get_thread_lock(lock_path: Path) -> threading.RLock:
    key = str(lock_path.resolve())
    with _THREAD_LOCKS_GUARD:
        lk = _THREAD_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _THREAD_LOCKS[key] = lk
        return lk


def _canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_record_hash(payload: dict[str, Any], prev_hash: str) -> str:
    raw = f"{prev_hash}|{_canonical_json(payload)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ProspectivePaperLedger:
    """Append-only, hash-chained, SQLite-trigger-protected prospective paper ledger."""

    def __init__(self, ledger_dir: Path, read_only: bool = False) -> None:
        assert_safety_contract()
        self.ledger_dir = assert_workspace_path(ledger_dir)
        self.read_only = bool(read_only)
        if not self.read_only:
            self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.ledger_dir / "paper_ledger.db"
        self.pred_jsonl = self.ledger_dir / "prospective_predictions.jsonl"
        self.out_jsonl = self.ledger_dir / "prospective_outcomes.jsonl"
        self.lock_path = self.ledger_dir / ".paper_ledger.lock"
        if not self.read_only:
            self._init_db()

    @contextmanager
    def _ledger_lock(self, *, exclusive: bool) -> Iterator[bool]:
        """Cross-process (fcntl.flock) + intra-process (RLock) concurrency guard for atomic SQLite+JSONL access.

        - Writers (`exclusive=True`): acquires thread RLock + cross-process LOCK_EX.
        - Read-only verifiers (`exclusive=False`): NEVER creates or modifies files on disk; if `.paper_ledger.lock`
          exists, opens it read-only (`rb`) and acquires cross-process LOCK_SH so SQLite and JSONL are always
          observed in one consistent atomic snapshot without colliding with active writers.
        """
        if exclusive and self.read_only:
            raise RuntimeError("Cannot acquire exclusive write lock on ProspectivePaperLedger opened with read_only=True")

        tlock = _get_thread_lock(self.lock_path)
        if exclusive:
            with tlock:
                self.ledger_dir.mkdir(parents=True, exist_ok=True)
                with self.lock_path.open("a+b") as fh:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    try:
                        yield True
                    finally:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return

        # Shared read lock (strictly read-only when self.read_only=True)
        with tlock:
            if self.lock_path.is_file():
                try:
                    with self.lock_path.open("rb") as fh:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                        try:
                            yield True
                        finally:
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    return
                except OSError:
                    pass
            elif not self.read_only:
                self.ledger_dir.mkdir(parents=True, exist_ok=True)
                with self.lock_path.open("a+b") as fh:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                    try:
                        yield True
                    finally:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return
            yield False

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            # 3-stage WAL-safe probed read-only open: SQLite defers opening -shm until the first query,
            # so execute an immediate read probe inside each stage to cleanly handle cleanly-checkpointed
            # WAL databases where -shm/-wal have been removed!
            last_exc: Exception | None = None
            for stage in ("uri_ro", "plain_query_only", "uri_immutable"):
                conn: sqlite3.Connection | None = None
                try:
                    if stage == "uri_ro":
                        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=30.0)
                    elif stage == "plain_query_only":
                        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
                    else:
                        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro&immutable=1", uri=True, timeout=30.0)
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA busy_timeout = 30000;")
                    conn.execute("PRAGMA query_only = ON;")
                    conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
                    return conn
                except Exception as exc:
                    last_exc = exc
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
            raise last_exc if last_exc is not None else sqlite3.OperationalError(f"Unable to open {self.db_path}")
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA synchronous = FULL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._ledger_lock(exclusive=True):
            with closing(self._connect()) as conn:
                conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id TEXT UNIQUE NOT NULL,
                    record_type TEXT NOT NULL CHECK(record_type = 'PROSPECTIVE_PAPER_ONLY'),
                    operation_mode TEXT NOT NULL CHECK(operation_mode = 'PAPER_RESEARCH_ONLY'),
                    frozen_at_utc TEXT NOT NULL,
                    frozen_at_beijing TEXT NOT NULL,
                    resolve_after_utc TEXT NOT NULL CHECK(resolve_after_utc > frozen_at_utc),
                    symbol TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_sha256 TEXT NOT NULL,
                    observed_price_okx REAL NOT NULL,
                    verified_price_binance REAL,
                    verified_price_bybit REAL,
                    direction TEXT NOT NULL CHECK(direction IN ('LONG', 'SHORT', 'NO_ACTION')),
                    calibrated_prob REAL NOT NULL,
                    net_ev_after_costs REAL NOT NULL,
                    entry_zone_low REAL NOT NULL,
                    entry_zone_high REAL NOT NULL,
                    invalidation_price REAL NOT NULL,
                    take_profit_price REAL NOT NULL,
                    external_intel_label_zh TEXT NOT NULL,
                    data_quality_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL UNIQUE
                );

                CREATE TRIGGER IF NOT EXISTS prevent_prediction_update
                BEFORE UPDATE ON predictions
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_LEDGER: updating frozen prospective predictions is forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS prevent_prediction_delete
                BEFORE DELETE ON predictions
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_LEDGER: deleting frozen prospective predictions is forbidden');
                END;

                CREATE TABLE IF NOT EXISTS outcomes (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    outcome_id TEXT UNIQUE NOT NULL,
                    prediction_id TEXT UNIQUE NOT NULL REFERENCES predictions(prediction_id),
                    reconciled_at_utc TEXT NOT NULL,
                    reconciled_at_beijing TEXT NOT NULL,
                    exit_price_okx REAL NOT NULL,
                    verified_exit_binance REAL,
                    verified_exit_bybit REAL,
                    cross_exchange_diff_bps REAL,
                    exit_reason TEXT NOT NULL,
                    simulated_gross_return REAL NOT NULL,
                    simulated_net_return REAL NOT NULL,
                    simulated_pnl_usdt_per_10k REAL NOT NULL,
                    directional_correct INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL UNIQUE
                );

                CREATE TRIGGER IF NOT EXISTS prevent_outcome_update
                BEFORE UPDATE ON outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_LEDGER: updating reconciled outcomes is forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS prevent_outcome_delete
                BEFORE DELETE ON outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_LEDGER: deleting reconciled outcomes is forbidden');
                END;
                """
                )

    def _append_jsonl_durable(self, jsonl_path: Path, entry: dict[str, Any]) -> None:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _heal_jsonl_if_prefix(self, conn: sqlite3.Connection) -> None:
        """Crash-recovery under LOCK_EX: if a prior writer crashed strictly between SQLite COMMIT and
        JSONL fsync, append only the missing committed tail rows when existing JSONL is a valid prefix.
        NEVER alters or overwrites existing JSONL lines (preserves tamper detection)."""
        for table, jsonl_path in (("predictions", self.pred_jsonl), ("outcomes", self.out_jsonl)):
            db_rows = conn.execute(
                f"SELECT payload_json, prev_hash, record_hash FROM {table} ORDER BY seq_id ASC"
            ).fetchall()
            if not db_rows:
                continue
            existing_lines: list[dict[str, Any]] = []
            if jsonl_path.is_file():
                try:
                    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
                        s = raw.strip()
                        if s:
                            existing_lines.append(json.loads(s))
                except Exception:
                    return
            if len(existing_lines) >= len(db_rows):
                continue
            # Verify existing lines are an exact hash-matched prefix before healing missing tail
            for jrec, drow in zip(existing_lines, db_rows):
                if jrec.get("prev_hash") != drow["prev_hash"] or jrec.get("record_hash") != drow["record_hash"]:
                    return
            for drow in db_rows[len(existing_lines) :]:
                pl = json.loads(str(drow["payload_json"]))
                self._append_jsonl_durable(
                    jsonl_path,
                    {**pl, "prev_hash": str(drow["prev_hash"]), "record_hash": str(drow["record_hash"])},
                )

    def _last_hash(self, conn: sqlite3.Connection, table: str) -> str:
        row = conn.execute(f"SELECT record_hash FROM {table} ORDER BY seq_id DESC LIMIT 1").fetchone()
        return str(row["record_hash"]) if row else GENESIS_HASH

    def freeze_prediction(
        self,
        record: dict[str, Any],
        allow_backdated: bool = False,
    ) -> dict[str, Any]:
        """Freeze a new prospective prediction BEFORE outcome is known."""
        assert_safety_contract()
        pred_id = record.get("prediction_id") or f"pred_{uuid.uuid4().hex[:16]}"
        frozen_dt = to_utc(record.get("frozen_at_utc") or utc_now())
        resolve_dt = to_utc(record["resolve_after_utc"])
        if resolve_dt <= frozen_dt:
            raise ValueError("resolve_after_utc must be strictly after frozen_at_utc (no retroactive freezing!)")
        if not allow_backdated and frozen_dt < (utc_now() - timedelta(minutes=5)):
            raise ValueError(
                f"Backdated freezing blocked in live mode: frozen_at_utc={format_utc(frozen_dt)}"
            )

        frozen_utc = format_utc(frozen_dt)
        frozen_bj = format_beijing(frozen_dt)
        resolve_utc = format_utc(resolve_dt)

        payload = {
            "prediction_id": pred_id,
            "record_type": "PROSPECTIVE_PAPER_ONLY",
            "operation_mode": ALLOWED_OPERATION_MODE,
            "frozen_at_utc": frozen_utc,
            "frozen_at_beijing": frozen_bj,
            "resolve_after_utc": resolve_utc,
            "symbol": str(record["symbol"]),
            "horizon": str(record["horizon"]),
            "model_version": str(record["model_version"]),
            "model_sha256": str(record["model_sha256"]),
            "observed_price_okx": float(record["observed_price_okx"]),
            "verified_price_binance": (
                float(record["verified_price_binance"]) if record.get("verified_price_binance") is not None else None
            ),
            "verified_price_bybit": (
                float(record["verified_price_bybit"]) if record.get("verified_price_bybit") is not None else None
            ),
            "direction": str(record["direction"]),
            "calibrated_prob": float(record["calibrated_prob"]),
            "net_ev_after_costs": float(record["net_ev_after_costs"]),
            "entry_zone_low": float(record["entry_zone_low"]),
            "entry_zone_high": float(record["entry_zone_high"]),
            "invalidation_price": float(record["invalidation_price"]),
            "take_profit_price": float(record["take_profit_price"]),
            "external_intel_label_zh": str(record.get("external_intel_label_zh") or "UNKNOWN"),
            "data_quality_status": str(record.get("data_quality_status", "PASS")),
            "rationale": record.get("rationale", {}),
            "calibration_evidence": record.get("calibration_evidence", {}),
        }

        with self._ledger_lock(exclusive=True):
            with closing(self._connect()) as conn:
                self._heal_jsonl_if_prefix(conn)
                conn.execute("BEGIN IMMEDIATE")
                try:
                    prev_hash = self._last_hash(conn, "predictions")
                    rec_hash = compute_record_hash(payload, prev_hash)
                    conn.execute(
                        """
                        INSERT INTO predictions (
                            prediction_id, record_type, operation_mode, frozen_at_utc, frozen_at_beijing,
                            resolve_after_utc, symbol, horizon, model_version, model_sha256,
                            observed_price_okx, verified_price_binance, verified_price_bybit,
                            direction, calibrated_prob, net_ev_after_costs,
                            entry_zone_low, entry_zone_high, invalidation_price, take_profit_price,
                            external_intel_label_zh, data_quality_status, payload_json, prev_hash, record_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            payload["prediction_id"],
                            payload["record_type"],
                            payload["operation_mode"],
                            payload["frozen_at_utc"],
                            payload["frozen_at_beijing"],
                            payload["resolve_after_utc"],
                            payload["symbol"],
                            payload["horizon"],
                            payload["model_version"],
                            payload["model_sha256"],
                            payload["observed_price_okx"],
                            payload["verified_price_binance"],
                            payload["verified_price_bybit"],
                            payload["direction"],
                            payload["calibrated_prob"],
                            payload["net_ev_after_costs"],
                            payload["entry_zone_low"],
                            payload["entry_zone_high"],
                            payload["invalidation_price"],
                            payload["take_profit_price"],
                            payload["external_intel_label_zh"],
                            payload["data_quality_status"],
                            _canonical_json(payload),
                            prev_hash,
                            rec_hash,
                        ),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise

            out_entry = {**payload, "prev_hash": prev_hash, "record_hash": rec_hash}
            self._append_jsonl_durable(self.pred_jsonl, out_entry)
            return out_entry

    def record_outcome(self, outcome: dict[str, Any]) -> dict[str, Any]:
        """Append immutable outcome reconciliation for a previously frozen prediction."""
        assert_safety_contract()
        pred_id = str(outcome["prediction_id"])
        rec_dt = to_utc(outcome.get("reconciled_at_utc") or utc_now())
        rec_utc = format_utc(rec_dt)
        rec_bj = format_beijing(rec_dt)

        with self._ledger_lock(exclusive=True):
            with closing(self._connect()) as conn:
                self._heal_jsonl_if_prefix(conn)
                conn.execute("BEGIN IMMEDIATE")
                try:
                    pred = conn.execute(
                        "SELECT frozen_at_utc, resolve_after_utc FROM predictions WHERE prediction_id = ?",
                        (pred_id,),
                    ).fetchone()
                    if pred is None:
                        raise ValueError(f"Cannot reconcile unknown prediction_id: {pred_id}")
                    if rec_dt < to_utc(str(pred["resolve_after_utc"])):
                        raise ValueError(
                            f"Premature reconciliation blocked: {rec_utc} < resolve_after_utc {pred['resolve_after_utc']}"
                        )

                    out_id = outcome.get("outcome_id") or f"out_{uuid.uuid4().hex[:16]}"
                    payload = {
                        "outcome_id": out_id,
                        "prediction_id": pred_id,
                        "reconciled_at_utc": rec_utc,
                        "reconciled_at_beijing": rec_bj,
                        "exit_price_okx": float(outcome["exit_price_okx"]),
                        "maturity_price_okx": (
                            float(outcome["maturity_price_okx"])
                            if outcome.get("maturity_price_okx") is not None
                            else float(outcome["exit_price_okx"])
                        ),
                        "verified_exit_binance": (
                            float(outcome["verified_exit_binance"]) if outcome.get("verified_exit_binance") is not None else None
                        ),
                        "verified_exit_bybit": (
                            float(outcome["verified_exit_bybit"]) if outcome.get("verified_exit_bybit") is not None else None
                        ),
                        "cross_exchange_diff_bps": (
                            float(outcome["cross_exchange_diff_bps"]) if outcome.get("cross_exchange_diff_bps") is not None else None
                        ),
                        "exit_reason": str(outcome["exit_reason"]),
                        "simulated_gross_return": float(outcome["simulated_gross_return"]),
                        "simulated_net_return": float(outcome["simulated_net_return"]),
                        "simulated_pnl_usdt_per_10k": float(outcome["simulated_pnl_usdt_per_10k"]),
                        "directional_correct": int(outcome["directional_correct"]),
                        "notes": outcome.get("notes", ""),
                    }
                    prev_hash = self._last_hash(conn, "outcomes")
                    rec_hash = compute_record_hash(payload, prev_hash)
                    conn.execute(
                        """
                        INSERT INTO outcomes (
                            outcome_id, prediction_id, reconciled_at_utc, reconciled_at_beijing,
                            exit_price_okx, verified_exit_binance, verified_exit_bybit,
                            cross_exchange_diff_bps, exit_reason, simulated_gross_return,
                            simulated_net_return, simulated_pnl_usdt_per_10k, directional_correct,
                            payload_json, prev_hash, record_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            payload["outcome_id"],
                            payload["prediction_id"],
                            payload["reconciled_at_utc"],
                            payload["reconciled_at_beijing"],
                            payload["exit_price_okx"],
                            payload["verified_exit_binance"],
                            payload["verified_exit_bybit"],
                            payload["cross_exchange_diff_bps"],
                            payload["exit_reason"],
                            payload["simulated_gross_return"],
                            payload["simulated_net_return"],
                            payload["simulated_pnl_usdt_per_10k"],
                            payload["directional_correct"],
                            _canonical_json(payload),
                            prev_hash,
                            rec_hash,
                        ),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise

            out_entry = {**payload, "prev_hash": prev_hash, "record_hash": rec_hash}
            self._append_jsonl_durable(self.out_jsonl, out_entry)
            return out_entry

    def _load_annotation_excluded_ids(self) -> set[str]:
        """Read append-only exclusion annotations (if present) without modifying historical records."""
        ann_path = self.ledger_dir.parent / "phase10a" / "historical_correction_annotations.jsonl"
        out: set[str] = set()
        if not ann_path.is_file():
            return out
        try:
            for line in ann_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s:
                    continue
                pl = json.loads(s).get("payload") or {}
                if pl.get("exclude_from_live_metrics") and pl.get("target_prediction_id"):
                    out.add(str(pl["target_prediction_id"]))
        except Exception:
            pass
        return out

    def _is_excluded_prediction(self, row: dict[str, Any], ann_excluded: set[str]) -> bool:
        return str(row.get("model_version", "")) == "v1_test" or str(row.get("prediction_id", "")) in ann_excluded

    def list_unreconciled_matured(
        self,
        as_of_utc: str | None = None,
        exclude_synthetic_test: bool = True,
    ) -> list[dict[str, Any]]:
        now = format_utc(as_of_utc or utc_now())
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT p.* FROM predictions p
                LEFT JOIN outcomes o ON p.prediction_id = o.prediction_id
                WHERE o.prediction_id IS NULL AND p.resolve_after_utc <= ?
                ORDER BY p.seq_id ASC
                """,
                (now,),
            ).fetchall()
            items = [dict(r) for r in rows]
        if exclude_synthetic_test:
            ann_excl = self._load_annotation_excluded_ids()
            items = [r for r in items if not self._is_excluded_prediction(r, ann_excl)]
        return items

    def list_all_predictions(self, exclude_synthetic_test: bool = False) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            items = [dict(r) for r in conn.execute("SELECT * FROM predictions ORDER BY seq_id ASC").fetchall()]
        if exclude_synthetic_test:
            ann_excl = self._load_annotation_excluded_ids()
            items = [r for r in items if not self._is_excluded_prediction(r, ann_excl)]
        return items

    def list_all_outcomes(self, exclude_synthetic_test: bool = False) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            items = [dict(r) for r in conn.execute("SELECT * FROM outcomes ORDER BY seq_id ASC").fetchall()]
        if exclude_synthetic_test:
            ann_excl = self._load_annotation_excluded_ids()
            all_preds = self.list_all_predictions(exclude_synthetic_test=False)
            excl_ids = {p["prediction_id"] for p in all_preds if self._is_excluded_prediction(p, ann_excl)}
            items = [o for o in items if o["prediction_id"] not in excl_ids]
        return items

    @staticmethod
    def _check_column_parity(row: sqlite3.Row, payload: dict[str, Any], cols: tuple[str, ...], label: str) -> list[str]:
        errs: list[str] = []
        for col in cols:
            db_v = row[col]
            pl_v = payload.get(col)
            if isinstance(db_v, float) and isinstance(pl_v, (int, float)):
                if abs(db_v - float(pl_v)) > 1e-9:
                    errs.append(f"{label} column '{col}' mismatch ({db_v} != {pl_v})")
            elif db_v != pl_v:
                errs.append(f"{label} column '{col}' mismatch ({db_v!r} != {pl_v!r})")
        return errs

    def verify_integrity(self) -> dict[str, Any]:
        """Independently verify immutability triggers, SHA-256 chains, SQLite column parity, orphans, and full JSONL parity."""
        errors: list[str] = []
        pred_cols = (
            "prediction_id",
            "record_type",
            "operation_mode",
            "frozen_at_utc",
            "frozen_at_beijing",
            "resolve_after_utc",
            "symbol",
            "horizon",
            "model_version",
            "model_sha256",
            "observed_price_okx",
            "verified_price_binance",
            "verified_price_bybit",
            "direction",
            "calibrated_prob",
            "net_ev_after_costs",
            "entry_zone_low",
            "entry_zone_high",
            "invalidation_price",
            "take_profit_price",
            "external_intel_label_zh",
            "data_quality_status",
        )
        out_cols = (
            "outcome_id",
            "prediction_id",
            "reconciled_at_utc",
            "reconciled_at_beijing",
            "exit_price_okx",
            "verified_exit_binance",
            "verified_exit_bybit",
            "cross_exchange_diff_bps",
            "exit_reason",
            "simulated_gross_return",
            "simulated_net_return",
            "simulated_pnl_usdt_per_10k",
            "directional_correct",
        )

        def _capture_and_verify() -> tuple[dict[str, Any], bool]:
            """Take a single shared-locked SQLite + JSONL snapshot and verify all invariants."""
            local_errors: list[str] = []
            with self._ledger_lock(exclusive=False) as lock_acquired:
                with closing(self._connect()) as conn:
                    trig_rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
                    preds_rows = conn.execute("SELECT * FROM predictions ORDER BY seq_id ASC").fetchall()
                    outs_rows = conn.execute(
                        """
                        SELECT o.*, p.prediction_id AS parent_pred_id, p.resolve_after_utc
                        FROM outcomes o LEFT JOIN predictions p ON o.prediction_id = p.prediction_id
                        ORDER BY o.seq_id ASC
                        """
                    ).fetchall()
                raw_jsonl_texts: dict[str, list[str]] = {}
                for label, jpath in (("predictions", self.pred_jsonl), ("outcomes", self.out_jsonl)):
                    if jpath.exists():
                        raw_jsonl_texts[label] = jpath.read_text(encoding="utf-8").splitlines()
                    else:
                        raw_jsonl_texts[label] = []

            # 1. Verify all 4 immutability triggers exist
            present_trigs = {str(r["name"]) for r in trig_rows}
            for req in REQUIRED_TRIGGERS:
                if req not in present_trigs:
                    local_errors.append(f"missing_immutability_trigger:{req}")

            # 2. Verify predictions hash chain, column parity, and chronological timestamps
            prev_p = GENESIS_HASH
            for row in preds_rows:
                payload = json.loads(row["payload_json"])
                expected = compute_record_hash(payload, prev_p)
                if row["prev_hash"] != prev_p:
                    local_errors.append(f"predictions seq={row['seq_id']} prev_hash mismatch")
                if row["record_hash"] != expected:
                    local_errors.append(f"predictions seq={row['seq_id']} record_hash tampered")
                if to_utc(str(row["frozen_at_utc"])) >= to_utc(str(row["resolve_after_utc"])):
                    local_errors.append(f"predictions seq={row['seq_id']} invalid resolve_after_utc")
                local_errors.extend(self._check_column_parity(row, payload, pred_cols, f"predictions seq={row['seq_id']}"))
                prev_p = str(row["record_hash"])

            # 3. Verify outcomes via LEFT JOIN (catches orphaned outcomes!), hash chain, parity, maturity
            prev_out = GENESIS_HASH
            for row in outs_rows:
                if row["parent_pred_id"] is None:
                    local_errors.append(f"outcomes seq={row['seq_id']} orphaned prediction_id={row['prediction_id']}")
                payload = json.loads(row["payload_json"])
                expected = compute_record_hash(payload, prev_out)
                if row["prev_hash"] != prev_out:
                    local_errors.append(f"outcomes seq={row['seq_id']} prev_hash mismatch")
                if row["record_hash"] != expected:
                    local_errors.append(f"outcomes seq={row['seq_id']} record_hash tampered")
                if row["resolve_after_utc"] is not None and to_utc(str(row["reconciled_at_utc"])) < to_utc(
                    str(row["resolve_after_utc"])
                ):
                    local_errors.append(f"outcomes seq={row['seq_id']} reconciled before maturity")
                local_errors.extend(self._check_column_parity(row, payload, out_cols, f"outcomes seq={row['seq_id']}"))
                prev_out = str(row["record_hash"])

            # 4. Full line-by-line JSONL content & hash parity check against SQLite
            for label, db_rows in (("predictions", preds_rows), ("outcomes", outs_rows)):
                jsonl_records: list[dict[str, Any]] = []
                for idx, line in enumerate(raw_jsonl_texts[label], start=1):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        jsonl_records.append(json.loads(s))
                    except json.JSONDecodeError:
                        local_errors.append(f"{label}_jsonl line {idx} invalid JSON")

                if len(jsonl_records) != len(db_rows):
                    local_errors.append(f"JSONL {label} count ({len(jsonl_records)}) != SQLite count ({len(db_rows)})")
                else:
                    for i, (jrec, drow) in enumerate(zip(jsonl_records, db_rows), start=1):
                        j_prev = jrec.get("prev_hash")
                        j_hash = jrec.get("record_hash")
                        j_payload = {k: v for k, v in jrec.items() if k not in ("prev_hash", "record_hash")}
                        if j_prev != drow["prev_hash"] or j_hash != drow["record_hash"]:
                            local_errors.append(f"JSONL {label} line {i} hash mismatch vs SQLite")
                        elif _canonical_json(j_payload) != str(drow["payload_json"]):
                            local_errors.append(f"JSONL {label} line {i} payload tampered vs SQLite")

            res = {
                "status": "PASS" if not local_errors else "FAIL",
                "predictions_count": len(preds_rows),
                "outcomes_count": len(outs_rows),
                "chain_head_predictions": prev_p,
                "chain_head_outcomes": prev_out,
                "shared_lock_acquired": bool(lock_acquired),
                "errors": local_errors,
            }
            return res, bool(lock_acquired)

        result, lock_used = _capture_and_verify()
        # Fallback retry ONLY if lockfile did not exist yet (legacy read-only dir) and error is pure count-skew race
        if (
            not lock_used
            and result["status"] == "FAIL"
            and result["errors"]
            and all("!= SQLite count" in e for e in result["errors"])
        ):
            for _ in range(2):
                time.sleep(0.15)
                result, _ = _capture_and_verify()
                if result["status"] == "PASS":
                    break
        return result

    def summarize_prospective_performance(self) -> dict[str, Any]:
        """Summarize strictly prospective paper performance (excluding annotated synthetic test rows)."""
        all_preds = self.list_all_predictions(exclude_synthetic_test=False)
        all_outs = self.list_all_outcomes(exclude_synthetic_test=False)
        ann_excl = self._load_annotation_excluded_ids()
        excluded_pred_ids = {p["prediction_id"] for p in all_preds if self._is_excluded_prediction(p, ann_excl)}
        preds = [p for p in all_preds if p["prediction_id"] not in excluded_pred_ids]
        outs = [o for o in all_outs if o["prediction_id"] not in excluded_pred_ids]
        excluded_outs_cnt = len(all_outs) - len(outs)
        out_by_pred = {o["prediction_id"]: o for o in outs}

        actionable_preds = [p for p in preds if p["direction"] in ("LONG", "SHORT")]
        reconciled_actionable = [out_by_pred[p["prediction_id"]] for p in actionable_preds if p["prediction_id"] in out_by_pred]
        reconciled_all = outs

        net_pnl_sum = sum(float(o["simulated_pnl_usdt_per_10k"]) for o in reconciled_actionable)
        wins = sum(1 for o in reconciled_actionable if float(o["simulated_net_return"]) > 0)
        dir_correct = sum(int(o["directional_correct"]) for o in reconciled_all)

        return {
            "record_scope": "PROSPECTIVE_PAPER_ONLY_SEPARATE_FROM_BACKTEST",
            "total_frozen_predictions": len(preds),
            "actionable_predictions": len(actionable_preds),
            "no_action_predictions": len(preds) - len(actionable_preds),
            "reconciled_total": len(reconciled_all),
            "reconciled_actionable": len(reconciled_actionable),
            "pending_maturity": len(preds) - len(reconciled_all),
            "excluded_synthetic_test_predictions": len(excluded_pred_ids),
            "excluded_synthetic_test_outcomes": excluded_outs_cnt,
            "prospective_directional_accuracy_pct": (
                round(dir_correct / len(reconciled_all) * 100.0, 2) if reconciled_all else None
            ),
            "prospective_actionable_win_rate_pct": (
                round(wins / len(reconciled_actionable) * 100.0, 2) if reconciled_actionable else None
            ),
            "prospective_cumulative_pnl_per_10k_usdt": round(net_pnl_sum, 2),
            "sufficient_evidence_to_prove_profitability": False,
        }
