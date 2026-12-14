"""Immutable append-only SQLite + JSONL hash-chained prospective paper research ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import format_beijing, format_utc, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.safety import ALLOWED_OPERATION_MODE, assert_safety_contract, assert_workspace_path

GENESIS_HASH = "0" * 64
REQUIRED_TRIGGERS = (
    "prevent_prediction_update",
    "prevent_prediction_delete",
    "prevent_outcome_update",
    "prevent_outcome_delete",
)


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
        if not self.read_only:
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            try:
                conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=30.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only = ON;")
                return conn
            except Exception:
                conn = sqlite3.connect(str(self.db_path), timeout=30.0)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only = ON;")
                return conn
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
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

        with self._connect() as conn:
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

        out_entry = {**payload, "prev_hash": prev_hash, "record_hash": rec_hash}
        with self.pred_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(out_entry, ensure_ascii=False) + "\n")
        return out_entry

    def record_outcome(self, outcome: dict[str, Any]) -> dict[str, Any]:
        """Append immutable outcome reconciliation for a previously frozen prediction."""
        assert_safety_contract()
        pred_id = str(outcome["prediction_id"])
        rec_dt = to_utc(outcome.get("reconciled_at_utc") or utc_now())
        rec_utc = format_utc(rec_dt)
        rec_bj = format_beijing(rec_dt)

        with self._connect() as conn:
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

        out_entry = {**payload, "prev_hash": prev_hash, "record_hash": rec_hash}
        with self.out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(out_entry, ensure_ascii=False) + "\n")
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
        with self._connect() as conn:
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
        with self._connect() as conn:
            items = [dict(r) for r in conn.execute("SELECT * FROM predictions ORDER BY seq_id ASC").fetchall()]
        if exclude_synthetic_test:
            ann_excl = self._load_annotation_excluded_ids()
            items = [r for r in items if not self._is_excluded_prediction(r, ann_excl)]
        return items

    def list_all_outcomes(self, exclude_synthetic_test: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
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

        with self._connect() as conn:
            # 1. Verify all 4 immutability triggers exist
            trig_rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
            present_trigs = {str(r["name"]) for r in trig_rows}
            for req in REQUIRED_TRIGGERS:
                if req not in present_trigs:
                    errors.append(f"missing_immutability_trigger:{req}")

            # 2. Verify predictions hash chain, column parity, and chronological timestamps
            preds = conn.execute("SELECT * FROM predictions ORDER BY seq_id ASC").fetchall()
            prev = GENESIS_HASH
            for row in preds:
                payload = json.loads(row["payload_json"])
                expected = compute_record_hash(payload, prev)
                if row["prev_hash"] != prev:
                    errors.append(f"predictions seq={row['seq_id']} prev_hash mismatch")
                if row["record_hash"] != expected:
                    errors.append(f"predictions seq={row['seq_id']} record_hash tampered")
                if to_utc(str(row["frozen_at_utc"])) >= to_utc(str(row["resolve_after_utc"])):
                    errors.append(f"predictions seq={row['seq_id']} invalid resolve_after_utc")
                errors.extend(self._check_column_parity(row, payload, pred_cols, f"predictions seq={row['seq_id']}"))
                prev = str(row["record_hash"])

            # 3. Verify outcomes via LEFT JOIN (catches orphaned outcomes!), hash chain, parity, maturity
            outs = conn.execute(
                """
                SELECT o.*, p.prediction_id AS parent_pred_id, p.resolve_after_utc
                FROM outcomes o LEFT JOIN predictions p ON o.prediction_id = p.prediction_id
                ORDER BY o.seq_id ASC
                """
            ).fetchall()
            prev_o = GENESIS_HASH
            for row in outs:
                if row["parent_pred_id"] is None:
                    errors.append(f"outcomes seq={row['seq_id']} orphaned prediction_id={row['prediction_id']}")
                payload = json.loads(row["payload_json"])
                expected = compute_record_hash(payload, prev_o)
                if row["prev_hash"] != prev_o:
                    errors.append(f"outcomes seq={row['seq_id']} prev_hash mismatch")
                if row["record_hash"] != expected:
                    errors.append(f"outcomes seq={row['seq_id']} record_hash tampered")
                if row["resolve_after_utc"] is not None and to_utc(str(row["reconciled_at_utc"])) < to_utc(
                    str(row["resolve_after_utc"])
                ):
                    errors.append(f"outcomes seq={row['seq_id']} reconciled before maturity")
                errors.extend(self._check_column_parity(row, payload, out_cols, f"outcomes seq={row['seq_id']}"))
                prev_o = str(row["record_hash"])

        # 4. Full line-by-line JSONL content & hash parity check against SQLite
        for label, jsonl_path, db_rows in (
            ("predictions", self.pred_jsonl, preds),
            ("outcomes", self.out_jsonl, outs),
        ):
            jsonl_records: list[dict[str, Any]] = []
            if jsonl_path.exists():
                with jsonl_path.open("r", encoding="utf-8") as fh:
                    for idx, line in enumerate(fh, start=1):
                        s = line.strip()
                        if not s:
                            continue
                        try:
                            jsonl_records.append(json.loads(s))
                        except json.JSONDecodeError:
                            errors.append(f"{label}_jsonl line {idx} invalid JSON")

            if len(jsonl_records) != len(db_rows):
                errors.append(f"JSONL {label} count ({len(jsonl_records)}) != SQLite count ({len(db_rows)})")
            else:
                for i, (jrec, drow) in enumerate(zip(jsonl_records, db_rows), start=1):
                    j_prev = jrec.get("prev_hash")
                    j_hash = jrec.get("record_hash")
                    j_payload = {k: v for k, v in jrec.items() if k not in ("prev_hash", "record_hash")}
                    if j_prev != drow["prev_hash"] or j_hash != drow["record_hash"]:
                        errors.append(f"JSONL {label} line {i} hash mismatch vs SQLite")
                    elif _canonical_json(j_payload) != str(drow["payload_json"]):
                        errors.append(f"JSONL {label} line {i} payload tampered vs SQLite")

        return {
            "status": "PASS" if not errors else "FAIL",
            "predictions_count": len(preds),
            "outcomes_count": len(outs),
            "chain_head_predictions": prev,
            "chain_head_outcomes": prev_o,
            "errors": errors,
        }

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
