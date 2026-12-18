"""Phase 10A Section 4: Versioned Probability Reporting Contract & Append-Only Historical Correction Annotations.

Strictly separates:
- `p_up`: calibrated probability that maturity_price > entry_price
- `p_down`: 1 - p_up
- `probability_implied_direction`: UP / DOWN / NEUTRAL strictly from p_up
- `best_ev_side`: LONG / SHORT chosen by argmax(net_ev_long, net_ev_short)
- `best_side_probability`: P(best_ev_side) (equals p_up if LONG, p_down if SHORT)
- `actionable_decision`: LONG / SHORT / NO_ACTION

NEVER labels `calibrated_prob` as `p_up`.
NEVER rewrites historical predictions or hashes in `paper_ledger.db` or `prospective_predictions.jsonl`.
Preserves the original 9 historical records (seq 1..9) verbatim and overlays corrections via an
append-only, SHA-256 hash-chained annotation ledger.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

PROBABILITY_CONTRACT_VERSION = "prob_contract_v2"
GENESIS_HASH = "0" * 64


def _canonical_annotation_hash(payload: dict[str, Any], prev_hash: str) -> str:
    raw = json.dumps({"prev_hash": prev_hash, "payload": payload}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_probability_contract(
    p_up: float,
    best_ev_side: str,
    actionable_decision: str,
    legacy_calibrated_prob: float | None = None,
) -> dict[str, Any]:
    """Construct the canonical v2 probability reporting contract explicitly separating p_up from best_side_probability."""
    if not 0 <= float(p_up) <= 1 or (
        legacy_calibrated_prob is not None and not 0 <= float(legacy_calibrated_prob) <= 1
    ):
        raise ValueError("INVALID_PROBABILITY")
    if best_ev_side not in ("LONG", "SHORT") or actionable_decision not in ("LONG", "SHORT", "NO_ACTION"):
        raise ValueError("INVALID_SIDE_OR_ACTION")
    p_up_f = round(max(0.0, min(1.0, float(p_up))), 6)
    p_down_f = round(1.0 - p_up_f, 6)
    if p_up_f > 0.5:
        implied_dir = "UP"
    elif p_up_f < 0.5:
        implied_dir = "DOWN"
    else:
        implied_dir = "NEUTRAL"

    side = "SHORT" if str(best_ev_side).upper() == "SHORT" else "LONG"
    best_side_prob = p_down_f if side == "SHORT" else p_up_f
    contradicts_pup = bool((side == "SHORT" and p_up_f > 0.5) or (side == "LONG" and p_up_f < 0.5))

    legacy_mismatch = False
    if legacy_calibrated_prob is not None:
        legacy_mismatch = abs(float(legacy_calibrated_prob) - best_side_prob) > 0.001

    return {
        "contract_version": PROBABILITY_CONTRACT_VERSION,
        "p_up": p_up_f,
        "p_down": p_down_f,
        "probability_implied_direction": implied_dir,
        "best_ev_side": side,
        "best_side_probability": best_side_prob,
        "actionable_decision": str(actionable_decision),
        "best_ev_side_contradicts_p_up": contradicts_pup,
        "legacy_calibrated_prob_field": round(float(legacy_calibrated_prob), 6) if legacy_calibrated_prob is not None else best_side_prob,
        "legacy_calibrated_prob_meaning": "P(best_ev_side) — NEVER interpret calibrated_prob as p_up",
        "legacy_calibrated_prob_is_not_p_up": True,
        "legacy_mismatch_detected": legacy_mismatch,
    }


class HistoricalCorrectionAnnotationLedger:
    """Append-only SHA-256 hash-chained annotation overlay for legacy V1 predictions (zero historical mutation)."""

    def __init__(self, base_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.base_dir = assert_workspace_path(base_dir)
        self.read_only = bool(read_only)
        if not self.read_only:
            self.base_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_jsonl = self.base_dir / "historical_correction_annotations.jsonl"

    def load_all_entries(self) -> list[dict[str, Any]]:
        if not self.annotations_jsonl.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.annotations_jsonl.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                entries.append(json.loads(s))
        return entries

    def load_by_prediction_id(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for entry in self.load_all_entries():
            pl = entry.get("payload") or {}
            pid = pl.get("target_prediction_id")
            if pid:
                out[str(pid)] = pl
        return out

    def load_excluded_prediction_ids(self) -> set[str]:
        """Return all prediction_ids annotated with exclude_from_live_metrics=True."""
        return {
            str(pl["target_prediction_id"])
            for pl in self.load_by_prediction_id().values()
            if pl.get("exclude_from_live_metrics") and pl.get("target_prediction_id")
        }

    def append_annotation(self, payload: dict[str, Any]) -> dict[str, Any]:
        entries = self.load_all_entries()
        prev_hash = str(entries[-1]["record_hash"]) if entries else GENESIS_HASH
        rec_hash = _canonical_annotation_hash(payload, prev_hash)
        entry = {"prev_hash": prev_hash, "record_hash": rec_hash, "payload": payload}
        with self.annotations_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def ensure_legacy_annotations(self, paper_db_path: Path) -> dict[str, Any]:
        """Idempotently annotate all legacy V1 predictions missing rationale.decision_best_side (seq 1..9)."""
        paper_db_path = assert_workspace_path(paper_db_path)
        if not paper_db_path.is_file():
            return {"status": "NO_PAPER_DB", "annotated_total": 0, "newly_appended": 0}

        existing = self.load_by_prediction_id()
        newly_appended = 0
        legacy_found = 0
        legacy_mismatches = 0
        synthetic_test_found = 0

        # Strictly read-only connection to historical paper_ledger.db!
        with sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=30.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM predictions ORDER BY seq_id ASC").fetchall()

        for row in rows:
            pid = str(row["prediction_id"])
            if str(row["model_version"]) == "v1_test":
                synthetic_test_found += 1
                if pid in existing:
                    continue
                now_iso = utc_now_iso()
                excl_payload = {
                    "annotation_id": f"ann_excl_test_{pid}",
                    "annotation_type": "TEST_CONTAMINATION_EXCLUSION",
                    "contract_version": PROBABILITY_CONTRACT_VERSION,
                    "annotated_at_utc": now_iso,
                    "annotated_at_beijing": format_beijing(now_iso),
                    "target_prediction_id": pid,
                    "target_seq_id": int(row["seq_id"]),
                    "target_frozen_at_utc": str(row["frozen_at_utc"]),
                    "target_symbol": str(row["symbol"]),
                    "target_horizon": str(row["horizon"]),
                    "target_original_record_hash": str(row["record_hash"]),
                    "historical_record_preserved_unmodified": True,
                    "exclude_from_live_metrics": True,
                    "audit_note": (
                        "Synthetic unit-test prediction (model_version='v1_test') leaked during Phase 10A test draft "
                        "before AppConfig override fix. Preserved verbatim in immutable append-only ledger (zero hash rewrites) "
                        "and excluded from live prospective reporting via this append-only annotation."
                    ),
                }
                self.append_annotation(excl_payload)
                newly_appended += 1
                continue

            pl = json.loads(row["payload_json"])
            rat = pl.get("rationale") or {}
            if rat.get("decision_best_side") is not None:
                continue
            legacy_found += 1
            p_up = float(rat.get("p_up_calibrated", row["calibrated_prob"]))
            ev_l = float(rat.get("net_ev_long", 0.0))
            ev_s = float(rat.get("net_ev_short", 0.0))
            derived_best_side = "SHORT" if ev_s > ev_l else "LONG"
            contract = build_probability_contract(
                p_up=p_up,
                best_ev_side=derived_best_side,
                actionable_decision=str(row["direction"]),
                legacy_calibrated_prob=float(row["calibrated_prob"]),
            )
            if contract["legacy_mismatch_detected"]:
                legacy_mismatches += 1

            if pid in existing:
                continue

            now_iso = utc_now_iso()
            ann_payload = {
                "annotation_id": f"ann_legacy_{pid}",
                "annotation_type": "LEGACY_V1_PROBABILITY_CONTRACT_OVERLAY",
                "contract_version": PROBABILITY_CONTRACT_VERSION,
                "annotated_at_utc": now_iso,
                "annotated_at_beijing": format_beijing(now_iso),
                "target_prediction_id": pid,
                "target_seq_id": int(row["seq_id"]),
                "target_frozen_at_utc": str(row["frozen_at_utc"]),
                "target_symbol": str(row["symbol"]),
                "target_horizon": str(row["horizon"]),
                "target_original_record_hash": str(row["record_hash"]),
                "historical_record_preserved_unmodified": True,
                "original_stored_fields": {
                    "direction": str(row["direction"]),
                    "calibrated_prob": float(row["calibrated_prob"]),
                    "rationale_p_up_calibrated": p_up,
                    "rationale_decision_best_side": None,
                    "net_ev_long": ev_l,
                    "net_ev_short": ev_s,
                },
                "corrected_probability_contract": contract,
                "audit_note": (
                    "Pre-fix historical V1 prediction lacked rationale.decision_best_side and stored p_up in calibrated_prob "
                    "even when net_ev_short > net_ev_long. Original ledger row & SHA-256 hash are preserved verbatim; "
                    "versioned reporting readers apply this append-only overlay."
                ),
            }
            self.append_annotation(ann_payload)
            newly_appended += 1

        integ = self.verify_integrity(paper_db_path=paper_db_path)
        return {
            "status": integ["status"],
            "legacy_records_detected": legacy_found,
            "legacy_short_ev_mismatches": legacy_mismatches,
            "synthetic_test_exclusions_detected": synthetic_test_found,
            "annotated_total": integ["annotations_count"],
            "newly_appended": newly_appended,
            "integrity": integ,
        }

    def verify_integrity(self, paper_db_path: Path | None = None) -> dict[str, Any]:
        """Verify append-only SHA-256 hash chain and cross-check target hashes against immutable paper_ledger.db."""
        errors: list[str] = []
        entries = self.load_all_entries()
        expected_prev = GENESIS_HASH
        target_hash_map: dict[str, str] = {}

        if paper_db_path is not None and paper_db_path.is_file():
            conn_p: sqlite3.Connection | None = None
            last_exc: Exception | None = None
            for stage in ("uri_ro", "plain_query_only", "uri_immutable"):
                try:
                    if stage == "uri_ro":
                        conn_p = sqlite3.connect(f"file:{paper_db_path}?mode=ro", uri=True, timeout=30.0)
                    elif stage == "plain_query_only":
                        conn_p = sqlite3.connect(str(paper_db_path), timeout=30.0)
                    else:
                        conn_p = sqlite3.connect(f"file:{paper_db_path}?mode=ro&immutable=1", uri=True, timeout=30.0)
                    conn_p.execute("PRAGMA busy_timeout = 30000;")
                    conn_p.execute("PRAGMA query_only = ON;")
                    conn_p.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
                    break
                except Exception as exc:
                    last_exc = exc
                    if conn_p is not None:
                        try:
                            conn_p.close()
                        except Exception:
                            pass
                        conn_p = None
            if conn_p is None:
                raise last_exc if last_exc is not None else sqlite3.OperationalError(f"Unable to open {paper_db_path}")
            try:
                for pid, rh in conn_p.execute("SELECT prediction_id, record_hash FROM predictions").fetchall():
                    target_hash_map[str(pid)] = str(rh)
            finally:
                conn_p.close()

        for idx, entry in enumerate(entries, start=1):
            if set(entry.keys()) != {"prev_hash", "record_hash", "payload"}:
                errors.append(f"line_{idx}:invalid_envelope_keys")
                continue
            prev_h = str(entry["prev_hash"])
            rec_h = str(entry["record_hash"])
            pl = entry["payload"]
            if prev_h != expected_prev:
                errors.append(f"line_{idx}:broken_prev_hash")
            if _canonical_annotation_hash(pl, prev_h) != rec_h:
                errors.append(f"line_{idx}:hash_tampered")
            if target_hash_map:
                tpid = str(pl.get("target_prediction_id", ""))
                trh = str(pl.get("target_original_record_hash", ""))
                if tpid not in target_hash_map:
                    errors.append(f"line_{idx}:missing_target_prediction:{tpid}")
                elif target_hash_map[tpid] != trh:
                    errors.append(f"line_{idx}:target_ledger_hash_mutated:{tpid}")
            expected_prev = rec_h

        return {
            "status": "PASS" if not errors else "FAIL",
            "annotations_count": len(entries),
            "chain_head": expected_prev,
            "errors": errors,
        }


def normalize_v1_prediction_record(
    pred: dict[str, Any],
    annotations_by_pred_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Versioned reporting compatibility layer returning explicit v2 probability fields for any V1 record."""
    if "payload_json" in pred and isinstance(pred["payload_json"], str):
        pl = json.loads(pred["payload_json"])
    else:
        pl = dict(pred)

    pid = str(pl.get("prediction_id", pred.get("prediction_id", "")))
    ann = (annotations_by_pred_id or {}).get(pid)
    rat = pl.get("rationale") or {}

    if ann and "corrected_probability_contract" in ann:
        contract = dict(ann["corrected_probability_contract"])
        compat_source = "APPEND_ONLY_CORRECTION_ANNOTATION"
    elif isinstance(rat.get("probability_contract"), dict) and rat["probability_contract"].get("contract_version") == PROBABILITY_CONTRACT_VERSION:
        contract = dict(rat["probability_contract"])
        compat_source = "NATIVE_V2"
    else:
        raw_best = rat.get("decision_best_side")
        action_dir = str(pl.get("direction", "NO_ACTION")).upper()
        if raw_best in ("LONG", "SHORT"):
            best_side = str(raw_best)
        elif "net_ev_short" in rat or "net_ev_long" in rat:
            ev_l = float(rat.get("net_ev_long", 0.0))
            ev_s = float(rat.get("net_ev_short", 0.0))
            best_side = "SHORT" if ev_s > ev_l else "LONG"
        elif action_dir in ("LONG", "SHORT"):
            best_side = action_dir
        else:
            best_side = "LONG"

        if "p_up_calibrated" in rat and rat["p_up_calibrated"] is not None:
            p_up = float(rat["p_up_calibrated"])
        elif pl.get("p_up") is not None:
            p_up = float(pl["p_up"])
        else:
            raw_cal = float(pl.get("calibrated_prob", 0.5))
            p_up = (1.0 - raw_cal) if best_side == "SHORT" else raw_cal

        contract = build_probability_contract(
            p_up=p_up,
            best_ev_side=best_side,
            actionable_decision=str(pl.get("direction", "NO_ACTION")),
            legacy_calibrated_prob=float(pl.get("calibrated_prob", p_up)),
        )
        compat_source = "COMPATIBILITY_LAYER_DERIVED"

    return {
        "prediction_id": pid,
        "frozen_at_utc": pl.get("frozen_at_utc"),
        "frozen_at_beijing": pl.get("frozen_at_beijing"),
        "symbol": pl.get("symbol"),
        "horizon": pl.get("horizon"),
        "observed_price_okx": pl.get("observed_price_okx"),
        "verified_price_binance": pl.get("verified_price_binance"),
        "verified_price_bybit": pl.get("verified_price_bybit"),
        "entry_zone_low": pl.get("entry_zone_low"),
        "entry_zone_high": pl.get("entry_zone_high"),
        "invalidation_price": pl.get("invalidation_price"),
        "take_profit_price": pl.get("take_profit_price"),
        "net_ev_after_costs": pl.get("net_ev_after_costs"),
        "external_intel_label_zh": pl.get("external_intel_label_zh"),
        "probability_contract": contract,
        "compatibility_source": compat_source,
        # Explicit flattened v2 reporting keys (NEVER labeling calibrated_prob as p_up!)
        "p_up": contract["p_up"],
        "p_down": contract["p_down"],
        "probability_implied_direction": contract["probability_implied_direction"],
        "best_ev_side": contract["best_ev_side"],
        "best_side_probability": contract["best_side_probability"],
        "actionable_decision": contract["actionable_decision"],
    }


def audit_v1_probability_contract(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Ensure legacy annotations exist and audit 100% of V1 predictions through the compatibility layer."""
    assert_safety_contract()
    cfg = cfg or load_config()
    paper_db = cfg.artifacts_dir / "paper" / "paper_ledger.db"
    ann_dir = assert_workspace_path(cfg.artifacts_dir / "phase10a")
    ann_ledger = HistoricalCorrectionAnnotationLedger(ann_dir)
    ann_res = ann_ledger.ensure_legacy_annotations(paper_db)
    ann_map = ann_ledger.load_by_prediction_id()

    if not paper_db.is_file():
        return {"status": "NO_PAPER_DB", "annotation_ledger": ann_res}

    with sqlite3.connect(f"file:{paper_db}?mode=ro", uri=True, timeout=30.0) as conn:
        conn.row_factory = sqlite3.Row
        all_rows = conn.execute("SELECT * FROM predictions ORDER BY seq_id ASC").fetchall()

    ann_excl_ids = ann_ledger.load_excluded_prediction_ids()
    rows = [
        r
        for r in all_rows
        if str(r["model_version"]) != "v1_test" and str(r["prediction_id"]) not in ann_excl_ids
    ]
    excluded_test_cnt = len(all_rows) - len(rows)
    total = len(rows)
    legacy_annotated = 0
    native_v2 = 0
    compat_derived = 0
    short_best_side_cnt = 0
    contradictions_cnt = 0
    latest_normalized: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        norm = normalize_v1_prediction_record(dict(row), ann_map)
        src = norm["compatibility_source"]
        if src == "APPEND_ONLY_CORRECTION_ANNOTATION":
            legacy_annotated += 1
        elif src == "NATIVE_V2":
            native_v2 += 1
        else:
            compat_derived += 1
        if norm["best_ev_side"] == "SHORT":
            short_best_side_cnt += 1
        if norm["probability_contract"]["best_ev_side_contradicts_p_up"]:
            contradictions_cnt += 1
        if idx >= total - 9:
            latest_normalized.append(norm)

    return {
        "contract_version": PROBABILITY_CONTRACT_VERSION,
        "historical_records_mutated": 0,
        "calibrated_prob_labeled_as_p_up": False,
        "total_predictions_audited": total,
        "excluded_synthetic_test_predictions_count": excluded_test_cnt,
        "compatibility_sources": {
            "APPEND_ONLY_CORRECTION_ANNOTATION": legacy_annotated,
            "NATIVE_V2": native_v2,
            "COMPATIBILITY_LAYER_DERIVED": compat_derived,
        },
        "best_ev_side_short_count": short_best_side_cnt,
        "best_ev_side_contradicts_p_up_count": contradictions_cnt,
        "annotation_ledger": ann_res,
        "latest_9_forecasts_v2": latest_normalized,
    }
