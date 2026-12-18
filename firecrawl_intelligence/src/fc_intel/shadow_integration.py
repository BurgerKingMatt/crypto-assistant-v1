"""Read-only Crypto Assistant signal comparison & append-only hash-chained shadow research ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from .quality import format_utc, parse_to_utc, utc_now
from .safety import MODULE_ROOT, assert_isolated_write_path, assert_safety_contract

GENESIS_HASH = "GENESIS_FIRECRAWL_SHADOW_RESEARCH_V1"


def read_crypto_assistant_signals_readonly(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read BTC, ETH, SOL research signals strictly read-only without mutating any production file."""
    ro_paths = cfg.get("readonly_crypto_assistant_paths", {})
    sig_rel = ro_paths.get("signals_json", "../artifacts/latest/CRYPTO_SIGNALS.json")
    reg_rel = ro_paths.get("regime_json", "../artifacts/latest/MARKET_REGIME.json")

    sig_path = (MODULE_ROOT / sig_rel).resolve()
    reg_path = (MODULE_ROOT / reg_rel).resolve()

    out: dict[str, Any] = {
        "available": False,
        "signals_generated_at_utc": None,
        "market_regime_primary": "UNKNOWN",
        "assets": {},
    }
    if not sig_path.is_file():
        return out

    with sig_path.open("rb") as fh:
        sig_doc = json.loads(fh.read().decode("utf-8"))

    reg_doc: dict[str, Any] = {}
    if reg_path.is_file():
        try:
            with reg_path.open("rb") as fh:
                reg_doc = json.loads(fh.read().decode("utf-8"))
        except Exception:
            reg_doc = {}

    out["available"] = True
    out["signals_generated_at_utc"] = sig_doc.get("generated_at_utc")
    out["market_regime_primary"] = sig_doc.get("market_regime_primary") or reg_doc.get("primary_regime") or "UNKNOWN"

    for item in sig_doc.get("signals") or []:
        inst = str(item.get("instrument") or "")
        base = inst.split("-")[0]
        if base not in ("BTC", "ETH", "SOL"):
            continue

        primary_action = str(item.get("action") or "NO_ACTION").upper()
        incumbent_meta = item.get("incumbent_lifecycle_meta") or {}
        incumbent_side = incumbent_meta.get("original_side")

        # Determine effective unified & underlying V1 model directional bias read-only
        model_dir = "NEUTRAL"
        direction_source = f"primary:{primary_action}"
        if "LONG" in primary_action and "CLOSE" not in primary_action:
            model_dir = "LONG"
        elif "SHORT" in primary_action and "CLOSE" not in primary_action:
            model_dir = "SHORT"
        elif incumbent_side in ("LONG", "SHORT"):
            model_dir = str(incumbent_side)
            direction_source = f"incumbent_active:{incumbent_side}"
        else:
            # Inspect non-expired or 12h/4h contributing V1 model candidates for directional comparison
            cands = item.get("contributing_candidates") or []
            dirs = [
                str(c.get("action") or "").upper()
                for c in cands
                if str(c.get("action") or "").upper() in ("LONG", "SHORT")
            ]
            if dirs and all(d == "LONG" for d in dirs):
                model_dir = "LONG"
                direction_source = "v1_contributing_consensus:LONG"
            elif dirs and all(d == "SHORT" for d in dirs):
                model_dir = "SHORT"
                direction_source = "v1_contributing_consensus:SHORT"

        out["assets"][base] = {
            "instrument": inst,
            "primary_action": primary_action,
            "effective_model_direction": model_dir,
            "direction_source": direction_source,
            "observed_price": item.get("observed_price"),
            "market_regime": item.get("market_regime"),
            "risk_level": item.get("risk_level"),
            "owner_strategy_id": item.get("owner_strategy_id"),
        }
    return out


def compare_intelligence_with_models(
    analysis_result: dict[str, Any],
    crypto_signals: dict[str, Any],
    max_signal_staleness_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Compare external intelligence against BTC, ETH, SOL model directions & evaluate zero-leverage filter shadow rules."""
    now_dt = utc_now()
    events = [
        e for e in (analysis_result.get("events") or [])
        if not e.get("calendar_schedule_snapshot") and not e.get("prompt_injection_detected")
    ]
    cross_summary = analysis_result.get("cross_market_summary") or {}
    risk_flags = list(cross_summary.get("risk_flags") or [])

    sig_gen_dt = parse_to_utc(crypto_signals.get("signals_generated_at_utc"))
    signals_fresh = bool(crypto_signals.get("available") and sig_gen_dt and 0 <= (now_dt - sig_gen_dt).total_seconds() <= max_signal_staleness_seconds)

    comparisons: dict[str, Any] = {}
    for asset in ("BTC", "ETH", "SOL"):
        a_sig = (crypto_signals.get("assets") or {}).get(asset) or {}
        model_dir = str(a_sig.get("effective_model_direction") or "UNKNOWN")
        obs_px = a_sig.get("observed_price")

        asset_events = [e for e in events if asset in (e.get("affected_assets") or [])]
        bull_cnt = sum(1 for e in asset_events if e["interpretation"] == "BULLISH" and e["cross_source_verified"])
        bear_cnt = sum(1 for e in asset_events if e["interpretation"] == "BEARISH" and e["cross_source_verified"])
        high_risk_events = [e["event_id"] for e in asset_events if e["risk_severity"] in ("HIGH", "CRITICAL") and e["cross_source_verified"]]

        if not asset_events or not signals_fresh or model_dir not in ("LONG","SHORT","NEUTRAL"):
            intel_dir = "MISSING_OR_STALE"
            alignment = "MISSING_OR_STALE_INTELLIGENCE"
        else:
            if bull_cnt > 0 and bear_cnt == 0:
                intel_dir = "BULLISH"
            elif bear_cnt > 0 and bull_cnt == 0:
                intel_dir = "BEARISH"
            elif bull_cnt > 0 and bear_cnt > 0:
                intel_dir = "CONFLICTING_MIXED"
            else:
                intel_dir = "NEUTRAL"

            if intel_dir in ("NEUTRAL", "CONFLICTING_MIXED"):
                alignment = "NEUTRAL_INTELLIGENCE"
            elif model_dir == "NEUTRAL":
                alignment = "NEUTRAL_MODEL_WITH_" + intel_dir + "_INTEL"
            elif (model_dir == "LONG" and intel_dir == "BULLISH") or (model_dir == "SHORT" and intel_dir == "BEARISH"):
                alignment = "AGREEMENT"
            else:
                alignment = "CONFLICT"

        potential_market_risk = bool(
            high_risk_events
            or risk_flags
            or a_sig.get("market_regime") == "HIGH_VOLATILITY"
            or alignment == "CONFLICT"
        )

        # Zero-leverage research shadow hypothesis (strictly prospective observation, zero execution impact):
        # Test whether vetoing unleveraged LONG signals during verified BEARISH/HIGH-RISK intelligence reduces drawdown.
        zero_lev_shadow_action = (
            "SHADOW_VETO_LONG_TO_CASH"
            if (model_dir == "LONG" and (intel_dir == "BEARISH" or bool(high_risk_events)))
            else f"SHADOW_HOLD_{model_dir}"
        )

        if intel_dir=="MISSING_OR_STALE":
            zero_lev_shadow_action="UNAVAILABLE"
        comparisons[asset] = {
            "asset": asset,
            "model_direction": model_dir,
            "model_direction_source": a_sig.get("direction_source"),
            "primary_action": a_sig.get("primary_action"),
            "observed_price": obs_px,
            "intelligence_direction": intel_dir,
            "alignment_classification": alignment,
            "potential_market_risk": potential_market_risk,
            "risk_reasons": high_risk_events + risk_flags,
            "fresh_relevant_events_count": len(asset_events),
            "verified_bullish_count": bull_cnt,
            "verified_bearish_count": bear_cnt,
            "zero_leverage_shadow_hypothesis": zero_lev_shadow_action,
        }

    return {
        "compared_at_utc": format_utc(now_dt),
        "crypto_signals_fresh": signals_fresh,
        "market_regime_primary": crypto_signals.get("market_regime_primary"),
        "comparisons": comparisons,
        "profitability_improvement_proven": False,
        "research_note": "Prospective zero-leverage shadow observation only; profitability improvement is NOT proven.",
    }


class ShadowResearchLedger:
    """Immutable append-only hash-chained SQLite ledger isolated inside firecrawl_intelligence/data/ledger/."""

    def __init__(self, db_path: Path | None = None) -> None:
        assert_safety_contract()
        self.db_path = assert_isolated_write_path(
            db_path or (MODULE_ROOT / "data" / "ledger" / "firecrawl_shadow_research_ledger.db")
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS shadow_comparison_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at_utc TEXT NOT NULL,
                    cycle_id TEXT NOT NULL,
                    btc_alignment TEXT NOT NULL,
                    eth_alignment TEXT NOT NULL,
                    sol_alignment TEXT NOT NULL,
                    potential_risk_flag INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL UNIQUE
                );
                CREATE TRIGGER IF NOT EXISTS trg_shadow_no_update
                BEFORE UPDATE ON shadow_comparison_events
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_SHADOW_LEDGER_UPDATE_FORBIDDEN');
                END;
                CREATE TRIGGER IF NOT EXISTS trg_shadow_no_delete
                BEFORE DELETE ON shadow_comparison_events
                BEGIN
                    SELECT RAISE(ABORT, 'IMMUTABLE_SHADOW_LEDGER_DELETE_FORBIDDEN');
                END;
                """
            )
            con.commit()
        finally:
            con.close()

    def append_comparison(self, cycle_id: str, comparison_doc: dict[str, Any]) -> dict[str, Any]:
        rec_at = comparison_doc["compared_at_utc"]
        comps = comparison_doc["comparisons"]
        btc_a = comps["BTC"]["alignment_classification"]
        eth_a = comps["ETH"]["alignment_classification"]
        sol_a = comps["SOL"]["alignment_classification"]
        risk_i = 1 if any(comps[k]["potential_market_risk"] for k in ("BTC", "ETH", "SOL")) else 0
        payload_s = json.dumps(comparison_doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT record_hash FROM shadow_comparison_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_h = str(row[0]) if row else GENESIS_HASH
            raw_chain = f"{prev_h}|{rec_at}|{cycle_id}|{btc_a}|{eth_a}|{sol_a}|{risk_i}|{payload_s}"
            rec_h = hashlib.sha256(raw_chain.encode("utf-8")).hexdigest()
            cur = con.execute(
                """
                INSERT INTO shadow_comparison_events (
                    recorded_at_utc, cycle_id, btc_alignment, eth_alignment, sol_alignment,
                    potential_risk_flag, payload_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (rec_at, cycle_id, btc_a, eth_a, sol_a, risk_i, payload_s, prev_h, rec_h),
            )
            con.commit()
            return {"seq_id": cur.lastrowid, "prev_hash": prev_h, "record_hash": rec_h}
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def verify_integrity(self) -> dict[str, Any]:
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT seq_id, recorded_at_utc, cycle_id, btc_alignment, eth_alignment, sol_alignment,
                       potential_risk_flag, payload_json, prev_hash, record_hash
                FROM shadow_comparison_events ORDER BY seq_id ASC
                """
            ).fetchall()
            trgs = {
                r[0]
                for r in con.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
            }
            prev_h = GENESIS_HASH
            for expected,r in enumerate(rows,1):
                seq_id, rec_at, cid, ba, ea, sa, rf, pj, ph, rh = r
                raw = f"{prev_h}|{rec_at}|{cid}|{ba}|{ea}|{sa}|{rf}|{pj}"
                calc = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                if seq_id!=expected or ph != prev_h or calc != rh:
                    return {"status": "FAIL", "failed_seq_id": seq_id}
                prev_h = rh
            triggers_ok = {"trg_shadow_no_update", "trg_shadow_no_delete"} <= trgs
            return {
                "status": "PASS" if triggers_ok else "FAIL_MISSING_TRIGGERS",
                "entries_verified": len(rows),
                "immutability_triggers_verified": triggers_ok,
                "tip_hash": prev_h,
            }
        finally:
            con.close()
