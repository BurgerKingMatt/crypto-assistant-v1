"""Phase 12 Sections 6, 7 & 9: Unified Actionable Trading Research Signal Engine,
Isolated Immutable Phase 12 Prospective Paper Ledger, and Real-Time `artifacts/latest/` Reporting.

Strict contracts:
- Supported universe: BTC-USDT, ETH-USDT, SOL-USDT (OKX).
- Merges live `ohlcv_live` from `data/phase9/microstructure_stream.db` onto historical parquets.
- Reads live open paper positions via `decision LIKE 'ADMITTED%'` and Phase 10 cohorts via
  `cohort_simulated_trades` JOIN `cohort_forecasts` (`data_status = 'READY'`).
- NEVER fabricates missing probabilities, targets, stops, or expected net returns (`None` on rule strategies
  and `None` at top level whenever `NO_ACTION` / `CLOSE` / `UNKNOWN` / conflict).
- Atomic writes (`temp + os.replace`) for all `artifacts/latest/*` files.
- `official_executable_recommendation` is ALWAYS `False`; every signal is explicitly `PAPER_RESEARCH_ONLY`.
- Isolated SQLite ledger (`artifacts/phase12/phase12_paper_ledger.db`) has DB-level `BEFORE UPDATE`/`BEFORE DELETE`
  immutability triggers, full-column SHA-256 hash chaining (including `recorded_at_beijing`), fail-closed
  missing-DB check when preregistered, and 3-stage WAL-safe read-only probe fallback.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1 import integrity18 as i18
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import (
    _open_sqlite_readonly_wal_safe,
    evaluate_live_market_regime,
    load_live_ohlcv_merged,
)
from crypto_assistant_v1.phase13bc.recommendation_lifecycle import (
    WeChatRecommendationProspectiveLedger,
    classify_notification_severity,
    make_immutable_recommendation_id,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

SUPPORTED_INSTRUMENTS: tuple[str, ...] = ("BTC-USDT", "ETH-USDT", "SOL-USDT")

PHASE13BC_SELECTION_POLICY_ID = "POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05"
EXCLUDED_FROM_PRIMARY_UNIFIED: frozenset[str] = frozenset(
    {
        "COHORT_A_SHORT_SQUEEZE_CONT",
        "COHORT_B_SHORT_SQUEEZE_EXHAUST",
        "COHORT_C_LONG_LIQ_CASCADE_EXHAUST",
        "COHORT_E_BREAKOUT_RETEST",
        "COHORT_F_RESISTANCE_REJECTION",
        "COHORT_G_PERSISTENT_OB_IMBALANCE",
        "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
        "PHASE10_ALL_COHORTS",
        "P12_REGIME_BEAR_DONCHIAN_SHORT_1X",
    }
)


def _selection_priority_and_eligibility(strategy_id: str, market_regime: str, action: str) -> tuple[bool, int, str]:
    """Enforce frozen Phase 13BC Profitability-Driven Selection Contract (`POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05`).
    100% parity with `CRYPTO_PHASE13BC_MODEL_SELECTION_CONTRACT.json`:
      - TIER 1 (100): `P13B_H_VOL_BREAKOUT_BOTH_4H` in {BULL_TREND, BEAR_TREND, SIDEWAYS}
      - TIER 2 (85):  `P12_REGIME_BULL_QUATTRO_MULTI_1X` in {BULL_TREND} LONG only
      - TIER 3 (75):  `P12_UNCOND_QUATTRO_MULTI_1X` in {BULL_TREND, SIDEWAYS} LONG only
      - TIER 4 (65):  `V1_12H_SHORT` in {BEAR_TREND, HIGH_VOLATILITY, SIDEWAYS} SHORT only
      - TIER 5 (45):  `COHORT_D_SPOT_PERP_DIVERGENCE` (alias `COHORT_D`) in {SIDEWAYS, BEAR_TREND, BULL_TREND} (excluded in HIGH_VOLATILITY)
    ALL other cohorts & uncontracted V1 sub-models are strictly excluded from PRIMARY_UNIFIED_RECOMMENDATION.
    """
    sid = str(strategy_id or "").upper()
    reg = str(market_regime or "UNKNOWN").upper()
    act = str(action or "NO_ACTION").upper()
    if sid in EXCLUDED_FROM_PRIMARY_UNIFIED:
        return False, 0, "excluded_unqualified_or_losing_cohort"
    if reg == "UNKNOWN":
        return False, 0, "unknown_regime_fail_closed"
    if sid == "P13B_H_VOL_BREAKOUT_BOTH_4H":
        if reg == "HIGH_VOLATILITY":
            return False, 0, "p13b_h_gated_off_in_high_volatility"
        return True, 100, "tier1_p13b_h_all_regime_breakout"
    if sid == "P12_REGIME_BULL_QUATTRO_MULTI_1X":
        if reg != "BULL_TREND" or act != "LONG":
            return False, 0, "bull_quattro_requires_bull_trend_long"
        return True, 85, "tier2_p12_bull_quattro"
    if sid == "P12_UNCOND_QUATTRO_MULTI_1X":
        if reg not in ("BULL_TREND", "SIDEWAYS") or act != "LONG":
            return False, 0, "uncond_quattro_gated_in_bear_or_hv"
        return True, 75, "tier3_p12_uncond_quattro"
    if sid == "V1_12H_SHORT":
        if reg not in ("BEAR_TREND", "HIGH_VOLATILITY", "SIDEWAYS") or act != "SHORT":
            return False, 0, "v1_12h_short_restricted_to_bear_hv_sideways_short"
        return True, 65, "tier4_v1_12h_short_positive_ev"
    if sid in ("COHORT_D_SPOT_PERP_DIVERGENCE", "COHORT_D"):
        if reg not in ("SIDEWAYS", "BEAR_TREND", "BULL_TREND"):
            return False, 0, "cohort_d_excluded_in_high_volatility"
        return True, 45, "tier5_cohort_d_positive_ev"
    return False, 0, "excluded_not_in_policy5_allowlist"


def _infer_signal_origin(source_family: str, strategy_id: str) -> str:
    sf = str(source_family or "").upper()
    sid = str(strategy_id or "").upper()
    if sf == "PHASE13B_ALL_REGIME_CHALLENGER" or sid.startswith("P13B_"):
        return "NEW_PHASE13B_CHALLENGER"
    if sf == "PHASE13A_PROFITABLE_CANDIDATE" or sid in (
        "P12_UNCOND_TRADELAB_TSMOM_1X",
        "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X",
        "P12_UNCOND_QUATTRO_MULTI_1X",
        "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "P12_ADAPTIVE_NESTED_WF_STAT_1X",
    ):
        return "HISTORICAL_PROFITABLE_CANDIDATE"
    return "EXISTING_BASELINE"

PHASE12_PREREGISTERED_STRATEGIES: list[dict[str, Any]] = [
    {
        "strategy_id": "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X",
        "regime_classifier_id": "REGIME_DET_V1",
        "portfolio_type": "SPOT",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "BULL_TREND": {"exposure_x": 1.0},
            "SIDEWAYS": {"exposure_x": 1.0},
            "HIGH_VOLATILITY": {"exposure_x": 0.5},
            "BEAR_TREND": {"exposure_x": 0.0},
            "UNKNOWN": {"exposure_x": 0.0},
            "assets": ["BTC", "ETH", "BNB", "SOL", "ADA", "XRP", "DOGE"],
            "lookbacks": [28, 60],
            "sma_period": 200,
            "rebalance_freq": "MS",
        },
        "validation_status": "PAPER_RESEARCH_ONLY_PROSPECTIVE_OBSERVING",
    },
    {
        "strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "regime_classifier_id": "REGIME_DET_V1",
        "portfolio_type": "PERPETUAL_FUTURES",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "allowed_regimes": ["BULL_TREND"],
            "symbols": ["BTC", "ETH", "SOL"],
            "timeframe": "4h",
            "entry_len": 20,
            "exit_len": 10,
            "daily_ema_len": 200,
            "hard_stop_pct": 0.05,
        },
        "validation_status": "PAPER_RESEARCH_ONLY_PROSPECTIVE_OBSERVING",
    },
    {
        "strategy_id": "P12_REGIME_BEAR_DONCHIAN_SHORT_1X",
        "regime_classifier_id": "REGIME_DET_V1",
        "portfolio_type": "PERPETUAL_FUTURES",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "allowed_regimes": ["BEAR_TREND"],
            "symbols": ["BTC", "ETH", "SOL"],
            "timeframe": "4h",
            "entry_len": 20,
            "exit_len": 10,
            "daily_ema_len": 200,
            "hard_stop_pct": 0.05,
        },
        "validation_status": "PAPER_RESEARCH_ONLY_PROSPECTIVE_OBSERVING",
    },
    {
        "strategy_id": "P12_ADAPTIVE_DET_V1_1X",
        "regime_classifier_id": "REGIME_DET_V1",
        "portfolio_type": "ADAPTIVE_MULTI_REGIME_1X",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "BULL_TREND": {"sleeve": "TRADELAB_OR_QUATTRO_LONG", "exposure_x": 1.0, "stop_loss_pct": 0.05},
            "BEAR_TREND": {"sleeve": "P12_DONCHIAN_SHORT_4H", "exposure_x": 1.0, "stop_loss_pct": 0.05},
            "SIDEWAYS": {"sleeve": "CASH_WAIT", "exposure_x": 0.0},
            "HIGH_VOLATILITY": {"sleeve": "CASH_RISK_OFF", "exposure_x": 0.0},
            "UNKNOWN": {"sleeve": "NO_ACTION", "exposure_x": 0.0},
        },
        "validation_status": "PAPER_RESEARCH_ONLY_PROSPECTIVE_OBSERVING",
    },
]


def _atomic_write_text(path: Path, content: str) -> None:
    """Write file atomically via temp file + `os.replace` to prevent partial concurrent reads."""
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


class Phase12ProspectiveLedger:
    """Append-only full-column SHA-256 hash-chained SQLite ledger for Phase 12 regime & unified research signals."""

    def __init__(self, phase12_dir: Path, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase12_dir = assert_workspace_path(phase12_dir)
        self.read_only = bool(read_only)
        self.db_path = self.phase12_dir / "phase12_paper_ledger.db"
        if not self.read_only:
            self.phase12_dir.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only and self.db_path.exists():
            con = _open_sqlite_readonly_wal_safe(self.db_path)
            if con is None:
                raise sqlite3.OperationalError(f"Unable to open {self.db_path} read-only")
            return con
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=15000;")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS phase12_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    strategy_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    market_regime TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    signal_ts_utc TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    recorded_at_beijing TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_p12_inst_ts ON phase12_events(instrument, strategy_id, signal_ts_utc)"
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_phase12_events_no_update
                BEFORE UPDATE ON phase12_events
                BEGIN
                    SELECT RAISE(ABORT, 'phase12_events is append-only immutable');
                END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_phase12_events_no_delete
                BEFORE DELETE ON phase12_events
                BEGIN
                    SELECT RAISE(ABORT, 'phase12_events is append-only immutable');
                END;
                """
            )
            con.commit()
        finally:
            con.close()

    @staticmethod
    def _compute_hash(
        prev_hash: str,
        event_id: str,
        strategy_id: str,
        instrument: str,
        market_regime: str,
        event_type: str,
        signal_ts_utc: str,
        recorded_at_utc: str,
        recorded_at_beijing: str,
        payload_json: str,
    ) -> str:
        raw = f"{prev_hash}|{event_id}|{strategy_id}|{instrument}|{market_regime}|{event_type}|{signal_ts_utc}|{recorded_at_utc}|{recorded_at_beijing}|{payload_json}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def append_event(
        self,
        *,
        event_id: str,
        strategy_id: str,
        instrument: str,
        market_regime: str,
        event_type: str,
        signal_ts_utc: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self.read_only:
            raise RuntimeError("Cannot append to read-only Phase12ProspectiveLedger")
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        now_utc = utc_now_iso()
        now_bj = format_beijing(now_utc)

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            existing = con.execute("SELECT seq_id, record_hash FROM phase12_events WHERE event_id = ?", (event_id,)).fetchone()
            if existing:
                con.rollback()
                return {"status": "DUPLICATE_IGNORED", "seq_id": int(existing[0]), "record_hash": str(existing[1])}
            last = con.execute("SELECT record_hash FROM phase12_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_hash = str(last[0]) if last else "GENESIS_PHASE12"
            rec_hash = self._compute_hash(
                prev_hash, event_id, strategy_id, instrument, market_regime, event_type, signal_ts_utc, now_utc, now_bj, payload_json
            )
            cur = con.execute(
                """
                INSERT INTO phase12_events (
                    event_id, strategy_id, instrument, market_regime, event_type,
                    signal_ts_utc, recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    strategy_id,
                    instrument,
                    market_regime,
                    event_type,
                    signal_ts_utc,
                    now_utc,
                    now_bj,
                    payload_json,
                    prev_hash,
                    rec_hash,
                ),
            )
            seq_id = int(cur.lastrowid)
            con.commit()
            return {"status": "APPENDED", "seq_id": seq_id, "record_hash": rec_hash}
        finally:
            con.close()

    def verify_integrity(self) -> dict[str, Any]:
        prereg_exists = (self.phase12_dir / "phase12_preregistered_strategies.json").is_file()
        if not self.db_path.is_file():
            # Fail closed if Phase 12 has been preregistered yet the ledger file is missing!
            return {
                "status": "FAIL" if prereg_exists else "PASS",
                "events_checked": 0,
                "immutability_triggers_verified": False,
                "note": "missing_ledger_after_preregistration" if prereg_exists else "not_yet_initialized",
            }
        con = self._connect()
        try:
            triggers = {
                str(r[0])
                for r in con.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='phase12_events'").fetchall()
            }
            triggers_ok = {"trg_phase12_events_no_update", "trg_phase12_events_no_delete"}.issubset(triggers)
            rows = con.execute(
                """
                SELECT seq_id, event_id, strategy_id, instrument, market_regime, event_type,
                       signal_ts_utc, recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                FROM phase12_events ORDER BY seq_id ASC
                """
            ).fetchall()
        finally:
            con.close()

        expected_prev = "GENESIS_PHASE12"
        for seq_id, ev_id, sid, inst, mreg, etype, sig_ts, rec_ts, rec_bj, pjson, prev_h, rec_h in rows:
            if prev_h != expected_prev:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            calc = self._compute_hash(prev_h, ev_id, sid, inst, mreg, etype, sig_ts, rec_ts, rec_bj, pjson)
            if calc != rec_h:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            expected_prev = rec_h
        return {
            "status": "PASS" if triggers_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": triggers_ok,
            "tip_hash": expected_prev,
        }

    def list_recent_events(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT seq_id, event_id, strategy_id, instrument, market_regime, event_type,
                       signal_ts_utc, recorded_at_utc, payload_json, record_hash
                FROM phase12_events ORDER BY seq_id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        finally:
            con.close()
        return [
            {
                "seq_id": int(r[0]),
                "event_id": str(r[1]),
                "strategy_id": str(r[2]),
                "instrument": str(r[3]),
                "market_regime": str(r[4]),
                "event_type": str(r[5]),
                "signal_ts_utc": str(r[6]),
                "recorded_at_utc": str(r[7]),
                "payload": json.loads(r[8]),
                "record_hash": str(r[9]),
            }
            for r in rows
        ]


def ensure_phase12_preregistration(cfg: AppConfig | None = None, *, force_rewrite: bool = False) -> dict[str, Any]:
    """Write idempotent frozen Phase 12 preregistration manifest before prospective execution."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    p12_dir = assert_workspace_path(cfg.artifacts_dir / "phase12")
    p12_dir.mkdir(parents=True, exist_ok=True)
    path = p12_dir / "phase12_preregistered_strategies.json"
    if path.is_file() and not force_rewrite:
        return json.loads(path.read_text(encoding="utf-8"))

    now_u = utc_now_iso()
    manifest = {
        "phase": "PHASE_12_PREREGISTERED_REGIME_STRATEGIES",
        "preregistered_at_utc": now_u,
        "preregistered_at_beijing": format_beijing(now_u),
        "safety_contract": safety,
        "isolation_guarantee": "Phase 12 prospective events & isolated 10,000 USDT / 1x paper portfolios reside strictly in artifacts/phase12/phase12_paper_ledger.db; zero writes or contamination to V1, Phase 10, Phase 10B, or Phase 11 ledgers.",
        "strategies": PHASE12_PREREGISTERED_STRATEGIES,
    }
    raw = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    manifest["preregistration_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    _atomic_write_text(path, json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def _read_latest_v1_predictions(cfg: AppConfig, now_dt: datetime) -> dict[str, list[dict[str, Any]]]:
    """Read latest V1 frozen predictions per instrument from paper_ledger.db (WAL-safe read-only, fail-closed)."""
    out: dict[str, list[dict[str, Any]]] = {inst: [] for inst in SUPPORTED_INSTRUMENTS}
    db_path = cfg.artifacts_dir / "paper" / "paper_ledger.db"
    if getattr(cfg, "artifacts_dir_override", None) is not None and not db_path.parent.exists():
        return out
    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is None:
        raise RuntimeError("UNKNOWN_PREDICTIONS")
    try:
        for sym in ("BTC", "ETH", "SOL"):
            inst = f"{sym}-USDT"
            for hor in ("15m", "4h", "12h"):
                row = con.execute(
                    """
                    SELECT prediction_id, frozen_at_utc, resolve_after_utc, observed_price_okx,
                           direction, calibrated_prob, net_ev_after_costs, entry_zone_low,
                           entry_zone_high, invalidation_price, take_profit_price,
                           data_quality_status, payload_json
                    FROM predictions
                    WHERE symbol = ? AND horizon = ? AND record_type = 'PROSPECTIVE_PAPER_ONLY'
                    ORDER BY seq_id DESC LIMIT 1
                    """,
                    (sym, hor),
                ).fetchone()
                if not row:
                    continue
                payload = json.loads(row[12]) if row[12] else {}
                rat = payload.get("rationale") or {}
                pc = rat.get("probability_contract") or {}
                res_dt = to_utc(str(row[2]))
                expired = now_dt >= res_dt
                out[inst].append(
                    {
                        "source_family": "V1_FROZEN_MODEL",
                        "strategy_id": f"V1_{hor.upper()}_{str(row[4]).upper()}" if str(row[4]) != "NO_ACTION" else f"V1_{hor.upper()}_MODEL",
                        "prediction_id": str(row[0]),
                        "horizon": hor,
                        "frozen_at_utc": str(row[1]),
                        "resolve_after_utc": str(row[2]),
                        "expired": expired,
                        "observed_price": float(row[3]),
                        "action": str(row[4]).upper(),
                        "best_ev_side": str(pc.get("best_ev_side", rat.get("decision_best_side", ""))).upper() or None,
                        "best_side_probability": float(pc.get("best_side_probability", row[5])) if row[5] is not None else None,
                        "p_up": float(pc["p_up"]) if "p_up" in pc else None,
                        "p_down": float(pc["p_down"]) if "p_down" in pc else None,
                        "expected_net_return": float(row[6]) if row[6] is not None else None,
                        "entry_reference": [round(float(row[7]), 4), round(float(row[8]), 4)] if (row[7] and row[8]) else None,
                        "stop_loss": round(float(row[9]), 4) if row[9] is not None else None,
                        "take_profit": round(float(row[10]), 4) if row[10] is not None else None,
                        "data_quality_status": str(row[11]),
                    }
                )
    finally:
        con.close()
    return out


def _read_latest_phase10_cohort_signals(cfg: AppConfig, now_dt: datetime) -> dict[str, list[dict[str, Any]]]:
    """Read latest non-expired Phase 10 prospective cohort signals strictly for each cohort's preregistered
    `primary_horizon`, joined via INNER JOIN with `cohort_forecasts` (`data_status = 'READY'` AND
    `eligible_trade_signal = 1`, WAL-safe read-only)."""
    from crypto_assistant_v1.phase10.prospective_cohorts import PROSPECTIVE_COHORT_SPECS

    primary_horizon_by_cohort = {str(s["cohort_id"]): str(s["primary_horizon"]) for s in PROSPECTIVE_COHORT_SPECS}
    out: dict[str, list[dict[str, Any]]] = {inst: [] for inst in SUPPORTED_INSTRUMENTS}
    db_path = cfg.artifacts_dir / "phase10" / "prospective_cohorts.db"
    if getattr(cfg, "artifacts_dir_override", None) is not None and not db_path.parent.exists():
        return out
    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is None:
        raise RuntimeError("UNKNOWN_PREDICTIONS")
    try:
        rows = con.execute(
            """
            SELECT t.trade_id, t.forecast_id, t.cohort_id, t.symbol, t.horizon, t.side,
                   t.frozen_at_utc, t.resolve_after_utc, t.entry_price, t.invalidation_price,
                   t.target_price, t.expected_net_return, cf.observed_price, cf.p_up_forecast,
                   cf.data_status, cf.eligible_trade_signal
            FROM cohort_simulated_trades t
            INNER JOIN (
                SELECT cohort_id, symbol, horizon, MAX(seq) AS max_seq
                FROM cohort_simulated_trades
                GROUP BY cohort_id, symbol, horizon
            ) latest ON t.seq = latest.max_seq
            INNER JOIN cohort_forecasts cf ON t.forecast_id = cf.forecast_id
            LEFT JOIN cohort_outcomes co ON t.trade_id = co.ref_id AND co.record_kind = 'SIMULATED_TRADE'
            WHERE cf.data_status = 'READY'
              AND cf.eligible_trade_signal = 1
              AND co.seq IS NULL
            """
        ).fetchall()
        for r in rows:
            cid = str(r[2])
            hor = str(r[4])
            # Strictly enforce each cohort's preregistered primary_horizon (never ingest non-primary horizons!)
            if primary_horizon_by_cohort.get(cid) != hor:
                continue
            sym = str(r[3])
            inst = f"{sym}-USDT"
            if inst not in out:
                continue
            res_dt = to_utc(str(r[7]))
            if now_dt >= res_dt:
                continue
            side = str(r[5]).upper()
            act = "LONG" if side in ("LONG", "BUY") else ("SHORT" if side in ("SHORT", "SELL") else "NO_ACTION")
            if act == "NO_ACTION":
                continue
            p_up = float(r[13]) if r[13] is not None else None
            cal_p = p_up if act == "LONG" else ((1.0 - p_up) if p_up is not None else None)
            obs_p = float(r[12]) if r[12] is not None else (float(r[8]) if r[8] is not None else None)
            out[inst].append(
                {
                    "source_family": "PHASE10_COHORT",
                    "strategy_id": cid,
                    "prediction_id": str(r[0]),
                    "horizon": hor,
                    "frozen_at_utc": str(r[6]),
                    "resolve_after_utc": str(r[7]),
                    "expired": False,
                    "observed_price": round(obs_p, 4) if obs_p is not None else None,
                    "action": act,
                    "best_ev_side": act,
                    "best_side_probability": round(cal_p, 4) if cal_p is not None else None,
                    "p_up": round(p_up, 4) if p_up is not None else None,
                    "p_down": round(1.0 - p_up, 4) if p_up is not None else None,
                    "expected_net_return": round(float(r[11]), 6) if r[11] is not None else None,
                    "entry_reference": round(float(r[8]), 4) if r[8] is not None else None,
                    "stop_loss": round(float(r[9]), 4) if r[9] is not None else None,
                    "take_profit": round(float(r[10]), 4) if r[10] is not None else None,
                }
            )
    finally:
        con.close()
    return out


def _evaluate_phase12_rule_candidates(
    cfg: AppConfig,
    market_regime: str,
    now_dt: datetime,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate strictly causal Phase 12 rule-based regime adapters on merged live+historical confirmed 4H bars."""
    out: dict[str, list[dict[str, Any]]] = {inst: [] for inst in SUPPORTED_INSTRUMENTS}
    if market_regime in ("HIGH_VOLATILITY", "UNKNOWN", "SIDEWAYS"):
        # Explicit risk-off / cash-wait regimes for preregistered Phase 12 rule strategies
        return out

    now_ts = pd.Timestamp(now_dt)
    for sym in ("BTC", "ETH", "SOL"):
        inst = f"{sym}-USDT"
        d4 = load_live_ohlcv_merged(cfg, sym, "swap", "4h")
        d1 = load_live_ohlcv_merged(cfg, sym, "swap", "1d")
        if d4.empty or d1.empty:
            continue
        d4 = d4[(d4["timestamp"] + pd.Timedelta(hours=4)) <= now_ts].sort_values("timestamp")
        d1 = d1[(d1["timestamp"] + pd.Timedelta(days=1)) <= now_ts].sort_values("timestamp")
        if len(d4) < 30 or len(d1) < 205:
            continue
        last_4h = d4.iloc[-1]
        bar_close = pd.Timestamp(last_4h["timestamp"]) + pd.Timedelta(hours=4)
        exp_dt_ts = bar_close + pd.Timedelta(hours=4)
        is_expired = bool(now_ts >= exp_dt_ts)
        # Strictly skip expired 4H signals (aligning stale guard with exact 4h signal expiration!)
        if is_expired:
            continue
        c_px = float(last_4h["close"])
        dema200 = float(d1["close"].ewm(span=200, adjust=False).mean().iloc[-1])
        dhigh20 = float(d4["high"].iloc[-21:-1].max())
        dlow20 = float(d4["low"].iloc[-21:-1].min())
        exp_ts = exp_dt_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

        if market_regime == "BULL_TREND" and c_px > dhigh20 and c_px > dema200:
            out[inst].append(
                {
                    "source_family": "PHASE12_REGIME_RULE",
                    "strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
                    "prediction_id": f"p12_bull_{sym}_{bar_close.strftime('%Y%m%dT%H%M')}",
                    "horizon": "4h",
                    "frozen_at_utc": bar_close.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "resolve_after_utc": exp_ts,
                    "expired": False,
                    "observed_price": round(c_px, 4),
                    "action": "LONG",
                    "best_ev_side": "LONG",
                    "best_side_probability": None,  # Rule-based trend strategy: NEVER invent probability!
                    "p_up": None,
                    "p_down": None,
                    "expected_net_return": None,    # Rule-based trend strategy: NEVER invent EV!
                    "entry_reference": round(c_px, 4),
                    "stop_loss": round(c_px * 0.95, 4),
                    "take_profit": None,            # Trailing Donchian exit — no fixed static TP!
                }
            )
        elif market_regime == "BEAR_TREND" and c_px < dlow20 and c_px < dema200:
            out[inst].append(
                {
                    "source_family": "PHASE12_REGIME_RULE",
                    "strategy_id": "P12_REGIME_BEAR_DONCHIAN_SHORT_1X",
                    "prediction_id": f"p12_bear_{sym}_{bar_close.strftime('%Y%m%dT%H%M')}",
                    "horizon": "4h",
                    "frozen_at_utc": bar_close.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "resolve_after_utc": exp_ts,
                    "expired": False,
                    "observed_price": round(c_px, 4),
                    "action": "SHORT",
                    "best_ev_side": "SHORT",
                    "best_side_probability": None,
                    "p_up": None,
                    "p_down": None,
                    "expected_net_return": None,
                    "entry_reference": round(c_px, 4),
                    "stop_loss": round(c_px * 1.05, 4),
                    "take_profit": None,
                }
            )
    return out


def _read_open_paper_positions_and_portfolio_status(cfg: AppConfig) -> dict[str, Any]:
    """Read live Phase 10B 10,000 USDT / 1x open positions (`decision LIKE 'ADMITTED%'`), settlements & exact MTM."""
    open_positions: list[dict[str, Any]] = []
    recent_settlements: list[dict[str, Any]] = []
    db_path = cfg.artifacts_dir / "phase10b" / "capital_constrained_portfolios.db"
    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is None and not (getattr(cfg, "artifacts_dir_override", None) is not None and not db_path.parent.exists()):
        raise RuntimeError("UNKNOWN_PORTFOLIO")
    if con is not None:
        try:
            open_rows = con.execute(
                """
                SELECT a.strategy_id, a.symbol, a.horizon, a.side, a.frozen_at_utc,
                       a.entry_fill_price, a.filled_notional_usdt, a.signal_id, a.decision
                FROM portfolio_admissions a
                LEFT JOIN portfolio_settlements s
                  ON a.portfolio_id = s.portfolio_id
                 AND a.strategy_id = s.strategy_id
                 AND a.signal_id = s.signal_id
                WHERE a.portfolio_id = 'PORTFOLIO_10K_1X'
                  AND a.decision LIKE 'ADMITTED%'
                  AND s.seq IS NULL
                ORDER BY a.seq DESC
                """
            ).fetchall()
            for r in open_rows:
                open_positions.append(
                    {
                        "portfolio_id": "PORTFOLIO_10K_1X",
                        "strategy_id": str(r[0]),
                        "instrument": f"{r[1]}-USDT",
                        "horizon": str(r[2]),
                        "side": str(r[3]),
                        "opened_at_utc": str(r[4]),
                        "entry_fill_price": round(float(r[5]), 4) if r[5] is not None else None,
                        "notional_usdt": round(float(r[6]), 2) if r[6] is not None else None,
                        "signal_id": str(r[7]),
                        "admission_decision": str(r[8]),
                    }
                )
            set_rows = con.execute(
                """
                SELECT strategy_id, symbol, exit_reason, actual_exit_utc, gross_ref_pnl_usdt,
                       total_friction_usdt, funding_pnl_usdt, net_pnl_usdt, signal_id
                FROM portfolio_settlements
                WHERE portfolio_id = 'PORTFOLIO_10K_1X'
                ORDER BY seq DESC LIMIT 12
                """
            ).fetchall()
            for r in set_rows:
                recent_settlements.append(
                    {
                        "strategy_id": str(r[0]),
                        "instrument": f"{r[1]}-USDT",
                        "exit_reason": str(r[2]),
                        "settled_at_utc": str(r[3]),
                        "gross_pnl_usdt": round(float(r[4]), 4) if r[4] is not None else 0.0,
                        "friction_usdt": round(float(r[5]), 4) if r[5] is not None else 0.0,
                        "funding_pnl_usdt": round(float(r[6]), 4) if r[6] is not None else 0.0,
                        "net_pnl_usdt": round(float(r[7]), 4) if r[7] is not None else 0.0,
                        "signal_id": str(r[8]),
                    }
                )
        finally:
            con.close()

    unique_open_keys = {(op["instrument"], op["side"], op["signal_id"]) for op in open_positions}

    strategies_10k: list[dict[str, Any]] = []
    dash_path = cfg.artifacts_dir / "phase10b" / "phase10b_dashboard_latest.json"
    dash_ts = None
    if dash_path.is_file():
        try:
            d = json.loads(dash_path.read_text(encoding="utf-8"))
            dash_ts = d.get("generated_at_utc")
            strats = ((d.get("portfolio_matrix_full_lifecycle") or {}).get("PORTFOLIO_10K_1X") or {}).get("strategies") or {}
            for sid, info in strats.items():
                pnl_s = info.get("pnl_summary") or {}
                risk_s = info.get("risk_and_margin_accounting") or {}
                unreal_v = pnl_s.get("unrealized_open_mtm_pnl_usdt", pnl_s.get("unrealized_net_pnl_usdt", 0.0))
                strategies_10k.append(
                    {
                        "strategy_id": str(sid),
                        "settled_trades": int(info.get("settled_executable_trades", 0) or 0),
                        "realized_net_pnl_usdt": round(float(pnl_s.get("realized_net_pnl_usdt", 0.0) or 0.0), 4),
                        "unrealized_net_pnl_usdt": round(float(unreal_v or 0.0), 4),
                        "total_mtm_pnl_usdt": round(float(pnl_s.get("total_mtm_pnl_usdt", 0.0) or 0.0), 4),
                        "max_drawdown_pct": round(float(risk_s.get("mtm_max_drawdown_pct", 0.0) or 0.0), 3),
                        "profitability_status": "PROFITABILITY_NOT_PROVEN",
                    }
                )
            strategies_10k.sort(key=lambda x: (-x["total_mtm_pnl_usdt"], x["strategy_id"]))
        except Exception:
            pass

    return {
        "dashboard_generated_at_utc": dash_ts,
        "portfolio_baseline": "PORTFOLIO_10K_1X (10,000 USDT / 1x)",
        "open_positions_count": len(open_positions),
        "unique_open_signals_count": len(unique_open_keys),
        "open_positions": open_positions,
        "recent_settlements": recent_settlements,
        "strategies_10k_1x": strategies_10k,
    }


def _load_post_freeze_ohlcv_bars(
    cfg: AppConfig,
    symbol: str,
    frozen_at_utc: str | None,
    now_dt: datetime,
    *,
    _cache: dict[tuple[str, str], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Load only confirmed, attributed 1m observations."""
    if not frozen_at_utc:
        return pd.DataFrame()
    try:
        frozen_ts=i18.ts(frozen_at_utc)
        now_ts=i18.ts(now_dt)
    except Exception:
        return pd.DataFrame()
    if now_ts <= frozen_ts:
        return pd.DataFrame()

    # 1. Fast, bounded 1m query directly against live `microstructure_stream.db` (zero large parquet overhead!)
    #    Cache stores `(queried_min_ms, queried_max_ms, df_1m)` so narrower later-window queries are NEVER
    #    reused for earlier `start_1m` incumbents (preventing silent post-publication 1m bar truncation!).
    sub_1m = pd.DataFrame()
    start_1m = frozen_ts.floor("min")
    if (start_1m + pd.Timedelta(minutes=1)) <= now_ts:
        min_ms = int((start_1m - pd.Timedelta(minutes=1)).timestamp() * 1000)
        max_ms = int(now_ts.timestamp() * 1000)
        key_1m = (symbol, "1m_live_sql")
        cached_1m = _cache.get(key_1m) if _cache is not None else None
        if (
            isinstance(cached_1m, tuple)
            and len(cached_1m) == 3
            and int(cached_1m[0]) <= min_ms
            and int(cached_1m[1]) >= max_ms
        ):
            df_1m = cached_1m[2]
        else:
            df_1m = pd.DataFrame()
            ms_db_cand = cfg.data_dir / "phase9" / "microstructure_stream.db"
            ms_db = ms_db_cand if ms_db_cand.is_file() else (PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db")
            con_1m = _open_sqlite_readonly_wal_safe(ms_db)
            if con_1m is not None:
                try:
                    cols = {r[1] for r in con_1m.execute("PRAGMA table_info(ohlcv_live)")}
                    is_legacy_unmigrated = False
                    if {"confirmed", "received_at_utc", "venue"} <= cols:
                        rows_1m = con_1m.execute(
                            """
                            SELECT timestamp_utc, open, high, low, close, volume,
                                   confirmed, received_at_utc, venue
                            FROM ohlcv_live
                            WHERE symbol = ? AND market_type = 'swap' AND timeframe = '1m'
                              AND confirmed = 1
                              AND ts_ms >= ? AND ts_ms <= ?
                            ORDER BY ts_ms ASC
                            """,
                            (symbol, min_ms, max_ms),
                        ).fetchall()
                    else:
                        rows_1m = []
                    if rows_1m:
                        df_1m = pd.DataFrame(
                            rows_1m,
                            columns=["timestamp", "open", "high", "low", "close", "volume", "confirmed", "received", "venue"],
                        )
                        df_1m["instrument"] = symbol + "-USDT-SWAP"
                        df_1m["confirmed"] = df_1m["confirmed"].eq(1)
                        for col in ("received","timestamp"): df_1m[col]=df_1m[col].map(i18.ts)
                        df_1m["received"] = pd.to_datetime(df_1m["received"], utc=True, format="ISO8601")
                        df_1m["timestamp"] = pd.to_datetime(df_1m["timestamp"], utc=True, format="ISO8601")
                        if is_legacy_unmigrated:
                            df_1m = df_1m.loc[df_1m["received"] >= df_1m["timestamp"] + pd.Timedelta(minutes=1)].reset_index(drop=True)
                        if not df_1m.empty and (
                            not (df_1m["venue"] == "OKX").all()
                            or not df_1m["confirmed"].all()
                            or not (df_1m["received"] >= df_1m["timestamp"] + pd.Timedelta(minutes=1)).all()
                        ):
                            raise ValueError("CANDLE_SOURCE_OR_TIME")
                        # Causally exclude bars received after `now_ts` (point-in-time receipt filter)
                        df_1m = df_1m.loc[df_1m["received"] <= now_ts].reset_index(drop=True)
                except Exception as exc:
                    raise RuntimeError("UNPROVEN_PATH") from exc
                finally:
                    con_1m.close()
            if _cache is not None:
                _cache[key_1m] = (min_ms, max_ms, df_1m)
        if not df_1m.empty:
            ts_1m = pd.to_datetime(df_1m["timestamp"], utc=True, format="ISO8601")
            mask_1m = (ts_1m >= start_1m) & ((ts_1m + pd.Timedelta(minutes=1)) <= now_ts)
            sub_1m = df_1m.loc[mask_1m]
            if not sub_1m.empty:
                required = {"confirmed", "received", "instrument", "venue"}
                if not required <= set(sub_1m.columns):
                    raise ValueError("CANDLE_PROVENANCE")
                received = sub_1m["received"].map(i18.ts)
                if not (
                    (sub_1m["venue"] == "OKX").all()
                    and (sub_1m["instrument"] == symbol + "-USDT-SWAP").all()
                    and sub_1m["confirmed"].map(lambda x: x is True).all()
                    and (received >= sub_1m["timestamp"].map(i18.ts) + i18.MIN).all()
                    and (received <= now_ts).all()
                ):
                    raise ValueError("UNVERIFIED_CACHE")
    return sub_1m


def _read_phase13a_unified_candidates(
    cfg: AppConfig,
    now_dt: datetime,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None]:
    """Read live Phase 13A historically profitable candidate status (`artifacts/phase13a/phase13a_live_status.json`)
    read-only and extract strictly non-expired, zero-fabrication per-instrument candidates for BTC/ETH/SOL."""
    out: dict[str, list[dict[str, Any]]] = {inst: [] for inst in SUPPORTED_INSTRUMENTS}
    p = cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json"
    if getattr(cfg, "artifacts_dir_override", None) is not None and not p.parent.exists():
        return out, None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        published = pd.Timestamp(doc["updated_at_utc"])
        if published.tzinfo is None or not published <= pd.Timestamp(now_dt):
            raise ValueError("STATUS_PUBLICATION")
        if not isinstance(doc["strategies"], list):
            raise ValueError("STRATEGY_LIST")
    except Exception as exc:
        raise RuntimeError("UNKNOWN_CANDIDATE_STATUS") from exc

    for st in doc.get("strategies") or []:
        if st.get("fail_closed_reason"):
            continue
        sid = str(st.get("strategy_id", ""))
        kind = str(st.get("strategy_kind", ""))
        snap = st.get("latest_signal") or {}
        bar_close = snap.get("bar_close_utc")
        next_close = snap.get("next_bar_close_utc")
        if not bar_close or not next_close:
            raise RuntimeError("MISSING_SIGNAL_TIME")
        start = pd.Timestamp(bar_close)
        end = pd.Timestamp(next_close)
        if start.tzinfo is None or end.tzinfo is None or not (start <= published and start < end):
            raise RuntimeError("UNPROVEN_SIGNAL_TIME")
        exp_dt = to_utc(str(next_close))
        expired = now_dt >= exp_dt

        if kind == "FOUR_HOUR_QUATTRO_MULTI":
            per_sym = snap.get("per_symbol") or {}
            for sym in ("BTC", "ETH", "SOL"):
                inst = f"{sym}-USDT"
                d = per_sym.get(sym)
                if not d:
                    continue
                act = str(d.get("action", "NO_ACTION")).upper()
                if act not in ("LONG", "CLOSE"):
                    continue
                out[inst].append(
                    {
                        "source_family": "PHASE13A_PROFITABLE_CANDIDATE",
                        "strategy_id": sid,
                        "prediction_id": f"p13a_{sid}_{sym}_{bar_close}",
                        "horizon": "4h",
                        "frozen_at_utc": str(bar_close),
                        "resolve_after_utc": str(next_close),
                        "expired": expired,
                        "observed_price": d.get("observed_close"),
                        "action": act,
                        "best_ev_side": act if act == "LONG" else None,
                        "best_side_probability": None,  # Deterministic rule strategy: NEVER invent probability!
                        "p_up": None,
                        "p_down": None,
                        "expected_net_return": None,    # Deterministic rule strategy: NEVER invent EV!
                        "entry_reference": d.get("observed_close") if act == "LONG" else None,
                        "stop_loss": d.get("stop_loss"),
                        "take_profit": None,
                    }
                )
        elif kind == "DAILY_BASKET_TRADELAB":
            act = str(snap.get("action", "NO_ACTION")).upper()
            if act not in ("LONG", "CLOSE"):
                continue
            px_map = snap.get("per_asset_close") or {}
            for sym in ("BTC", "ETH", "SOL"):
                inst = f"{sym}-USDT"
                obs = px_map.get(sym)
                out[inst].append(
                    {
                        "source_family": "PHASE13A_PROFITABLE_CANDIDATE",
                        "strategy_id": sid,
                        "prediction_id": f"p13a_{sid}_{sym}_{bar_close}",
                        "horizon": "1d",
                        "frozen_at_utc": str(bar_close),
                        "resolve_after_utc": str(next_close),
                        "expired": expired,
                        "observed_price": round(float(obs), 4) if obs is not None else None,
                        "action": act,
                        "best_ev_side": act if act == "LONG" else None,
                        "best_side_probability": None,
                        "p_up": None,
                        "p_down": None,
                        "expected_net_return": None,
                        "entry_reference": round(float(obs), 4) if (act == "LONG" and obs is not None) else None,
                        "stop_loss": None,
                        "take_profit": None,
                        "target_exposure_x": snap.get("target_exposure_x"),
                        "basket_level_only": True,
                    }
                )
    return out, doc


def _read_phase13b_unified_candidates(
    cfg: AppConfig,
    now_dt: datetime,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None]:
    """Read live Phase 13B all-regime challenger status (`artifacts/phase13b/phase13b_live_status.json`)
    read-only and extract non-expired, zero-fabrication `P13B_H_VOL_BREAKOUT_BOTH_4H` candidates."""
    out: dict[str, list[dict[str, Any]]] = {inst: [] for inst in SUPPORTED_INSTRUMENTS}
    p = cfg.artifacts_dir / "phase13b" / "phase13b_live_status.json"
    if getattr(cfg, "artifacts_dir_override", None) is not None and not p.parent.exists():
        return out, None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        published = pd.Timestamp(doc["updated_at_utc"])
        if published.tzinfo is None or not published <= pd.Timestamp(now_dt):
            raise ValueError("STATUS_PUBLICATION")
        if not isinstance(doc["strategies"], list):
            raise ValueError("STRATEGY_LIST")
    except Exception as exc:
        raise RuntimeError("UNKNOWN_CANDIDATE_STATUS") from exc

    for st in doc.get("strategies") or []:
        if st.get("fail_closed_reason"):
            continue
        sid = str(st.get("strategy_id", ""))
        if sid != "P13B_H_VOL_BREAKOUT_BOTH_4H":
            continue
        snap = st.get("latest_signal") or {}
        bar_close = snap.get("bar_close_utc")
        next_close = snap.get("next_bar_close_utc")
        if not bar_close or not next_close:
            raise RuntimeError("MISSING_SIGNAL_TIME")
        start = pd.Timestamp(bar_close)
        end = pd.Timestamp(next_close)
        if start.tzinfo is None or end.tzinfo is None or not (start <= published and start < end):
            raise RuntimeError("UNPROVEN_SIGNAL_TIME")
        exp_dt = to_utc(str(next_close))
        expired = now_dt >= exp_dt
        per_sym = snap.get("per_symbol") or {}
        for sym in ("BTC", "ETH", "SOL"):
            inst = f"{sym}-USDT"
            d = per_sym.get(sym)
            if not d:
                continue
            act = str(d.get("action", "NO_ACTION")).upper()
            if act not in ("LONG", "SHORT", "CLOSE", "CLOSE_LONG", "CLOSE_SHORT"):
                continue
            out[inst].append(
                {
                    "source_family": "PHASE13B_ALL_REGIME_CHALLENGER",
                    "signal_origin": "NEW_PHASE13B_CHALLENGER",
                    "strategy_id": sid,
                    "prediction_id": f"p13b_{sid}_{sym}_{bar_close}",
                    "horizon": "4h",
                    "frozen_at_utc": str(bar_close),
                    "resolve_after_utc": str(next_close),
                    "expired": expired,
                    "observed_price": d.get("observed_close"),
                    "action": act,
                    "best_ev_side": act if act in ("LONG", "SHORT") else None,
                    "best_side_probability": None,  # Deterministic breakout rule: NEVER fabricate probability!
                    "p_up": None,
                    "p_down": None,
                    "expected_net_return": None,    # Deterministic breakout rule: NEVER fabricate EV!
                    "entry_reference": d.get("observed_close") if act in ("LONG", "SHORT") else None,
                    "stop_loss": d.get("stop_loss"),
                    "take_profit": None,
                }
            )
    return out, doc


def _read_active_unified_recommendations(cfg: AppConfig) -> list[dict[str, Any]]:
    """Read active immutable unified recommendations read-only from `wechat_recommendations_ledger.db` (fail-closed)."""
    p13bc_dir = cfg.artifacts_dir / "phase13bc"
    if not (p13bc_dir/"wechat_recommendations_ledger.db").is_file(): raise RuntimeError("UNKNOWN_LEDGER_STATE")
    try:
        rec_ledger = WeChatRecommendationProspectiveLedger(p13bc_dir, read_only=True)
        if rec_ledger.verify_integrity().get("status")!="PASS":raise ValueError("INTEGRITY")
        rows = rec_ledger.get_active_positions()
        if not isinstance(rows, list) or len({r["instrument"] for r in rows}) != len(rows):
            raise ValueError("INVALID_INCUMBENTS")
        return rows
    except Exception as exc:
        raise RuntimeError("UNKNOWN_LEDGER_STATE") from exc


def build_unified_signals(
    cfg: AppConfig | None = None,
    *,
    regime_snapshot: dict[str, Any] | None = None,
    portfolio_status: dict[str, Any] | None = None,
    now_utc: datetime | None = None,
    active_recommendations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Produce unified, profitability-driven (`POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05`), single-owner
    incumbent-locked, zero-fabrication research signals for BTC-USDT, ETH-USDT, SOL-USDT.

    Strictly eliminates ambiguous generic `CLOSE` — every signal uses explicit lifecycle taxonomy:
    OPEN_LONG, OPEN_SHORT, HOLD_LONG, HOLD_SHORT, CLOSE_LONG, CLOSE_SHORT, TAKE_PROFIT, STOP_LOSS, EXPIRED, NO_ACTION.
    """
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    reg = regime_snapshot or evaluate_live_market_regime(cfg, now_utc=now_dt)
    port = portfolio_status or _read_open_paper_positions_and_portfolio_status(cfg)
    primary_regime = str(reg.get("primary_regime", "UNKNOWN"))

    v1_map = _read_latest_v1_predictions(cfg, now_dt)
    p10_map = _read_latest_phase10_cohort_signals(cfg, now_dt)
    p12_map = _evaluate_phase12_rule_candidates(cfg, primary_regime, now_dt)
    is_historical_fixture_replay = (regime_snapshot is not None) and (portfolio_status is not None)
    try:
        p13a_map, p13a_doc = _read_phase13a_unified_candidates(cfg, now_dt)
    except RuntimeError as exc:
        if is_historical_fixture_replay and isinstance(exc.__cause__, ValueError) and str(exc.__cause__) == "STATUS_PUBLICATION":
            p13a_map, p13a_doc = {inst: [] for inst in SUPPORTED_INSTRUMENTS}, None
        else:
            raise
    try:
        p13b_map, p13b_doc = _read_phase13b_unified_candidates(cfg, now_dt)
    except RuntimeError as exc:
        if is_historical_fixture_replay and isinstance(exc.__cause__, ValueError) and str(exc.__cause__) == "STATUS_PUBLICATION":
            p13b_map, p13b_doc = {inst: [] for inst in SUPPORTED_INSTRUMENTS}, None
        else:
            raise

    if active_recommendations is None:
        if (
            is_historical_fixture_replay
            and getattr(cfg, "artifacts_dir_override", None) is not None
            and not (cfg.artifacts_dir / "phase13bc").exists()
        ):
            active_recs_list = []
        else:
            active_recs_list = _read_active_unified_recommendations(cfg)
    else:
        active_recs_list = list(active_recommendations)
    if (
        any(r.get("instrument") not in SUPPORTED_INSTRUMENTS or not r.get("recommendation_id") for r in active_recs_list)
        or len({r["instrument"] for r in active_recs_list}) != len(active_recs_list)
        or len({r["recommendation_id"] for r in active_recs_list}) != len(active_recs_list)
    ):
        raise RuntimeError("INVALID_INCUMBENT_OWNERSHIP")
    active_rec_by_inst: dict[str, dict[str, Any]] = {
        str(r["instrument"]): r for r in active_recs_list if r.get("instrument") in SUPPORTED_INSTRUMENTS
    }

    settled_by_strat = {s["strategy_id"]: int(s["settled_trades"]) for s in port.get("strategies_10k_1x", [])}
    if p13a_doc:
        for st in p13a_doc.get("strategies") or []:
            settled_by_strat[str(st["strategy_id"])] = int(st.get("settled_trades", 0) or 0)
    if p13b_doc:
        for st in p13b_doc.get("strategies") or []:
            settled_by_strat[str(st["strategy_id"])] = int(st.get("settled_trades", 0) or 0)

    open_by_inst: dict[str, list[dict[str, Any]]] = {inst: [] for inst in SUPPORTED_INSTRUMENTS}
    for op in port.get("open_positions", []):
        if op["instrument"] in open_by_inst:
            open_by_inst[op["instrument"]].append(op)

    ohlcv_path_cache: dict[tuple[str, str], pd.DataFrame] = {}
    signals: list[dict[str, Any]] = []
    for inst in SUPPORTED_INSTRUMENTS:
        sym = inst.split("-")[0]
        v1_list = v1_map.get(inst, [])
        p10_list = p10_map.get(inst, [])
        p12_list = p12_map.get(inst, [])
        seen_p12_ids = {str(c.get("strategy_id")) for c in p12_list}
        p13a_list = [c for c in p13a_map.get(inst, []) if str(c.get("strategy_id")) not in seen_p12_ids]
        p13b_list = p13b_map.get(inst, [])
        inst_reg_info = (reg.get("per_instrument_regime") or {}).get(inst) or {}

        # Current observed price: strictly verify explicit freeze_proof when supplied, otherwise require fresh L2 / non-expired quote
        ob_inst = inst_reg_info.get("orderbook") or {}
        qv_inst = inst_reg_info.get("quote_verification") or {}
        if "freeze_proof" in inst_reg_info and inst_reg_info["freeze_proof"] is not None:
            fp = inst_reg_info["freeze_proof"]
            if fp.get("instrument") != inst:
                raise ValueError("UNBOUND_INSTRUMENT")
            i18.validate_freeze(fp, now_dt)
            obs_price = i18.scalar(ob_inst["mid_price"])
            if not ob_inst.get("fresh") or obs_price <= 0 or obs_price != fp["quotes"]["OKX"]["price"]:
                raise ValueError("STALE_OBSERVATION")
            obs_price = round(float(obs_price), 4)
        else:
            qv_halted = str(qv_inst.get("discrepancy_status", "")).upper() == "HALT"
            obs_price = ob_inst.get("mid_price") if (ob_inst.get("fresh") and not qv_halted) else None
            if obs_price is None and v1_list:
                non_exp_v1 = [v for v in v1_list if not v.get("expired") and v.get("data_quality_status") != "FAIL"]
                if non_exp_v1:
                    obs_price = non_exp_v1[0].get("observed_price")
            if obs_price is None:
                obs_price = inst_reg_info.get("observed_daily_close")
            if obs_price is not None:
                obs_f = float(obs_price)
                obs_price = round(obs_f, 4) if (math.isfinite(obs_f) and obs_f > 0.0) else None

        def _is_stop_invalidated(cand: dict[str, Any]) -> bool:
            """Check timestamp provenance, bracket positivity, instantaneous live price, and confirmed post-freeze 1m bar path."""
            sl_v = cand.get("stop_loss")
            tp_v = cand.get("take_profit")
            act_c = str(cand.get("action", "")).upper()
            if act_c not in ("LONG", "SHORT"):
                return False
            try:
                if cand.get("frozen_at_utc") is not None:
                    anchor = i18.ts(cand["frozen_at_utc"])
                    if anchor > i18.ts(now_dt):
                        return True
                for x in (sl_v, tp_v):
                    if x is not None and i18.scalar(x) <= 0:
                        return True
            except ValueError:
                return True
            if sl_v is None and tp_v is None:
                return False
            if obs_price is not None:
                if act_c == "LONG":
                    if (sl_v is not None and float(obs_price) <= float(sl_v)) or (tp_v is not None and float(obs_price) >= float(tp_v)):
                        return True
                else:
                    if (sl_v is not None and float(obs_price) >= float(sl_v)) or (tp_v is not None and float(obs_price) <= float(tp_v)):
                        return True
            pf_bars = _load_post_freeze_ohlcv_bars(cfg, sym, cand.get("frozen_at_utc"), now_dt, _cache=ohlcv_path_cache)
            cand["verified_1m_path_complete"] = False
            try:
                end = i18.ts(now_dt)
                if cand.get("frozen_at_utc") is not None:
                    start_chk = anchor.ceil("min")
                    end_chk = end.floor("min")
                    if start_chk >= end_chk:
                        cand["verified_1m_path_complete"] = True
                    elif not pf_bars.empty:
                        i18.window(pf_bars, start_chk, end_chk)
                        cand["verified_1m_path_complete"] = True
            except (ValueError, KeyError, TypeError, UnboundLocalError):
                cand["verified_1m_path_complete"] = False
            if not pf_bars.empty:
                min_low = float(pf_bars["low"].astype(float).min())
                max_high = float(pf_bars["high"].astype(float).max())
                if act_c == "LONG":
                    if (sl_v is not None and min_low <= float(sl_v)) or (tp_v is not None and max_high >= float(tp_v)):
                        return True
                else:
                    if (sl_v is not None and max_high >= float(sl_v)) or (tp_v is not None and min_low <= float(tp_v)):
                        return True
            return False

        # Collect qualified active candidates under frozen `POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05`
        active_cands: list[dict[str, Any]] = []
        excluded_audit: list[dict[str, Any]] = []

        def _consider_candidate(c: dict[str, Any], require_pos_ev: bool) -> None:
            import math

            def _reject(reason: str) -> None:
                excluded_audit.append({"strategy_id": c.get("strategy_id"), "action": c.get("action"), "reason": reason})

            if c.get("basket_level_only") or c.get("expired"):
                return _reject("EXPIRED_OR_BASKET")
            act_c = str(c.get("action", "")).upper()
            if act_c not in ("LONG", "SHORT"):
                return _reject("MODEL_NO_ACTION")
            ev_val = c.get("expected_net_return")
            prob_val = c.get("calibrated_prob", c.get("best_side_probability"))
            if ev_val is not None:
                try:
                    if not math.isfinite(float(ev_val)):
                        return _reject("INVALID_EV")
                except (TypeError, ValueError):
                    return _reject("INVALID_EV")
            if prob_val is not None:
                try:
                    if not math.isfinite(float(prob_val)) or not (0.0 <= float(prob_val) <= 1.0):
                        return _reject("INVALID_PROBABILITY")
                except (TypeError, ValueError):
                    return _reject("INVALID_PROBABILITY")
            if require_pos_ev and (ev_val is None or float(ev_val) <= 0.0):
                return _reject("INSUFFICIENT_EV")
            if c.get("source_family") == "V1_FROZEN_MODEL":
                if c.get("data_quality_status") != "PASS" or prob_val is None:
                    return _reject("INVALID_MARKET_DATA_OR_PROBABILITY")
                if float(prob_val) < 0.52:
                    return _reject("INSUFFICIENT_PROBABILITY")
            if _is_stop_invalidated(c):
                return _reject("PATH_UNVERIFIED" if c.get("path_unverified") else "STOP_OR_TARGET_INVALIDATED")
            elig, tier, rsn = _selection_priority_and_eligibility(c["strategy_id"], primary_regime, act_c)
            if not elig:
                excluded_audit.append({"strategy_id": c["strategy_id"], "action": act_c, "reason": rsn})
                return
            c_copy = dict(c)
            c_copy["_priority_tier"] = tier
            c_copy["_selection_reason"] = rsn
            active_cands.append(c_copy)

        for c in v1_list:
            _consider_candidate(c, require_pos_ev=True)
        for c in p10_list:
            _consider_candidate(c, require_pos_ev=True)
        for c in p12_list + p13a_list + p13b_list:
            _consider_candidate(c, require_pos_ev=False)

        risk_level = (
            "EXTREME"
            if primary_regime == "UNKNOWN"
            else ("HIGH" if primary_regime == "HIGH_VOLATILITY" else ("MEDIUM" if primary_regime in ("BULL_TREND", "BEAR_TREND") else "LOW"))
        )

        incumbent = active_rec_by_inst.get(inst)
        incumbent_locked = False
        blocked_unrelated: list[dict[str, Any]] = []
        recommendation_id: str | None = None
        conflict_detected = False
        conflict_reason: str | None = None
        chosen: dict[str, Any] | None = None
        action = "NO_ACTION"
        incumbent_lifecycle_meta: dict[str, Any] | None = None

        if incumbent is not None:
            # SINGLE-OWNER INCUMBENT LOCK: Preserve immutable recommendation_id, entry, SL, TP & expiration!
            # NEVER allow unrelated strategies (e.g., COHORT_H) to implicitly close an active recommendation!
            incumbent_locked = True
            recommendation_id = str(incumbent["recommendation_id"])
            inc_side = str(incumbent["side"]).upper()
            inc_owner = str(incumbent["owner_strategy_id"])
            inc_sl = incumbent.get("stop_loss")
            inc_tp = incumbent.get("take_profit")
            inc_exp_dt = to_utc(str(incumbent["expiration_utc"]))

            tracking_start_utc = incumbent.get("wechat_published_at_utc") or incumbent.get("opened_at_utc")
            capped_eval_dt = min(inc_exp_dt, now_dt)
            try:
                pf_bars=_load_post_freeze_ohlcv_bars(cfg,sym,tracking_start_utc,now_dt,_cache=ohlcv_path_cache)
                resolved_path_outcome=i18.resolve_post_freeze_path_1m(
                    pf_bars,tracking_start_utc,inc_exp_dt,now_dt,inc_side,
                    incumbent["paper_fill_price"],inc_sl,inc_tp)
                i18.check(resolved_path_outcome.get("ambiguous") is False,"AMBIGUOUS_BARRIERS")
            except (ValueError,RuntimeError,TypeError,KeyError) as exc:
                resolved_path_outcome={"kind":"DEFERRED","reason":str(exc)[:100]}

            # Never forward aggregate future extremes into a second un-ordered resolver
            path_high = None
            path_low = None

            # Strict causal owner-exit verification (`i18.owner_match`): prevents stale/pre-open/wrong-side/foreign CLOSE
            inc_for_match = {
                "recommendation_id": recommendation_id,
                "owner_strategy_id": inc_owner,
                "instrument": inst,
                "side": inc_side,
                "opened_at_utc": incumbent["opened_at_utc"],
                "expiration_utc": incumbent["expiration_utc"],
            }
            owner_exit = False
            for c_all in (p12_list + p13a_list + p13b_list):
                msg_norm = {
                    "recommendation_id": c_all.get("recommendation_id"),
                    "strategy_id": c_all.get("strategy_id"),
                    "instrument": c_all.get("instrument"),
                    "action": str(c_all.get("action", "")).upper(),
                    "issued": c_all.get("issued") or c_all.get("frozen_at_utc"),
                    "expires": c_all.get("expires") or c_all.get("resolve_after_utc"),
                }
                try:
                    if msg_norm["issued"] and msg_norm["expires"] and i18.owner_match(inc_for_match, msg_norm, now_dt):
                        owner_exit = True
                        break
                except ValueError:
                    continue

            # Record any unrelated/opposing candidates blocked by Single-Owner Incumbent Lock
            for c in active_cands:
                if str(c.get("strategy_id")) != inc_owner:
                    blocked_unrelated.append(
                        {"strategy_id": c["strategy_id"], "action": c["action"], "blocked_by_incumbent": recommendation_id}
                    )

            # Chronological exit order: resolved_path_outcome (TP/SL/EXPIRED) -> OWNER_EXIT -> CRITICAL_HV -> HOLD
            if resolved_path_outcome is not None and resolved_path_outcome.get("kind") in ("STOP_LOSS", "TAKE_PROFIT", "EXPIRED"):
                action = str(resolved_path_outcome["kind"])
                conflict_reason = f"chronological_{action.lower()}_{inc_side.lower()}"
            elif owner_exit:
                action = "CLOSE_LONG" if inc_side == "LONG" else "CLOSE_SHORT"
                conflict_reason = f"owner_strategy_explicit_exit_{inc_side.lower()}"
            elif primary_regime == "HIGH_VOLATILITY" and inc_side == "LONG":
                # Risk-off protection on ANY active primary LONG recommendation during HIGH_VOLATILITY
                # unless supported by a non-invalidated positive-EV LONG signal.
                cal_pos_long = [
                    c for c in active_cands
                    if c["action"] == "LONG" and (c.get("expected_net_return") is not None and float(c["expected_net_return"]) > 0.0)
                ]
                if not cal_pos_long:
                    action = "CLOSE_LONG"
                    conflict_reason = "critical_high_volatility_override_active_long"
                else:
                    action = "HOLD_LONG"
                    conflict_reason = f"single_owner_incumbent_locked:{inc_owner}"
            elif resolved_path_outcome is not None and resolved_path_outcome.get("kind") == "DEFERRED" and now_dt >= inc_exp_dt:
                action = "NO_ACTION"
                conflict_reason = "ACCOUNTING_DEFERRED:" + str(resolved_path_outcome.get("reason", ""))
            else:
                action = "HOLD_LONG" if inc_side == "LONG" else "HOLD_SHORT"
                conflict_reason = f"single_owner_incumbent_locked:{inc_owner}"

            serializable_outcome = (
                {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in resolved_path_outcome.items()}
                if isinstance(resolved_path_outcome, dict)
                else None
            )

            incumbent_lifecycle_meta = {
                "recommendation_id": recommendation_id,
                "original_side": inc_side,
                "owner_strategy_id": inc_owner,
                "signal_origin": incumbent.get("signal_origin") or _infer_signal_origin("", inc_owner),
                "opened_at_utc": incumbent["opened_at_utc"],
                "wechat_published_at_utc": incumbent.get("wechat_published_at_utc"),
                "tracking_anchor_utc": tracking_start_utc,
                "expiration_utc": incumbent["expiration_utc"],
                "entry_reference": incumbent["entry_reference"],
                "paper_fill_price": incumbent["paper_fill_price"],
                "stop_loss": inc_sl,
                "take_profit": inc_tp,
                "calibrated_prob": incumbent.get("calibrated_prob"),
                "expected_net_return": incumbent.get("expected_net_return"),
                "resolved_path_outcome": serializable_outcome,
                "bar_path_high": path_high,
                "bar_path_low": path_low,
                "owner_explicit_exit": owner_exit,
                "critical_override": ("critical_high_volatility_override_active_long" if conflict_reason == "critical_high_volatility_override_active_long" else None),
                "unrealized_mtm_pnl_usdt": incumbent.get("unrealized_mtm_pnl_usdt"),
                "accrued_funding_usdt": float(incumbent.get("accrued_funding_usdt") or 0.0),
                "last_funding_checkpoint_utc": incumbent.get("last_funding_checkpoint_utc"),
                "wechat_receipt_id": incumbent.get("wechat_receipt_id"),
                "wechat_pushid": incumbent.get("wechat_pushid"),
            }
        else:
            dirs = {c["action"] for c in active_cands}
            conflict_detected = len(dirs) > 1
            if primary_regime == "UNKNOWN":
                action = "NO_ACTION"
                conflict_reason = "market_regime_unknown_fail_closed"
            elif primary_regime == "HIGH_VOLATILITY":
                # In HIGH_VOLATILITY when flat (no active unified REC-...), NEVER emit an unanchored `CLOSE_LONG`
                # (`rec_id=null`) driven by unrelated Phase 10B standalone cohorts! Only evaluate qualified positive-EV candidates.
                cal_pos = [c for c in active_cands if (c.get("expected_net_return") is not None and float(c["expected_net_return"]) > 0.0)]
                cal_dirs = {c["action"] for c in cal_pos}
                conflict_detected = len(cal_dirs) > 1
                if conflict_detected:
                    action = "NO_ACTION"
                    conflict_reason = f"contradictory_active_candidates:{sorted(cal_dirs)}"
                elif cal_pos:
                    cal_pos.sort(key=lambda x: (-int(x.get("_priority_tier", 0)), -(x.get("expected_net_return") or 0.0)))
                    chosen = cal_pos[0]
                    action = "OPEN_LONG" if chosen["action"] == "LONG" else "OPEN_SHORT"
                else:
                    action = "NO_ACTION"
                    conflict_reason = "high_volatility_regime_risk_off_cash"
            elif conflict_detected:
                action = "NO_ACTION"
                conflict_reason = f"contradictory_active_candidates:{sorted(dirs)}"
            elif active_cands:
                # Profitability-Driven Selection Contract (`POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05`) — NOT horizon-first!
                active_cands.sort(key=lambda x: (-int(x.get("_priority_tier", 0)), -(x.get("expected_net_return") or 0.0)))
                chosen = active_cands[0]
                action = "OPEN_LONG" if chosen["action"] == "LONG" else "OPEN_SHORT"
            else:
                action = "NO_ACTION"
                conflict_reason = "no_active_positive_ev_or_breakout_signal"

        # Strictly zero-fabrication top-level signal fields!
        if incumbent_lifecycle_meta is not None:
            sig_ts = str(incumbent_lifecycle_meta["opened_at_utc"])
            exp_ts = str(incumbent_lifecycle_meta["expiration_utc"])
            hor_h = max(1, int(round((to_utc(exp_ts) - to_utc(sig_ts)).total_seconds() / 3600.0)))
            hor = f"{hor_h}h" if hor_h < 24 else ("1d" if hor_h == 24 else f"{hor_h}h")
            strat_id = str(incumbent_lifecycle_meta["owner_strategy_id"])
            sig_origin = str(incumbent_lifecycle_meta["signal_origin"])
            entry_ref = incumbent_lifecycle_meta["entry_reference"]
            sl = incumbent_lifecycle_meta["stop_loss"]
            tp = incumbent_lifecycle_meta["take_profit"]
            cal_prob = incumbent_lifecycle_meta["calibrated_prob"]
            inc_side = str(incumbent_lifecycle_meta["original_side"])
            p_up = cal_prob if (cal_prob is not None and inc_side == "LONG") else ((round(1.0 - cal_prob, 4)) if (cal_prob is not None and inc_side == "SHORT") else None)
            p_down = cal_prob if (cal_prob is not None and inc_side == "SHORT") else ((round(1.0 - cal_prob, 4)) if (cal_prob is not None and inc_side == "LONG") else None)
            ev_net = incumbent_lifecycle_meta["expected_net_return"]
            settled_n = settled_by_strat.get(strat_id, 0)
            ev_status = {
                "operation_mode": "PAPER_RESEARCH_ONLY",
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
                "official_executable_recommendation": False,
                "not_an_authorized_trade": True,
                "validation_tier": "ACTIVE_INCUMBENT_TRACKED_PAPER_ONLY" if action.startswith("HOLD_") else f"INCUMBENT_LIFECYCLE_{action}",
                "settled_prospective_trades_10k_1x": settled_n,
                "incumbent_locked": True,
                "owner_strategy_id": strat_id,
                "wechat_receipt_id": incumbent_lifecycle_meta.get("wechat_receipt_id"),
                "wechat_pushid": incumbent_lifecycle_meta.get("wechat_pushid"),
                "unrealized_mtm_pnl_usdt": incumbent_lifecycle_meta.get("unrealized_mtm_pnl_usdt"),
            }
        elif chosen is not None:
            sig_ts = chosen["frozen_at_utc"]
            exp_ts = chosen["resolve_after_utc"]
            hor = chosen["horizon"]
            strat_id = chosen["strategy_id"]
            sig_origin = chosen.get("signal_origin") or _infer_signal_origin(chosen["source_family"], strat_id)
            side_c = "LONG" if action == "OPEN_LONG" else "SHORT"
            recommendation_id = make_immutable_recommendation_id(inst, side_c, sig_ts, str(chosen.get("prediction_id") or strat_id))
            entry_ref = chosen.get("entry_reference")
            sl = chosen.get("stop_loss")
            tp = chosen.get("take_profit")
            cal_prob = chosen.get("best_side_probability")
            p_up = chosen.get("p_up")
            p_down = chosen.get("p_down")
            ev_net = chosen.get("expected_net_return")
            settled_n = settled_by_strat.get(strat_id, settled_by_strat.get("V1_12H_SHORT" if "12H_SHORT" in strat_id else "", 0))
            ev_status = {
                "operation_mode": "PAPER_RESEARCH_ONLY",
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
                "official_executable_recommendation": False,
                "not_an_authorized_trade": True,
                "validation_tier": "PROSPECTIVE_PAPER_INSUFFICIENT_SAMPLE" if settled_n < 30 else "PROSPECTIVE_PAPER_OBSERVING",
                "settled_prospective_trades_10k_1x": settled_n,
                "source_family": chosen["source_family"],
                "selection_policy_id": PHASE13BC_SELECTION_POLICY_ID,
                "selection_reason": chosen.get("_selection_reason"),
                "verified_1m_path_complete": bool(chosen.get("verified_1m_path_complete", False)),
                "probability_note": "Exact calibrated directional probability for chosen action from V1 prob_contract_v2 / Phase 10 cohort" if cal_prob is not None else "Rule-based deterministic strategy (no calibrated probability model; not invented)",
            }
        else:
            sig_ts = now_iso
            hor = "4h"
            exp_ts = (now_dt + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
            strat_id = "P12_UNIFIED_REGIME_GATE"
            sig_origin = "EXISTING_BASELINE"
            entry_ref = None
            sl = None
            tp = None
            cal_prob = None
            p_up = None
            p_down = None
            ev_net = None
            ev_status = {
                "operation_mode": "PAPER_RESEARCH_ONLY",
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
                "official_executable_recommendation": False,
                "not_an_authorized_trade": True,
                "validation_tier": (
                    "RISK_OFF_CLOSE_LONG_PAPER_POSITION_RESEARCH_ONLY"
                    if action in ("CLOSE_LONG", "CLOSE_SHORT")
                    else "NO_ACTION_INSUFFICIENT_EDGE_OR_RISK_OFF"
                ),
                "reason": conflict_reason or "no_actionable_signal",
            }

        notif_severity = classify_notification_severity(
            channel="PRIMARY_UNIFIED_RECOMMENDATION",
            action_or_event=action,
            strategy_id=strat_id,
        )

        unique_inst_open = {(op.get("side"), op.get("signal_id", op.get("strategy_id"))) for op in open_by_inst[inst]}
        signals.append(
            {
                "recommendation_id": recommendation_id,
                "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                "notification_severity": notif_severity,
                "selection_policy_id": PHASE13BC_SELECTION_POLICY_ID,
                "instrument": inst,
                "exchange": "OKX",
                "action": action,
                "incumbent_locked": incumbent_locked,
                "owner_strategy_id": strat_id,
                "signal_origin": sig_origin,
                "signal_timestamp_utc": sig_ts,
                "signal_timestamp_beijing": format_beijing(sig_ts),
                "observed_price": obs_price,
                "entry_reference": entry_ref,
                "stop_loss": sl,
                "take_profit": tp,
                "prediction_horizon": hor,
                "signal_expiration_utc": exp_ts,
                "signal_expiration_beijing": format_beijing(exp_ts),
                "market_regime": primary_regime,
                "instrument_local_regime": inst_reg_info.get("local_regime", "UNKNOWN"),
                "strategy_id": strat_id,
                "calibrated_directional_probability": round(float(cal_prob), 4) if cal_prob is not None else None,
                "p_up": round(float(p_up), 4) if p_up is not None else None,
                "p_down": round(float(p_down), 4) if p_down is not None else None,
                "expected_net_return_after_costs": round(float(ev_net), 6) if ev_net is not None else None,
                "risk_level": risk_level,
                "conflict_detected": conflict_detected,
                "conflict_reason": conflict_reason,
                "blocked_unrelated_candidates": blocked_unrelated,
                "excluded_unqualified_candidates": excluded_audit,
                "incumbent_lifecycle_meta": incumbent_lifecycle_meta,
                "source_ref": (incumbent.get("source_ref") if incumbent else (chosen.get("prediction_id") if chosen else None)),
                "evidence_and_validation_status": ev_status,
                "open_paper_positions_count": len(unique_inst_open) + (1 if (incumbent is not None and action.startswith("HOLD_")) else 0),
                "contributing_candidates": [
                    {
                        "source_family": c["source_family"],
                        "strategy_id": c["strategy_id"],
                        "horizon": c["horizon"],
                        "action": c["action"],
                        "expired": c["expired"],
                        "best_ev_side": c.get("best_ev_side"),
                        "best_side_probability": c.get("best_side_probability"),
                        "p_up": c.get("p_up"),
                        "p_down": c.get("p_down"),
                        "expected_net_return": c.get("expected_net_return"),
                    }
                    for c in (v1_list + p10_list + p12_list + p13a_list + p13b_list)
                ],
            }
        )

    p13a_summary = None
    if p13a_doc:
        p13a_summary = {
            "updated_at_utc": p13a_doc.get("updated_at_utc"),
            "ledger_integrity_status": (p13a_doc.get("ledger_integrity") or {}).get("status"),
            "capital_isolation_note": p13a_doc.get("capital_isolation_note"),
            "strategies": [
                {
                    "strategy_id": s.get("strategy_id"),
                    "native_timeframe": s.get("native_timeframe"),
                    "portfolio_type": s.get("portfolio_type"),
                    "regime_classifier_id": s.get("regime_classifier_id"),
                    "last_processed_bar_close_utc": s.get("last_processed_bar_close_utc"),
                    "latest_action": (s.get("latest_signal") or {}).get("action", "NO_ACTION"),
                    "target_exposure_x": (s.get("latest_signal") or {}).get("target_exposure_x"),
                    "open_positions": s.get("open_positions", 0),
                    "settled_trades": s.get("settled_trades", 0),
                    "realized_net_pnl_usdt": s.get("realized_net_pnl_usdt", 0.0),
                    "unrealized_net_pnl_usdt": s.get("unrealized_net_pnl_usdt", 0.0),
                    "total_mtm_pnl_usdt": s.get("total_mtm_pnl_usdt", 0.0),
                    "max_drawdown_pct": s.get("max_drawdown_pct", 0.0),
                    "fail_closed_reason": s.get("fail_closed_reason"),
                    "prospective_validation_status": s.get("prospective_validation_status"),
                    "profitability_status": "PROFITABILITY_NOT_PROVEN",
                }
                for s in (p13a_doc.get("strategies") or [])
            ],
        }

    return {
        "phase": "PHASE_13BC_UNIFIED_RESEARCH_SIGNALS",
        "selection_policy_id": PHASE13BC_SELECTION_POLICY_ID,
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "official_executable_recommendations_enabled": False,
        "generic_close_eliminated": True,
        "market_regime_primary": primary_regime,
        "market_regime_statistical": reg.get("statistical_regime", "UNKNOWN"),
        "signals": signals,
        "phase13a_profitable_candidates": p13a_summary,
    }


def _render_latest_signals_markdown_zh(
    regime_snap: dict[str, Any],
    signals_bundle: dict[str, Any],
    portfolio_status: dict[str, Any],
    p12_ledger_integ: dict[str, Any],
) -> str:
    """Render concise, actionable-format Chinese local report `artifacts/latest/CRYPTO_SIGNALS_ZH.md`."""
    ts_bj = signals_bundle["generated_at_beijing"]
    ts_utc = signals_bundle["generated_at_utc"]
    intel = regime_snap.get("live_external_intelligence") or {}
    btc_f = regime_snap.get("btc_causal_features") or {}
    ob_btc = ((regime_snap.get("live_orderbook") or {}).get("by_instrument") or {}).get("BTC-USDT-SWAP") or {}

    lines: list[str] = [
        "# CRYPTO_ASSISTANT_V1 — 实时市场状态与统一研究信号报告",
        "",
        f"- **更新时间**: `{ts_bj}` (`{ts_utc}`)",
        "- **强制安全声明**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`（**非实盘交易授权建议**）",
        "",
        "---",
        "## 一、当前市场状态（严格因果判定）",
        "",
        f"- **主分类器（`REGIME_DET_V1`）**: **`{regime_snap.get('primary_regime')}`**（置信度 `{regime_snap.get('primary_confidence')}`，依据：`{regime_snap.get('primary_reason')}`）",
        f"- **统计分类器（`REGIME_STAT_GAUSSIAN_HMM_V1`）**: **`{regime_snap.get('statistical_regime')}`**（后验概率 `{regime_snap.get('statistical_confidence')}`，与主分类器一致：`{regime_snap.get('classifiers_agree')}`）",
        f"- **BTC 关键因果指标**（收盘 `{regime_snap.get('confirmed_daily_bar_close_utc')}`）: 收盘 `{btc_f.get('close')}` | 20日年化波动率 `{btc_f.get('rv_20d_ann_pct')}%`（分位 `{btc_f.get('rv_20d_pct_rank')}`） | ADX(14) `{btc_f.get('adx_14')}` | 7日年化资金费 `{btc_f.get('funding_7d_ann_pct')}%` | 24h 期现基差 `{btc_f.get('basis_24h_bps')} bps`",
        f"- **实时 OKX L2 订单簿（BTC-USDT-SWAP）**: 中间价 `{ob_btc.get('mid_price')}` | 价差 `{ob_btc.get('spread_bps')} bps` | Top20失衡 `{ob_btc.get('imbalance_top20')}`（新鲜：`{ob_btc.get('fresh')}`）",
        f"- **外部市场情报**: 状态 `{intel.get('intel_status')}` | 有效标签 `{intel.get('effective_label_zh')}` | 采集时间 `{intel.get('collected_at_utc')}`（新鲜事件 `{intel.get('fresh_events_evaluated', 0)}` 条）",
        "",
        "---",
        "## 二、最新统一研究信号（BTC-USDT / ETH-USDT / SOL-USDT，OKX · Phase 13BC 盈利驱动选择与单所有者生命周期锁）",
        "",
        f"- **主选模型策略**: `{signals_bundle.get('selection_policy_id', PHASE13BC_SELECTION_POLICY_ID)}` | **禁止模糊通用 `CLOSE`**: `true`",
        "",
        "| 标的 | 推荐编号 | 生命周期动作 | 通知级别 | 观测现价 | 入场参考 | 止损位 | 止盈位 | 周期 | 失效时间(CST) | 市场状态 | 归属策略 | 校准方向概率 | 预期净收益 | 验证状态 |",
        "|---|---|---|---|---:|---|---|---|---|---|---|---|---|---:|---|",
    ]
    for s in signals_bundle.get("signals", []):
        ent = s.get("entry_reference")
        ent_s = f"{ent[0]}~{ent[1]}" if isinstance(ent, list) else (str(ent) if ent is not None else "N/A")
        sl_s = str(s["stop_loss"]) if s.get("stop_loss") is not None else "N/A"
        tp_s = str(s["take_profit"]) if s.get("take_profit") is not None else "N/A"
        act = str(s.get("action", "NO_ACTION"))
        rec_id_s = str(s.get("recommendation_id") or "—")
        sev_s = str(s.get("notification_severity") or "INFO")
        if s.get("calibrated_directional_probability") is not None:
            side_lbl = "P_up" if "LONG" in act else ("P_down" if "SHORT" in act else "P")
            pr_s = f"{side_lbl}={s['calibrated_directional_probability']*100:.1f}%"
        else:
            pr_s = "N/A"
        ev_s = f"{s['expected_net_return_after_costs']*100:+.3f}%" if s.get("expected_net_return_after_costs") is not None else "N/A"
        vt = (s.get("evidence_and_validation_status") or {}).get("validation_tier", "PAPER_RESEARCH_ONLY")
        lines.append(
            f"| `{s['instrument']}` | `{rec_id_s}` | **`{act}`** | `{sev_s}` | `{s['observed_price']}` | `{ent_s}` | `{sl_s}` | `{tp_s}` | "
            f"`{s['prediction_horizon']}` | `{s['signal_expiration_beijing']}` | `{s['market_regime']}` | `{s['strategy_id']}` | "
            f"`{pr_s}` | `{ev_s}` | `{vt}` |"
        )

    wx_rec_perf = signals_bundle.get("wechat_unified_recommendations_profitability")
    if isinstance(wx_rec_perf, dict) and wx_rec_perf.get("available"):
        lines.extend(
            [
                "",
                "### 微信统一主推荐专属盈利账本（绝不以独立策略收益替代）",
                "",
                f"- **核算基准**: `10,000 USDT / 1x` | **在途主推荐**: `{wx_rec_perf.get('active_recommendations', 0)}` 笔 | "
                f"**已结算**: `{wx_rec_perf.get('settled_recommendations', 0)}` 笔（独立样本 `{wx_rec_perf.get('prospective_sample_progress', '0/30')}`） | "
                f"**已实现净盈亏**: `{float(wx_rec_perf.get('realized_net_pnl_usdt', 0.0)):+.2f} U` | "
                f"**未实现浮盈亏**: `{float(wx_rec_perf.get('unrealized_mtm_pnl_usdt', 0.0)):+.2f} U` | "
                f"**总盯市盈亏**: `{float(wx_rec_perf.get('total_mtm_pnl_usdt', 0.0)):+.2f} U`（`{float(wx_rec_perf.get('mtm_roi_pct', 0.0)):+.2f}%`） | "
                f"**最大回撤**: `{float(wx_rec_perf.get('max_drawdown_pct', 0.0)):.2f}%` | **状态**: `PROFITABILITY_NOT_PROVEN`",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            "## 三、当前模拟盘持仓与结算盈亏（10,000 USDT / 1x 资金约束基准）",
            "",
            f"- **在途未平仓组合槽位数**: `{portfolio_status.get('open_positions_count', 0)}`（去重独立信号 `{portfolio_status.get('unique_open_signals_count', 0)}` 笔） | **Phase 12 独立账本完整性**: `{p12_ledger_integ.get('status')}`（记录 `{p12_ledger_integ.get('events_checked', 0)}` 条）",
            "",
        ]
    )
    if portfolio_status.get("open_positions"):
        lines.append("| 策略ID | 标的 | 方向 | 周期 | 建仓价 | 名义本金(U) | 建仓时间(UTC) |")
        lines.append("|---|---|---|---|---:|---:|---|")
        for op in portfolio_status["open_positions"][:15]:
            lines.append(
                f"| `{op['strategy_id']}` | `{op['instrument']}` | `{op['side']}` | `{op['horizon']}` | "
                f"`{op['entry_fill_price']}` | `{op['notional_usdt']}` | `{op['opened_at_utc']}` |"
            )
    else:
        lines.append("- 当前无在途未平仓模拟头寸。")

    lines.extend(
        [
            "",
            "### 策略实时模拟盈利汇总（PORTFOLIO_10K_1X）",
            "",
            "| 策略/队列 | 已结算笔数 | 已实现净盈亏(U) | 未实现浮盈亏(U) | 盯市总盈亏(U) | 最大回撤 | 状态 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for st in portfolio_status.get("strategies_10k_1x", []):
        lines.append(
            f"| `{st['strategy_id']}` | {st['settled_trades']} | `{st['realized_net_pnl_usdt']:+.2f}` | "
            f"`{st['unrealized_net_pnl_usdt']:+.2f}` | `{st['total_mtm_pnl_usdt']:+.2f}` | `{st['max_drawdown_pct']:.2f}%` | `{st['profitability_status']}` |"
        )

    p13a_blk = signals_bundle.get("phase13a_profitable_candidates")
    if p13a_blk and p13a_blk.get("strategies"):
        lines.extend(
            [
                "",
                "---",
                "## 四、历史盈利候选策略实时模拟盘（Phase 13A · 各自独立 10,000 USDT / 1x，绝不合并资金）",
                "",
                f"- **Phase 13A 独立账本完整性**: `{p13a_blk.get('ledger_integrity_status')}` | **口径说明**: 历史回测正收益≠实时盈利已验证，全部维持 `PROFITABILITY_NOT_PROVEN` / `PAPER_RESEARCH_ONLY`。",
                "",
                "| 策略ID | 原生周期 | 分类器 | 最新确认K线(UTC) | 当前研究动作 | 在途仓位 | 已结算 | 已实现净盈亏(U) | 未实现浮盈亏(U) | 盯市总盈亏(U) | 最大回撤 | 验证状态 |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for s13 in p13a_blk["strategies"]:
            lines.append(
                f"| `{s13['strategy_id']}` | `{s13['native_timeframe']}` | `{s13['regime_classifier_id']}` | "
                f"`{s13.get('last_processed_bar_close_utc') or 'N/A'}` | **`{s13.get('latest_action', 'NO_ACTION')}`** | "
                f"{s13.get('open_positions', 0)} | {s13.get('settled_trades', 0)} | "
                f"`{float(s13.get('realized_net_pnl_usdt', 0.0)):+.2f}` | `{float(s13.get('unrealized_net_pnl_usdt', 0.0)):+.2f}` | "
                f"`{float(s13.get('total_mtm_pnl_usdt', 0.0)):+.2f}` | `{float(s13.get('max_drawdown_pct', 0.0)):.2f}%` | "
                f"`{s13.get('prospective_validation_status')}` |"
            )

    p13b_blk = signals_bundle.get("phase13b_all_regime_challengers")
    if p13b_blk and p13b_blk.get("strategies"):
        p13b_leg_st = (p13b_blk.get("ledger_integrity") or {}).get("status", "UNKNOWN")
        lines.extend(
            [
                "",
                "---",
                "## 五、全状态多空挑战策略实时模拟盘（Phase 13B · 各自独立 10,000 USDT / 1x，绝不合并资金）",
                "",
                f"- **Phase 13B 独立账本完整性**: `{p13b_leg_st}` | **信号来源**: `NEW_PHASE13B_CHALLENGER`（与既有基线/Phase 13A 严格隔离，盈利尚未前瞻验证）。",
                "",
                "| 策略ID | 原生周期 | 最新确认K线(UTC) | 当前研究动作 | 在途仓位 | 样本进度 | 已实现净盈亏(U) | 未实现浮盈亏(U) | 盯市总盈亏(U) | 最大回撤 | 验证状态 |",
                "|---|---|---|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for s13b in p13b_blk["strategies"]:
            lines.append(
                f"| `{s13b['strategy_id']}` | `{s13b['native_timeframe']}` | "
                f"`{s13b.get('last_processed_bar_close_utc') or 'N/A'}` | **`{s13b.get('latest_action', 'NO_ACTION')}`** | "
                f"{s13b.get('open_positions', 0)} | `{s13b.get('prospective_sample_progress', '0/30')}` | "
                f"`{float(s13b.get('realized_net_pnl_usdt', 0.0)):+.2f}` | `{float(s13b.get('unrealized_net_pnl_usdt', 0.0)):+.2f}` | "
                f"`{float(s13b.get('total_mtm_pnl_usdt', 0.0)):+.2f}` | `{float(s13b.get('max_drawdown_pct', 0.0)):.2f}%` | "
                f"`{s13b.get('prospective_validation_status')}` |"
            )

    p13bc_7s_blk = signals_bundle.get("phase13bc_7sleeve_portfolios")
    if p13bc_7s_blk and p13bc_7s_blk.get("strategies"):
        leg_7s = (p13bc_7s_blk.get("ledger_integrity") or {}).get("status", "UNKNOWN")
        lines.extend(
            [
                "",
                "---",
                "## 六、全状态7子策略14币永续自适应组合实时模拟盘（Phase 13BC · 5个独立 10,000 USDT / 1x，零代理替代）",
                "",
                f"- **14币永续实盘覆盖**: `{p13bc_7s_blk.get('perp_14_live_coverage', 'UNKNOWN/14')}` | **独立账本完整性**: `{leg_7s}` | **状态**: `PROFITABILITY_NOT_PROVEN` / `PAPER_RESEARCH_ONLY`。",
                "",
                "| 组合策略ID | 最新确认日线(UTC) | 目标总仓位 | 在途子策略 | 样本进度 | 已实现净盈亏(U) | 盯市总盈亏(U) | 最大回撤 | 状态 |",
                "|---|---|---:|---:|---|---:|---:|---:|---|",
            ]
        )
        for s7 in p13bc_7s_blk["strategies"]:
            gw = (s7.get("latest_signal") or {}).get("gross_target_weight_x", 0.0)
            lines.append(
                f"| `{s7['strategy_id']}` | `{s7.get('last_processed_bar_close_utc') or 'N/A'}` | `{float(gw):.2f}x` | "
                f"{s7.get('open_positions', 0)} | `{s7.get('prospective_sample_progress', '0/30')}` | "
                f"`{float(s7.get('realized_net_pnl_usdt', 0.0)):+.2f}` | `{float(s7.get('total_mtm_pnl_usdt', 0.0)):+.2f}` | "
                f"`{float(s7.get('max_drawdown_pct', 0.0)):.2f}%` | `{s7.get('prospective_validation_status')}` |"
            )

    if portfolio_status.get("recent_settlements"):
        lines.extend(
            [
                "",
                "### 最近结算记录",
                "",
                "| 结算时间(UTC) | 策略ID | 标的 | 退出原因 | 净盈亏(U) | 摩擦成本(U) |",
                "|---|---|---|---|---:|---:|",
            ]
        )
        for rs in portfolio_status["recent_settlements"][:8]:
            lines.append(
                f"| `{rs['settled_at_utc']}` | `{rs['strategy_id']}` | `{rs['instrument']}` | `{rs['exit_reason']}` | "
                f"`{rs['net_pnl_usdt']:+.2f}` | `{rs['friction_usdt']:.2f}` |"
            )

    lines.append("")
    return "\n".join(lines)


def run_phase12_live_signal_and_reporting_cycle(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
    record_ledger: bool = True,
    funding_provider=None, primary_stream=None,
) -> dict[str, Any]:
    """Refresh live market regime, unified research signals, isolated Phase 12 ledger, and `artifacts/latest/*`.

    Set `record_ledger=False` in watchdog catch-up refreshes so watchdog updates `artifacts/latest/*`
    without stealing signal-transition alerts from `run_phase9_ops_paper.py`.
    """
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    prereg = ensure_phase12_preregistration(cfg)
    ledger = Phase12ProspectiveLedger(cfg.artifacts_dir / "phase12", read_only=(not record_ledger))
    if not (cfg.artifacts_dir/"phase13bc"/"wechat_recommendations_ledger.db").is_file(): raise RuntimeError("UNKNOWN_LEDGER_STATE")
    rec_ledger = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=(not record_ledger))

    regime_snap = evaluate_live_market_regime(cfg, now_utc=now_dt)
    port_status = _read_open_paper_positions_and_portfolio_status(cfg)
    active_recs_before = _read_active_unified_recommendations(cfg)
    if primary_stream is not None:
        # Never mutate or reinterpret a legacy position as an executed new-stream fill.
        active_recs_before = list(active_recs_before) + primary_stream.active_positions()
    signals_bundle = build_unified_signals(
        cfg,
        regime_snapshot=regime_snap,
        portfolio_status=port_status,
        now_utc=now_dt,
        active_recommendations=active_recs_before,
    )

    newly_transitioned_recs: list[dict[str, Any]] = []
    if record_ledger and primary_stream is None:
        # Advance dedicated immutable WeChat Unified Recommendation Ledger (strictly separated from independent strategies!)

        for sig in signals_bundle["signals"]:
            inst = sig["instrument"]
            sym = inst.split("-")[0]
            act = str(sig.get("action", "NO_ACTION")).upper()
            rec_id = sig.get("recommendation_id")
            obs_px = sig.get("observed_price")
            inc_meta = sig.get("incumbent_lifecycle_meta")

            if inc_meta is not None and (not rec_id or obs_px is None):
                sig.update(action="NO_ACTION",notification_severity="INFO",conflict_reason="ACCOUNTING_DEFERRED")
                continue
            if inc_meta is not None and rec_id and obs_px is not None:
                # Recompute the complete uninterrupted lot from publication under lock.
                try:
                    bars=_load_post_freeze_ohlcv_bars(cfg,sym,inc_meta["wechat_published_at_utc"],now_dt)
                    if act in ("CLOSE_LONG","CLOSE_SHORT"):
                        raise ValueError("DISCRETIONARY_EXIT_REQUIRES_BOUND_EXECUTION")
                    upd=rec_ledger.update_or_close_active_recommendation(
                        recommendation_id=str(rec_id),observed_price=float(obs_px),
                        path_bars=bars,funding_provider=funding_provider,
                        resolved_path_outcome=inc_meta["resolved_path_outcome"],
                        now_utc=now_dt)
                except (ValueError,TypeError,KeyError,ArithmeticError,RuntimeError) as exc:
                    upd={"status":"DEFERRED","reason":str(exc)[:100]}
                if upd.get("status") not in ("ACTIVE","CLOSED"):
                    sig.update(action="NO_ACTION",notification_severity="INFO",
                               conflict_reason="ACCOUNTING_DEFERRED")
                    sig.setdefault("evidence_and_validation_status",{})["settlement"]=upd
                    continue
                if upd.get("status") == "CLOSED":
                    sig["action"] = str(upd["lifecycle_action"])
                    sig["notification_severity"] = "HIGH"
                    sig["closed_settlement_summary"] = upd
                    newly_transitioned_recs.append(
                        {
                            "transition_type": "CLOSED",
                            "recommendation_id": rec_id,
                            "instrument": inst,
                            "action": sig["action"],
                            "severity": "HIGH",
                            "settlement": upd,
                            "signal": sig,
                        }
                    )
                elif upd.get("status") == "ACTIVE":
                    sig["action"] = str(upd["lifecycle_action"])
                    sig["evidence_and_validation_status"]["unrealized_mtm_pnl_usdt"] = upd.get("unrealized_mtm_pnl_usdt")
            elif act in ("OPEN_LONG", "OPEN_SHORT") and rec_id and obs_px is not None:
                # A proposed signal has neither a publication time nor an execution price.
                newly_transitioned_recs.append(dict(transition_type="INTENT", signal=sig))

    newly_appended: list[dict[str, Any]] = []
    if record_ledger:
        recent_prev = ledger.list_recent_events(limit=30)
        last_action_by_inst: dict[str, str] = {}
        for ev in recent_prev:
            if ev["event_type"] == "UNIFIED_SIGNAL_SNAPSHOT" and ev["instrument"] not in last_action_by_inst:
                last_action_by_inst[ev["instrument"]] = str((ev.get("payload") or {}).get("action", "NONE"))

        for sig in signals_bundle["signals"]:
            inst = sig["instrument"]
            if sig["strategy_id"] == "P12_UNIFIED_REGIME_GATE":
                bar_4h_utc = now_dt.replace(hour=(now_dt.hour // 4) * 4, minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00:00Z")
                ev_id = f"P12_SIG:{inst}:{sig['strategy_id']}:{bar_4h_utc}:{sig['action']}:{sig['market_regime']}"
            else:
                ev_id = f"P12_SIG:{inst}:{sig['strategy_id']}:{sig['signal_timestamp_utc']}:{sig['action']}:{sig['market_regime']}"
            res = ledger.append_event(
                event_id=ev_id,
                strategy_id=sig["strategy_id"],
                instrument=inst,
                market_regime=sig["market_regime"],
                event_type="UNIFIED_SIGNAL_SNAPSHOT",
                signal_ts_utc=sig["signal_timestamp_utc"],
                payload=sig,
            )
            if res["status"] == "APPENDED":
                prev_act = last_action_by_inst.get(inst, "NONE")
                newly_appended.append(
                    {
                        "event_id": ev_id,
                        "instrument": inst,
                        "action": sig["action"],
                        "previous_action": prev_act,
                        "action_changed": sig["action"] != prev_act,
                        "signal": sig,
                    }
                )

    p12_integ = ledger.verify_integrity()
    wx_rec_integ = rec_ledger.verify_integrity()
    wx_rec_perf = rec_ledger.compute_profitability_summary(initial_capital_usdt=10_000.0)
    signals_bundle["wechat_unified_recommendations_profitability"] = wx_rec_perf
    signals_bundle["wechat_recommendations_ledger_integrity"] = wx_rec_integ

    latest_dir = assert_workspace_path(cfg.artifacts_dir / "latest")
    latest_dir.mkdir(parents=True, exist_ok=True)

    p13a_live_path = cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json"
    p13a_live_doc = None
    if p13a_live_path.is_file():
        try:
            p13a_live_doc = json.loads(p13a_live_path.read_text(encoding="utf-8"))
        except Exception:
            p13a_live_doc = None

    p13b_live_path = cfg.artifacts_dir / "phase13b" / "phase13b_live_status.json"
    p13b_live_doc = None
    if p13b_live_path.is_file():
        try:
            p13b_live_doc = json.loads(p13b_live_path.read_text(encoding="utf-8"))
        except Exception:
            p13b_live_doc = None

    p13bc_7s_path = cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_live_status.json"
    p13bc_7s_doc = None
    if p13bc_7s_path.is_file():
        try:
            p13bc_7s_doc = json.loads(p13bc_7s_path.read_text(encoding="utf-8"))
        except Exception:
            p13bc_7s_doc = None

    if p13b_live_doc and isinstance(p13b_live_doc.get("strategies"), list):
        signals_bundle["phase13b_all_regime_challengers"] = {
            "status": p13b_live_doc.get("status"),
            "updated_at_utc": p13b_live_doc.get("updated_at_utc"),
            "ledger_integrity": p13b_live_doc.get("ledger_integrity"),
            "strategies": [
                {
                    "strategy_id": s.get("strategy_id"),
                    "native_timeframe": s.get("native_timeframe"),
                    "signal_origin": s.get("signal_origin"),
                    "last_processed_bar_close_utc": s.get("last_processed_bar_close_utc"),
                    "latest_action": (s.get("latest_signal") or {}).get("action", "NO_ACTION"),
                    "open_positions": s.get("open_positions", 0),
                    "settled_trades": s.get("settled_trades", 0),
                    "prospective_sample_progress": s.get("prospective_sample_progress"),
                    "realized_net_pnl_usdt": s.get("realized_net_pnl_usdt", 0.0),
                    "unrealized_net_pnl_usdt": s.get("unrealized_net_pnl_usdt", 0.0),
                    "total_mtm_pnl_usdt": s.get("total_mtm_pnl_usdt", 0.0),
                    "max_drawdown_pct": s.get("max_drawdown_pct", 0.0),
                    "fail_closed_reason": s.get("fail_closed_reason"),
                    "prospective_validation_status": s.get("prospective_validation_status"),
                    "profitability_status": "PROFITABILITY_NOT_PROVEN",
                }
                for s in p13b_live_doc["strategies"]
            ],
        }

    if p13bc_7s_doc and isinstance(p13bc_7s_doc.get("strategies"), list):
        p14_parity = p13bc_7s_doc.get("marketdata_14perp_parity") or {}
        cov_cnt = p14_parity.get("covered_count")
        tot_cnt = p14_parity.get("total_instruments", 14)
        signals_bundle["phase13bc_7sleeve_portfolios"] = {
            "status": p13bc_7s_doc.get("status"),
            "updated_at_utc": p13bc_7s_doc.get("updated_at_utc"),
            "perp_14_live_coverage": f"{cov_cnt}/{tot_cnt}" if cov_cnt is not None else "UNKNOWN/14",
            "ledger_integrity": p13bc_7s_doc.get("ledger_integrity"),
            "strategies": p13bc_7s_doc["strategies"],
        }

    full_portfolio_status = {
        "phase": "PHASE_13BC_LIVE_PORTFOLIO_STATUS",
        "generated_at_utc": signals_bundle["generated_at_utc"],
        "generated_at_beijing": signals_bundle["generated_at_beijing"],
        "safety_contract": safety,
        "market_regime_primary": regime_snap.get("primary_regime"),
        "selection_policy_id": PHASE13BC_SELECTION_POLICY_ID,
        "phase12_preregistration_sha256": prereg.get("preregistration_sha256"),
        "phase12_ledger_integrity": p12_integ,
        "wechat_unified_recommendations_profitability": wx_rec_perf,
        "wechat_recommendations_ledger_integrity": wx_rec_integ,
        "wechat_active_recommendations": rec_ledger.get_active_positions() if rec_ledger.db_path.is_file() else [],
        "phase13a_isolated_portfolios_10k_1x": (p13a_live_doc.get("strategies") if p13a_live_doc else []),
        "phase13a_open_positions": (p13a_live_doc.get("open_positions") if p13a_live_doc else []),
        "phase13a_ledger_integrity": (p13a_live_doc.get("ledger_integrity") if p13a_live_doc else None),
        "phase13b_isolated_portfolios_10k_1x": (p13b_live_doc.get("strategies") if p13b_live_doc else []),
        "phase13b_open_positions": (p13b_live_doc.get("open_positions") if p13b_live_doc else []),
        "phase13b_ledger_integrity": (p13b_live_doc.get("ledger_integrity") if p13b_live_doc else None),
        "phase13bc_7sleeve_portfolios_10k_1x": (p13bc_7s_doc.get("strategies") if p13bc_7s_doc else []),
        "phase13bc_7sleeve_ledger_integrity": (p13bc_7s_doc.get("ledger_integrity") if p13bc_7s_doc else None),
        **port_status,
    }

    _atomic_write_text(latest_dir / "MARKET_REGIME.json", json.dumps(regime_snap, indent=2, ensure_ascii=False))
    _atomic_write_text(latest_dir / "CRYPTO_SIGNALS.json", json.dumps(signals_bundle, indent=2, ensure_ascii=False))
    _atomic_write_text(latest_dir / "PORTFOLIO_STATUS.json", json.dumps(full_portfolio_status, indent=2, ensure_ascii=False))
    md_text = _render_latest_signals_markdown_zh(regime_snap, signals_bundle, port_status, p12_integ)
    _atomic_write_text(latest_dir / "CRYPTO_SIGNALS_ZH.md", md_text)

    return {
        "status": "OK",
        "updated_at_utc": signals_bundle["generated_at_utc"],
        "updated_at_beijing": signals_bundle["generated_at_beijing"],
        "primary_regime": regime_snap.get("primary_regime"),
        "statistical_regime": regime_snap.get("statistical_regime"),
        "selection_policy_id": PHASE13BC_SELECTION_POLICY_ID,
        "phase12_ledger_integrity": p12_integ,
        "wechat_recommendations_ledger_integrity": wx_rec_integ,
        "wechat_unified_recommendations_profitability": wx_rec_perf,
        "newly_transitioned_recommendations": newly_transitioned_recs,
        "newly_appended_signals": newly_appended,
        "legacy_locks": [r["instrument"] for r in active_recs_before if not r.get("primary18")],
        "existing_owners": {r["instrument"]: r["recommendation_id"] for r in active_recs_before},
        "primary_candidates": signals_bundle["signals"],
        "signals_summary": [
            {
                "recommendation_id": s.get("recommendation_id"),
                "instrument": s["instrument"],
                "action": s["action"],
                "severity": s.get("notification_severity"),
                "strategy_id": s["strategy_id"],
                "market_regime": s["market_regime"],
            }
            for s in signals_bundle["signals"]
        ],
        "latest_files": [
            str((latest_dir / "CRYPTO_SIGNALS_ZH.md").relative_to(PROJECT_ROOT)),
            str((latest_dir / "CRYPTO_SIGNALS.json").relative_to(PROJECT_ROOT)),
            str((latest_dir / "MARKET_REGIME.json").relative_to(PROJECT_ROOT)),
            str((latest_dir / "PORTFOLIO_STATUS.json").relative_to(PROJECT_ROOT)),
        ],
    }
