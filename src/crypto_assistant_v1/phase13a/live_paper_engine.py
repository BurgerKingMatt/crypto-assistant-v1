"""Phase 13A: Live Isolated Paper Engine & Immutable Ledger for Historically Profitable Phase 12 Candidates.

Operationally integrates ALL FIVE historically profitable Phase 12 candidate strategies into live
prospective paper research while strictly preserving V1, Phase 10, Phase 10B, Phase 11, and Phase 12
frozen baselines, models, and ledgers:

1. `P12_UNCOND_TRADELAB_TSMOM_1X`          (Spot 7-asset basket, native 1D, unconditional 1x)
2. `P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X` (Spot 7-asset basket, native 1D, REGIME_DET_V1 gated)
3. `P12_UNCOND_QUATTRO_MULTI_1X`           (OKX Perp BTC/ETH/SOL 3-sleeve, native 4H, unconditional 1x)
4. `P12_REGIME_BULL_QUATTRO_MULTI_1X`      (OKX Perp BTC/ETH/SOL 3-sleeve, native 4H, REGIME_DET_V1 BULL_TREND)
5. `P12_ADAPTIVE_NESTED_WF_STAT_1X`        (Adaptive Multi-Regime 1x, native 1D, REGIME_STAT_GAUSSIAN_HMM_V1
                                            using frozen causal 2026 outer-OOS fold selection strictly trained <2026-01-01)

Strict guarantees:
- Independent 10,000.00 USDT / 1.0x isolated paper account per strategy (NEVER combined).
- Exact historical-to-live feature, execution, cost, and funding parity with `adaptive_benchmark.py`.
- Native frequency discipline: 1D strategies evaluate once per confirmed UTC daily close; 4H strategies
  evaluate once per confirmed 4H close; intraday cycles update live MTM only (zero artificial signals).
- Zero historical replay backfill into prospective ledgers: starts cleanly forward-only from inception bar.
- Append-only SQLite ledger (`artifacts/phase13a/phase13a_paper_ledger.db`) with DB-level immutability
  triggers (`BEFORE UPDATE` / `BEFORE DELETE` ABORT), full-column SHA-256 hash chain, fail-closed
  missing-DB check after preregistration, and 3-stage WAL-safe read-only probe fallback.
- Mandatory safety contract: REAL_MONEY=NO, AUTO_TRADING=NO, execution_authorized=false,
  PROMOTION=false, PROFITABILITY_NOT_PROVEN, PAPER_RESEARCH_ONLY.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.phase11.benchmark_engine import (
    INITIAL_CAPITAL_USDT,
    ExecutionCostProfile,
    calibrate_okx_cost_profile,
)
from crypto_assistant_v1.phase12.regime_detector import (
    _open_sqlite_readonly_wal_safe,
    build_causal_daily_regime_features,
    classify_deterministic_regime_causal,
    classify_statistical_regime_causal,
    load_live_ohlcv_merged,
)
from crypto_assistant_v1.phase13a.live_marketdata import (
    QUATTRO_SWAP_ASSETS,
    TRADELAB_BASKET_ASSETS,
    load_phase13a_live_spot_prices,
    load_phase13a_live_swap_prices,
    load_phase13a_settled_funding_8h,
    load_phase13a_spot_1d_merged,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

PHASE13A_TARGET_STRATEGY_IDS: tuple[str, ...] = (
    "P12_UNCOND_TRADELAB_TSMOM_1X",
    "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X",
    "P12_UNCOND_QUATTRO_MULTI_1X",
    "P12_REGIME_BULL_QUATTRO_MULTI_1X",
    "P12_ADAPTIVE_NESTED_WF_STAT_1X",
)

PHASE13A_STRATEGY_SPECS: list[dict[str, Any]] = [
    {
        "strategy_id": "P12_UNCOND_TRADELAB_TSMOM_1X",
        "strategy_kind": "DAILY_BASKET_TRADELAB",
        "portfolio_type": "SPOT",
        "native_timeframe": "1d",
        "regime_classifier_id": "NONE",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "assets": list(TRADELAB_BASKET_ASSETS),
            "lookbacks": [28, 60],
            "sma_period": 200,
            "rebalance_freq": "MS",
            "regime_exposure_map": {
                "BULL_TREND": 1.0,
                "BEAR_TREND": 1.0,
                "SIDEWAYS": 1.0,
                "HIGH_VOLATILITY": 1.0,
                "UNKNOWN": 1.0,
            },
            "live_venue_data_source": "okx_spot_1d_merged_7_assets",
        },
        "historical_backtest_reference": {
            "scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY",
            "eval_window": "2022-01..2026-12",
            "net_pnl_10k_usdt": 15044.87,
            "max_drawdown_pct": 32.10,
            "annualized_sharpe": 0.709,
            "profit_factor": 2.356,
            "historical_data_note": "Backtest used Binance 7-asset spot 1D for full 2022 BNB coverage; live paper uses OKX 7-asset spot 1D (BNB since 2022-12-21, >1450 bars) for direct OKX execution parity.",
        },
        "prospective_validation_status": "HISTORICALLY_PROFITABLE_CANDIDATE_LIVE_PROFITABILITY_NOT_PROVEN",
    },
    {
        "strategy_id": "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X",
        "strategy_kind": "DAILY_BASKET_TRADELAB",
        "portfolio_type": "SPOT",
        "native_timeframe": "1d",
        "regime_classifier_id": "REGIME_DET_V1",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "assets": list(TRADELAB_BASKET_ASSETS),
            "lookbacks": [28, 60],
            "sma_period": 200,
            "rebalance_freq": "MS",
            "regime_exposure_map": {
                "BULL_TREND": 1.0,
                "SIDEWAYS": 1.0,
                "HIGH_VOLATILITY": 0.5,
                "BEAR_TREND": 0.0,
                "UNKNOWN": 0.0,
            },
            "live_venue_data_source": "okx_spot_1d_merged_7_assets",
        },
        "historical_backtest_reference": {
            "scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY",
            "eval_window": "2022-01..2026-12",
            "net_pnl_10k_usdt": 11757.99,
            "max_drawdown_pct": 29.38,
            "annualized_sharpe": 0.650,
            "profit_factor": 2.227,
            "historical_data_note": "Backtest used Binance 7-asset spot 1D + REGIME_DET_V1; live paper uses OKX 7-asset spot 1D + causal REGIME_DET_V1.",
        },
        "prospective_validation_status": "HISTORICALLY_PROFITABLE_CANDIDATE_LIVE_PROFITABILITY_NOT_PROVEN",
    },
    {
        "strategy_id": "P12_UNCOND_QUATTRO_MULTI_1X",
        "strategy_kind": "FOUR_HOUR_QUATTRO_MULTI",
        "portfolio_type": "PERPETUAL_FUTURES",
        "native_timeframe": "4h",
        "regime_classifier_id": "NONE",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "symbols": list(QUATTRO_SWAP_ASSETS),
            "sleeve_allocation_mode": "equal_3_sleeves",
            "entry_len": 20,
            "exit_len": 10,
            "daily_ema_len": 200,
            "hard_stop_pct": 0.05,
            "allowed_regimes": None,
            "live_venue_data_source": "okx_swap_4h_1d_and_8h_settled_funding",
        },
        "historical_backtest_reference": {
            "scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY",
            "eval_window": "2022-01..2026-12",
            "net_pnl_10k_usdt": 6503.66,
            "max_drawdown_pct": 25.03,
            "annualized_sharpe": 0.557,
            "profit_factor": 1.229,
            "historical_data_note": "OKX swap 4H/1D + 8h funding parity across BTC/ETH/SOL equal sleeves.",
        },
        "prospective_validation_status": "HISTORICALLY_PROFITABLE_CANDIDATE_LIVE_PROFITABILITY_NOT_PROVEN",
    },
    {
        "strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "strategy_kind": "FOUR_HOUR_QUATTRO_MULTI",
        "portfolio_type": "PERPETUAL_FUTURES",
        "native_timeframe": "4h",
        "regime_classifier_id": "REGIME_DET_V1",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "symbols": list(QUATTRO_SWAP_ASSETS),
            "sleeve_allocation_mode": "equal_3_sleeves",
            "entry_len": 20,
            "exit_len": 10,
            "daily_ema_len": 200,
            "hard_stop_pct": 0.05,
            "allowed_regimes": ["BULL_TREND"],
            "live_venue_data_source": "okx_swap_4h_1d_and_8h_settled_funding",
        },
        "historical_backtest_reference": {
            "scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY",
            "eval_window": "2022-01..2026-12",
            "net_pnl_10k_usdt": 4656.32,
            "max_drawdown_pct": 16.68,
            "annualized_sharpe": 0.593,
            "profit_factor": 1.403,
            "historical_data_note": "OKX swap 4H/1D + 8h funding + causal REGIME_DET_V1 BULL_TREND gate.",
        },
        "prospective_validation_status": "HISTORICALLY_PROFITABLE_CANDIDATE_LIVE_PROFITABILITY_NOT_PROVEN",
    },
    {
        "strategy_id": "P12_ADAPTIVE_NESTED_WF_STAT_1X",
        "strategy_kind": "DAILY_BASKET_TRADELAB",
        "portfolio_type": "ADAPTIVE_MULTI_REGIME_1X",
        "native_timeframe": "1d",
        "regime_classifier_id": "REGIME_STAT_GAUSSIAN_HMM_V1",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "parameters": {
            "assets": list(TRADELAB_BASKET_ASSETS),
            "lookbacks": [28, 60],
            "sma_period": 200,
            "rebalance_freq": "MS",
            "nested_wf_outer_year": 2026,
            "nested_wf_train_end_exclusive": "2026-01-01",
            "frozen_2026_sleeve_map": {
                "BULL_TREND": {"sleeve": "TRADELAB_BULL", "exposure_x": 1.0},
                "HIGH_VOLATILITY": {"sleeve": "TRADELAB_HV05", "exposure_x": 0.5},
                "BEAR_TREND": {"sleeve": "CASH", "exposure_x": 0.0},
                "SIDEWAYS": {"sleeve": "CASH", "exposure_x": 0.0},
                "UNKNOWN": {"sleeve": "CASH", "exposure_x": 0.0},
            },
            "regime_exposure_map": {
                "BULL_TREND": 1.0,
                "HIGH_VOLATILITY": 0.5,
                "BEAR_TREND": 0.0,
                "SIDEWAYS": 0.0,
                "UNKNOWN": 0.0,
            },
            "annual_reselection_protocol": "Frozen 2026 map applies strictly through 2026-12-31; for calendar year Y >= 2027, re-select causally strictly from < Y-01-01 before activating.",
            "live_venue_data_source": "okx_spot_1d_merged_7_assets_and_stat_hmm_v1",
        },
        "historical_backtest_reference": {
            "scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY",
            "eval_window": "2023-01..2026-12",
            "net_pnl_10k_usdt": 12772.60,
            "max_drawdown_pct": 32.86,
            "annualized_sharpe": 0.933,
            "profit_factor": 3.840,
            "historical_data_note": "2023-2026 outer OOS nested WF driven by REGIME_STAT_GAUSSIAN_HMM_V1; live paper executes exact frozen 2026 outer-OOS fold selection.",
        },
        "prospective_validation_status": "HISTORICALLY_PROFITABLE_CANDIDATE_LIVE_PROFITABILITY_NOT_PROVEN",
    },
]

SPEC_BY_ID: dict[str, dict[str, Any]] = {s["strategy_id"]: s for s in PHASE13A_STRATEGY_SPECS}


def _atomic_write_text(path: Path, content: str) -> None:
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Immutable Append-Only Hash-Chained Ledger (`artifacts/phase13a/phase13a_paper_ledger.db`)
# ---------------------------------------------------------------------------

class Phase13AProspectiveLedger:
    """Append-only full-column SHA-256 hash-chained SQLite ledger + isolated portfolio state store."""

    def __init__(self, phase13a_dir: Path, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase13a_dir = assert_workspace_path(phase13a_dir)
        self.read_only = bool(read_only)
        self.db_path = self.phase13a_dir / "phase13a_paper_ledger.db"
        if not self.read_only:
            self.phase13a_dir.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only and self.db_path.exists():
            con = _open_sqlite_readonly_wal_safe(self.db_path)
            if con is None:
                raise sqlite3.OperationalError(f"Unable to open {self.db_path} read-only")
            return con
        con = sqlite3.connect(str(self.db_path), timeout=20.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=20000;")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p13a_ledger_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    strategy_id TEXT NOT NULL,
                    portfolio_type TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    bar_close_utc TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    recorded_at_beijing TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_p13a_strat_bar ON p13a_ledger_events(strategy_id, bar_close_utc, event_type)"
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p13a_events_no_update
                BEFORE UPDATE ON p13a_ledger_events
                BEGIN
                    SELECT RAISE(ABORT, 'p13a_ledger_events is append-only immutable');
                END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p13a_events_no_delete
                BEFORE DELETE ON p13a_ledger_events
                BEGIN
                    SELECT RAISE(ABORT, 'p13a_ledger_events is append-only immutable');
                END;
                """
            )
            # Isolated reconstructable state snapshot per strategy (append-only events remain source of truth!)
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p13a_portfolio_state (
                    strategy_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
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
        portfolio_type: str,
        timeframe: str,
        event_type: str,
        bar_close_utc: str,
        recorded_at_utc: str,
        recorded_at_beijing: str,
        payload_json: str,
    ) -> str:
        raw = (
            f"{prev_hash}|{event_id}|{strategy_id}|{portfolio_type}|{timeframe}|"
            f"{event_type}|{bar_close_utc}|{recorded_at_utc}|{recorded_at_beijing}|{payload_json}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def append_event(
        self,
        *,
        event_id: str,
        strategy_id: str,
        portfolio_type: str,
        timeframe: str,
        event_type: str,
        bar_close_utc: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self.read_only:
            raise RuntimeError("Cannot append to read-only Phase13AProspectiveLedger")
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        now_utc = utc_now_iso()
        now_bj = format_beijing(now_utc)

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            existing = con.execute(
                "SELECT seq_id, record_hash FROM p13a_ledger_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if existing:
                con.rollback()
                return {"status": "DUPLICATE_IGNORED", "seq_id": int(existing[0]), "record_hash": str(existing[1])}
            last = con.execute("SELECT record_hash FROM p13a_ledger_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_hash = str(last[0]) if last else "GENESIS_PHASE13A"
            rec_hash = self._compute_hash(
                prev_hash,
                event_id,
                strategy_id,
                portfolio_type,
                timeframe,
                event_type,
                bar_close_utc,
                now_utc,
                now_bj,
                payload_json,
            )
            cur = con.execute(
                """
                INSERT INTO p13a_ledger_events (
                    event_id, strategy_id, portfolio_type, timeframe, event_type,
                    bar_close_utc, recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    strategy_id,
                    portfolio_type,
                    timeframe,
                    event_type,
                    bar_close_utc,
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

    def load_state(self, strategy_id: str) -> dict[str, Any] | None:
        if not self.db_path.is_file():
            return None
        con = self._connect()
        try:
            row = con.execute(
                "SELECT state_json FROM p13a_portfolio_state WHERE strategy_id = ?", (strategy_id,)
            ).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            con.close()

    def save_state(self, strategy_id: str, state: dict[str, Any]) -> None:
        if self.read_only:
            raise RuntimeError("Cannot write state on read-only Phase13AProspectiveLedger")
        now_u = utc_now_iso()
        con = self._connect()
        try:
            con.execute(
                "INSERT OR REPLACE INTO p13a_portfolio_state (strategy_id, state_json, updated_at_utc) VALUES (?, ?, ?)",
                (strategy_id, json.dumps(state, sort_keys=True, ensure_ascii=False), now_u),
            )
            con.commit()
        finally:
            con.close()

    def commit_events_and_state(
        self,
        strategy_id: str,
        pending_events: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Atomically append all pending ledger events AND persist updated strategy state in ONE transaction.

        Prevents split commits between `p13a_ledger_events` and `p13a_portfolio_state` on crash.
        Returns the subset of pending events whose `emit_alert` flag is True and that were newly APPENDED.
        """
        if self.read_only:
            raise RuntimeError("Cannot commit on read-only Phase13AProspectiveLedger")
        now_u = utc_now_iso()
        now_bj = format_beijing(now_u)
        emitted: list[dict[str, Any]] = []
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            last = con.execute("SELECT record_hash FROM p13a_ledger_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_hash = str(last[0]) if last else "GENESIS_PHASE13A"

            for ev in pending_events:
                ev_id = str(ev["event_id"])
                existing = con.execute(
                    "SELECT seq_id, record_hash FROM p13a_ledger_events WHERE event_id = ?", (ev_id,)
                ).fetchone()
                if existing:
                    continue
                payload_json = json.dumps(ev["payload"], sort_keys=True, ensure_ascii=False)
                rec_hash = self._compute_hash(
                    prev_hash,
                    ev_id,
                    str(ev["strategy_id"]),
                    str(ev["portfolio_type"]),
                    str(ev["timeframe"]),
                    str(ev["event_type"]),
                    str(ev["bar_close_utc"]),
                    now_u,
                    now_bj,
                    payload_json,
                )
                con.execute(
                    """
                    INSERT INTO p13a_ledger_events (
                        event_id, strategy_id, portfolio_type, timeframe, event_type,
                        bar_close_utc, recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev_id,
                        str(ev["strategy_id"]),
                        str(ev["portfolio_type"]),
                        str(ev["timeframe"]),
                        str(ev["event_type"]),
                        str(ev["bar_close_utc"]),
                        now_u,
                        now_bj,
                        payload_json,
                        prev_hash,
                        rec_hash,
                    ),
                )
                prev_hash = rec_hash
                if ev.get("emit_alert"):
                    emitted.append(
                        {
                            "event_id": ev_id,
                            "event_type": str(ev["event_type"]),
                            "strategy_id": str(ev["strategy_id"]),
                            "bar_close_utc": str(ev["bar_close_utc"]),
                            "next_bar_close_utc": ev.get("next_bar_close_utc"),
                            "payload": ev["payload"],
                        }
                    )

            con.execute(
                "INSERT OR REPLACE INTO p13a_portfolio_state (strategy_id, state_json, updated_at_utc) VALUES (?, ?, ?)",
                (strategy_id, json.dumps(state, sort_keys=True, ensure_ascii=False), now_u),
            )
            con.commit()
            return emitted
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def list_events(self, strategy_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        con = self._connect()
        try:
            if strategy_id:
                rows = con.execute(
                    """
                    SELECT seq_id, event_id, strategy_id, portfolio_type, timeframe, event_type,
                           bar_close_utc, recorded_at_utc, payload_json, record_hash
                    FROM p13a_ledger_events
                    WHERE strategy_id = ?
                    ORDER BY seq_id DESC LIMIT ?
                    """,
                    (strategy_id, int(limit)),
                ).fetchall()
            else:
                rows = con.execute(
                    """
                    SELECT seq_id, event_id, strategy_id, portfolio_type, timeframe, event_type,
                           bar_close_utc, recorded_at_utc, payload_json, record_hash
                    FROM p13a_ledger_events
                    ORDER BY seq_id DESC LIMIT ?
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
                "portfolio_type": str(r[3]),
                "timeframe": str(r[4]),
                "event_type": str(r[5]),
                "bar_close_utc": str(r[6]),
                "recorded_at_utc": str(r[7]),
                "payload": json.loads(r[8]),
                "record_hash": str(r[9]),
            }
            for r in rows
        ]

    def verify_integrity(self) -> dict[str, Any]:
        prereg_exists = (self.phase13a_dir / "phase13a_preregistered_strategies.json").is_file()
        if not self.db_path.is_file():
            return {
                "status": "FAIL" if prereg_exists else "PASS",
                "events_checked": 0,
                "immutability_triggers_verified": False,
                "note": "missing_ledger_after_preregistration" if prereg_exists else "not_yet_initialized",
            }
        con: sqlite3.Connection | None = None
        try:
            con = self._connect()
            trig_rows = con.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='p13a_ledger_events'"
            ).fetchall()
            trig_map = {str(r[0]): str(r[1] or "").upper() for r in trig_rows}
            triggers_ok = (
                "trg_p13a_events_no_update" in trig_map
                and "trg_p13a_events_no_delete" in trig_map
                and "RAISE(ABORT" in trig_map["trg_p13a_events_no_update"]
                and "RAISE(ABORT" in trig_map["trg_p13a_events_no_delete"]
            )
            rows = con.execute(
                """
                SELECT seq_id, event_id, strategy_id, portfolio_type, timeframe, event_type,
                       bar_close_utc, recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                FROM p13a_ledger_events ORDER BY seq_id ASC
                """
            ).fetchall()
        except sqlite3.Error as exc:
            return {
                "status": "FAIL",
                "events_checked": 0,
                "immutability_triggers_verified": False,
                "reason": f"sqlite_error:{exc}",
            }
        finally:
            if con is not None:
                con.close()

        expected_prev = "GENESIS_PHASE13A"
        for seq_id, ev_id, sid, ptype, tf, etype, bar_ts, rec_u, rec_bj, pjson, prev_h, rec_h in rows:
            if prev_h != expected_prev:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            calc = self._compute_hash(prev_h, ev_id, sid, ptype, tf, etype, bar_ts, rec_u, rec_bj, pjson)
            if calc != rec_h:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            expected_prev = rec_h
        return {
            "status": "PASS" if triggers_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": triggers_ok,
            "tip_hash": expected_prev,
        }


def ensure_phase13a_preregistration(
    cfg: AppConfig | None = None,
    *,
    cost_profile: ExecutionCostProfile | None = None,
    force_rewrite: bool = False,
) -> dict[str, Any]:
    """Write idempotent frozen Phase 13A preregistration manifest before prospective paper execution."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    p13_dir = assert_workspace_path(cfg.artifacts_dir / "phase13a")
    p13_dir.mkdir(parents=True, exist_ok=True)
    path = p13_dir / "phase13a_preregistered_strategies.json"
    if path.is_file() and not force_rewrite:
        return json.loads(path.read_text(encoding="utf-8"))

    cp = cost_profile or calibrate_okx_cost_profile()[0]
    now_u = utc_now_iso()
    manifest = {
        "phase": "PHASE_13A_HISTORICALLY_PROFITABLE_CANDIDATES_LIVE_PAPER",
        "preregistered_at_utc": now_u,
        "preregistered_at_beijing": format_beijing(now_u),
        "safety_contract": safety,
        "isolation_guarantee": (
            "All 5 Phase 13A strategies run in strictly isolated 10,000 USDT / 1x paper accounts inside "
            "artifacts/phase13a/phase13a_paper_ledger.db. Zero shared capital, zero writes to V1/Phase 10/10B/11/12 ledgers."
        ),
        "calibrated_execution_costs": {
            "spot_taker_fee": cp.spot_taker_fee,
            "spot_half_spread": cp.spot_half_spread,
            "perp_taker_fee": cp.perp_taker_fee,
            "perp_half_spread": cp.perp_half_spread,
            "base_slippage": cp.base_slippage,
        },
        "strategies": PHASE13A_STRATEGY_SPECS,
    }
    raw = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    manifest["preregistration_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    _atomic_write_text(path, json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


# ---------------------------------------------------------------------------
# Causal Feature Builders (Exact Parity with Phase 12 Backtest `adaptive_benchmark.py`)
# ---------------------------------------------------------------------------

def compute_tradelab_basket_causal_panel(
    asset_1d_frames: dict[str, pd.DataFrame],
    *,
    required_assets: tuple[str, ...] = TRADELAB_BASKET_ASSETS,
    lookbacks: tuple[int, ...] = (28, 60),
    sma_period: int = 200,
    one_way_rebalance_cost: float = 0.00145,
    now_utc: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact causal Trade-Lab drifted monthly-rebalanced 7-asset index, SMA(200), and TSMOM(28,60).

    Exact parity with `run_regime_gated_tradelab_tsmom()` in `adaptive_benchmark.py`.
    Fails closed (`ValueError`) if ANY required constituent lacks a confirmed closed bar at the latest
    date or lacks sufficient warmup bars (`>= sma_period`).

    Returns `(signal_panel_df, close_prices_df)` indexed by UTC bar open midnight date.
    """
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    close_cols: dict[str, pd.Series] = {}
    for sym in required_assets:
        df = asset_1d_frames.get(sym, pd.DataFrame())
        if df.empty:
            continue
        t = df.copy()
        t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True).dt.normalize()
        t = t[(t["timestamp"] + pd.Timedelta(days=1)) <= now_ts]
        t = t.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")
        if not t.empty:
            close_cols[sym] = t["close"].astype(float)

    if not close_cols:
        raise ValueError("FAIL_CLOSED_NO_CONFIRMED_DAILY_BARS")

    prices = pd.DataFrame(close_cols).sort_index()
    latest_dt = prices.index[-1]
    missing_latest = [s for s in required_assets if (s not in prices.columns) or (not np.isfinite(prices.loc[latest_dt, s]))]
    if missing_latest:
        raise ValueError(f"FAIL_CLOSED_STALE_OR_MISSING_CONSTITUENTS at {latest_dt.date()}: {missing_latest}")
    if len(prices) < sma_period + 5:
        raise ValueError(f"FAIL_CLOSED_INSUFFICIENT_WARMUP_BARS: {len(prices)} < {sma_period + 5}")

    dates = prices.index.to_list()
    syms = list(prices.columns)
    idx_vals = np.full(len(dates), np.nan, dtype=np.float64)
    val = 100.0
    weights: dict[str, float] = {}
    prev_active: set[str] = set()
    prev_ym: tuple[int, int] | None = None

    for i, dt in enumerate(dates):
        row = prices.iloc[i]
        active = {s for s in syms if np.isfinite(row[s]) and row[s] > 0}
        if i > 0 and weights:
            prev_row = prices.iloc[i - 1]
            grown: dict[str, float] = {}
            day_ret = 0.0
            for s, w in weights.items():
                p0, p1 = prev_row[s], row[s]
                if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0:
                    rs = (p1 / p0) - 1.0
                    day_ret += w * rs
                    grown[s] = max(0.0, w * (1.0 + rs))
            val *= max(0.01, 1.0 + day_ret)
            tg = sum(grown.values())
            if tg > 1e-12:
                weights = {s: v / tg for s, v in grown.items() if v > 0.0}
        cur_ym = (dt.year, dt.month)
        if active and ((not weights) or (cur_ym != prev_ym) or (active != prev_active)):
            target_w = {s: 1.0 / len(active) for s in active}
            if weights:
                all_s = set(weights.keys()) | active
                turn = 0.5 * sum(abs(target_w.get(s, 0.0) - weights.get(s, 0.0)) for s in all_s)
                val *= max(0.01, 1.0 - turn * one_way_rebalance_cost * 2.0)
            weights = target_w
            prev_active = active
            prev_ym = cur_ym
        idx_vals[i] = val

    idx_s = pd.Series(idx_vals, index=prices.index)
    sma_s = idx_s.rolling(sma_period).mean()
    parts = [(idx_s.pct_change(L, fill_method=None) > 0).astype(float) for L in lookbacks]
    raw_sig = (sum(parts) / max(len(parts), 1)).where(idx_s > sma_s, 0.0).fillna(0.0)

    panel = pd.DataFrame(
        {
            "basket_index": idx_s,
            "basket_sma200": sma_s,
            "vote_28d": parts[0] if len(parts) > 0 else 0.0,
            "vote_60d": parts[1] if len(parts) > 1 else 0.0,
            "regime_open": (idx_s > sma_s).fillna(False),
            "raw_tsmom_exposure": raw_sig.astype(float),
        },
        index=prices.index,
    )
    return panel, prices


def compute_quattro_4h_causal_panel(
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    *,
    entry_len: int = 20,
    exit_len: int = 10,
    daily_ema_len: int = 200,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Compute exact causal 4H Quattro Donchian indicators matching `run_regime_gated_quattro_4h()`."""
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    df = df_4h.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] + pd.Timedelta(hours=4)) <= now_ts]
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")
    if len(df) < max(entry_len, exit_len) + 5:
        raise ValueError(f"FAIL_CLOSED_INSUFFICIENT_4H_BARS: {len(df)}")

    d1 = df_1d.copy()
    d1["timestamp"] = pd.to_datetime(d1["timestamp"], utc=True).dt.normalize()
    d1 = d1[(d1["timestamp"] + pd.Timedelta(days=1)) <= now_ts]
    d1 = d1.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")
    if len(d1) < daily_ema_len:
        raise ValueError(f"FAIL_CLOSED_INSUFFICIENT_1D_BARS: {len(d1)}")

    d1["ema200"] = d1["close"].ewm(span=daily_ema_len, adjust=False).mean()
    d_avail = d1[["ema200"]].copy()
    d_avail.index = d_avail.index + pd.Timedelta(days=1)
    df["d_ema200"] = d_avail.reindex(df.index, method="ffill")["ema200"]

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    df["dhigh20"] = df["high"].rolling(entry_len).max().shift(1)
    df["dlow10"] = df["low"].rolling(exit_len).min().shift(1)
    return df


def _compute_daily_regime_series_live(
    cfg: AppConfig,
    now_dt: datetime,
    *,
    marketdata_db_path: Path | None = None,
    btc_1d_override: pd.DataFrame | None = None,
    btc_4h_override: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Compute exact full-history causal daily `REGIME_DET_V1` & `REGIME_STAT_GAUSSIAN_HMM_V1` series up to `now_dt`.

    Uses the unified BTC 1D merged loader (including `phase13a_marketdata.db`) AND full 2022-2026 BTC
    8h funding history (`include_binance_history=True`, matching `pipeline.py:193` & `evaluate_live_market_regime()`)
    so `funding_7d_ann` is fully populated across all HMM expanding-window refits (0/2173 parity).
    """
    now_ts = pd.Timestamp(now_dt)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    btc_1d = (
        btc_1d_override
        if btc_1d_override is not None
        else load_phase13a_spot_1d_merged(cfg, "BTC", db_path=marketdata_db_path)
    )
    btc_4h = btc_4h_override if btc_4h_override is not None else load_live_ohlcv_merged(cfg, "BTC", "swap", "4h")
    btc_sp_1h = load_live_ohlcv_merged(cfg, "BTC", "spot", "1h") if btc_1d_override is None else None
    btc_sw_1h = load_live_ohlcv_merged(cfg, "BTC", "swap", "1h") if btc_1d_override is None else None
    btc_f = (
        load_phase13a_settled_funding_8h(
            cfg, "BTC", db_path=marketdata_db_path, include_binance_history=True, now_utc=now_dt
        )
        if btc_1d_override is None
        else None
    )

    feat_df, _ = build_causal_daily_regime_features(
        btc_1d,
        btc_4h=btc_4h if (btc_4h is not None and not btc_4h.empty) else None,
        btc_funding_8h=btc_f if (btc_f is not None and not btc_f.empty) else None,
        btc_spot_1h=btc_sp_1h if (btc_sp_1h is not None and not btc_sp_1h.empty) else None,
        btc_swap_1h=btc_sw_1h if (btc_sw_1h is not None and not btc_sw_1h.empty) else None,
        cutoff_utc=now_ts,
    )
    det_df = classify_deterministic_regime_causal(feat_df)
    stat_df = classify_statistical_regime_causal(feat_df, det_df)
    return det_df["regime"], stat_df["regime"]


# ---------------------------------------------------------------------------
# Stateful Isolated Portfolio Processors (Exact Realized + Unrealized == MTM Identity)
# ---------------------------------------------------------------------------

def _init_daily_basket_state(spec: dict[str, Any]) -> dict[str, Any]:
    cap = float(spec["isolated_capital_usdt"])
    return {
        "strategy_id": spec["strategy_id"],
        "strategy_kind": "DAILY_BASKET_TRADELAB",
        "portfolio_type": spec["portfolio_type"],
        "native_timeframe": "1d",
        "initial_capital_usdt": cap,
        "cash_usdt": cap,
        "holdings_qty": {},
        "holdings_cost_basis_usdt": {},
        "active_exposure_x": 0.0,
        "position_opened_at_utc": None,
        "last_rebalance_ym": None,
        "realized_net_pnl_usdt": 0.0,
        "unrealized_net_pnl_usdt": 0.0,
        "total_mtm_pnl_usdt": 0.0,
        "mtm_equity_usdt": cap,
        "mtm_roi_pct": 0.0,
        "peak_mtm_equity_usdt": cap,
        "max_drawdown_pct": 0.0,
        "cumulative_fees_usdt": 0.0,
        "cumulative_slippage_usdt": 0.0,
        "cumulative_funding_pnl_usdt": 0.0,
        "cumulative_traded_notional_usdt": 0.0,
        "settled_trades_count": 0,
        "last_processed_bar_close_utc": None,
        "last_signal_snapshot": None,
        "fail_closed_reason": None,
    }


def _mark_daily_basket_mtm(
    state: dict[str, Any],
    spot_prices: dict[str, float],
    cp: ExecutionCostProfile,
) -> None:
    """Update live unrealized P&L, total MTM P&L, ROI, and peak-to-trough drawdown with EXACT identity:
    `realized_net_pnl_usdt + unrealized_net_pnl_usdt == total_mtm_pnl_usdt`!
    """
    one_way = cp.spot_taker_fee + cp.spot_half_spread + cp.base_slippage
    holdings: dict[str, float] = state.get("holdings_qty") or {}
    basis_map: dict[str, float] = state.get("holdings_cost_basis_usdt") or {}
    gross_val = 0.0
    total_basis = 0.0
    missing_price_syms: list[str] = []
    for sym, qty in holdings.items():
        q = float(qty)
        if q <= 0.0:
            continue
        px = float(spot_prices.get(sym, 0.0))
        b_sym = float(basis_map.get(sym, 0.0))
        if px > 0.0:
            gross_val += q * px
        else:
            # NEVER value a held asset at $0.00 on a transient missing quote (prevents phantom -14.3% DD!)
            gross_val += b_sym
            missing_price_syms.append(sym)
        total_basis += b_sym
    est_exit_fric = gross_val * one_way
    cash_v = float(state["cash_usdt"])
    mtm_eq = max(0.0, cash_v + gross_val - est_exit_fric)
    init_cap = float(state["initial_capital_usdt"])
    realized = float(state["realized_net_pnl_usdt"])
    total_mtm_pnl = mtm_eq - init_cap
    unrealized = total_mtm_pnl - realized  # Exact algebraic identity: (gross_val - est_exit_fric) - total_basis!
    peak = max(float(state.get("peak_mtm_equity_usdt", init_cap)), mtm_eq)
    dd_pct = ((peak - mtm_eq) / peak * 100.0) if peak > 0 else 0.0

    state["mtm_equity_usdt"] = round(mtm_eq, 6)
    state["unrealized_net_pnl_usdt"] = round(unrealized, 6)
    state["total_mtm_pnl_usdt"] = round(total_mtm_pnl, 6)
    state["mtm_roi_pct"] = round(100.0 * total_mtm_pnl / init_cap, 4)
    state["peak_mtm_equity_usdt"] = round(peak, 6)
    state["max_drawdown_pct"] = round(max(float(state.get("max_drawdown_pct", 0.0)), dd_pct), 4)
    state["active_exposure_x"] = round(min(1.0, (gross_val / max(cash_v + gross_val, 1.0))) if gross_val > 0.0 else 0.0, 4)
    state["mtm_price_missing"] = bool(missing_price_syms)
    state["mtm_missing_symbols"] = sorted(missing_price_syms)


def _rebalance_daily_basket_to_target(
    state: dict[str, Any],
    *,
    target_exposure_x: float,
    prices: dict[str, float],
    assets: list[str],
    cp: ExecutionCostProfile,
    bar_open_utc: str,
    bar_close_utc: str,
    next_bar_close_utc: str,
    observed_regime: str,
    opened_timestamp_utc: str,
    reason: str,
    pending_events: list[dict[str, Any]],
    spec: dict[str, Any],
) -> None:
    """Execute exact spot buys/sells on the 7-asset basket to reach `target_exposure_x` in [0.0, 1.0].

    Appends event descriptors into `pending_events` for single-transaction atomic commit alongside state.
    """
    fee_r = cp.spot_taker_fee
    slip_r = cp.spot_half_spread + cp.base_slippage
    one_way = fee_r + slip_r

    holdings: dict[str, float] = {k: float(v) for k, v in (state.get("holdings_qty") or {}).items() if float(v) > 0.0}
    basis_map: dict[str, float] = {k: float(v) for k, v in (state.get("holdings_cost_basis_usdt") or {}).items() if float(v) > 0.0}
    cash = float(state["cash_usdt"])
    was_open = len(holdings) > 0

    # 1. Compute pre-trade mark-to-market equity
    gross_now = sum(holdings.get(s, 0.0) * prices[s] for s in assets if s in prices and prices[s] > 0.0)
    pre_eq = max(0.0, cash + gross_now - gross_now * one_way)
    t_exp = float(np.clip(target_exposure_x, 0.0, 1.0))

    # Case A: Full exit to cash (`t_exp == 0.0`)
    if t_exp <= 1e-9:
        if not was_open:
            return
        tot_fees = tot_slip = tot_not = tot_realized = tot_basis = 0.0
        for s in list(holdings.keys()):
            q = holdings[s]
            px = prices[s]
            proceeds_pre_fee = q * px * (1.0 - slip_r)
            ef = proceeds_pre_fee * fee_r
            es = q * px * slip_r
            net_in = proceeds_pre_fee - ef
            b_rel = basis_map.get(s, 0.0)
            cash += net_in
            tot_fees += ef
            tot_slip += es
            tot_not += proceeds_pre_fee
            tot_basis += b_rel
            tot_realized += net_in - b_rel
        state["cash_usdt"] = round(cash, 8)
        state["holdings_qty"] = {}
        state["holdings_cost_basis_usdt"] = {}
        state["realized_net_pnl_usdt"] = round(float(state["realized_net_pnl_usdt"]) + tot_realized, 6)
        state["cumulative_fees_usdt"] = round(float(state["cumulative_fees_usdt"]) + tot_fees, 6)
        state["cumulative_slippage_usdt"] = round(float(state["cumulative_slippage_usdt"]) + tot_slip, 6)
        state["cumulative_traded_notional_usdt"] = round(float(state["cumulative_traded_notional_usdt"]) + tot_not, 4)
        state["settled_trades_count"] = int(state["settled_trades_count"]) + 1
        opened_at = state.get("position_opened_at_utc")
        state["position_opened_at_utc"] = None
        state["last_rebalance_ym"] = None
        _mark_daily_basket_mtm(state, prices, cp)

        ev_id = f"{spec['strategy_id']}:CLOSE:{bar_close_utc}"
        payload = {
            "symbol": "BASKET_7",
            "instrument": "7-ASSET-SPOT-BASKET",
            "side": "LONG",
            "opened_at_utc": opened_at,
            "closed_at_utc": bar_close_utc,
            "exit_reason": reason,
            "market_regime": observed_regime,
            "cost_basis_usdt": round(tot_basis, 4),
            "exit_notional_usdt": round(tot_not, 4),
            "fees_usdt": round(tot_fees, 4),
            "slippage_usdt": round(tot_slip, 4),
            "funding_pnl_usdt": 0.0,
            "net_pnl_usdt": round(tot_realized, 4),
            "post_equity_usdt": state["mtm_equity_usdt"],
            "safety_mode": "PAPER_RESEARCH_ONLY",
        }
        pending_events.append(
            {
                "event_id": ev_id,
                "strategy_id": spec["strategy_id"],
                "portfolio_type": spec["portfolio_type"],
                "timeframe": "1d",
                "event_type": "POSITION_CLOSED",
                "bar_close_utc": bar_close_utc,
                "next_bar_close_utc": next_bar_close_utc,
                "payload": payload,
                "emit_alert": True,
            }
        )
        return

    # Case B: Open / Scale / Month-Start Equal-Weight Rebalance (`t_exp > 0.0`)
    k = len(assets)
    target_per_asset = (pre_eq * t_exp) / float(k)

    # First sell any overweight assets to free cash
    tot_fees = tot_slip = tot_not = tot_realized_slice = 0.0
    for s in assets:
        px = prices[s]
        cur_val = holdings.get(s, 0.0) * px
        if cur_val > target_per_asset + 1e-4 and holdings.get(s, 0.0) > 0.0:
            sell_val = cur_val - target_per_asset
            frac = min(1.0, sell_val / cur_val)
            sell_q = holdings[s] * frac
            proceeds_pre_fee = sell_q * px * (1.0 - slip_r)
            ef = proceeds_pre_fee * fee_r
            es = sell_q * px * slip_r
            net_in = proceeds_pre_fee - ef
            b_rel = basis_map.get(s, 0.0) * frac
            cash += net_in
            holdings[s] = max(0.0, holdings[s] - sell_q)
            basis_map[s] = max(0.0, basis_map.get(s, 0.0) - b_rel)
            tot_fees += ef
            tot_slip += es
            tot_not += proceeds_pre_fee
            tot_realized_slice += net_in - b_rel

    # Next buy underweight assets strictly bounded by available cash (ZERO over-allocation!)
    buy_needs: dict[str, float] = {}
    for s in assets:
        px = prices[s]
        cur_val = holdings.get(s, 0.0) * px
        if cur_val < target_per_asset - 1e-4:
            buy_needs[s] = target_per_asset - cur_val
    total_gross_buy_need = sum(buy_needs.values()) * (1.0 + fee_r)
    scale_cash = min(1.0, cash / total_gross_buy_need) if total_gross_buy_need > 1e-6 else 0.0

    for s, need_not in buy_needs.items():
        if scale_cash <= 0.0:
            break
        px = prices[s]
        notional = need_not * scale_cash
        ef = notional * fee_r
        spend = notional + ef
        if spend > cash:
            spend = cash
            notional = spend / (1.0 + fee_r)
            ef = spend - notional
        if notional <= 1e-6:
            continue
        fill_px = px * (1.0 + slip_r)
        buy_q = notional / fill_px
        es = buy_q * px * slip_r
        cash -= spend
        holdings[s] = holdings.get(s, 0.0) + buy_q
        basis_map[s] = basis_map.get(s, 0.0) + spend
        tot_fees += ef
        tot_slip += es
        tot_not += notional

    if tot_not <= 1e-4:
        return

    state["cash_usdt"] = round(max(0.0, cash), 8)
    state["holdings_qty"] = {s: round(q, 10) for s, q in holdings.items() if q > 1e-12}
    state["holdings_cost_basis_usdt"] = {s: round(b, 6) for s, b in basis_map.items() if b > 1e-8}
    state["realized_net_pnl_usdt"] = round(float(state["realized_net_pnl_usdt"]) + tot_realized_slice, 6)
    state["cumulative_fees_usdt"] = round(float(state["cumulative_fees_usdt"]) + tot_fees, 6)
    state["cumulative_slippage_usdt"] = round(float(state["cumulative_slippage_usdt"]) + tot_slip, 6)
    state["cumulative_traded_notional_usdt"] = round(float(state["cumulative_traded_notional_usdt"]) + tot_not, 4)
    # Match adaptive_benchmark.py:291 month-start rebalance cadence using bar_open's (year, month)
    open_dt = to_utc(bar_open_utc)
    state["last_rebalance_ym"] = f"{open_dt.year:04d}-{open_dt.month:02d}"
    if not was_open:
        state["position_opened_at_utc"] = opened_timestamp_utc
        ev_type = "POSITION_OPENED"
    elif reason == "monthly_rebalance":
        ev_type = "REBALANCE_EXECUTED"
    else:
        ev_type = "POSITION_SCALED"
    _mark_daily_basket_mtm(state, prices, cp)

    ev_id = f"{spec['strategy_id']}:{ev_type}:{bar_close_utc}"
    payload = {
        "symbol": "BASKET_7",
        "instrument": "7-ASSET-SPOT-BASKET",
        "side": "LONG",
        "target_exposure_x": round(t_exp, 4),
        "actual_exposure_x": state["active_exposure_x"],
        "reason": reason,
        "market_regime": observed_regime,
        "traded_notional_usdt": round(tot_not, 4),
        "fees_usdt": round(tot_fees, 4),
        "slippage_usdt": round(tot_slip, 4),
        "realized_slice_pnl_usdt": round(tot_realized_slice, 4),
        "per_asset_prices": {s: round(prices[s], 6) for s in assets},
        "post_equity_usdt": state["mtm_equity_usdt"],
        "safety_mode": "PAPER_RESEARCH_ONLY",
    }
    pending_events.append(
        {
            "event_id": ev_id,
            "strategy_id": spec["strategy_id"],
            "portfolio_type": spec["portfolio_type"],
            "timeframe": "1d",
            "event_type": ev_type,
            "bar_close_utc": bar_close_utc,
            "next_bar_close_utc": next_bar_close_utc,
            "payload": payload,
            "emit_alert": ev_type in ("POSITION_OPENED", "POSITION_SCALED"),
        }
    )


def _process_daily_basket_strategy(
    spec: dict[str, Any],
    *,
    panel: pd.DataFrame,
    prices_df: pd.DataFrame,
    regime_series: pd.Series | None,
    observed_det_regime_series: pd.Series | None,
    live_spot_prices: dict[str, float],
    cp: ExecutionCostProfile,
    ledger: Phase13AProspectiveLedger,
    now_dt: datetime,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Advance one daily Trade-Lab / Adaptive WF strategy strictly forward on newly closed UTC daily bars."""
    sid = spec["strategy_id"]
    params = spec["parameters"]
    assets = list(params["assets"])
    reg_map: dict[str, float] = dict(params["regime_exposure_map"])
    wf_outer_year = params.get("nested_wf_outer_year")
    state = ledger.load_state(sid) or _init_daily_basket_state(spec)
    pending_events: list[dict[str, Any]] = []

    latest_bar_open = panel.index[-1]
    latest_bar_close = latest_bar_open + pd.Timedelta(days=1)
    bar_age_hours = (pd.Timestamp(now_dt) - latest_bar_close).total_seconds() / 3600.0
    if bar_age_hours > 48.0:
        state["fail_closed_reason"] = f"FAIL_CLOSED_STALE_1D_BAR: age_hours={bar_age_hours:.1f} > 48.0"
        _mark_daily_basket_mtm(state, live_spot_prices, cp)
        ledger.save_state(sid, state)
        return state, []

    reg_norm = None
    if regime_series is not None and not regime_series.empty:
        reg_norm = regime_series.copy()
        reg_norm.index = pd.to_datetime(reg_norm.index, utc=True).normalize()
        reg_norm = reg_norm[~reg_norm.index.duplicated(keep="last")]

    det_obs_norm = None
    if observed_det_regime_series is not None and not observed_det_regime_series.empty:
        det_obs_norm = observed_det_regime_series.copy()
        det_obs_norm.index = pd.to_datetime(det_obs_norm.index, utc=True).normalize()
        det_obs_norm = det_obs_norm[~det_obs_norm.index.duplicated(keep="last")]

    # Fail closed if a regime-gated daily strategy lacks the latest confirmed daily regime bar (never spurious UNKNOWN liquidation!)
    if spec["regime_classifier_id"] != "NONE":
        if reg_norm is None or latest_bar_open not in reg_norm.index:
            state["fail_closed_reason"] = f"FAIL_CLOSED_MISSING_DAILY_REGIME_BAR at {latest_bar_open.date()}"
            _mark_daily_basket_mtm(state, live_spot_prices, cp)
            ledger.save_state(sid, state)
            return state, []

    state["fail_closed_reason"] = None

    last_done_raw = state.get("last_processed_bar_close_utc")
    is_inception = last_done_raw is None
    if is_inception:
        # Inception: process ONLY the current latest confirmed daily bar (ZERO pre-inception historical backfill!)
        bars_to_process = [latest_bar_open]
    else:
        last_done_ts = pd.Timestamp(last_done_raw)
        if last_done_ts.tzinfo is None:
            last_done_ts = last_done_ts.tz_localize("UTC")
        bars_to_process = [dt for dt in panel.index if (dt + pd.Timedelta(days=1)) > last_done_ts]

    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    for bar_open in bars_to_process:
        bar_open_iso = bar_open.strftime("%Y-%m-%dT%H:%M:%SZ")
        bar_close = bar_open + pd.Timedelta(days=1)
        bar_close_iso = bar_close.strftime("%Y-%m-%dT%H:%M:%SZ")
        next_bar_close_iso = (bar_close + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        row_p = panel.loc[bar_open]
        raw_sig = float(row_p["raw_tsmom_exposure"])
        bar_prices = {s: float(prices_df.loc[bar_open, s]) for s in assets}
        exec_prices = (
            {s: float(live_spot_prices.get(s, bar_prices[s])) for s in assets}
            if is_inception
            else bar_prices
        )
        opened_ts = now_iso if is_inception else bar_close_iso
        was_invested = len(state.get("holdings_qty") or {}) > 0

        # Resolve observed live market regime for accurate user-facing display even on UNCONDITIONAL strategies!
        obs_market_reg = (
            str(reg_norm.loc[bar_open])
            if (spec["regime_classifier_id"] != "NONE" and reg_norm is not None and bar_open in reg_norm.index)
            else (
                str(det_obs_norm.loc[bar_open])
                if (det_obs_norm is not None and bar_open in det_obs_norm.index)
                else "UNKNOWN"
            )
        )

        # Enforce preregistered annual nested-WF outer-year boundary (fail closed on EITHER bar_close OR wall clock > outer_year!)
        if wf_outer_year is not None and (int(bar_close.year) > int(wf_outer_year) or int(now_dt.year) > int(wf_outer_year)):
            fc_yr = max(int(bar_close.year), int(now_dt.year))
            if was_invested:
                _rebalance_daily_basket_to_target(
                    state,
                    target_exposure_x=0.0,
                    prices=exec_prices,
                    assets=assets,
                    cp=cp,
                    bar_open_utc=bar_open_iso,
                    bar_close_utc=bar_close_iso,
                    next_bar_close_utc=next_bar_close_iso,
                    observed_regime=obs_market_reg,
                    opened_timestamp_utc=opened_ts,
                    reason="annual_wf_reselection_required_fail_closed",
                    pending_events=pending_events,
                    spec=spec,
                )
            fc_reason = f"FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_{fc_yr}"
            state["fail_closed_reason"] = fc_reason
            state["last_signal_snapshot"] = {
                "bar_open_utc": bar_open_iso,
                "bar_close_utc": bar_close_iso,
                "next_bar_close_utc": next_bar_close_iso,
                "native_timeframe": "1d",
                "basket_index_close": round(float(row_p["basket_index"]), 4),
                "basket_sma200": round(float(row_p["basket_sma200"]), 4) if np.isfinite(row_p["basket_sma200"]) else None,
                "regime_open": bool(row_p["regime_open"]),
                "lookback_votes": {"28d": float(row_p["vote_28d"]), "60d": float(row_p["vote_60d"])},
                "raw_tsmom_exposure_x": round(raw_sig, 4),
                "market_regime": obs_market_reg,
                "observed_market_regime": obs_market_reg,
                "regime_multiplier": 0.0,
                "target_exposure_x": 0.0,
                "action": "CLOSE" if was_invested else "NO_ACTION",
                "signal_action": "FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED",
                "state_changed": bool(was_invested),
                "fail_closed": True,
                "fail_closed_reason": fc_reason,
                "active_assets": assets,
                "per_asset_close": {s: round(bar_prices[s], 6) for s in assets},
            }
            state["last_processed_bar_close_utc"] = bar_close_iso
            continue

        if spec["regime_classifier_id"] == "NONE":
            reg_label = "UNCONDITIONAL"
            reg_mult = 1.0
        else:
            if reg_norm is None or bar_open not in reg_norm.index:
                state["fail_closed_reason"] = f"FAIL_CLOSED_MISSING_DAILY_REGIME_BAR at {bar_open.date()}"
                continue
            reg_label = str(reg_norm.loc[bar_open])
            reg_mult = float(reg_map.get(reg_label, 0.0))

        target_exp = round(float(np.clip(raw_sig * reg_mult, 0.0, 1.0)), 4)
        prev_target = float((state.get("last_signal_snapshot") or {}).get("target_exposure_x", 0.0))

        # Execute trade transitions strictly on exposure change OR month-start rebalance while invested!
        cur_ym = f"{bar_open.year:04d}-{bar_open.month:02d}"
        if target_exp == 0.0 and was_invested:
            exit_rsn = "regime_exit" if (raw_sig > 0.0 and reg_mult == 0.0) else "tsmom_flat"
            _rebalance_daily_basket_to_target(
                state,
                target_exposure_x=0.0,
                prices=exec_prices,
                assets=assets,
                cp=cp,
                bar_open_utc=bar_open_iso,
                bar_close_utc=bar_close_iso,
                next_bar_close_utc=next_bar_close_iso,
                observed_regime=obs_market_reg,
                opened_timestamp_utc=opened_ts,
                reason=exit_rsn,
                pending_events=pending_events,
                spec=spec,
            )
        elif target_exp > 0.0 and ((not was_invested) or abs(target_exp - prev_target) > 1e-6):
            rsn = "tsmom_entry" if not was_invested else ("regime_scale_down" if target_exp < prev_target else "exposure_scale_up")
            _rebalance_daily_basket_to_target(
                state,
                target_exposure_x=target_exp,
                prices=exec_prices,
                assets=assets,
                cp=cp,
                bar_open_utc=bar_open_iso,
                bar_close_utc=bar_close_iso,
                next_bar_close_utc=next_bar_close_iso,
                observed_regime=obs_market_reg,
                opened_timestamp_utc=opened_ts,
                reason=rsn,
                pending_events=pending_events,
                spec=spec,
            )
        elif target_exp > 0.0 and was_invested and state.get("last_rebalance_ym") != cur_ym:
            _rebalance_daily_basket_to_target(
                state,
                target_exposure_x=target_exp,
                prices=exec_prices,
                assets=assets,
                cp=cp,
                bar_open_utc=bar_open_iso,
                bar_close_utc=bar_close_iso,
                next_bar_close_utc=next_bar_close_iso,
                observed_regime=obs_market_reg,
                opened_timestamp_utc=opened_ts,
                reason="monthly_rebalance",
                pending_events=pending_events,
                spec=spec,
            )
        else:
            _mark_daily_basket_mtm(state, exec_prices, cp)

        sig_snap = {
            "bar_open_utc": bar_open_iso,
            "bar_close_utc": bar_close_iso,
            "next_bar_close_utc": next_bar_close_iso,
            "native_timeframe": "1d",
            "basket_index_close": round(float(row_p["basket_index"]), 4),
            "basket_sma200": round(float(row_p["basket_sma200"]), 4) if np.isfinite(row_p["basket_sma200"]) else None,
            "regime_open": bool(row_p["regime_open"]),
            "lookback_votes": {"28d": float(row_p["vote_28d"]), "60d": float(row_p["vote_60d"])},
            "raw_tsmom_exposure_x": round(raw_sig, 4),
            "market_regime": reg_label,
            "observed_market_regime": obs_market_reg,
            "regime_multiplier": reg_mult,
            "target_exposure_x": target_exp,
            "action": "LONG" if target_exp > 0.0 else ("CLOSE" if was_invested else "NO_ACTION"),
            "signal_action": "TARGET_LONG_EXPOSURE" if target_exp > 0.0 else "TARGET_CASH_FLAT",
            "state_changed": abs(target_exp - prev_target) > 1e-6,
            "active_assets": assets,
            "per_asset_close": {s: round(bar_prices[s], 6) for s in assets},
        }
        pending_events.append(
            {
                "event_id": f"{sid}:SIGNAL:{bar_close_iso}",
                "strategy_id": sid,
                "portfolio_type": spec["portfolio_type"],
                "timeframe": "1d",
                "event_type": "BAR_SIGNAL_FROZEN",
                "bar_close_utc": bar_close_iso,
                "next_bar_close_utc": next_bar_close_iso,
                "payload": sig_snap,
                "emit_alert": False,
            }
        )
        state["last_signal_snapshot"] = sig_snap
        state["last_processed_bar_close_utc"] = bar_close_iso

    # Persist annual nested-WF outer-year fail-closed guard across ALL subsequent intraday cycles (bars_to_process == [])!
    if wf_outer_year is not None and (int(latest_bar_close.year) > int(wf_outer_year) or int(now_dt.year) > int(wf_outer_year)):
        fc_yr_p = max(int(latest_bar_close.year), int(now_dt.year))
        state["fail_closed_reason"] = f"FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_{fc_yr_p}"

    # Always mark open positions to freshest intraday live spot prices without creating artificial signals!
    _mark_daily_basket_mtm(state, live_spot_prices, cp)
    emitted = ledger.commit_events_and_state(sid, pending_events, state)
    return state, emitted


def _init_quattro_multi_state(spec: dict[str, Any]) -> dict[str, Any]:
    cap = float(spec["isolated_capital_usdt"])
    syms = list(spec["parameters"]["symbols"])
    sl_cap = cap / float(len(syms))
    sleeves = {
        sym: {
            "symbol": sym,
            "instrument": f"{sym}-USDT",
            "initial_capital_usdt": sl_cap,
            "equity_usdt": sl_cap,
            "in_pos": False,
            "qty": 0.0,
            "avg_entry_price": 0.0,
            "stop_price": 0.0,
            "entry_bar_open_utc": None,
            "entry_bar_close_utc": None,
            "tr_fees_usdt": 0.0,
            "tr_slip_usdt": 0.0,
            "tr_funding_pnl_usdt": 0.0,
            "tr_notional_usdt": 0.0,
            "realized_net_pnl_usdt": 0.0,
            "unrealized_net_pnl_usdt": 0.0,
            "mtm_equity_usdt": sl_cap,
            "settled_trades_count": 0,
            "cumulative_fees_usdt": 0.0,
            "cumulative_slippage_usdt": 0.0,
            "cumulative_funding_pnl_usdt": 0.0,
            "cumulative_traded_notional_usdt": 0.0,
            "missing_funding_events": 0,
        }
        for sym in syms
    }
    return {
        "strategy_id": spec["strategy_id"],
        "strategy_kind": "FOUR_HOUR_QUATTRO_MULTI",
        "portfolio_type": spec["portfolio_type"],
        "native_timeframe": "4h",
        "initial_capital_usdt": cap,
        "sleeves": sleeves,
        "realized_net_pnl_usdt": 0.0,
        "unrealized_net_pnl_usdt": 0.0,
        "total_mtm_pnl_usdt": 0.0,
        "mtm_equity_usdt": cap,
        "mtm_roi_pct": 0.0,
        "peak_mtm_equity_usdt": cap,
        "max_drawdown_pct": 0.0,
        "cumulative_fees_usdt": 0.0,
        "cumulative_slippage_usdt": 0.0,
        "cumulative_funding_pnl_usdt": 0.0,
        "cumulative_traded_notional_usdt": 0.0,
        "settled_trades_count": 0,
        "open_positions_count": 0,
        "last_processed_bar_close_utc": None,
        "last_signal_snapshot": None,
        "fail_closed_reason": None,
    }


def _mark_quattro_multi_mtm(
    state: dict[str, Any],
    live_swap_prices: dict[str, float],
    cp: ExecutionCostProfile,
) -> None:
    """Update exact sleeve & portfolio MTM preserving `realized + unrealized == total_mtm_pnl`."""
    fee_r = cp.perp_taker_fee
    slip_r = cp.perp_half_spread + cp.base_slippage
    tot_real = tot_unreal = tot_mtm_eq = 0.0
    tot_fees = tot_slip = tot_fund = tot_not = 0.0
    tot_settled = open_cnt = 0

    for sym, sl in state["sleeves"].items():
        sl_init = float(sl["initial_capital_usdt"])
        sl_real = float(sl["realized_net_pnl_usdt"])
        if sl["in_pos"] and float(sl["qty"]) > 0.0:
            open_cnt += 1
            px = float(live_swap_prices.get(sym, sl["avg_entry_price"]))
            q = float(sl["qty"])
            est_exit = q * px * (fee_r + slip_r)
            mtm_eq = max(0.0, float(sl["equity_usdt"]) + q * (px - float(sl["avg_entry_price"])) - est_exit)
        else:
            mtm_eq = max(0.0, float(sl["equity_usdt"]))
        sl_unreal = (mtm_eq - sl_init) - sl_real
        sl["mtm_equity_usdt"] = round(mtm_eq, 6)
        sl["unrealized_net_pnl_usdt"] = round(sl_unreal, 6)
        tot_real += sl_real
        tot_unreal += sl_unreal
        tot_mtm_eq += mtm_eq
        tot_fees += float(sl["cumulative_fees_usdt"])
        tot_slip += float(sl["cumulative_slippage_usdt"])
        tot_fund += float(sl["cumulative_funding_pnl_usdt"])
        tot_not += float(sl["cumulative_traded_notional_usdt"])
        tot_settled += int(sl["settled_trades_count"])

    init_cap = float(state["initial_capital_usdt"])
    tot_mtm_pnl = tot_mtm_eq - init_cap
    peak = max(float(state.get("peak_mtm_equity_usdt", init_cap)), tot_mtm_eq)
    dd_pct = ((peak - tot_mtm_eq) / peak * 100.0) if peak > 0 else 0.0

    state["realized_net_pnl_usdt"] = round(tot_real, 6)
    state["unrealized_net_pnl_usdt"] = round(tot_unreal, 6)
    state["total_mtm_pnl_usdt"] = round(tot_mtm_pnl, 6)
    state["mtm_equity_usdt"] = round(tot_mtm_eq, 6)
    state["mtm_roi_pct"] = round(100.0 * tot_mtm_pnl / init_cap, 4)
    state["peak_mtm_equity_usdt"] = round(peak, 6)
    state["max_drawdown_pct"] = round(max(float(state.get("max_drawdown_pct", 0.0)), dd_pct), 4)
    state["cumulative_fees_usdt"] = round(tot_fees, 6)
    state["cumulative_slippage_usdt"] = round(tot_slip, 6)
    state["cumulative_funding_pnl_usdt"] = round(tot_fund, 6)
    state["cumulative_traded_notional_usdt"] = round(tot_not, 4)
    state["settled_trades_count"] = tot_settled
    state["open_positions_count"] = open_cnt


def _process_quattro_multi_strategy(
    spec: dict[str, Any],
    *,
    panels_by_sym: dict[str, pd.DataFrame],
    funding_by_sym: dict[str, pd.DataFrame],
    daily_regime: pd.Series | None,
    observed_det_regime_series: pd.Series | None,
    live_swap_prices: dict[str, float],
    cp: ExecutionCostProfile,
    ledger: Phase13AProspectiveLedger,
    now_dt: datetime,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Advance one 4H 3-sleeve Quattro Multi strategy strictly forward on newly confirmed closed 4H bars.

    Executes bar-close decisions IMMEDIATELY upon bar confirmation (`bar_close = bar_open + 4h`):
    - Eliminates 4-hour deferred execution lag, zombie post-exit positions, phantom drawdown, and
      same-bar entry/stop collisions while preserving exact continuous-market parity with
      `run_regime_gated_quattro_4h()` (`close[k] == open[k+1]`).
    - Evaluates midnight UTC (`20:00Z` bar close = `Day D+1 00:00Z`) strictly against Day D's
      freshly closed regime (`avail_reg.asof(bar_close)`), fixing stale previous-day midnight previews.
    - Enforces 48-hour daily regime freshness on regime-gated Quattro strategies.
    - Logs explicit `FUNDING_EVIDENCE_MISSING` events if an 8h funding boundary lacks verified data.
    """
    sid = spec["strategy_id"]
    params = spec["parameters"]
    syms = list(params["symbols"])
    allowed_raw = params.get("allowed_regimes")
    allowed_set = set(allowed_raw) if allowed_raw is not None else None
    hard_stop_pct = float(params.get("hard_stop_pct", 0.05))
    fee_r = cp.perp_taker_fee
    slip_r = cp.perp_half_spread + cp.base_slippage

    state = ledger.load_state(sid) or _init_quattro_multi_state(spec)
    pending_events: list[dict[str, Any]] = []

    if any((s not in panels_by_sym or panels_by_sym[s].empty) for s in syms):
        state["fail_closed_reason"] = "FAIL_CLOSED_MISSING_4H_SWAP_DATA"
        _mark_quattro_multi_mtm(state, live_swap_prices, cp)
        ledger.save_state(sid, state)
        return state, []

    common_idx = panels_by_sym[syms[0]].index
    for s in syms[1:]:
        common_idx = common_idx.intersection(panels_by_sym[s].index)
    common_idx = common_idx.sort_values()
    if len(common_idx) < 25:
        state["fail_closed_reason"] = f"FAIL_CLOSED_INSUFFICIENT_COMMON_4H_BARS: {len(common_idx)}"
        _mark_quattro_multi_mtm(state, live_swap_prices, cp)
        ledger.save_state(sid, state)
        return state, []

    latest_bar_open = common_idx[-1]
    latest_bar_close = latest_bar_open + pd.Timedelta(hours=4)
    age_h = (pd.Timestamp(now_dt) - latest_bar_close).total_seconds() / 3600.0
    if age_h > 12.0:
        state["fail_closed_reason"] = f"FAIL_CLOSED_STALE_4H_BAR: age_hours={age_h:.1f} > 12.0"
        _mark_quattro_multi_mtm(state, live_swap_prices, cp)
        ledger.save_state(sid, state)
        return state, []

    # Build strictly causal daily regime availability index:
    # Day D's daily bar closes at `D + 1d 00:00Z` -> governs `[D+1d 00:00Z, D+2d 00:00Z)`!
    avail_reg: pd.Series | None = None
    if allowed_set is not None:
        if daily_regime is None or daily_regime.empty:
            state["fail_closed_reason"] = "FAIL_CLOSED_MISSING_DAILY_REGIME"
            _mark_quattro_multi_mtm(state, live_swap_prices, cp)
            ledger.save_state(sid, state)
            return state, []
        avail_reg = daily_regime.copy()
        avail_reg.index = pd.to_datetime(avail_reg.index, utc=True).normalize() + pd.Timedelta(days=1)
        avail_reg = avail_reg[~avail_reg.index.duplicated(keep="last")].sort_index()
        reg_age_h = (latest_bar_close - avail_reg.index[-1]).total_seconds() / 3600.0
        if reg_age_h > 48.0:
            state["fail_closed_reason"] = f"FAIL_CLOSED_STALE_DAILY_REGIME: age_hours={reg_age_h:.1f} > 48.0"
            _mark_quattro_multi_mtm(state, live_swap_prices, cp)
            ledger.save_state(sid, state)
            return state, []

    avail_obs_reg: pd.Series | None = None
    if observed_det_regime_series is not None and not observed_det_regime_series.empty:
        avail_obs_reg = observed_det_regime_series.copy()
        avail_obs_reg.index = pd.to_datetime(avail_obs_reg.index, utc=True).normalize() + pd.Timedelta(days=1)
        avail_obs_reg = avail_obs_reg[~avail_obs_reg.index.duplicated(keep="last")].sort_index()

    state["fail_closed_reason"] = None

    def _lookup_regime_at(ts: pd.Timestamp, series: pd.Series | None, default_val: str) -> str:
        if series is None or series.empty or ts < series.index[0]:
            return default_val
        val = series.asof(ts)
        return str(val) if pd.notna(val) else default_val

    # Index settled funding maps by exact 4H boundary timestamp (00:00 / 08:00 / 16:00 UTC)
    f_maps: dict[str, dict[pd.Timestamp, tuple[float, str]]] = {}
    for s in syms:
        fm: dict[pd.Timestamp, tuple[float, str]] = {}
        fdf = funding_by_sym.get(s, pd.DataFrame())
        if not fdf.empty:
            t_f = fdf.copy()
            t_f["bar_4h"] = pd.to_datetime(t_f["timestamp"], utc=True).dt.floor("4h")
            for bts, grp in t_f.groupby("bar_4h"):
                fm[pd.Timestamp(bts)] = (float(grp["funding_rate"].sum()), str(grp["source"].iloc[-1]))
        f_maps[s] = fm

    last_done_raw = state.get("last_processed_bar_close_utc")
    is_inception = last_done_raw is None
    if is_inception:
        # Inception: freeze ONLY the latest confirmed 4H bar's signal snapshot (ZERO retroactive fill!)
        bars_to_process = [latest_bar_open]
    else:
        last_done_ts = pd.Timestamp(last_done_raw)
        if last_done_ts.tzinfo is None:
            last_done_ts = last_done_ts.tz_localize("UTC")
        bars_to_process = [ts for ts in common_idx if (ts + pd.Timedelta(hours=4)) > last_done_ts]

    def _close_sleeve(
        sl: dict[str, Any],
        sym: str,
        bar_close_iso: str,
        next_bar_close_iso: str,
        actual_exit_iso: str,
        px_raw: float,
        reason: str,
        obs_reg: str,
    ) -> None:
        q = float(sl["qty"])
        avg_ent = float(sl["avg_entry_price"])
        fill = px_raw * (1.0 - slip_r)
        notional = q * fill
        ef = notional * fee_r
        es = q * px_raw * slip_r
        gross = q * (px_raw - avg_ent)
        tot_f = float(sl["tr_fees_usdt"]) + ef
        tot_s = float(sl["tr_slip_usdt"]) + es
        tr_fund = float(sl["tr_funding_pnl_usdt"])
        net = gross - tot_f - tot_s + tr_fund

        sl["equity_usdt"] = round(max(0.0, float(sl["equity_usdt"]) + gross - ef - es), 6)
        sl["realized_net_pnl_usdt"] = round(float(sl["realized_net_pnl_usdt"]) + net, 6)
        sl["cumulative_fees_usdt"] = round(float(sl["cumulative_fees_usdt"]) + ef, 6)
        sl["cumulative_slippage_usdt"] = round(float(sl["cumulative_slippage_usdt"]) + es, 6)
        sl["cumulative_traded_notional_usdt"] = round(float(sl["cumulative_traded_notional_usdt"]) + notional, 4)
        sl["settled_trades_count"] = int(sl["settled_trades_count"]) + 1
        ent_open_iso = sl.get("entry_bar_open_utc")
        sl["in_pos"] = False
        sl["qty"] = 0.0
        sl["avg_entry_price"] = 0.0
        sl["stop_price"] = 0.0
        sl["entry_bar_open_utc"] = None
        sl["entry_bar_close_utc"] = None
        sl["tr_fees_usdt"] = 0.0
        sl["tr_slip_usdt"] = 0.0
        sl["tr_funding_pnl_usdt"] = 0.0
        sl["tr_notional_usdt"] = 0.0

        ev_id = f"{sid}:CLOSE:{sym}:{bar_close_iso}"
        payload = {
            "symbol": sym,
            "instrument": f"{sym}-USDT",
            "side": "LONG",
            "horizon": "4h",
            "opened_at_utc": ent_open_iso,
            "actual_exit_utc": actual_exit_iso,
            "entry_fill_price": round(avg_ent, 4),
            "exit_price": round(px_raw, 4),
            "exit_reason": reason,
            "market_regime": obs_reg,
            "gross_pnl_usdt": round(gross, 4),
            "fees_usdt": round(tot_f, 4),
            "slippage_usdt": round(tot_s, 4),
            "total_friction_usdt": round(tot_f + tot_s, 4),
            "funding_pnl_usdt": round(tr_fund, 4),
            "net_pnl_usdt": round(net, 4),
            "strategy_id": sid,
            "safety_mode": "PAPER_RESEARCH_ONLY",
        }
        pending_events.append(
            {
                "event_id": ev_id,
                "strategy_id": sid,
                "portfolio_type": spec["portfolio_type"],
                "timeframe": "4h",
                "event_type": "POSITION_CLOSED",
                "bar_close_utc": bar_close_iso,
                "next_bar_close_utc": next_bar_close_iso,
                "payload": payload,
                "emit_alert": True,
            }
        )

    for bar_open in bars_to_process:
        bar_open_iso = bar_open.strftime("%Y-%m-%dT%H:%M:%SZ")
        bar_close = bar_open + pd.Timedelta(hours=4)
        bar_close_iso = bar_close.strftime("%Y-%m-%dT%H:%M:%SZ")
        next_bar_close_iso = (bar_close + pd.Timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Regime governing execution at `bar_close` (at Day D 20:00Z close = Day D+1 00:00Z, uses Day D's newly closed regime!)
        reg_at_close = (
            _lookup_regime_at(bar_close, avail_reg, "UNKNOWN")
            if allowed_set is not None
            else "UNCONDITIONAL"
        )
        obs_reg_at_close = (
            reg_at_close
            if allowed_set is not None
            else _lookup_regime_at(bar_close, avail_obs_reg, "UNKNOWN")
        )
        reg_ok_at_close = True if allowed_set is None else (reg_at_close in allowed_set)
        per_sym_snap: dict[str, Any] = {}

        for sym in syms:
            df_s = panels_by_sym[sym]
            pos_i = int(df_s.index.get_loc(bar_open))
            cur_r = df_s.iloc[pos_i]
            open_px = float(cur_r["open"])
            low_px = float(cur_r["low"])
            close_px = float(cur_r["close"])
            cur_dhigh = float(cur_r["dhigh20"]) if np.isfinite(cur_r["dhigh20"]) else float("nan")
            cur_dlow = float(cur_r["dlow10"]) if np.isfinite(cur_r["dlow10"]) else float("nan")
            cur_dema = float(cur_r["d_ema200"]) if np.isfinite(cur_r["d_ema200"]) else float("nan")
            cur_atr = float(cur_r["atr14"]) if np.isfinite(cur_r["atr14"]) else float("nan")

            sl = state["sleeves"][sym]
            closed_this_bar = False
            opened_this_bar = False

            # Phase A: Manage positions held DURING `[bar_open, bar_close]` (gap stop -> intrabar stop)
            if sl["in_pos"]:
                stop_px = float(sl["stop_price"])
                if open_px <= stop_px:
                    _close_sleeve(sl, sym, bar_close_iso, next_bar_close_iso, bar_open_iso, open_px, "hard_stop_open_gap", obs_reg_at_close)
                    closed_this_bar = True
                elif low_px <= stop_px:
                    _close_sleeve(sl, sym, bar_close_iso, next_bar_close_iso, bar_close_iso, stop_px, "hard_stop", obs_reg_at_close)
                    closed_this_bar = True

            # Phase B: At exact `bar_close` instant — apply settled 8h funding at `bar_close`, then immediate exits!
            if sl["in_pos"]:
                f_info = f_maps[sym].get(bar_close)
                if f_info is not None:
                    fr_v, fr_src = f_info
                    if fr_v != 0.0:
                        fp = -(float(sl["qty"]) * close_px) * fr_v
                        sl["equity_usdt"] = round(float(sl["equity_usdt"]) + fp, 6)
                        sl["tr_funding_pnl_usdt"] = round(float(sl["tr_funding_pnl_usdt"]) + fp, 6)
                        sl["cumulative_funding_pnl_usdt"] = round(float(sl["cumulative_funding_pnl_usdt"]) + fp, 6)
                        pending_events.append(
                            {
                                "event_id": f"{sid}:FUNDING:{sym}:{bar_close_iso}",
                                "strategy_id": sid,
                                "portfolio_type": spec["portfolio_type"],
                                "timeframe": "4h",
                                "event_type": "FUNDING_APPLIED",
                                "bar_close_utc": bar_close_iso,
                                "next_bar_close_utc": next_bar_close_iso,
                                "payload": {
                                    "symbol": sym,
                                    "funding_rate": fr_v,
                                    "funding_pnl_usdt": round(fp, 6),
                                    "mark_close_price": close_px,
                                    "funding_evidence_source": fr_src,
                                },
                                "emit_alert": False,
                            }
                        )
                elif bar_close.hour in (0, 8, 16):
                    sl["missing_funding_events"] = int(sl.get("missing_funding_events", 0)) + 1
                    pending_events.append(
                        {
                            "event_id": f"{sid}:FUNDING_MISSING:{sym}:{bar_close_iso}",
                            "strategy_id": sid,
                            "portfolio_type": spec["portfolio_type"],
                            "timeframe": "4h",
                            "event_type": "FUNDING_EVIDENCE_MISSING",
                            "bar_close_utc": bar_close_iso,
                            "next_bar_close_utc": next_bar_close_iso,
                            "payload": {
                                "symbol": sym,
                                "funding_boundary_utc": bar_close_iso,
                                "note": "No verified OKX 8h funding rate available at settlement boundary; explicitly flagged (never silently zeroed).",
                            },
                            "emit_alert": False,
                        }
                    )

                if not reg_ok_at_close:
                    _close_sleeve(sl, sym, bar_close_iso, next_bar_close_iso, bar_close_iso, close_px, "regime_exit", obs_reg_at_close)
                    closed_this_bar = True
                elif np.isfinite(cur_dlow) and close_px < cur_dlow:
                    _close_sleeve(sl, sym, bar_close_iso, next_bar_close_iso, bar_close_iso, close_px, "donchian_exit", obs_reg_at_close)
                    closed_this_bar = True

            # Phase C: Immediate entry at `bar_close` when flat, not closed on this bar, and post-inception!
            breakout_now = bool(
                reg_ok_at_close
                and np.isfinite(cur_dhigh)
                and np.isfinite(cur_dema)
                and close_px > cur_dhigh
                and close_px > cur_dema
            )
            if (not is_inception) and (not closed_this_bar) and (not sl["in_pos"]) and breakout_now and float(sl["equity_usdt"]) > 50.0 / 3.0:
                notional = float(sl["equity_usdt"]) * 1.0
                ef = notional * fee_r
                es = notional * slip_r
                fill_e = close_px * (1.0 + slip_r)
                qty = notional / fill_e
                stop_px = close_px * (1.0 - hard_stop_pct)
                sl["equity_usdt"] = round(float(sl["equity_usdt"]) - ef - es, 6)
                sl["in_pos"] = True
                sl["qty"] = round(qty, 10)
                sl["avg_entry_price"] = round(close_px, 6)
                sl["stop_price"] = round(stop_px, 6)
                sl["entry_bar_open_utc"] = bar_close_iso
                sl["entry_bar_close_utc"] = bar_close_iso
                sl["tr_fees_usdt"] = round(ef, 6)
                sl["tr_slip_usdt"] = round(es, 6)
                sl["tr_funding_pnl_usdt"] = 0.0
                sl["tr_notional_usdt"] = round(notional, 4)
                sl["cumulative_fees_usdt"] = round(float(sl["cumulative_fees_usdt"]) + ef, 6)
                sl["cumulative_slippage_usdt"] = round(float(sl["cumulative_slippage_usdt"]) + es, 6)
                sl["cumulative_traded_notional_usdt"] = round(float(sl["cumulative_traded_notional_usdt"]) + notional, 4)
                opened_this_bar = True

                ev_id = f"{sid}:OPEN:{sym}:{bar_close_iso}"
                payload = {
                    "symbol": sym,
                    "instrument": f"{sym}-USDT",
                    "side": "LONG",
                    "horizon": "4h",
                    "entry_price": round(close_px, 4),
                    "stop_loss": round(stop_px, 4),
                    "take_profit": None,
                    "notional_usdt": round(notional, 2),
                    "fees_usdt": round(ef, 4),
                    "slippage_usdt": round(es, 4),
                    "market_regime": obs_reg_at_close,
                    "strategy_id": sid,
                    "safety_mode": "PAPER_RESEARCH_ONLY",
                }
                pending_events.append(
                    {
                        "event_id": ev_id,
                        "strategy_id": sid,
                        "portfolio_type": spec["portfolio_type"],
                        "timeframe": "4h",
                        "event_type": "POSITION_OPENED",
                        "bar_close_utc": bar_close_iso,
                        "next_bar_close_utc": next_bar_close_iso,
                        "payload": payload,
                        "emit_alert": True,
                    }
                )

            if opened_this_bar or (is_inception and breakout_now):
                sig_act = "LONG"
            elif closed_this_bar:
                sig_act = "CLOSE"
            elif sl["in_pos"]:
                sig_act = "HOLD_OPEN_LONG"
            else:
                sig_act = "NO_ACTION"

            per_sym_snap[sym] = {
                "instrument": f"{sym}-USDT",
                "observed_close": round(close_px, 4),
                "donchian_high_20": round(cur_dhigh, 4) if np.isfinite(cur_dhigh) else None,
                "donchian_low_10": round(cur_dlow, 4) if np.isfinite(cur_dlow) else None,
                "daily_ema200_causal": round(cur_dema, 4) if np.isfinite(cur_dema) else None,
                "atr14": round(cur_atr, 4) if np.isfinite(cur_atr) else None,
                "regime_up": bool(np.isfinite(cur_dema) and close_px > cur_dema),
                "in_position": bool(sl["in_pos"]),
                "entry_price": sl["avg_entry_price"] if sl["in_pos"] else None,
                "stop_loss": sl["stop_price"] if sl["in_pos"] else (round(close_px * (1.0 - hard_stop_pct), 4) if sig_act == "LONG" else None),
                "action": sig_act,
            }

        bar_snap = {
            "bar_open_utc": bar_open_iso,
            "bar_close_utc": bar_close_iso,
            "next_bar_close_utc": next_bar_close_iso,
            "native_timeframe": "4h",
            "market_regime": reg_at_close,
            "observed_market_regime": obs_reg_at_close,
            "regime_allowed": reg_ok_at_close,
            "per_symbol": per_sym_snap,
            "active_long_symbols": [s for s, d in per_sym_snap.items() if d["action"] == "LONG"],
            "open_position_symbols": [s for s, d in per_sym_snap.items() if d["in_position"]],
            "action": (
                "LONG"
                if any(d["action"] == "LONG" for d in per_sym_snap.values())
                else (
                    "CLOSE"
                    if any(d["action"] == "CLOSE" for d in per_sym_snap.values())
                    else ("HOLD_OPEN_LONG" if any(d["action"] == "HOLD_OPEN_LONG" for d in per_sym_snap.values()) else "NO_ACTION")
                )
            ),
        }
        pending_events.append(
            {
                "event_id": f"{sid}:SIGNAL:{bar_close_iso}",
                "strategy_id": sid,
                "portfolio_type": spec["portfolio_type"],
                "timeframe": "4h",
                "event_type": "BAR_SIGNAL_FROZEN",
                "bar_close_utc": bar_close_iso,
                "next_bar_close_utc": next_bar_close_iso,
                "payload": bar_snap,
                "emit_alert": False,
            }
        )
        state["last_signal_snapshot"] = bar_snap
        state["last_processed_bar_close_utc"] = bar_close_iso

    _mark_quattro_multi_mtm(state, live_swap_prices, cp)
    emitted = ledger.commit_events_and_state(sid, pending_events, state)
    return state, emitted


# ---------------------------------------------------------------------------
# Public Orchestration & Status Loader
# ---------------------------------------------------------------------------

def _build_strategy_status_row(spec: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Serialize one Phase 13A strategy into a clean, uniform live paper status record."""
    open_positions: list[dict[str, Any]] = []
    if spec["strategy_kind"] == "DAILY_BASKET_TRADELAB":
        hqty = state.get("holdings_qty") or {}
        if hqty:
            open_positions.append(
                {
                    "portfolio_id": f"PHASE13A_{spec['strategy_id']}_10K_1X",
                    "strategy_id": spec["strategy_id"],
                    "instrument": "7-ASSET-SPOT-BASKET",
                    "assets": sorted(hqty.keys()),
                    "side": "LONG",
                    "horizon": "1d",
                    "opened_at_utc": state.get("position_opened_at_utc"),
                    "exposure_x": state.get("active_exposure_x", 0.0),
                    "cost_basis_usdt": round(sum(float(v) for v in (state.get("holdings_cost_basis_usdt") or {}).values()), 2),
                }
            )
    else:
        for sym, sl in (state.get("sleeves") or {}).items():
            if sl.get("in_pos"):
                open_positions.append(
                    {
                        "portfolio_id": f"PHASE13A_{spec['strategy_id']}_10K_1X",
                        "strategy_id": spec["strategy_id"],
                        "instrument": f"{sym}-USDT",
                        "side": "LONG",
                        "horizon": "4h",
                        "opened_at_utc": sl.get("entry_bar_open_utc"),
                        "entry_fill_price": round(float(sl["avg_entry_price"]), 4),
                        "stop_loss": round(float(sl["stop_price"]), 4),
                        "notional_usdt": round(float(sl["tr_notional_usdt"]), 2),
                    }
                )

    settled_n = int(state.get("settled_trades_count", 0))
    missing_funding = sum(int(sl.get("missing_funding_events", 0) or 0) for sl in (state.get("sleeves") or {}).values())
    return {
        "strategy_id": spec["strategy_id"],
        "strategy_kind": spec["strategy_kind"],
        "portfolio_type": spec["portfolio_type"],
        "native_timeframe": spec["native_timeframe"],
        "regime_classifier_id": spec["regime_classifier_id"],
        "isolated_capital_usdt": float(spec["isolated_capital_usdt"]),
        "max_exposure_x": float(spec["max_exposure_x"]),
        "realized_net_pnl_usdt": round(float(state.get("realized_net_pnl_usdt", 0.0)), 4),
        "unrealized_net_pnl_usdt": round(float(state.get("unrealized_net_pnl_usdt", 0.0)), 4),
        "total_mtm_pnl_usdt": round(float(state.get("total_mtm_pnl_usdt", 0.0)), 4),
        "mtm_equity_usdt": round(float(state.get("mtm_equity_usdt", 10_000.0)), 4),
        "mtm_roi_pct": round(float(state.get("mtm_roi_pct", 0.0)), 4),
        "max_drawdown_pct": round(float(state.get("max_drawdown_pct", 0.0)), 4),
        "cumulative_fees_usdt": round(float(state.get("cumulative_fees_usdt", 0.0)), 4),
        "cumulative_slippage_usdt": round(float(state.get("cumulative_slippage_usdt", 0.0)), 4),
        "cumulative_funding_pnl_usdt": round(float(state.get("cumulative_funding_pnl_usdt", 0.0)), 4),
        "cumulative_traded_notional_usdt": round(float(state.get("cumulative_traded_notional_usdt", 0.0)), 2),
        "missing_funding_events": missing_funding,
        "mtm_price_missing": bool(state.get("mtm_price_missing", False)),
        "settled_trades": settled_n,
        "open_positions": len(open_positions),
        "open_positions_detail": open_positions,
        "last_processed_bar_close_utc": state.get("last_processed_bar_close_utc"),
        "latest_signal": state.get("last_signal_snapshot"),
        "fail_closed_reason": state.get("fail_closed_reason"),
        "historical_backtest_reference": spec["historical_backtest_reference"],
        "prospective_validation_status": (
            "FAIL_CLOSED_STALE_DATA"
            if state.get("fail_closed_reason")
            else ("PROSPECTIVE_OBSERVING_INSUFFICIENT_SAMPLE" if settled_n < 30 else "PROSPECTIVE_OBSERVING")
        ),
        "profitability_status": "PROFITABILITY_NOT_PROVEN",
        "operation_mode": "PAPER_RESEARCH_ONLY",
    }


def run_phase13a_live_paper_cycle(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
    cost_profile: ExecutionCostProfile | None = None,
    marketdata_db_path: Path | None = None,
    asset_1d_frames_override: dict[str, pd.DataFrame] | None = None,
    quattro_4h_override: dict[str, pd.DataFrame] | None = None,
    quattro_1d_override: dict[str, pd.DataFrame] | None = None,
    funding_8h_override: dict[str, pd.DataFrame] | None = None,
    det_regime_override: pd.Series | None = None,
    stat_regime_override: pd.Series | None = None,
    live_spot_prices_override: dict[str, float] | None = None,
    live_swap_prices_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute one idempotent, strictly causal live paper cycle for ALL 5 historically profitable Phase 12 strategies."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    cp = cost_profile or calibrate_okx_cost_profile()[0]
    one_way_spot = cp.spot_taker_fee + cp.spot_half_spread + cp.base_slippage
    prereg = ensure_phase13a_preregistration(cfg, cost_profile=cp)
    p13_dir = assert_workspace_path(cfg.artifacts_dir / "phase13a")
    ledger = Phase13AProspectiveLedger(p13_dir, read_only=False)

    # 1. Load live merged 7-asset spot 1D data + 3-asset swap 4H/1D + 8h settled funding + live prices
    if asset_1d_frames_override is not None:
        spot_1d_frames = asset_1d_frames_override
    else:
        spot_1d_frames = {
            sym: load_phase13a_spot_1d_merged(cfg, sym, db_path=marketdata_db_path)
            for sym in TRADELAB_BASKET_ASSETS
        }

    if live_spot_prices_override is not None:
        live_spot_prices = dict(live_spot_prices_override)
        live_spot_meta = {s: {"price": p, "source": "override", "fresh": True} for s, p in live_spot_prices.items()}
    else:
        live_spot_meta = load_phase13a_live_spot_prices(cfg, TRADELAB_BASKET_ASSETS, db_path=marketdata_db_path, now_utc=now_dt)
        live_spot_prices = {s: float(d["price"]) for s, d in live_spot_meta.items()}

    if quattro_4h_override is not None and quattro_1d_override is not None:
        q4_frames = quattro_4h_override
        q1_frames = quattro_1d_override
    else:
        q4_frames = {sym: load_live_ohlcv_merged(cfg, sym, "swap", "4h") for sym in QUATTRO_SWAP_ASSETS}
        q1_frames = {sym: load_live_ohlcv_merged(cfg, sym, "swap", "1d") for sym in QUATTRO_SWAP_ASSETS}

    if funding_8h_override is not None:
        fund_frames = funding_8h_override
    else:
        fund_frames = {
            sym: load_phase13a_settled_funding_8h(cfg, sym, db_path=marketdata_db_path, now_utc=now_dt)
            for sym in QUATTRO_SWAP_ASSETS
        }

    if live_swap_prices_override is not None:
        live_swap_prices = dict(live_swap_prices_override)
        live_swap_meta = {s: {"price": p, "source": "override", "fresh": True} for s, p in live_swap_prices.items()}
    else:
        live_swap_meta = load_phase13a_live_swap_prices(cfg, QUATTRO_SWAP_ASSETS, now_utc=now_dt)
        live_swap_prices = {s: float(d["price"]) for s, d in live_swap_meta.items()}

    # 2. Compute exact causal daily regime series (BOTH REGIME_DET_V1 and REGIME_STAT_GAUSSIAN_HMM_V1)
    if det_regime_override is not None and stat_regime_override is not None:
        det_reg_s, stat_reg_s = det_regime_override, stat_regime_override
    else:
        det_reg_s, stat_reg_s = _compute_daily_regime_series_live(
            cfg,
            now_dt,
            marketdata_db_path=marketdata_db_path,
            btc_1d_override=spot_1d_frames.get("BTC") if asset_1d_frames_override is not None else None,
            btc_4h_override=q4_frames.get("BTC") if quattro_4h_override is not None else None,
        )

    # 3. Compute shared causal feature panels once per cycle (fail-closed per family)
    tl_panel: pd.DataFrame | None = None
    tl_prices_df: pd.DataFrame | None = None
    tl_err: str | None = None
    try:
        tl_panel, tl_prices_df = compute_tradelab_basket_causal_panel(
            spot_1d_frames,
            required_assets=TRADELAB_BASKET_ASSETS,
            one_way_rebalance_cost=one_way_spot,
            now_utc=now_dt,
        )
    except Exception as exc:
        tl_err = str(exc)

    quattro_panels: dict[str, pd.DataFrame] = {}
    quattro_err: str | None = None
    try:
        for sym in QUATTRO_SWAP_ASSETS:
            quattro_panels[sym] = compute_quattro_4h_causal_panel(
                q4_frames[sym], q1_frames[sym], now_utc=now_dt
            )
    except Exception as exc:
        quattro_err = str(exc)

    # 4. Advance all 5 isolated strategies strictly independently
    strategy_rows: list[dict[str, Any]] = []
    newly_emitted_events: list[dict[str, Any]] = []
    all_open_positions: list[dict[str, Any]] = []

    for spec in PHASE13A_STRATEGY_SPECS:
        sid = spec["strategy_id"]
        if spec["strategy_kind"] == "DAILY_BASKET_TRADELAB":
            if tl_panel is None or tl_prices_df is None:
                st = ledger.load_state(sid) or _init_daily_basket_state(spec)
                st["fail_closed_reason"] = tl_err or "FAIL_CLOSED_TRADELAB_DATA_ERROR"
                _mark_daily_basket_mtm(st, live_spot_prices, cp)
                ledger.save_state(sid, st)
                evs: list[dict[str, Any]] = []
            else:
                reg_s = (
                    None
                    if spec["regime_classifier_id"] == "NONE"
                    else (stat_reg_s if spec["regime_classifier_id"] == "REGIME_STAT_GAUSSIAN_HMM_V1" else det_reg_s)
                )
                st, evs = _process_daily_basket_strategy(
                    spec,
                    panel=tl_panel,
                    prices_df=tl_prices_df,
                    regime_series=reg_s,
                    observed_det_regime_series=det_reg_s,
                    live_spot_prices=live_spot_prices,
                    cp=cp,
                    ledger=ledger,
                    now_dt=now_dt,
                )
        else:
            if quattro_err is not None or len(quattro_panels) < len(QUATTRO_SWAP_ASSETS):
                st = ledger.load_state(sid) or _init_quattro_multi_state(spec)
                st["fail_closed_reason"] = quattro_err or "FAIL_CLOSED_QUATTRO_DATA_ERROR"
                _mark_quattro_multi_mtm(st, live_swap_prices, cp)
                ledger.save_state(sid, st)
                evs = []
            else:
                reg_s = det_reg_s if spec["regime_classifier_id"] == "REGIME_DET_V1" else None
                st, evs = _process_quattro_multi_strategy(
                    spec,
                    panels_by_sym=quattro_panels,
                    funding_by_sym=fund_frames,
                    daily_regime=reg_s,
                    observed_det_regime_series=det_reg_s,
                    live_swap_prices=live_swap_prices,
                    cp=cp,
                    ledger=ledger,
                    now_dt=now_dt,
                )

        row = _build_strategy_status_row(spec, st)
        strategy_rows.append(row)
        newly_emitted_events.extend(evs)
        all_open_positions.extend(row["open_positions_detail"])

    integ = ledger.verify_integrity()
    status_doc = {
        "phase": "PHASE_13A_PROFITABLE_CANDIDATES_LIVE_STATUS",
        "status": "OK" if integ.get("status") == "PASS" else "LEDGER_INTEGRITY_FAIL",
        "updated_at_utc": now_iso,
        "updated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "preregistration_sha256": prereg.get("preregistration_sha256"),
        "ledger_integrity": integ,
        "latest_det_regime": str(det_reg_s.iloc[-1]) if not det_reg_s.empty else "UNKNOWN",
        "latest_stat_regime": str(stat_reg_s.iloc[-1]) if not stat_reg_s.empty else "UNKNOWN",
        "capital_isolation_note": "Each of the 5 Phase 13A strategies operates an isolated 10,000 USDT / 1x paper account; NEVER combine accounts or present historical backtest returns as proven live profitability.",
        "live_market_data_sources": {
            "spot_7_assets": {s: {"source": d["source"], "fresh": d["fresh"]} for s, d in live_spot_meta.items()},
            "swap_3_assets": {s: {"source": d["source"], "fresh": d["fresh"]} for s, d in live_swap_meta.items()},
        },
        "strategies_count": len(strategy_rows),
        "total_open_positions_across_isolated_accounts": len(all_open_positions),
        "newly_emitted_events_count": len(newly_emitted_events),
        "newly_emitted_events": newly_emitted_events,
        "open_positions": all_open_positions,
        "strategies": strategy_rows,
    }
    _atomic_write_text(p13_dir / "phase13a_live_status.json", json.dumps(status_doc, indent=2, ensure_ascii=False))
    return status_doc


def load_phase13a_live_status(cfg: AppConfig | None = None) -> dict[str, Any] | None:
    """Read `artifacts/phase13a/phase13a_live_status.json` read-only (returns None if not yet initialized)."""
    cfg = cfg or load_config()
    p = cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
