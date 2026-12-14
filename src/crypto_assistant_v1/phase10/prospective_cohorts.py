"""Phase 10 Section 4: Separately Pre-Registered Prospective Research Cohorts (A–H).

Implements an immutable, trigger-protected SQLite (WAL + busy_timeout) + SHA-256 hash-chained JSONL ledger
(`artifacts/phase10/prospective_cohorts.db`) strictly separating:
1. `cohort_forecasts` (EVERY cohort x symbol x 6 horizons [15m..24h], including NO_SIGNAL / losing forecasts)
2. `cohort_simulated_trades` (ONLY eligible non-overlapping simulated entries frozen pre-outcome with SL/TP/costs)
3. `cohort_outcomes` (immutable post-maturity reconciliation with >60m sleep 1m history catch-up, contiguous path
   check, exact realized 8h perpetual funding cashflows, forecast p_up propagation, and NULL directional_correct
   for NEUTRAL / DATA_WARMUP_INSUFFICIENT forecasts).

Enforces strict epistemic separation: NEVER reinterprets subjective commentary as a quantitative trading signal.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.models.targets import HORIZON_MINUTES
from crypto_assistant_v1.paper.runner import _fetch_okx_historical_1m_window
from crypto_assistant_v1.phase9.microstructure_collector import DEFAULT_MIN_WALL_NOTIONAL_BY_SYM
from crypto_assistant_v1.phase9.ops_service import _atomic_write_json, _safe_load_json, exclusive_ops_lock
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets

COHORT_HORIZONS: tuple[str, ...] = ("15m", "1h", "4h", "8h", "12h", "24h")
SIMULATED_EXECUTION_RULES: dict[str, Any] = {
    "market_type": "perp",
    "leverage": 1.0,
    "notional_per_trade_usdt": 10_000.0,
    "entry_fee_rate": 0.0005,
    "exit_fee_rate": 0.0005,
    "base_half_spread_bps": 1.5,
    "impact_coefficient_bps": 15.0,
    "sl_slippage_multiplier": 1.5,
    "funding_settlement": "REALIZED_8H_UTC_SETTLEMENTS_IN_HOLDING_WINDOW",
    "intrabar_ordering": "CONSERVATIVE_SL_BEFORE_TP",
    "overlapping_positions_per_cohort_symbol_horizon": "PROHIBITED",
}

PROSPECTIVE_COHORT_SPECS: list[dict[str, Any]] = [
    {
        "cohort_id": "COHORT_A_SHORT_SQUEEZE_CONT",
        "letter": "A",
        "name": "Short Squeeze Continuation",
        "name_zh": "空头挤压延续",
        "direction_mode": "LONG_ONLY",
        "entry_conditions": {
            "funding_rate_max": -0.00005,
            "ret_4h_atr_min": 0.65,
            "perp_taker_buy_ratio_min": 0.54,
            "oi_change_4h_max": -0.004,
        },
        "invalidation_sl_atr_mult": 1.5,
        "target_tp_atr_mult": 2.5,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "4h",
    },
    {
        "cohort_id": "COHORT_B_SHORT_SQUEEZE_EXHAUST",
        "letter": "B",
        "name": "Short Squeeze Exhaustion and Reversal",
        "name_zh": "空头挤压衰竭与反转",
        "direction_mode": "SHORT_ONLY",
        "entry_conditions": {
            "ret_12h_atr_min": 2.2,
            "oi_change_12h_max": -0.015,
            "perp_taker_buy_ratio_max": 0.48,
            "upper_wick_fraction_min": 0.30,
        },
        "invalidation_sl_atr_mult": 1.5,
        "target_tp_atr_mult": 2.2,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "12h",
    },
    {
        "cohort_id": "COHORT_C_LONG_LIQ_CASCADE_EXHAUST",
        "letter": "C",
        "name": "Long Liquidation Cascade Exhaustion",
        "name_zh": "多头强平瀑布衰竭反转",
        "direction_mode": "LONG_ONLY",
        "entry_conditions": {
            "min_liq_baseline_hours": 12,
            "trailing_1h_long_liq_multiple_min": 3.0,
            "recent_15m_liq_decay_ratio_max": 0.35,
            "price_reclaims_prev_15m_low": True,
        },
        "invalidation_sl_atr_mult": 1.25,
        "target_tp_atr_mult": 2.25,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "4h",
    },
    {
        "cohort_id": "COHORT_D_SPOT_PERP_DIVERGENCE",
        "letter": "D",
        "name": "Persistent Spot/Perpetual Divergence",
        "name_zh": "持续现货/永续流量背离",
        "direction_mode": "LONG_AND_SHORT",
        "entry_conditions": {
            "cvd_window_1h_bars": 12,
            "zscore_rolling_window_1h_bars": 72,
            "spot_minus_perp_cvd_z_abs_min": 1.25,
            "min_consecutive_divergent_bars": 2,
        },
        "invalidation_sl_atr_mult": 1.5,
        "target_tp_atr_mult": 2.2,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "12h",
    },
    {
        "cohort_id": "COHORT_E_BREAKOUT_RETEST",
        "letter": "E",
        "name": "Breakout with Confirmed Retest",
        "name_zh": "突破与回踩确认",
        "direction_mode": "LONG_AND_SHORT",
        "entry_conditions": {
            "donchian_window_1h": 48,
            "retest_lookback_1h_bars": 6,
            "retest_tolerance_atr": 0.35,
            "vol_confirm_mult": 1.10,
            "uses_true_broken_level_ffill": True,
        },
        "invalidation_sl_atr_mult": 1.5,
        "target_tp_atr_mult": 3.0,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "24h",
    },
    {
        "cohort_id": "COHORT_F_RESISTANCE_REJECTION",
        "letter": "F",
        "name": "Resistance / Support Rejection",
        "name_zh": "关键阻力/支撑位拒绝",
        "direction_mode": "LONG_AND_SHORT",
        "entry_conditions": {
            "range_window_1h": 48,
            "min_sweep_atr": 0.15,
            "min_rejection_wick_fraction": 0.35,
        },
        "invalidation_sl_atr_mult": 1.25,
        "target_tp_atr_mult": 2.25,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "12h",
    },
    {
        "cohort_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
        "letter": "G",
        "name": "Persistent Order Book Imbalance",
        "name_zh": "持续盘口深度失衡",
        "direction_mode": "LONG_AND_SHORT",
        "entry_conditions": {
            "top10_imbalance_abs_min": 0.35,
            "min_consecutive_snapshots": 4,
            "max_snapshot_age_seconds": 180,
        },
        "invalidation_sl_atr_mult": 1.0,
        "target_tp_atr_mult": 1.8,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "15m",
    },
    {
        "cohort_id": "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
        "letter": "H",
        "name": "Liquidity Wall Absorption and Cancellation",
        "name_zh": "流动性挂单墙吸收与撤单",
        "direction_mode": "LONG_AND_SHORT",
        "entry_conditions": {
            "detector_version_required": "v2_v3_or_v4_side_filtered_50lvl",
            "lookback_minutes": 15,
            "absorbed_ask_wall_bias": "LONG",
            "absorbed_bid_wall_bias": "SHORT",
            "cancelled_bid_wall_bias": "SHORT",
            "cancelled_ask_wall_bias": "LONG",
            "min_wall_notional_btc_eth_usdt": 25_000.0,
            "min_wall_notional_sol_usdt": 10_000.0,
        },
        "invalidation_sl_atr_mult": 1.0,
        "target_tp_atr_mult": 1.8,
        "horizons": list(COHORT_HORIZONS),
        "primary_horizon": "1h",
    },
]


def _canonical_hash(payload: dict[str, Any], prev_hash: str) -> str:
    raw = json.dumps({"prev_hash": prev_hash, "payload": payload}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_barrier_consistent_expected_net_return(
    p_dir: float,
    sl_pct: float,
    tp_pct: float,
    atr_1h_pct: float,
    horizon_minutes: int,
    rt_cost: float,
) -> float:
    """Horizon- and barrier-consistent expected net return anchored at random-walk first-passage probability.

    Under a zero-drift random walk, P(TP before SL) = SL / (SL + TP), NOT 0.50!
    Tilts that neutral barrier hit probability by directional edge `(p_dir - 0.5)` and scales by
    horizon volatility reachability `min(1.0, sqrt(horizon_hours) * atr_1h_pct / sl_pct)`.
    """
    sl = max(float(sl_pct), 1e-4)
    tp = max(float(tp_pct), 1e-4)
    p0_tbs = sl / (sl + tp)
    edge = float(p_dir) - 0.50
    p_tbs = float(np.clip(p0_tbs + edge * (4.0 * p0_tbs * (1.0 - p0_tbs)), 0.02, 0.98))
    h_hours = max(float(horizon_minutes) / 60.0, 0.25)
    reach = min(1.0, (math.sqrt(h_hours) * max(float(atr_1h_pct), 1e-4)) / sl)
    barrier_ev = p_tbs * tp - (1.0 - p_tbs) * sl
    # Blend reached-barrier EV and unreached directional drift EV cleanly
    drift_ev = (2.0 * float(p_dir) - 1.0) * (math.sqrt(h_hours) * max(float(atr_1h_pct), 1e-4) * 0.65)
    gross_ev = reach * barrier_ev + (1.0 - reach) * drift_ev
    return float(gross_ev - rt_cost)


def create_phase10_cohort_preregistration(
    cfg: AppConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Seal Phase 10 A–H prospective cohorts protocol with SHA-256 BEFORE recording any cohort rows."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase10")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "prospective_cohorts_preregistration.json"
    if target.exists() and not overwrite:
        return json.loads(target.read_text(encoding="utf-8"))

    now_iso = utc_now_iso()
    doc = {
        "protocol_version": "CRYPTO_ASSISTANT_V1_PHASE10_COHORTS_PREREG_V1",
        "preregistered_at_utc": now_iso,
        "preregistered_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "epistemic_rules": {
            "subjective_commentary_is_never_a_trading_signal": True,
            "record_all_eligible_signals_including_losers": True,
            "retrospective_cherry_picking_prohibited": True,
            "separate_forecasts_from_simulated_trades": True,
            "no_optimization_against_previously_inspected_sets": True,
        },
        "horizons_evaluated": list(COHORT_HORIZONS),
        "simulated_execution_rules": SIMULATED_EXECUTION_RULES,
        "cohorts": PROSPECTIVE_COHORT_SPECS,
        "total_cohorts": len(PROSPECTIVE_COHORT_SPECS),
    }
    digest = hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    doc["preregistration_sha256"] = digest
    target.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


class ProspectiveCohortLedger:
    """Append-only, trigger-protected WAL SQLite + hash-chained JSONL ledger for Phase 10 Cohorts A–H."""

    GENESIS_HASH = "0" * 64

    def __init__(self, base_dir: Path, read_only: bool = False) -> None:
        self.base_dir = assert_workspace_path(base_dir)
        self.read_only = bool(read_only)
        if not self.read_only:
            self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.base_dir / "prospective_cohorts.db"
        self.forecasts_jsonl = self.base_dir / "cohort_forecasts.jsonl"
        self.trades_jsonl = self.base_dir / "cohort_simulated_trades.jsonl"
        self.outcomes_jsonl = self.base_dir / "cohort_outcomes.jsonl"
        if not self.read_only:
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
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
                    conn.execute("PRAGMA busy_timeout = 30000")
                    conn.execute("PRAGMA query_only = ON")
                    conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                    return conn
                except Exception as exc:
                    last_exc = exc
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
            raise last_exc if last_exc is not None else sqlite3.OperationalError(f"Unable to open {self.db_path}")
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cohort_forecasts (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    forecast_id TEXT UNIQUE NOT NULL,
                    frozen_at_utc TEXT NOT NULL,
                    resolve_after_utc TEXT NOT NULL,
                    bar_close_utc TEXT NOT NULL,
                    cluster_day_utc TEXT NOT NULL,
                    cohort_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    observed_price REAL NOT NULL,
                    market_bias TEXT NOT NULL,
                    p_up_forecast REAL NOT NULL,
                    eligible_trade_signal INTEGER NOT NULL,
                    data_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_cohort_fc_dedupe
                ON cohort_forecasts(cohort_id, symbol, horizon, bar_close_utc)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cohort_simulated_trades (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_id TEXT UNIQUE NOT NULL,
                    forecast_id TEXT NOT NULL,
                    frozen_at_utc TEXT NOT NULL,
                    resolve_after_utc TEXT NOT NULL,
                    cluster_day_utc TEXT NOT NULL,
                    cohort_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    invalidation_price REAL NOT NULL,
                    target_price REAL NOT NULL,
                    expected_net_return REAL NOT NULL,
                    notional_usdt REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            # Safely upgrade empty cohort_outcomes table so directional_correct allows NULL for NEUTRAL forecasts
            has_out = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='cohort_outcomes'"
            ).fetchone()[0]
            if has_out:
                out_cnt = conn.execute("SELECT COUNT(*) FROM cohort_outcomes").fetchone()[0]
                col_info = {r[1]: r[3] for r in conn.execute("PRAGMA table_info(cohort_outcomes)").fetchall()}
                if out_cnt == 0 and col_info.get("directional_correct", 0) == 1:
                    conn.execute("DROP TABLE cohort_outcomes")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cohort_outcomes (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    outcome_id TEXT UNIQUE NOT NULL,
                    record_kind TEXT NOT NULL,
                    ref_id TEXT UNIQUE NOT NULL,
                    settled_at_utc TEXT NOT NULL,
                    cohort_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    cluster_day_utc TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    maturity_price REAL NOT NULL,
                    exit_reason TEXT NOT NULL,
                    directional_correct INTEGER,
                    brier_error REAL NOT NULL,
                    log_loss_val REAL NOT NULL,
                    target_before_stop_hit INTEGER,
                    gross_pnl_usdt REAL NOT NULL,
                    execution_cost_usdt REAL NOT NULL,
                    funding_pnl_usdt REAL NOT NULL,
                    net_pnl_usdt REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            for tbl in ("cohort_forecasts", "cohort_simulated_trades", "cohort_outcomes"):
                conn.execute(
                    f"""
                    CREATE TRIGGER IF NOT EXISTS prevent_{tbl}_update
                    BEFORE UPDATE ON {tbl}
                    BEGIN SELECT RAISE(ABORT, 'Prospective cohort ledger is immutable: UPDATE forbidden'); END;
                    """
                )
                conn.execute(
                    f"""
                    CREATE TRIGGER IF NOT EXISTS prevent_{tbl}_delete
                    BEFORE DELETE ON {tbl}
                    BEGIN SELECT RAISE(ABORT, 'Prospective cohort ledger is immutable: DELETE forbidden'); END;
                    """
                )
            conn.commit()

    def _last_hash(self, conn: sqlite3.Connection, table: str) -> str:
        row = conn.execute(f"SELECT record_hash FROM {table} ORDER BY seq DESC LIMIT 1").fetchone()
        return str(row[0]) if row else self.GENESIS_HASH

    def has_forecast_for_bar(self, cohort_id: str, symbol: str, horizon: str, bar_close_utc: str) -> bool:
        with self._connect() as conn:
            cnt = conn.execute(
                """
                SELECT COUNT(*) FROM cohort_forecasts
                WHERE cohort_id = ? AND symbol = ? AND horizon = ? AND bar_close_utc = ?
                """,
                (cohort_id, symbol, horizon, bar_close_utc),
            ).fetchone()[0]
        return int(cnt) > 0

    def freeze_forecast(self, rec: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            prev_h = self._last_hash(conn, "cohort_forecasts")
            payload = dict(rec)
            r_hash = _canonical_hash(payload, prev_h)
            conn.execute(
                """
                INSERT INTO cohort_forecasts (
                    forecast_id, frozen_at_utc, resolve_after_utc, bar_close_utc, cluster_day_utc,
                    cohort_id, symbol, horizon, observed_price, market_bias, p_up_forecast,
                    eligible_trade_signal, data_status, payload_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["forecast_id"],
                    payload["frozen_at_utc"],
                    payload["resolve_after_utc"],
                    payload["bar_close_utc"],
                    payload["cluster_day_utc"],
                    payload["cohort_id"],
                    payload["symbol"],
                    payload["horizon"],
                    float(payload["observed_price"]),
                    payload["market_bias"],
                    float(payload["p_up_forecast"]),
                    int(payload["eligible_trade_signal"]),
                    payload["data_status"],
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    prev_h,
                    r_hash,
                ),
            )
            conn.commit()
        entry = {"prev_hash": prev_h, "record_hash": r_hash, "payload": payload}
        with self.forecasts_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def has_open_simulated_trade(self, cohort_id: str, symbol: str, horizon: str) -> bool:
        with self._connect() as conn:
            cnt = conn.execute(
                """
                SELECT COUNT(*) FROM cohort_simulated_trades t
                LEFT JOIN cohort_outcomes o ON o.ref_id = t.trade_id
                WHERE t.cohort_id = ? AND t.symbol = ? AND t.horizon = ? AND o.ref_id IS NULL
                """,
                (cohort_id, symbol, horizon),
            ).fetchone()[0]
        return int(cnt) > 0

    def freeze_simulated_trade(self, rec: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            prev_h = self._last_hash(conn, "cohort_simulated_trades")
            payload = dict(rec)
            r_hash = _canonical_hash(payload, prev_h)
            conn.execute(
                """
                INSERT INTO cohort_simulated_trades (
                    trade_id, forecast_id, frozen_at_utc, resolve_after_utc, cluster_day_utc,
                    cohort_id, symbol, horizon, side, entry_price, invalidation_price,
                    target_price, expected_net_return, notional_usdt, payload_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["trade_id"],
                    payload["forecast_id"],
                    payload["frozen_at_utc"],
                    payload["resolve_after_utc"],
                    payload["cluster_day_utc"],
                    payload["cohort_id"],
                    payload["symbol"],
                    payload["horizon"],
                    payload["side"],
                    float(payload["entry_price"]),
                    float(payload["invalidation_price"]),
                    float(payload["target_price"]),
                    float(payload["expected_net_return"]),
                    float(payload["notional_usdt"]),
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    prev_h,
                    r_hash,
                ),
            )
            conn.commit()
        entry = {"prev_hash": prev_h, "record_hash": r_hash, "payload": payload}
        with self.trades_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def record_outcome(self, rec: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            prev_h = self._last_hash(conn, "cohort_outcomes")
            payload = dict(rec)
            r_hash = _canonical_hash(payload, prev_h)
            dir_val = payload.get("directional_correct")
            conn.execute(
                """
                INSERT INTO cohort_outcomes (
                    outcome_id, record_kind, ref_id, settled_at_utc, cohort_id, symbol, horizon,
                    cluster_day_utc, entry_price, maturity_price, exit_reason, directional_correct,
                    brier_error, log_loss_val, target_before_stop_hit, gross_pnl_usdt,
                    execution_cost_usdt, funding_pnl_usdt, net_pnl_usdt, payload_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["outcome_id"],
                    payload["record_kind"],
                    payload["ref_id"],
                    payload["settled_at_utc"],
                    payload["cohort_id"],
                    payload["symbol"],
                    payload["horizon"],
                    payload["cluster_day_utc"],
                    float(payload["entry_price"]),
                    float(payload["maturity_price"]),
                    payload["exit_reason"],
                    int(dir_val) if dir_val is not None else None,
                    float(payload["brier_error"]),
                    float(payload["log_loss_val"]),
                    payload.get("target_before_stop_hit"),
                    float(payload["gross_pnl_usdt"]),
                    float(payload["execution_cost_usdt"]),
                    float(payload["funding_pnl_usdt"]),
                    float(payload["net_pnl_usdt"]),
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    prev_h,
                    r_hash,
                ),
            )
            conn.commit()
        entry = {"prev_hash": prev_h, "record_hash": r_hash, "payload": payload}
        with self.outcomes_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def verify_integrity(self) -> dict[str, Any]:
        """Full cryptographic, column-parity, JSONL-payload, orphan, and maturity tamper audit (parity with V1)."""
        errors: list[str] = []
        counts: dict[str, int] = {}
        missing_tr: list[str] = []

        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            triggers = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall()
            }
            expected_triggers = {
                f"prevent_{t}_{op}"
                for t in ("cohort_forecasts", "cohort_simulated_trades", "cohort_outcomes")
                for op in ("update", "delete")
            }
            missing_tr = sorted(expected_triggers - triggers)
            if missing_tr:
                errors.append(f"missing_immutability_triggers:{missing_tr}")

            fc_resolve_map: dict[str, str] = {}
            tr_resolve_map: dict[str, str] = {}

            table_specs = (
                (
                    "cohort_forecasts",
                    self.forecasts_jsonl,
                    ("forecast_id", "frozen_at_utc", "resolve_after_utc", "bar_close_utc", "cluster_day_utc", "cohort_id", "symbol", "horizon", "market_bias", "data_status"),
                    ("eligible_trade_signal",),
                    ("observed_price", "p_up_forecast"),
                ),
                (
                    "cohort_simulated_trades",
                    self.trades_jsonl,
                    ("trade_id", "forecast_id", "frozen_at_utc", "resolve_after_utc", "cluster_day_utc", "cohort_id", "symbol", "horizon", "side"),
                    (),
                    ("entry_price", "invalidation_price", "target_price", "expected_net_return", "notional_usdt"),
                ),
                (
                    "cohort_outcomes",
                    self.outcomes_jsonl,
                    ("outcome_id", "record_kind", "ref_id", "settled_at_utc", "cohort_id", "symbol", "horizon", "cluster_day_utc", "exit_reason"),
                    ("directional_correct", "target_before_stop_hit"),
                    ("entry_price", "maturity_price", "brier_error", "log_loss_val", "gross_pnl_usdt", "execution_cost_usdt", "funding_pnl_usdt", "net_pnl_usdt"),
                ),
            )

            for tbl, jpath, str_cols, int_cols, float_cols in table_specs:
                rows = conn.execute(f"SELECT * FROM {tbl} ORDER BY seq ASC").fetchall()
                counts[tbl] = len(rows)
                expected_prev = self.GENESIS_HASH
                db_records: list[tuple[str, str, str]] = []

                for row in rows:
                    p_str = str(row["payload_json"])
                    try:
                        p_dict = json.loads(p_str)
                    except json.JSONDecodeError as exc:
                        errors.append(f"{tbl}:corrupt_payload_json_at_seq_{row['seq']}:{exc}")
                        break
                    p_hash = str(row["prev_hash"])
                    r_hash = str(row["record_hash"])
                    if p_hash != expected_prev:
                        errors.append(f"{tbl}:broken_prev_hash_at_seq_{row['seq']}")
                        break
                    recomp = _canonical_hash(p_dict, p_hash)
                    if recomp != r_hash:
                        errors.append(f"{tbl}:hash_mismatch_at_seq_{row['seq']}")
                        break
                    # Full column <-> payload parity across ALL string, integer/nullable, and numeric/PnL columns!
                    col_err = False
                    for col in str_cols:
                        if str(row[col]) != str(p_dict.get(col)):
                            errors.append(f"{tbl}:column_payload_mismatch:{col}_at_seq_{row['seq']}")
                            col_err = True
                            break
                    if not col_err:
                        for col in int_cols:
                            db_v = row[col]
                            p_v = p_dict.get(col)
                            db_norm = int(db_v) if db_v is not None else None
                            p_norm = int(p_v) if p_v is not None else None
                            if db_norm != p_norm:
                                errors.append(f"{tbl}:column_payload_mismatch:{col}_at_seq_{row['seq']}")
                                col_err = True
                                break
                    if not col_err:
                        for col in float_cols:
                            db_v = row[col]
                            p_v = p_dict.get(col)
                            if db_v is None or p_v is None or abs(float(db_v) - float(p_v)) > 1e-9:
                                errors.append(f"{tbl}:column_payload_mismatch:{col}_at_seq_{row['seq']}")
                                col_err = True
                                break
                    # Temporal order & foreign-key orphan checks
                    if tbl in ("cohort_forecasts", "cohort_simulated_trades"):
                        if to_utc(str(row["resolve_after_utc"])) <= to_utc(str(row["frozen_at_utc"])):
                            errors.append(f"{tbl}:invalid_maturity_order_at_seq_{row['seq']}")
                        if tbl == "cohort_forecasts":
                            fc_resolve_map[str(row["forecast_id"])] = str(row["resolve_after_utc"])
                        else:
                            if str(row["forecast_id"]) not in fc_resolve_map:
                                errors.append(f"cohort_simulated_trades:orphan_forecast_id:{row['forecast_id']}")
                            tr_resolve_map[str(row["trade_id"])] = str(row["resolve_after_utc"])
                    else:
                        kind = str(row["record_kind"])
                        ref = str(row["ref_id"])
                        settled_dt = to_utc(str(row["settled_at_utc"]))
                        if kind not in ("FORECAST", "SIMULATED_TRADE"):
                            errors.append(f"cohort_outcomes:invalid_record_kind:{kind}_at_seq_{row['seq']}")
                        else:
                            parent_map = fc_resolve_map if kind == "FORECAST" else tr_resolve_map
                            if ref not in parent_map:
                                errors.append(f"cohort_outcomes:orphan_ref_{kind}:{ref}")
                            elif settled_dt < to_utc(parent_map[ref]):
                                errors.append(f"cohort_outcomes:premature_settlement:{ref}")

                    expected_prev = r_hash
                    db_records.append((p_hash, r_hash, json.dumps(p_dict, sort_keys=True, ensure_ascii=False)))

                # Full JSONL row-by-row parity (prev_hash, record_hash, canonical payload, AND exact envelope keys!)
                jsonl_records: list[tuple[str, str, str]] = []
                if jpath.is_file():
                    for line_idx, line in enumerate(jpath.read_text(encoding="utf-8").splitlines(), start=1):
                        if line.strip():
                            try:
                                obj = json.loads(line)
                            except json.JSONDecodeError as exc:
                                errors.append(f"{tbl}:corrupt_jsonl_at_line_{line_idx}:{exc}")
                                break
                            if not isinstance(obj, dict) or set(obj.keys()) != {"prev_hash", "record_hash", "payload"}:
                                errors.append(f"{tbl}:jsonl_envelope_keys_tampered_at_line_{line_idx}")
                                continue
                            jsonl_records.append(
                                (
                                    str(obj.get("prev_hash")),
                                    str(obj.get("record_hash")),
                                    json.dumps(obj.get("payload", {}), sort_keys=True, ensure_ascii=False),
                                )
                            )
                if db_records != jsonl_records:
                    errors.append(f"{tbl}:sqlite_jsonl_payload_mismatch({len(db_records)} vs {len(jsonl_records)})")

        return {
            "status": "PASS" if not errors else "FAIL",
            "errors": errors,
            "counts": counts,
            "immutability_triggers_verified": 6 - len(missing_tr),
        }

    def get_forecast_p_up(self, forecast_id: str) -> float | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT p_up_forecast FROM cohort_forecasts WHERE forecast_id = ?", (forecast_id,)
            ).fetchone()
        return float(row[0]) if row else None

    def list_unreconciled_forecasts(self, as_of_utc: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.payload_json FROM cohort_forecasts f
                LEFT JOIN cohort_outcomes o ON o.ref_id = f.forecast_id
                WHERE o.ref_id IS NULL AND f.resolve_after_utc <= ?
                ORDER BY f.seq ASC
                """,
                (as_of_utc,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def list_unreconciled_trades(self, as_of_utc: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.payload_json FROM cohort_simulated_trades t
                LEFT JOIN cohort_outcomes o ON o.ref_id = t.trade_id
                WHERE o.ref_id IS NULL AND t.resolve_after_utc <= ?
                ORDER BY t.seq ASC
                """,
                (as_of_utc,),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]


def _evaluate_cohort_signals_for_symbol(
    sym: str,
    conn: sqlite3.Connection,
    now_dt: pd.Timestamp,
) -> tuple[float | None, float, str | None, dict[str, dict[str, Any]]]:
    """Deterministically evaluate all 8 cohorts (A–H) strictly on point-in-time live DB data."""
    now_iso_bound = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df1h = pd.read_sql_query(
        """
        SELECT ts_ms, timestamp_utc, open, high, low, close, volume, vol_quote
        FROM ohlcv_live WHERE symbol = ? AND market_type = 'swap' AND timeframe = '1h'
          AND ingested_at_utc <= ?
        ORDER BY ts_ms ASC
        """,
        conn,
        params=(sym, now_iso_bound),
    )
    df15m = pd.read_sql_query(
        """
        SELECT ts_ms, timestamp_utc, open, high, low, close, volume
        FROM ohlcv_live WHERE symbol = ? AND market_type = 'swap' AND timeframe = '15m'
          AND ingested_at_utc <= ?
        ORDER BY ts_ms ASC
        """,
        conn,
        params=(sym, now_iso_bound),
    )
    ob_latest = conn.execute(
        """
        SELECT snapshot_ts_utc, mid_price, spread_bps, top10_imbalance, imbalance_streak_sign, imbalance_persistence_streak
        FROM orderbook_snapshots WHERE symbol = ? AND snapshot_ts_utc <= ? ORDER BY id DESC LIMIT 1
        """,
        (sym, now_iso_bound),
    ).fetchone()
    fb_latest = conn.execute(
        """
        SELECT snapshot_ts_utc, okx_swap_mid, funding_rate_current, perp_spot_basis_bps
        FROM funding_and_basis_snapshots WHERE symbol = ? AND snapshot_ts_utc <= ? ORDER BY id DESC LIMIT 1
        """,
        (sym, now_iso_bound),
    ).fetchone()

    obs_px: float | None = None
    if ob_latest and ob_latest[1]:
        obs_px = float(ob_latest[1])
    elif fb_latest and fb_latest[1]:
        obs_px = float(fb_latest[1])
    elif not df15m.empty:
        obs_px = float(df15m["close"].iloc[-1])
    if obs_px is None or obs_px <= 0:
        return None, 0.012, None, {}

    # Strictly derive bar_close_utc from confirmed 15m candle (NEVER fall back to wall-clock now_dt!)
    if df15m.empty:
        return obs_px, 0.012, None, {}
    bar_close_utc = (pd.to_datetime(df15m["timestamp_utc"].iloc[-1], utc=True) + pd.Timedelta(minutes=15)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )

    atr_pct = 0.012
    ret_4 = 0.0
    ret_12 = 0.0
    upper_wick = 0.0
    lower_wick = 0.0
    has_48h = len(df1h) >= 48
    if len(df1h) >= 15:
        c = df1h["close"].astype(float)
        h = df1h["high"].astype(float)
        l = df1h["low"].astype(float)
        o = df1h["open"].astype(float)
        tr = pd.concat([(h - l).abs(), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr = float(tr.rolling(14, min_periods=5).mean().iloc[-1])
        atr_pct = float(np.clip(atr / max(float(c.iloc[-1]), 1e-9), 0.004, 0.08))
        ret_4 = float(c.iloc[-1] / c.iloc[-5] - 1.0) if len(c) >= 5 else 0.0
        ret_12 = float(c.iloc[-1] / c.iloc[-13] - 1.0) if len(c) >= 13 else 0.0
        rng = max(float(h.iloc[-1] - l.iloc[-1]), 1e-9)
        upper_wick = float((h.iloc[-1] - max(o.iloc[-1], c.iloc[-1])) / rng)
        lower_wick = float((min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1]) / rng)

    now_ms_bound = int(now_dt.timestamp() * 1000)
    pt_df = pd.read_sql_query(
        "SELECT ts_ms, taker_buy, taker_sell, taker_delta FROM taker_flow_and_cvd WHERE symbol = ? AND market_type = 'perp' AND timeframe = '1h' AND ts_ms <= ? ORDER BY ts_ms ASC",
        conn,
        params=(sym, now_ms_bound),
    )
    st_df = pd.read_sql_query(
        "SELECT ts_ms, taker_buy, taker_sell, taker_delta FROM taker_flow_and_cvd WHERE symbol = ? AND market_type = 'spot' AND timeframe = '1h' AND ts_ms <= ? ORDER BY ts_ms ASC",
        conn,
        params=(sym, now_ms_bound),
    )
    oi_df = pd.read_sql_query(
        "SELECT ts_ms, oi_ccy FROM open_interest_snapshots WHERE symbol = ? AND timeframe = '1h' AND ts_ms <= ? ORDER BY ts_ms ASC",
        conn,
        params=(sym, now_ms_bound),
    )

    pt_buy_ratio = (
        float(pt_df["taker_buy"].iloc[-1] / max(float(pt_df["taker_buy"].iloc[-1] + pt_df["taker_sell"].iloc[-1]), 1e-9))
        if not pt_df.empty
        else None
    )
    oi_chg_4h = float(oi_df["oi_ccy"].iloc[-1] / oi_df["oi_ccy"].iloc[-5] - 1.0) if len(oi_df) >= 5 else None
    oi_chg_12h = float(oi_df["oi_ccy"].iloc[-1] / oi_df["oi_ccy"].iloc[-13] - 1.0) if len(oi_df) >= 13 else None
    fr_now = float(fb_latest[2]) if (fb_latest and fb_latest[2] is not None) else None

    out: dict[str, dict[str, Any]] = {}

    # Cohort A: Short Squeeze Continuation
    if fr_now is None or pt_buy_ratio is None or oi_chg_4h is None or len(df1h) < 15:
        out["COHORT_A_SHORT_SQUEEZE_CONT"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "DATA_WARMUP_INSUFFICIENT", "note": "missing_funding_oi_or_taker"}
    else:
        r4_atr = ret_4 / max(atr_pct * 2.0, 1e-6)
        hit = (fr_now <= -0.00005) and (r4_atr >= 0.65) and (pt_buy_ratio >= 0.54) and (oi_chg_4h <= -0.004)
        out["COHORT_A_SHORT_SQUEEZE_CONT"] = {
            "bias": "LONG" if hit else "NEUTRAL",
            "p_up": 0.57 if hit else 0.50,
            "eligible": hit,
            "data_status": "READY",
            "note": f"fr={fr_now:.6f},r4_atr={r4_atr:.2f},pt_ratio={pt_buy_ratio:.3f},oi4h={oi_chg_4h:.4f}",
        }

    # Cohort B: Short Squeeze Exhaustion & Reversal
    if pt_buy_ratio is None or oi_chg_12h is None or len(df1h) < 15:
        out["COHORT_B_SHORT_SQUEEZE_EXHAUST"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "DATA_WARMUP_INSUFFICIENT", "note": "missing_oi_or_taker"}
    else:
        r12_atr = ret_12 / max(atr_pct * np.sqrt(12.0), 1e-6)
        hit = (r12_atr >= 2.2) and (oi_chg_12h <= -0.015) and (pt_buy_ratio <= 0.48) and (upper_wick >= 0.30)
        out["COHORT_B_SHORT_SQUEEZE_EXHAUST"] = {
            "bias": "SHORT" if hit else "NEUTRAL",
            "p_up": 0.43 if hit else 0.50,
            "eligible": hit,
            "data_status": "READY",
            "note": f"r12_atr={r12_atr:.2f},oi12h={oi_chg_12h:.4f},pt_ratio={pt_buy_ratio:.3f},uwick={upper_wick:.2f}",
        }

    # Cohort C: Long Liquidation Cascade Exhaustion
    liq_df = pd.read_sql_query(
        "SELECT ts_ms, side, pos_side, notional_usdt FROM liquidation_records WHERE symbol = ? AND ts_ms <= ? ORDER BY ts_ms ASC",
        conn,
        params=(sym, now_ms_bound),
    )
    if liq_df.empty or (liq_df["ts_ms"].max() - liq_df["ts_ms"].min()) < 12 * 3600 * 1000:
        span_h = round((liq_df["ts_ms"].max() - liq_df["ts_ms"].min()) / 3_600_000.0, 2) if len(liq_df) >= 2 else 0.0
        out["COHORT_C_LONG_LIQ_CASCADE_EXHAUST"] = {
            "bias": "NEUTRAL",
            "p_up": 0.50,
            "eligible": False,
            "data_status": "DATA_WARMUP_INSUFFICIENT",
            "note": f"liq_span_{span_h}h_below_12h_baseline",
        }
    else:
        now_ms = int(now_dt.timestamp() * 1000)
        long_liqs = liq_df[liq_df["side"].str.lower() == "sell"]
        liq_1h = float(long_liqs[long_liqs["ts_ms"] >= now_ms - 3_600_000]["notional_usdt"].sum())
        liq_15m = float(long_liqs[long_liqs["ts_ms"] >= now_ms - 900_000]["notional_usdt"].sum())
        span_hrs = max((liq_df["ts_ms"].max() - liq_df["ts_ms"].min()) / 3_600_000.0, 1.0)
        mean_1h = float(long_liqs["notional_usdt"].sum()) / span_hrs
        decay_ratio = (liq_15m * 4.0) / max(liq_1h, 1.0)
        reclaimed = bool(len(df15m) >= 2 and float(df15m["close"].iloc[-1]) > float(df15m["low"].iloc[-2]))
        hit = (mean_1h > 0) and (liq_1h >= 3.0 * mean_1h) and (decay_ratio <= 0.35) and reclaimed
        out["COHORT_C_LONG_LIQ_CASCADE_EXHAUST"] = {
            "bias": "LONG" if hit else "NEUTRAL",
            "p_up": 0.56 if hit else 0.50,
            "eligible": hit,
            "data_status": "READY",
            "note": f"liq1h={liq_1h:.0f},base1h={mean_1h:.0f},decay={decay_ratio:.2f},reclaimed={reclaimed}",
        }

    # Cohort D: Strictly Causal 72h Rolling Z-Score Spot/Perp CVD Divergence (zero whole-table leakage!)
    if len(pt_df) < 30 or len(st_df) < 30:
        out["COHORT_D_SPOT_PERP_DIVERGENCE"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "DATA_WARMUP_INSUFFICIENT", "note": "need_30h_spot_and_perp_taker"}
    else:
        merged_t = pd.merge(
            st_df[["ts_ms", "taker_delta"]].rename(columns={"taker_delta": "sp_d"}),
            pt_df[["ts_ms", "taker_delta"]].rename(columns={"taker_delta": "pp_d"}),
            on="ts_ms",
            how="inner",
        ).sort_values("ts_ms").reset_index(drop=True)
        if len(merged_t) < 30:
            out["COHORT_D_SPOT_PERP_DIVERGENCE"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "DATA_WARMUP_INSUFFICIENT", "note": "insufficient_overlap"}
        else:
            sp_sum = merged_t["sp_d"].rolling(12, min_periods=6).sum()
            pp_sum = merged_t["pp_d"].rolling(12, min_periods=6).sum()
            sp_z = (sp_sum - sp_sum.rolling(72, min_periods=24).mean()) / (sp_sum.rolling(72, min_periods=24).std(ddof=1) + 1e-12)
            pp_z = (pp_sum - pp_sum.rolling(72, min_periods=24).mean()) / (pp_sum.rolling(72, min_periods=24).std(ddof=1) + 1e-12)
            div = (sp_z - pp_z).dropna()
            if len(div) < 2:
                out["COHORT_D_SPOT_PERP_DIVERGENCE"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "DATA_WARMUP_INSUFFICIENT", "note": "rolling_72_warming_up"}
            else:
                last2 = div.iloc[-2:].to_numpy()
                long_h = bool(np.all(last2 >= 1.25))
                short_h = bool(np.all(last2 <= -1.25))
                bias = "LONG" if long_h else ("SHORT" if short_h else "NEUTRAL")
                out["COHORT_D_SPOT_PERP_DIVERGENCE"] = {
                    "bias": bias,
                    "p_up": 0.56 if long_h else (0.44 if short_h else 0.50),
                    "eligible": long_h or short_h,
                    "data_status": "READY",
                    "note": f"causal_roll72_div_z_last2={[round(float(x), 3) for x in last2]}",
                }

    # Cohort E & Cohort F
    if not has_48h:
        for cid in ("COHORT_E_BREAKOUT_RETEST", "COHORT_F_RESISTANCE_REJECTION"):
            out[cid] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "DATA_WARMUP_INSUFFICIENT", "note": f"have_{len(df1h)}_of_48_1h_bars"}
    else:
        h = df1h["high"].astype(float)
        l = df1h["low"].astype(float)
        c = df1h["close"].astype(float)
        vq = df1h["vol_quote"].astype(float)
        atr_s = pd.concat([(h - l).abs(), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1).rolling(14, min_periods=5).mean()
        prior_hi = h.rolling(48, min_periods=24).max().shift(1)
        prior_lo = l.rolling(48, min_periods=24).min().shift(1)
        vol_ratio = vq / (vq.rolling(48, min_periods=12).median() + 1e-12)
        brk_up = (c > prior_hi) & (vol_ratio >= 1.10)
        brk_dn = (c < prior_lo) & (vol_ratio >= 1.10)
        rec_up = bool(brk_up.shift(1).rolling(6, min_periods=1).max().iloc[-1] > 0)
        rec_dn = bool(brk_dn.shift(1).rolling(6, min_periods=1).max().iloc[-1] > 0)
        lvl_up = prior_hi.where(brk_up).ffill().shift(1).iloc[-1]
        lvl_dn = prior_lo.where(brk_dn).ffill().shift(1).iloc[-1]
        r1 = float(c.iloc[-1] / c.iloc[-2] - 1.0)
        a_last = float(atr_s.iloc[-1])

        e_long = bool(rec_up and pd.notna(lvl_up) and (l.iloc[-1] <= lvl_up + 0.35 * a_last) and (c.iloc[-1] > lvl_up) and (r1 > 0))
        e_short = bool(rec_dn and pd.notna(lvl_dn) and (h.iloc[-1] >= lvl_dn - 0.35 * a_last) and (c.iloc[-1] < lvl_dn) and (r1 < 0))
        out["COHORT_E_BREAKOUT_RETEST"] = {
            "bias": "LONG" if e_long else ("SHORT" if e_short else "NEUTRAL"),
            "p_up": 0.56 if e_long else (0.44 if e_short else 0.50),
            "eligible": e_long or e_short,
            "data_status": "READY",
            "note": f"rec_up={rec_up},rec_dn={rec_dn},r1={r1:+.4f}",
        }

        p_hi = float(prior_hi.iloc[-1])
        p_lo = float(prior_lo.iloc[-1])
        f_short = bool((h.iloc[-1] > p_hi + 0.15 * a_last) and (c.iloc[-1] < p_hi) and (upper_wick >= 0.35))
        f_long = bool((l.iloc[-1] < p_lo - 0.15 * a_last) and (c.iloc[-1] > p_lo) and (lower_wick >= 0.35))
        out["COHORT_F_RESISTANCE_REJECTION"] = {
            "bias": "LONG" if f_long else ("SHORT" if f_short else "NEUTRAL"),
            "p_up": 0.56 if f_long else (0.44 if f_short else 0.50),
            "eligible": f_long or f_short,
            "data_status": "READY",
            "note": f"uwick={upper_wick:.2f},lwick={lower_wick:.2f}",
        }

    # Cohort G: Persistent Order Book Imbalance
    if not ob_latest:
        out["COHORT_G_PERSISTENT_OB_IMBALANCE"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "DATA_WARMUP_INSUFFICIENT", "note": "no_ob_snapshots"}
    else:
        ob_age = (now_dt - pd.Timestamp(to_utc(str(ob_latest[0])))).total_seconds()
        imb10 = float(ob_latest[3])
        sgn = int(ob_latest[4])
        streak = int(ob_latest[5])
        if ob_age > 180.0 or ob_age < -1.0:
            out["COHORT_G_PERSISTENT_OB_IMBALANCE"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "STALE_BOOK_SKIPPED", "note": f"age={ob_age:.1f}s"}
        else:
            hit_l = (sgn == 1) and (streak >= 4) and (imb10 >= 0.35)
            hit_s = (sgn == -1) and (streak >= 4) and (imb10 <= -0.35)
            out["COHORT_G_PERSISTENT_OB_IMBALANCE"] = {
                "bias": "LONG" if hit_l else ("SHORT" if hit_s else "NEUTRAL"),
                "p_up": 0.56 if hit_l else (0.44 if hit_s else 0.50),
                "eligible": hit_l or hit_s,
                "data_status": "READY",
                "note": f"imb10={imb10:+.3f},sign={sgn},streak={streak},age={ob_age:.1f}s",
            }

    # Cohort H: Liquidity Wall Absorption & Cancellation (enforces min USD notional floor directly in SQL!)
    cutoff_15m = (now_dt - pd.Timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    min_wall_usd = DEFAULT_MIN_WALL_NOTIONAL_BY_SYM.get(sym, 25_000.0)
    wall_rows = conn.execute(
        """
        SELECT side, classification, prev_notional_usdt, absorption_ratio
        FROM liquidity_wall_events
        WHERE symbol = ? AND detected_ts_utc >= ? AND detected_ts_utc <= ?
          AND detector_version != 'v1_legacy'
          AND prev_notional_usdt >= ?
          AND classification IN ('WALL_ABSORBED', 'WALL_CANCELLED_OR_SPOOFED')
        ORDER BY id DESC LIMIT 10
        """,
        (sym, cutoff_15m, now_iso_bound, min_wall_usd),
    ).fetchall()
    if not wall_rows:
        out["COHORT_H_LIQ_WALL_ABSORB_CANCEL"] = {"bias": "NEUTRAL", "p_up": 0.50, "eligible": False, "data_status": "READY_NO_WALL_TRIGGER", "note": "0_recent_absorbed_or_cancelled_walls"}
    else:
        w_side, w_cls, w_not, w_rat = wall_rows[0]
        if w_cls == "WALL_ABSORBED":
            bias = "LONG" if w_side == "ASK" else "SHORT"
        else:
            bias = "SHORT" if w_side == "BID" else "LONG"
        out["COHORT_H_LIQ_WALL_ABSORB_CANCEL"] = {
            "bias": bias,
            "p_up": 0.56 if bias == "LONG" else 0.44,
            "eligible": True,
            "data_status": "READY",
            "note": f"latest={w_side}:{w_cls},notional={w_not:.0f},abs_ratio={w_rat:.2f}",
        }

    return obs_px, atr_pct, bar_close_utc, out


def _compute_realized_funding_pnl(
    side: str,
    notional_usdt: float,
    frozen_ts: pd.Timestamp,
    exit_ts: pd.Timestamp,
    funding_events: list[tuple[pd.Timestamp, float]],
) -> float:
    """Sum exact OKX 8h perpetual funding cashflows occurring strictly in (frozen_ts, exit_ts]."""
    total = 0.0
    for f_ts, fr in funding_events:
        if frozen_ts < f_ts <= exit_ts:
            total += TransactionCostModel.funding_cashflow_usdt(side, notional_usdt, fr)
    return float(total)


def _reconcile_cohort_outcomes(
    ledger: ProspectiveCohortLedger,
    ms_conn: sqlite3.Connection,
    now_dt: pd.Timestamp,
    cfg: AppConfig | None = None,
    allow_live_network_catchup: bool = True,
    funding_history_override: dict[str, list[tuple[pd.Timestamp, float]]] | None = None,
) -> dict[str, int]:
    """Reconcile all matured cohort forecasts and simulated trades with sleep catch-up, path continuity, and 8h funding."""
    as_of_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cm = TransactionCostModel(
        CostParameters(
            market_type="perp",
            taker_fee_rate=0.0005,
            base_half_spread_bps=1.5,
            impact_coefficient_bps=15.0,
        )
    )

    matured_fcs = ledger.list_unreconciled_forecasts(as_of_iso)
    matured_trs = ledger.list_unreconciled_trades(as_of_iso)
    if not matured_fcs and not matured_trs:
        return {"reconciled_forecasts": 0, "reconciled_trades": 0, "sleep_catchup_bars_fetched": 0}

    def _load_c1m(sym: str) -> pd.DataFrame:
        df = pd.read_sql_query(
            "SELECT ts_ms, timestamp_utc, open, high, low, close, vol_quote FROM ohlcv_live WHERE symbol = ? AND market_type = 'swap' AND timeframe = '1m' ORDER BY ts_ms ASC",
            ms_conn,
            params=(sym,),
        )
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp_utc"], utc=True)
            df["bar_close"] = df["timestamp"] + pd.Timedelta(minutes=1)
        return df

    c1m_map: dict[str, pd.DataFrame] = {sym: _load_c1m(sym) for sym in ("BTC", "ETH", "SOL")}
    catchup_bars = 0

    # Targeted OKX historical 1m catch-up for ANY >60m / overnight sleep gap so simulated trades NEVER deadlock!
    funding_events_map: dict[str, list[tuple[pd.Timestamp, float]]] = dict(funding_history_override or {})
    if allow_live_network_catchup and cfg is not None:
        needed_ranges: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
        for item in matured_fcs + matured_trs:
            sym = item["symbol"]
            f_ts = pd.Timestamp(to_utc(item["frozen_at_utc"]))
            r_ts = pd.Timestamp(to_utc(item["resolve_after_utc"]))
            df = c1m_map.get(sym, pd.DataFrame())
            exp_bars = max(1, int((r_ts - f_ts.ceil("min")).total_seconds() // 60))
            have_bars = 0
            last_gap = 9999.0
            if not df.empty:
                win = df[(df["timestamp"] >= f_ts.ceil("min")) & (df["bar_close"] <= r_ts)]
                have_bars = len(win)
                cand = df[df["bar_close"] <= r_ts]
                if not cand.empty:
                    last_gap = abs((r_ts - cand["bar_close"].iloc[-1]).total_seconds())
            item_max_gap = 60.0 if item["horizon"] == "15m" else 120.0
            if have_bars < max(1, int(exp_bars * 0.90)) or last_gap > item_max_gap:
                needed_ranges.setdefault(sym, []).append((f_ts, r_ts))

        if needed_ranges or (matured_trs and not funding_history_override):
            try:
                with OkxPublicClient(min_interval_seconds=0.09) as okx:
                    for sym, ranges in needed_ranges.items():
                        if sym not in cfg.core_instruments:
                            continue
                        inst_id = cfg.core_instruments[sym].okx_swap
                        min_s = min(a for a, _ in ranges)
                        max_e = max(b for _, b in ranges)
                        hist = _fetch_okx_historical_1m_window(okx, inst_id, min_s, max_e)
                        if not hist.empty:
                            ing_iso = utc_now_iso()
                            for r in hist.itertuples(index=False):
                                vq = float(getattr(r, "vol_quote", float(r.close) * float(r.volume)))
                                cur = ms_conn.execute(
                                    """
                                    INSERT OR IGNORE INTO ohlcv_live (
                                        symbol, market_type, timeframe, ts_ms, timestamp_utc,
                                        open, high, low, close, volume, vol_quote, ingested_at_utc
                                    ) VALUES (?, 'swap', '1m', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (sym, int(r.ts_ms), pd.Timestamp(r.timestamp).isoformat(), float(r.open), float(r.high), float(r.low), float(r.close), float(r.volume), vq, ing_iso),
                                )
                                catchup_bars += max(0, cur.rowcount)
                            ms_conn.commit()
                            c1m_map[sym] = _load_c1m(sym)

                    # Fetch settled OKX 8h funding history for exact perpetual funding cashflows
                    if matured_trs and not funding_history_override:
                        for sym in {tr["symbol"] for tr in matured_trs}:
                            if sym in cfg.core_instruments:
                                fh = okx.get_funding_rate_history(cfg.core_instruments[sym].okx_swap, target_records=60)
                                if not fh.empty:
                                    funding_events_map[sym] = [
                                        (pd.Timestamp(r.timestamp).tz_convert("UTC"), float(r.funding_rate))
                                        for r in fh.itertuples(index=False)
                                    ]
            except Exception:
                pass

    # Fallback local funding rates from funding_and_basis_snapshots if live API unavailable
    for sym in ("BTC", "ETH", "SOL"):
        if sym not in funding_events_map:
            rows = ms_conn.execute(
                "SELECT snapshot_ts_utc, funding_rate_current FROM funding_and_basis_snapshots WHERE symbol = ? AND funding_rate_current IS NOT NULL ORDER BY id ASC",
                (sym,),
            ).fetchall()
            # Map nearest snapshot rate to any 8h boundary (00:00, 08:00, 16:00 UTC) within 2h
            evs: list[tuple[pd.Timestamp, float]] = []
            seen_b: set[pd.Timestamp] = set()
            for ts_s, fr_v in rows:
                t = pd.Timestamp(to_utc(str(ts_s)))
                b = t.floor("8h")
                if b not in seen_b and abs((t - b).total_seconds()) <= 7200.0:
                    seen_b.add(b)
                    evs.append((b, float(fr_v)))
            funding_events_map[sym] = evs

    def _lookup_path(sym: str, frozen_str: str, resolve_str: str, horizon: str, require_full_path: bool) -> tuple[pd.DataFrame, float | None]:
        df = c1m_map.get(sym, pd.DataFrame())
        if df.empty:
            return pd.DataFrame(), None
        f_ts = pd.Timestamp(to_utc(frozen_str))
        r_ts = pd.Timestamp(to_utc(resolve_str))
        win = df[(df["timestamp"] >= f_ts.ceil("min")) & (df["bar_close"] <= r_ts)]
        cand = df[df["bar_close"] <= r_ts]
        if cand.empty:
            return win, None
        max_gap = 60.0 if horizon == "15m" else 120.0
        if abs((r_ts - cand["bar_close"].iloc[-1]).total_seconds()) > max_gap:
            return win, None
        if require_full_path:
            expected_bars = max(1, int((r_ts - f_ts.ceil("min")).total_seconds() // 60))
            if len(win) < max(1, int(expected_bars * 0.90)):
                return win, None
        return win, float(cand["close"].iloc[-1])

    reconciled_forecasts = 0
    reconciled_trades = 0

    # 1. Reconcile forecasts (NEUTRAL / non-READY forecasts get directional_correct = None!)
    for fc in matured_fcs:
        _, mat_px = _lookup_path(fc["symbol"], fc["frozen_at_utc"], fc["resolve_after_utc"], fc["horizon"], require_full_path=False)
        if mat_px is None or mat_px <= 0:
            continue
        entry_px = float(fc["observed_price"])
        y_up = 1 if mat_px > entry_px else 0
        p = float(np.clip(fc["p_up_forecast"], 1e-5, 1.0 - 1e-5))
        bias = str(fc.get("market_bias", "NEUTRAL"))
        d_status = str(fc.get("data_status", "READY"))
        is_directional = (bias in ("LONG", "SHORT")) and (d_status == "READY")
        dir_ok: int | None = (
            (1 if ((bias == "LONG" and y_up == 1) or (bias == "SHORT" and y_up == 0)) else 0)
            if is_directional
            else None
        )
        brier = (y_up - p) ** 2
        ll = -(y_up * np.log(p) + (1 - y_up) * np.log(1.0 - p))
        ledger.record_outcome(
            {
                "outcome_id": f"out_fc_{fc['forecast_id']}",
                "record_kind": "FORECAST",
                "ref_id": fc["forecast_id"],
                "settled_at_utc": as_of_iso,
                "cohort_id": fc["cohort_id"],
                "symbol": fc["symbol"],
                "horizon": fc["horizon"],
                "cluster_day_utc": fc["cluster_day_utc"],
                "entry_price": entry_px,
                "maturity_price": mat_px,
                "exit_reason": "FORECAST_HORIZON_EXPIRED",
                "directional_correct": dir_ok,
                "is_directional_forecast": is_directional,
                "forecast_data_status": d_status,
                "brier_error": round(float(brier), 6),
                "log_loss_val": round(float(ll), 6),
                "target_before_stop_hit": None,
                "gross_pnl_usdt": 0.0,
                "execution_cost_usdt": 0.0,
                "funding_pnl_usdt": 0.0,
                "net_pnl_usdt": 0.0,
            }
        )
        reconciled_forecasts += 1

    # 2. Reconcile simulated trades (contiguous 1m path + conservative SL-before-TP + realized 8h funding + linked forecast p_up!)
    for tr in matured_trs:
        win, mat_px = _lookup_path(tr["symbol"], tr["frozen_at_utc"], tr["resolve_after_utc"], tr["horizon"], require_full_path=True)
        if mat_px is None or mat_px <= 0:
            continue
        side = tr["side"]
        entry_px = float(tr["entry_price"])
        sl_px = float(tr["invalidation_price"])
        tp_px = float(tr["target_price"])
        notional = float(tr["notional_usdt"])
        f_ts = pd.Timestamp(to_utc(tr["frozen_at_utc"]))
        r_ts = pd.Timestamp(to_utc(tr["resolve_after_utc"]))

        exit_reason = "HORIZON_EXPIRED"
        exit_raw_px = mat_px
        actual_exit_ts = r_ts
        tbs_hit: int | None = None
        for r in win.itertuples(index=False):
            if side == "LONG":
                if float(r.low) <= sl_px:
                    exit_reason = "STOP_LOSS"
                    exit_raw_px = min(float(r.open), sl_px)
                    actual_exit_ts = pd.Timestamp(r.bar_close)
                    tbs_hit = 0
                    break
                if float(r.high) >= tp_px:
                    exit_reason = "TAKE_PROFIT"
                    exit_raw_px = max(float(r.open), tp_px)
                    actual_exit_ts = pd.Timestamp(r.bar_close)
                    tbs_hit = 1
                    break
            else:
                if float(r.high) >= sl_px:
                    exit_reason = "STOP_LOSS"
                    exit_raw_px = max(float(r.open), sl_px)
                    actual_exit_ts = pd.Timestamp(r.bar_close)
                    tbs_hit = 0
                    break
                if float(r.low) <= tp_px:
                    exit_reason = "TAKE_PROFIT"
                    exit_raw_px = min(float(r.open), tp_px)
                    actual_exit_ts = pd.Timestamp(r.bar_close)
                    tbs_hit = 1
                    break

        qvol = float(win["vol_quote"].median()) * 60.0 if (not win.empty and "vol_quote" in win.columns) else 20_000_000.0
        slip_in = cm.one_way_slippage_rate(notional, qvol, 1.0)
        slip_out = cm.one_way_slippage_rate(notional, qvol, 1.5 if exit_reason == "STOP_LOSS" else 1.0)
        raw_ret = ((exit_raw_px - entry_px) / entry_px) if side == "LONG" else ((entry_px - exit_raw_px) / entry_px)
        gross_usdt = notional * raw_ret
        cost_usdt = notional * (cm.entry_fee_rate + cm.exit_fee_rate + slip_in + slip_out)
        funding_pnl = _compute_realized_funding_pnl(
            side=side,
            notional_usdt=notional,
            frozen_ts=f_ts,
            exit_ts=actual_exit_ts,
            funding_events=funding_events_map.get(tr["symbol"], []),
        )
        net_usdt = gross_usdt - cost_usdt + funding_pnl

        y_up = 1 if mat_px > entry_px else 0
        linked_p = ledger.get_forecast_p_up(tr["forecast_id"])
        p = float(np.clip(linked_p if linked_p is not None else (0.56 if side == "LONG" else 0.44), 1e-5, 1.0 - 1e-5))
        dir_ok = 1 if ((side == "LONG" and mat_px > entry_px) or (side == "SHORT" and mat_px < entry_px)) else 0

        ledger.record_outcome(
            {
                "outcome_id": f"out_tr_{tr['trade_id']}",
                "record_kind": "SIMULATED_TRADE",
                "ref_id": tr["trade_id"],
                "settled_at_utc": as_of_iso,
                "actual_exit_ts_utc": actual_exit_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "cohort_id": tr["cohort_id"],
                "symbol": tr["symbol"],
                "horizon": tr["horizon"],
                "cluster_day_utc": tr["cluster_day_utc"],
                "entry_price": entry_px,
                "maturity_price": mat_px,
                "exit_reason": exit_reason,
                "directional_correct": dir_ok,
                "brier_error": round(float((y_up - p) ** 2), 6),
                "log_loss_val": round(float(-(y_up * np.log(p) + (1 - y_up) * np.log(1.0 - p))), 6),
                "target_before_stop_hit": tbs_hit,
                "gross_pnl_usdt": round(gross_usdt, 4),
                "execution_cost_usdt": round(cost_usdt, 4),
                "funding_pnl_usdt": round(funding_pnl, 4),
                "net_pnl_usdt": round(net_usdt, 4),
            }
        )
        reconciled_trades += 1

    return {
        "reconciled_forecasts": reconciled_forecasts,
        "reconciled_trades": reconciled_trades,
        "sleep_catchup_bars_fetched": catchup_bars,
    }


def run_phase10_prospective_cohort_cycle(
    cfg: AppConfig | None = None,
    freeze_new: bool = True,
    allow_live_network_catchup: bool = True,
    ms_db_path: Path | None = None,
    ledger_dir: Path | None = None,
    pre_freeze_hook: Any | None = None,
) -> dict[str, Any]:
    """Lock-protected prospective Cohort A–H cycle with per-symbol monotonic watermarks & atomic state."""
    assert_safety_contract()
    cfg = cfg or load_config()
    l_dir = assert_workspace_path(ledger_dir or (cfg.artifacts_dir / "phase10"))
    l_dir.mkdir(parents=True, exist_ok=True)

    with exclusive_ops_lock(l_dir / "cohorts.lock") as acquired:
        if not acquired:
            now_iso = utc_now_iso()
            return {"status": "SKIPPED_LOCK_HELD", "timestamp_utc": now_iso, "timestamp_beijing": format_beijing(now_iso)}

        prereg = create_phase10_cohort_preregistration(cfg, overwrite=False)
        ledger = ProspectiveCohortLedger(l_dir)
        target_ms_db = assert_workspace_path(ms_db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db"))
        state_path = l_dir / "cohort_cycle_state.json"

        reconcile_now_dt = pd.Timestamp(utc_now())
        if not target_ms_db.is_file():
            return {"status": "SKIPPED_NO_MICROSTRUCTURE_DB", "timestamp_utc": reconcile_now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")}

        spec_by_id = {c["cohort_id"]: c for c in PROSPECTIVE_COHORT_SPECS}
        rt_cost = 0.0014
        frozen_forecasts = 0
        frozen_trades = 0
        sample_notifications: list[dict[str, Any]] = []
        pre_freeze_result: Any = None

        # Step 1: Reconcile matured outcomes FIRST (so slow catch-up never ages out synchronized L2 orderbook!)
        with sqlite3.connect(target_ms_db, timeout=30.0) as conn:
            conn.execute("PRAGMA busy_timeout=30000")
            reconciled = _reconcile_cohort_outcomes(
                ledger,
                conn,
                reconcile_now_dt,
                cfg=cfg,
                allow_live_network_catchup=allow_live_network_catchup,
            )

        # Step 2: Optional synchronized pre-freeze L2 orderbook refresh (strictly BEFORE capturing freeze now_dt!)
        if freeze_new and callable(pre_freeze_hook):
            try:
                pre_freeze_result = pre_freeze_hook()
            except Exception as exc:
                pre_freeze_result = {"status": "ERROR_PRE_FREEZE_HOOK", "error": redact_secrets(f"{type(exc).__name__}: {exc}")}

        # Step 3: Capture fresh causal now_dt AFTER reconciliation and sync burst so snapshot_ts_utc <= now_iso!
        now_dt = pd.Timestamp(utc_now())
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        cluster_day = now_dt.strftime("%Y-%m-%d")

        with sqlite3.connect(target_ms_db, timeout=30.0) as conn:
            conn.execute("PRAGMA busy_timeout=30000")
            state, _ = _safe_load_json(state_path)
            # Upgrade legacy single watermark into per-symbol monotonic watermark dict cleanly
            sym_watermarks: dict[str, str] = dict(state.get("last_frozen_bar_close_by_symbol", {}))
            if not sym_watermarks and state.get("last_frozen_bar_close_utc"):
                for s in cfg.core_instruments:
                    sym_watermarks[s] = str(state["last_frozen_bar_close_utc"])

            if freeze_new:
                state_updated = False
                for sym in cfg.core_instruments:
                    obs_px, atr_pct, b_close, cohort_evals = _evaluate_cohort_signals_for_symbol(sym, conn, now_dt)
                    if obs_px is None or not b_close or not cohort_evals:
                        continue
                    prev_sym_bar = sym_watermarks.get(sym)
                    if prev_sym_bar and to_utc(b_close) <= to_utc(prev_sym_bar):
                        # Strictly monotonic per-symbol duplicate prevention!
                        continue

                    sym_froze_any = False
                    bar_tag = to_utc(b_close).strftime("%Y%m%dT%H%M%SZ")
                    for cid, ev in cohort_evals.items():
                        spec = spec_by_id[cid]
                        sl_pct = float(np.clip(atr_pct * float(spec["invalidation_sl_atr_mult"]), 0.006, 0.12))
                        tp_pct = float(np.clip(atr_pct * float(spec["target_tp_atr_mult"]), 0.010, 0.20))

                        for horizon in COHORT_HORIZONS:
                            if ledger.has_forecast_for_bar(cid, sym, horizon, b_close):
                                continue
                            h_mins = HORIZON_MINUTES[horizon]
                            res_iso = (now_dt + pd.Timedelta(minutes=h_mins)).strftime("%Y-%m-%dT%H:%M:%SZ")
                            fc_id = f"fc_{cid}_{sym}_{horizon}_{bar_tag}"
                            ledger.freeze_forecast(
                                {
                                    "forecast_id": fc_id,
                                    "frozen_at_utc": now_iso,
                                    "resolve_after_utc": res_iso,
                                    "bar_close_utc": b_close,
                                    "cluster_day_utc": cluster_day,
                                    "cohort_id": cid,
                                    "symbol": sym,
                                    "horizon": horizon,
                                    "observed_price": obs_px,
                                    "market_bias": ev["bias"],
                                    "p_up_forecast": ev["p_up"],
                                    "eligible_trade_signal": int(bool(ev["eligible"])),
                                    "data_status": ev["data_status"],
                                    "rationale_note": ev["note"],
                                    "preregistration_sha256": prereg["preregistration_sha256"],
                                }
                            )
                            frozen_forecasts += 1
                            sym_froze_any = True

                            if ev["eligible"] and ev["bias"] in ("LONG", "SHORT"):
                                if not ledger.has_open_simulated_trade(cid, sym, horizon):
                                    side = ev["bias"]
                                    sl_px = obs_px * (1.0 - sl_pct) if side == "LONG" else obs_px * (1.0 + sl_pct)
                                    tp_px = obs_px * (1.0 + tp_pct) if side == "LONG" else obs_px * (1.0 - tp_pct)
                                    p_dir = ev["p_up"] if side == "LONG" else (1.0 - ev["p_up"])
                                    exp_net = compute_barrier_consistent_expected_net_return(
                                        p_dir=p_dir,
                                        sl_pct=sl_pct,
                                        tp_pct=tp_pct,
                                        atr_1h_pct=atr_pct,
                                        horizon_minutes=h_mins,
                                        rt_cost=rt_cost,
                                    )
                                    tr_id = f"tr_{cid}_{sym}_{horizon}_{bar_tag}"
                                    tr_rec = {
                                        "trade_id": tr_id,
                                        "forecast_id": fc_id,
                                        "frozen_at_utc": now_iso,
                                        "resolve_after_utc": res_iso,
                                        "cluster_day_utc": cluster_day,
                                        "cohort_id": cid,
                                        "symbol": sym,
                                        "horizon": horizon,
                                        "side": side,
                                        "entry_price": obs_px,
                                        "entry_zone_low": round(obs_px * 0.999, 4),
                                        "entry_zone_high": round(obs_px * 1.001, 4),
                                        "invalidation_price": round(sl_px, 4),
                                        "target_price": round(tp_px, 4),
                                        "expected_net_return": round(float(exp_net), 6),
                                        "notional_usdt": SIMULATED_EXECUTION_RULES["notional_per_trade_usdt"],
                                        "preregistration_sha256": prereg["preregistration_sha256"],
                                    }
                                    ledger.freeze_simulated_trade(tr_rec)
                                    frozen_trades += 1
                                    if len(sample_notifications) < 5:
                                        sample_notifications.append(tr_rec)

                    if sym_froze_any:
                        sym_watermarks[sym] = b_close
                        state_updated = True

                if state_updated:
                    state["last_frozen_bar_close_by_symbol"] = sym_watermarks
                    state["last_cycle_utc"] = now_iso
                    state.pop("last_frozen_bar_close_utc", None)
                    _atomic_write_json(state_path, state)

        integ = ledger.verify_integrity()
        return {
            "status": "OK",
            "timestamp_utc": now_iso,
            "timestamp_beijing": format_beijing(now_iso),
            "preregistration_sha256": prereg["preregistration_sha256"],
            "reconciled": reconciled,
            "pre_freeze_sync_result": pre_freeze_result,
            "frozen_forecasts_this_cycle": frozen_forecasts,
            "frozen_simulated_trades_this_cycle": frozen_trades,
            "ledger_integrity": integ,
            "sample_eligible_trades": sample_notifications,
        }
