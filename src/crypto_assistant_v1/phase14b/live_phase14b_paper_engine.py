"""Phase 14B Requirements #15 & #16 — Conditionally Preregistered Isolated Live 10x Paper Portfolios & Immutable Ledger.

Strict Isolation & Safety Contract:
- Preserves ALL Phase 13D live models (9/9), frozen parameter manifests (7/7), all 10 Phase 13D ledgers,
  ALL THREE Phase 14 live 10x paper portfolios (`artifacts/phase14/phase14_10x_paper_ledger.db`), and
  existing WeChat notification contracts completely untouched!
- Deploys the two top strictly-qualified 10x isolated Phase 14B v2 challengers (`P14B_MTF_OI_FUNDING_CLOSECONF_4H`
  at 20% and 10% margin) using the EXACT 4-fold consistent walk-forward-selected frozen parameters
  (`keltner_mult=2.2, compression_quantile=0.45, soft_close_confirmed_stop_atr_mult=1.8, hard_stop=4.5%, max_hold=60`).
  Note: Same-clock correlation with Phase 14's live `P14_KELTNER_VOLTARGET_4H` is ~0.92; Phase 14B is an upgraded
  v2 OI+Funding+Close-Confirmed successor (+18,487 USDT vs +9,061 USDT, Sharpe 1.43 vs 0.84, MaxDD 22.1% vs 28.9%).
- Operational Reliability & Historical Parity Guarantees:
  * Causal settled 8h funding merged strictly via `pd.merge_asof(..., direction='backward')` (NEVER broadcasting unsettled live rates).
  * Pure OKX `timeframe='5m'` OI resampled via `resample('4h', origin='epoch', label='right', closed='left').last()`
    matching Bybit bar-open alignment (NEVER concatenating raw Bybit and OKX OI levels or mixing `1h`/`5m` snapshots).
  * Forward-only inception (`PORTFOLIO_ACTIVATED` on first run without trading pre-inception bars), `min()` common closed
    4h bar across BTC/ETH/SOL, and sequential multi-bar catchup across all newly confirmed 4h bars.
  * Confirmed 4h bar `open`/`high`/`low` + live 1m `ohlcv_live` extremes checked against intrabar 4.5% hard catastrophe stop
    and exact OKX isolated liquidation price (with gap escalation to `LIQUIDATION_ISOLATED_GAP`).
  * Isolated funding updates `isolated_collateral_usdt` and recomputes `liq_price_est` post-funding; per-position
    `last_funding_settled_utc` prevents missed 8h settlements; exit slippage accumulated cleanly in `total_slippage_usdt`.
  * Fail-closed (`stale_reasons` non-empty) preserves last valid SQLite ledger state untouched (never overwrites MTM/MaxDD).
  * Deleted DB detection in `verify_integrity()` returns `FAIL` once preregistration or live status exists.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe, load_live_ohlcv_merged
from crypto_assistant_v1.phase13a.live_marketdata import load_phase13a_settled_funding_8h
from crypto_assistant_v1.phase13b.challengers import _compute_atr, _funding_lookup, _funding_sum_interval
from crypto_assistant_v1.phase14.entry_and_exit_models import CORE_PERP_SYMBOLS
from crypto_assistant_v1.phase14.leveraged_margin_engine import (
    LeveragedCostProfile,
    compute_exact_isolated_liq_price,
    load_okx_tiers_by_mode,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

# Phase 14B-R BLOCKING-01 & BLOCKING-02 Strict Execution Realism Constants:
# - Historical catchup bars NEVER open prospective paper fills (emit MISSED_SIGNAL + read-only HISTORICAL_RECONSTRUCTION).
# - Live entries require post-bar-close arrival within MAX_SIGNAL_ENTRY_DELAY_SECONDS, fresh executable OKX L2 bid/ask
#   strictly observed >= bar_close_utc, and executable price within MAX_ENTRY_RANGE_DEVIATION_BPS of bar close.
# - Confirmed-bar OHLC checks NEVER assume stop executes before liquidation if conservative intrabar bounds cross liq_px.
MAX_SIGNAL_ENTRY_DELAY_SECONDS: float = 1800.0  # 30-minute signal validity window after 4H bar close
MAX_EXECUTABLE_QUOTE_AGE_SECONDS: float = 300.0  # L2 bid/ask must be <= 5 minutes old
MAX_ENTRY_RANGE_DEVIATION_BPS: float = 25.0  # Reject entries whose executable bid/ask chased > 25 bps beyond bar close
LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT: float = 0.0075  # 0.75% conservative mark-vs-trade divergence bound on OHLC bars

PHASE14B_PREREGISTERED_PORTFOLIOS: tuple[dict[str, Any], ...] = (
    {
        "portfolio_id": "P14B_LIVE_OI_FUND_CLOSECONF_10X_20PCT",
        "strategy_id": "P14B_MTF_OI_FUNDING_CLOSECONF_4H",
        "role": "PRIMARY_PHASE14B_QUALIFIED_10X_ISOLATED_V2_SUCCESSOR",
        "display_name_zh": "10x逐仓·20%保证金·OI资金费率收盘确认突破v2（4H）",
        "display_name_en": "10x Isolated / 20% Margin OI+Funding Close-Confirmed Breakout v2 (4H)",
        "margin_mode": "ISOLATED",
        "exchange_leverage_x": 10.0,
        "margin_allocation_fraction": 0.20,
        "max_effective_exposure_x": 2.0,
        "isolated_capital_usdt": 10_000.0,
        "native_timeframe": "4h",
        "symbols": list(CORE_PERP_SYMBOLS),
        "vol_target_sizing": True,
        "frozen_strategy_params": {
            "keltner_mult": 2.2,
            "compression_quantile": 0.45,
            "compression_window_bars": 180,
            "compression_lookback_bars": 6,
            "oi_expansion_required": True,
            "funding_long_max_8h": 0.0004,
            "funding_short_min_8h": -0.0002,
            "soft_close_confirmed_stop_atr_mult": 1.8,
            "hard_intrabar_catastrophe_stop_pct": 0.045,
            "max_hold_bars": 60,
        },
        "nested_wf_qualification_evidence": (
            "3.5y Nested WF OOS (72h purge + 24h embargo, all 4 folds selected k=2.2/comp_q=0.45/soft_stop=1.8): "
            "+18,486.62 USDT (1x cost), +13,742.48 USDT (2x cost), Sharpe 1.43, MaxDD 22.08% (<=25%), Trade PF 1.78, "
            "Daily PF 1.46, 0 liquidations, deduplicated M=13 BH-FDR q1=0.080 (<=0.10), DSR=0.86 (DSR_m20=0.81, "
            "DSR_emp=0.44), 3/4 regimes positive, same-clock corr=0.92 vs Phase 14 champion (upgraded v2 successor; PAPER_RESEARCH_ONLY)"
        ),
    },
    {
        "portfolio_id": "P14B_LIVE_OI_FUND_CLOSECONF_10X_10PCT",
        "strategy_id": "P14B_MTF_OI_FUNDING_CLOSECONF_4H_1XEFF",
        "role": "CONSERVATIVE_PHASE14B_QUALIFIED_10X_ISOLATED_V2_SUCCESSOR",
        "display_name_zh": "10x逐仓·10%保证金·低回撤OI资金费率收盘确认突破v2（4H）",
        "display_name_en": "10x Isolated / 10% Margin Low-DD OI+Funding Close-Confirmed Breakout v2 (4H)",
        "margin_mode": "ISOLATED",
        "exchange_leverage_x": 10.0,
        "margin_allocation_fraction": 0.10,
        "max_effective_exposure_x": 1.0,
        "isolated_capital_usdt": 10_000.0,
        "native_timeframe": "4h",
        "symbols": list(CORE_PERP_SYMBOLS),
        "vol_target_sizing": True,
        "frozen_strategy_params": {
            "keltner_mult": 2.2,
            "compression_quantile": 0.45,
            "compression_window_bars": 180,
            "compression_lookback_bars": 6,
            "oi_expansion_required": True,
            "funding_long_max_8h": 0.0004,
            "funding_short_min_8h": -0.0002,
            "soft_close_confirmed_stop_atr_mult": 1.8,
            "hard_intrabar_catastrophe_stop_pct": 0.045,
            "max_hold_bars": 60,
        },
        "nested_wf_qualification_evidence": (
            "3.5y Nested WF OOS (72h purge + 24h embargo, all 4 folds selected k=2.2/comp_q=0.45/soft_stop=1.8): "
            "+7,326.10 USDT (1x cost), +5,814.00 USDT (2x cost), Sharpe 1.43, MaxDD 11.59% (<=25%), Trade PF 1.81, "
            "Daily PF 1.46, 0 liquidations, deduplicated M=13 BH-FDR q1=0.080 (<=0.10), DSR=0.86 (DSR_m20=0.81, "
            "DSR_emp=0.43), 4/4 regimes positive, same-clock corr=0.92 vs Phase 14 champion (upgraded v2 successor; PAPER_RESEARCH_ONLY)"
        ),
    },
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def ensure_phase14b_preregistration(
    cfg: AppConfig | None = None,
    *,
    write_root_deliverable: bool = False,
) -> dict[str, Any]:
    """Idempotently seal, verify SHA-256 integrity, and return the frozen Phase 14B preregistration manifest."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    target = assert_workspace_path(cfg.artifacts_dir / "phase14b" / "phase14b_preregistered_portfolios.json")
    is_prod_artifacts = cfg.artifacts_dir.resolve() == (PROJECT_ROOT / "artifacts").resolve()
    root_p = PROJECT_ROOT / "CRYPTO_PHASE14B_PREREGISTERED_PORTFOLIOS.json"
    if target.is_file():
        doc = json.loads(target.read_text(encoding="utf-8"))
        saved_sha = str(doc.get("preregistration_sha256") or "")
        body_check = {k: v for k, v in doc.items() if k != "preregistration_sha256"}
        calc_sha = hashlib.sha256(json.dumps(body_check, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if saved_sha != calc_sha:
            raise RuntimeError(f"PHASE14B_PREREGISTRATION_SHA256_MISMATCH: expected={saved_sha} calc={calc_sha}")
        if write_root_deliverable and is_prod_artifacts and not root_p.is_file():
            _atomic_write_json(root_p, doc)
        return doc

    now_u = utc_now_iso()
    body = {
        "schema": "CRYPTO_PHASE14B_PREREGISTERED_PORTFOLIOS_V2",
        "preregistered_at_utc": now_u,
        "preregistered_at_beijing": format_beijing(now_u),
        "safety_contract": safety,
        "isolation_policy": {
            "preserves_phase13d_live_models_and_10_ledgers": True,
            "preserves_phase14_3_live_10x_portfolios_untouched": True,
            "dedicated_ledger_db": "artifacts/phase14b/phase14b_paper_ledger.db",
            "gates_relaxed": False,
        },
        "portfolios": list(PHASE14B_PREREGISTERED_PORTFOLIOS),
        "deferred_qualified_note": (
            "Other qualified configs (P14B_MTF_KELTNER_CLOSECONF_4H_1XEFF & P14B_MTF_OI_FUNDING_BREAKOUT_4H_1XEFF, "
            "corr=0.94) are strictly dominated by P14B_MTF_OI_FUNDING_CLOSECONF_4H (Sharpe 1.43, MaxDD 11.59%–22.08%). "
            "P14B_14ASSET_TSMOM_VOLTARGET_1D_1X_BASE qualified ONLY at 1x unleveraged (Sharpe 1.05, corr=0.29, DSR_m20=0.52) "
            "and fails 10x isolated margin (169+ altcoin liquidations), so it is retained as a 1x unleveraged research diversifier."
        ),
    }
    sha = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    doc = {**body, "preregistration_sha256": sha}
    _atomic_write_json(target, doc)
    if write_root_deliverable and is_prod_artifacts:
        _atomic_write_json(root_p, doc)
    return doc


class Phase14BLivePaperLedger:
    """Immutable SHA-256 hash-chained SQLite ledger dedicated exclusively to Phase 14B qualified paper portfolios."""

    def __init__(self, phase14b_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase14b_dir = assert_workspace_path(phase14b_dir)
        self.db_path = self.phase14b_dir / "phase14b_paper_ledger.db"
        self.read_only = bool(read_only)
        if not self.read_only:
            self.phase14b_dir.mkdir(parents=True, exist_ok=True)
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
    def _compute_hash(
        prev_h: str,
        event_id: str,
        portfolio_id: str,
        strategy_id: str,
        event_type: str,
        bar_close_utc: str,
        recorded_at_utc: str,
        payload_json: str,
    ) -> str:
        raw = "|".join(
            [prev_h, event_id, portfolio_id, strategy_id, event_type, bar_close_utc, recorded_at_utc, payload_json]
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p14b_paper_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    portfolio_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    bar_close_utc TEXT NOT NULL,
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
                CREATE TABLE IF NOT EXISTS p14b_portfolio_state (
                    portfolio_id TEXT PRIMARY KEY,
                    strategy_id TEXT NOT NULL,
                    margin_mode TEXT NOT NULL,
                    exchange_leverage_x REAL NOT NULL,
                    margin_allocation_fraction REAL NOT NULL,
                    initial_capital_usdt REAL NOT NULL,
                    wallet_balance_usdt REAL NOT NULL,
                    allocated_margin_usdt REAL NOT NULL,
                    realized_net_pnl_usdt REAL NOT NULL,
                    unrealized_mtm_pnl_usdt REAL NOT NULL,
                    total_mtm_pnl_usdt REAL NOT NULL,
                    total_fees_usdt REAL NOT NULL,
                    total_slippage_usdt REAL NOT NULL,
                    total_funding_pnl_usdt REAL NOT NULL,
                    peak_equity_usdt REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    effective_exposure_x REAL NOT NULL,
                    settled_trades INTEGER NOT NULL,
                    winning_trades INTEGER NOT NULL,
                    liquidation_count INTEGER NOT NULL,
                    last_bar_close_utc TEXT,
                    positions_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p14b_events_no_update
                BEFORE UPDATE ON p14b_paper_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE14B_LEDGER_UPDATE_FORBIDDEN'); END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p14b_events_no_delete
                BEFORE DELETE ON p14b_paper_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE14B_LEDGER_DELETE_FORBIDDEN'); END;
                """
            )
            con.commit()
        finally:
            con.close()

    def ensure_portfolio_initialized(self, spec: dict[str, Any]) -> None:
        assert not self.read_only
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            if con.execute("SELECT 1 FROM p14b_portfolio_state WHERE portfolio_id = ?", (spec["portfolio_id"],)).fetchone():
                con.commit()
                return
            init_c = float(spec["isolated_capital_usdt"])
            now_u = utc_now_iso()
            con.execute(
                """
                INSERT INTO p14b_portfolio_state (
                    portfolio_id, strategy_id, margin_mode, exchange_leverage_x, margin_allocation_fraction,
                    initial_capital_usdt, wallet_balance_usdt, allocated_margin_usdt,
                    realized_net_pnl_usdt, unrealized_mtm_pnl_usdt, total_mtm_pnl_usdt,
                    total_fees_usdt, total_slippage_usdt, total_funding_pnl_usdt,
                    peak_equity_usdt, max_drawdown_pct, effective_exposure_x,
                    settled_trades, winning_trades, liquidation_count, last_bar_close_utc,
                    positions_json, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ?, 0.0, 0.0, 0, 0, 0, NULL, '{}', ?)
                """,
                (
                    spec["portfolio_id"], spec["strategy_id"], spec["margin_mode"],
                    float(spec["exchange_leverage_x"]), float(spec["margin_allocation_fraction"]),
                    init_c, init_c, init_c, now_u,
                ),
            )
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def get_state(self, portfolio_id: str) -> dict[str, Any] | None:
        con = self._connect()
        try:
            cols = [r[1] for r in con.execute("PRAGMA table_info(p14b_portfolio_state)").fetchall()]
            row = con.execute("SELECT * FROM p14b_portfolio_state WHERE portfolio_id = ?", (portfolio_id,)).fetchone()
            if not row:
                return None
            d = dict(zip(cols, row))
            d["positions"] = json.loads(d.pop("positions_json") or "{}")
            return d
        finally:
            con.close()

    def commit_atomic_update(self, state: dict[str, Any], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        assert not self.read_only
        emitted: list[dict[str, Any]] = []
        now_u = utc_now_iso()
        now_bj = format_beijing(now_u)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            last = con.execute("SELECT record_hash FROM p14b_paper_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_h = str(last[0]) if last else "GENESIS_PHASE14B_LIVE_PAPER"
            for ev in events:
                eid = str(ev["event_id"])
                if con.execute("SELECT 1 FROM p14b_paper_events WHERE event_id = ?", (eid,)).fetchone():
                    continue
                pjson = json.dumps(ev["payload"], sort_keys=True, ensure_ascii=False)
                rec_h = self._compute_hash(
                    prev_h, eid, str(ev["portfolio_id"]), str(ev["strategy_id"]),
                    str(ev["event_type"]), str(ev["bar_close_utc"]), now_u, pjson,
                )
                con.execute(
                    """
                    INSERT INTO p14b_paper_events (
                        event_id, portfolio_id, strategy_id, event_type, bar_close_utc,
                        recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (eid, ev["portfolio_id"], ev["strategy_id"], ev["event_type"], ev["bar_close_utc"], now_u, now_bj, pjson, prev_h, rec_h),
                )
                prev_h = rec_h
                emitted.append({"event_id": eid, "event_type": ev["event_type"], "record_hash": rec_h})

            con.execute(
                """
                UPDATE p14b_portfolio_state SET
                    wallet_balance_usdt = ?, allocated_margin_usdt = ?,
                    realized_net_pnl_usdt = ?, unrealized_mtm_pnl_usdt = ?, total_mtm_pnl_usdt = ?,
                    total_fees_usdt = ?, total_slippage_usdt = ?, total_funding_pnl_usdt = ?,
                    peak_equity_usdt = ?, max_drawdown_pct = ?, effective_exposure_x = ?,
                    settled_trades = ?, winning_trades = ?, liquidation_count = ?,
                    last_bar_close_utc = ?, positions_json = ?, updated_at_utc = ?
                WHERE portfolio_id = ?
                """,
                (
                    float(state["wallet_balance_usdt"]), float(state["allocated_margin_usdt"]),
                    float(state["realized_net_pnl_usdt"]), float(state["unrealized_mtm_pnl_usdt"]), float(state["total_mtm_pnl_usdt"]),
                    float(state["total_fees_usdt"]), float(state["total_slippage_usdt"]), float(state["total_funding_pnl_usdt"]),
                    float(state["peak_equity_usdt"]), float(state["max_drawdown_pct"]), float(state["effective_exposure_x"]),
                    int(state["settled_trades"]), int(state["winning_trades"]), int(state["liquidation_count"]),
                    state.get("last_bar_close_utc"), json.dumps(state["positions"], sort_keys=True, ensure_ascii=False),
                    now_u, state["portfolio_id"],
                ),
            )
            con.commit()
            return emitted
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def verify_integrity(self, *, require_initialized: bool = False) -> dict[str, Any]:
        if not self.db_path.is_file():
            # MAJOR-1 FIX: Fail loudly if DB was deleted after preregistration or live status existed!
            prereg_exists = (self.phase14b_dir / "phase14b_preregistered_portfolios.json").is_file()
            status_exists = (self.phase14b_dir / "phase14b_live_status.json").is_file()
            if require_initialized or prereg_exists or status_exists:
                return {
                    "status": "FAIL",
                    "events_checked": 0,
                    "immutability_triggers_verified": False,
                    "reason": "missing_db_after_preregistration",
                }
            return {"status": "PASS", "events_checked": 0, "immutability_triggers_verified": True, "tip_hash": "GENESIS_PHASE14B_LIVE_PAPER"}
        con: sqlite3.Connection | None = None
        try:
            con = self._connect()
            trgs = con.execute("SELECT name, tbl_name, sql FROM sqlite_master WHERE type='trigger'").fetchall()
            valid = {str(r[0]) for r in trgs if str(r[1]) == "p14b_paper_events" and "RAISE(ABORT" in str(r[2] or "").upper()}
            trgs_ok = {"trg_p14b_events_no_update", "trg_p14b_events_no_delete"}.issubset(valid)
            rows = con.execute(
                "SELECT seq_id, event_id, portfolio_id, strategy_id, event_type, bar_close_utc, recorded_at_utc, payload_json, prev_hash, record_hash "
                "FROM p14b_paper_events ORDER BY seq_id ASC"
            ).fetchall()
        except Exception as exc:
            return {"status": "FAIL", "events_checked": 0, "immutability_triggers_verified": False, "reason": f"sqlite_error:{exc}"}
        finally:
            if con is not None:
                con.close()

        expected = "GENESIS_PHASE14B_LIVE_PAPER"
        for seq_id, eid, pid, sid, etype, bclose, rec_u, pjson, prev_h, rec_h in rows:
            if str(prev_h) != expected:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            calc = self._compute_hash(expected, str(eid), str(pid), str(sid), str(etype), str(bclose), str(rec_u), str(pjson))
            if calc != str(rec_h):
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            expected = str(rec_h)
        return {
            "status": "PASS" if trgs_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": trgs_ok,
            "tip_hash": expected,
        }


def _load_live_mark_oi_and_1m_extremes(
    cfg: AppConfig,
    *,
    now_dt_override: datetime | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Read-only loader from `microstructure_stream.db`:
    1. Live OKX mark prices (`<= 1800s` freshness threshold) AND executable OKX L2 orderbook `best_bid`/`best_ask`
       (`<= 300s` freshness threshold for BLOCKING-01/02 live entry & exit realism).
    2. Pure OKX `timeframe='5m'` OI resampled strictly via `resample('4h', origin='epoch', label='right', closed='left').last()`
       matching historical Bybit `timestamp=T` bar-open alignment (NO mixed `1h`/`5m`, NO cross-venue raw-level stitch!).
    3. Recent 1m OKX swap OHLCV bars for intrabar 4.5% hard catastrophe stop & liquidation checks on forming bars.
    """
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    if not ms_db.is_file():
        ms_db = PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db"
    marks: dict[str, dict[str, Any]] = {}
    okx_oi_4h: dict[str, pd.DataFrame] = {}
    live_1m: dict[str, pd.DataFrame] = {}
    con = _open_sqlite_readonly_wal_safe(ms_db)
    if con is None:
        return marks, okx_oi_4h, live_1m
    now_dt = now_dt_override or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    try:
        for sym in CORE_PERP_SYMBOLS:
            row = con.execute(
                "SELECT snapshot_ts_utc, mark_price, okx_swap_mid, funding_rate_current "
                "FROM funding_and_basis_snapshots WHERE symbol = ? ORDER BY id DESC LIMIT 1",
                (sym,),
            ).fetchone()
            ob_row = con.execute(
                "SELECT snapshot_ts_utc, best_bid, best_ask, spread_bps "
                "FROM orderbook_snapshots WHERE symbol = ? ORDER BY id DESC LIMIT 1",
                (sym,),
            ).fetchone()
            if row:
                age_s = (now_dt - to_utc(str(row[0]))).total_seconds()
                ob_ts_u = str(ob_row[0]) if ob_row else None
                ob_age_s = (now_dt - to_utc(ob_ts_u)).total_seconds() if ob_ts_u else None
                bb = float(ob_row[1]) if (ob_row and ob_row[1] is not None) else None
                ba = float(ob_row[2]) if (ob_row and ob_row[2] is not None) else None
                sp_bps = float(ob_row[3]) if (ob_row and ob_row[3] is not None) else (
                    ((ba - bb) / max(0.5 * (ba + bb), 1e-12)) * 10_000.0 if (bb and ba and ba >= bb) else None
                )
                marks[sym] = {
                    "snapshot_ts_utc": str(row[0]),
                    "mark_price": float(row[1]),
                    "swap_mid": float(row[2]),
                    "funding_rate_current": float(row[3] or 0.0),
                    "age_seconds": round(age_s, 1),
                    "stale": bool(age_s > 1800.0),  # 1800s parity with Phase 14!
                    "orderbook_ts_utc": ob_ts_u,
                    "orderbook_age_seconds": round(ob_age_s, 1) if ob_age_s is not None else None,
                    "orderbook_stale": bool(
                        ob_age_s is None or ob_age_s < -5.0 or ob_age_s > MAX_EXECUTABLE_QUOTE_AGE_SECONDS
                    ),
                    "best_bid": bb,
                    "best_ask": ba,
                    "spread_bps": round(sp_bps, 4) if sp_bps is not None else None,
                }

            # BLOCKING-2 FIX: Filter strictly `AND timeframe = '5m'` (non-overlapping `1h` strictly prior only!)
            oi_5m = pd.read_sql_query(
                "SELECT timestamp_utc, oi_ccy, ingested_at_utc FROM open_interest_snapshots "
                "WHERE symbol = ? AND timeframe = '5m' ORDER BY ts_ms ASC",
                con,
                params=(sym,),
            )
            if not oi_5m.empty:
                oi_5m["timestamp"] = pd.to_datetime(oi_5m["timestamp_utc"], utc=True)
                last_ing = to_utc(str(oi_5m["ingested_at_utc"].iloc[-1]))
                oi_age_s = (now_dt - last_ing).total_seconds()
                first_5m_ts = oi_5m["timestamp"].iloc[0]

                # Optional strictly-prior OKX 1h historical parquet (same OKX venue, zero overlap!)
                oi_parts = []
                okx_1h_p = PROJECT_ROOT / "data" / "core" / "derivatives" / f"{sym}_oi_1h.parquet"
                if okx_1h_p.is_file():
                    h1 = pd.read_parquet(okx_1h_p)[["timestamp", "oi_ccy"]].copy()
                    h1["timestamp"] = pd.to_datetime(h1["timestamp"], utc=True)
                    h1 = h1[h1["timestamp"] < first_5m_ts]
                    if not h1.empty:
                        oi_parts.append(h1)
                oi_parts.append(oi_5m[["timestamp", "oi_ccy"]])
                oi_okx = pd.concat(oi_parts, ignore_index=True).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                # Resample with `label='right', closed='left'` so timestamp T holds last OKX OI snapshot strictly < T
                # (exact bar-open alignment matching historical Bybit OI `timestamp = T`, cross-venue r = +0.39..+0.56!)
                oi4 = (
                    oi_okx.set_index("timestamp")["oi_ccy"]
                    .resample("4h", origin="epoch", label="right", closed="left")
                    .last()
                    .dropna()
                    .reset_index()
                    .rename(columns={"oi_ccy": "okx_oi_ccy"})
                )
                oi4["oi_chg_4h"] = oi4["okx_oi_ccy"].pct_change(1, fill_method=None)
                oi4.attrs["live_oi_age_seconds"] = round(oi_age_s, 1)
                oi4.attrs["live_oi_stale"] = bool(oi_age_s > 1800.0)
                okx_oi_4h[sym] = oi4

            # Recent 1m swap OHLCV for live intrabar 4.5% hard stop & liquidation checks on forming bar
            m1 = pd.read_sql_query(
                "SELECT timestamp_utc, open, high, low, close FROM ohlcv_live "
                "WHERE symbol = ? AND market_type = 'swap' AND timeframe = '1m' ORDER BY ts_ms DESC LIMIT 480",
                con,
                params=(sym,),
            )
            if not m1.empty:
                m1["timestamp"] = pd.to_datetime(m1["timestamp_utc"], utc=True)
                live_1m[sym] = m1.sort_values("timestamp").reset_index(drop=True)
    finally:
        con.close()
    return marks, okx_oi_4h, live_1m


def compute_live_oi_funding_signal_frame(
    df4: pd.DataFrame,
    *,
    okx_oi_4h: pd.DataFrame,
    settled_fmap: dict[pd.Timestamp, float],
    frozen_params: dict[str, Any],
) -> pd.DataFrame:
    """Strictly causal 4h feature & signal builder driven 100% by `frozen_params` (zero hardcoded constants!).
    Uses exact OKX 4h OI timestamp join (no 8h tolerance masking) and causal backward `merge_asof` settled 8h funding."""
    d = df4.copy().sort_values("timestamp").reset_index(drop=True)
    # Exact timestamp merge on pure OKX 4h OI (no forward fill / no tolerance masking!)
    d = d.merge(okx_oi_4h[["timestamp", "okx_oi_ccy", "oi_chg_4h"]], on="timestamp", how="left")
    # Causal backward merge of settled 8h funding rates (BLOCKING-1 fix — identical to entry_and_exit_models.py!)
    f_ser = pd.DataFrame(
        {"timestamp": sorted(settled_fmap.keys()), "settled_funding_8h": [settled_fmap[t] for t in sorted(settled_fmap.keys())]}
    )
    d = pd.merge_asof(d.sort_values("timestamp"), f_ser, on="timestamp", direction="backward")

    c = d["close"].astype(float)
    d["atr_14"] = _compute_atr(d, period=14)
    d["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    d["ema_100"] = c.ewm(span=100, adjust=False, min_periods=100).mean()

    k_mult = float(frozen_params["keltner_mult"])
    comp_q = float(frozen_params["compression_quantile"])
    comp_win = int(frozen_params.get("compression_window_bars", 180))
    comp_lb = int(frozen_params.get("compression_lookback_bars", 6))
    f_long_max = float(frozen_params["funding_long_max_8h"])
    f_short_min = float(frozen_params["funding_short_min_8h"])

    atr_pct = d["atr_14"] / c.replace(0.0, np.nan)
    comp_t = atr_pct.rolling(comp_win, min_periods=min(60, comp_win)).quantile(comp_q).shift(1)
    was_c = (atr_pct.shift(1) <= comp_t).rolling(comp_lb, min_periods=1).max().fillna(0.0) > 0.5
    oi_exp = d["oi_chg_4h"] > 0.0  # NaN evaluates to False strictly!
    f8 = d["settled_funding_8h"]
    long_c = was_c & oi_exp & f8.notna() & (f8 < f_long_max) & (c > d["ema_20"] + k_mult * d["atr_14"]) & (c > d["ema_100"])
    short_c = was_c & oi_exp & f8.notna() & (f8 > f_short_min) & (c < d["ema_20"] - k_mult * d["atr_14"]) & (c < d["ema_100"])
    d["signal"] = np.where(long_c, 1, np.where(short_c, -1, 0)).astype(np.int8)

    rv_ann = c.pct_change(1, fill_method=None).rolling(42, min_periods=20).std() * math.sqrt(365.0 * 6.0)
    raw_vs = np.clip(0.25 / np.maximum(rv_ann.to_numpy(dtype=float), 0.25), 0.25, 1.0)
    d["vol_scale"] = np.where(np.isfinite(raw_vs), raw_vs, 0.5)
    return d


def _recompute_p14b_mtm(state: dict[str, Any], live_marks: dict[str, dict[str, Any]]) -> None:
    """Enforce exact MTM accounting identity: realized + unrealized == total_mtm == (wallet + iso_coll + unr) - init_cap!"""
    alloc_m = 0.0
    iso_coll_tot = 0.0
    unr_tot = 0.0
    gross_not = 0.0
    for sym, pos in state["positions"].items():
        m_px = float(live_marks[sym]["mark_price"])
        side_s = 1 if pos["side"] == "LONG" else -1
        iso_c = float(pos["isolated_collateral_usdt"])
        raw_unr = side_s * float(pos["qty_base"]) * (m_px - float(pos["entry_fill_price"]))
        eff_unr = max(-iso_c, raw_unr)
        pos["current_mark_price"] = round(m_px, 4)
        pos["unrealized_pnl_usdt"] = round(eff_unr, 4)
        alloc_m += float(pos["allocated_margin_usdt"])
        iso_coll_tot += iso_c
        unr_tot += eff_unr
        gross_not += abs(float(pos["qty_base"]) * m_px)

    init_c = float(state["initial_capital_usdt"])
    eq = max(0.0, float(state["wallet_balance_usdt"]) + iso_coll_tot + unr_tot)
    total_mtm = eq - init_c
    # Realized net PnL = (wallet + iso_coll_tot) - init_c -> includes accrued isolated funding & closed trades;
    # guarantees realized + unrealized == total_mtm identically whenever eq > 0!
    realized = (float(state["wallet_balance_usdt"]) + iso_coll_tot) - init_c
    state["allocated_margin_usdt"] = round(alloc_m, 4)
    state["unrealized_mtm_pnl_usdt"] = round(unr_tot, 4)
    state["realized_net_pnl_usdt"] = round(realized, 4)
    state["total_mtm_pnl_usdt"] = round(total_mtm, 4)
    state["peak_equity_usdt"] = round(max(float(state["peak_equity_usdt"]), eq), 4)
    dd = ((float(state["peak_equity_usdt"]) - eq) / max(float(state["peak_equity_usdt"]), 1e-9)) * 100.0
    state["max_drawdown_pct"] = round(max(float(state["max_drawdown_pct"]), dd), 3)
    state["effective_exposure_x"] = round(gross_not / max(eq, 1e-9), 4)


def run_phase14b_live_paper_cycle(
    cfg: AppConfig | None = None,
    *,
    write_root_deliverable: bool = False,
    now_utc_override: datetime | None = None,
    max_signal_entry_delay_seconds: float = MAX_SIGNAL_ENTRY_DELAY_SECONDS,
    max_entry_range_deviation_bps: float = MAX_ENTRY_RANGE_DEVIATION_BPS,
) -> dict[str, Any]:
    """Execute one idempotent, fail-closed, flock-protected Phase 14B live paper research cycle.

    Phase 14B-R BLOCKING-01 & BLOCKING-02 Execution Realism Guarantees:
    - Historical catchup bars NEVER open prospective paper positions (emit `MISSED_SIGNAL` and keep any
      shadow reconstruction strictly in `offline_downtime_shadow_reconstructions` excluded from prospective PnL).
    - Live entries ONLY execute as `ACTUAL_FORWARD_PAPER_FILL` when `bar_close_utc` is the latest common bar,
      `(now - bar_close_utc) <= max_signal_entry_delay_seconds` (not expired), a fresh post-bar-close OKX L2
      bid/ask quote (`quote_ts >= bar_close_utc`, `age <= 300s`) exists, and executable `best_ask` (LONG) /
      `best_bid` (SHORT) lies within `max_entry_range_deviation_bps` of bar close.
    - Existing open positions exposed during downtime or live bars apply funding-adjusted maintenance margin
      FIRST and enforce conservative stop-vs-liquidation bounds (NEVER assuming stop fills ahead of liquidation
      when intrabar/mark-divergence bounds cross `liq_price_est`, and removing artificial 2.5% stop-slip caps).
    """
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    p14b_dir = assert_workspace_path(cfg.artifacts_dir / "phase14b")
    p14b_dir.mkdir(parents=True, exist_ok=True)
    lock_path = p14b_dir / "phase14b_paper.lock"

    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            prereg = ensure_phase14b_preregistration(cfg, write_root_deliverable=write_root_deliverable)
            # BLOCKING-5 FIX: Iterate strictly over SHA-256-verified `prereg["portfolios"]`!
            verified_portfolios: list[dict[str, Any]] = list(prereg["portfolios"])
            ledger = Phase14BLivePaperLedger(p14b_dir, read_only=False)
            cp = LeveragedCostProfile()
            tiers = load_okx_tiers_by_mode(margin_mode="ISOLATED")
            live_marks, okx_oi_4h, live_1m = (
                _load_live_mark_oi_and_1m_extremes(cfg)
                if now_utc_override is None
                else _load_live_mark_oi_and_1m_extremes(cfg, now_dt_override=now_utc_override)
            )
            now_dt = now_utc_override or datetime.now(timezone.utc)
            if now_dt.tzinfo is None:
                now_dt = now_dt.replace(tzinfo=timezone.utc)

            # 1. Validate freshness across ALL 3 symbols (mark price, pure OKX 5m OI, settled 8h funding, closed 4h bars)
            raw_4h: dict[str, pd.DataFrame] = {}
            sym_fmaps: dict[str, dict[pd.Timestamp, float]] = {}
            stale_reasons: list[str] = []
            per_sym_last_close: list[pd.Timestamp] = []

            for sym in CORE_PERP_SYMBOLS:
                m_info = live_marks.get(sym)
                if not m_info or m_info.get("stale"):
                    stale_reasons.append(f"{sym}_mark_stale")
                    continue
                oi_df = okx_oi_4h.get(sym)
                if oi_df is None or len(oi_df) < 2 or oi_df.attrs.get("live_oi_stale"):
                    stale_reasons.append(f"{sym}_live_oi_stale_or_insufficient")
                    continue

                f_df = load_phase13a_settled_funding_8h(cfg, sym)
                fmap = _funding_lookup(f_df) if (f_df is not None and not f_df.empty) else {}
                if not fmap:
                    stale_reasons.append(f"{sym}_settled_funding_missing")
                    continue

                df4 = load_live_ohlcv_merged(cfg, sym, "swap", "4h")
                if df4 is None or len(df4) < 220:
                    stale_reasons.append(f"{sym}_4h_bars_insufficient")
                    continue
                df4 = df4.copy()
                df4["timestamp"] = pd.to_datetime(df4["timestamp"], utc=True)
                # MINOR-4 FIX: Drop ALL unclosed bars cleanly (not just single iloc[-1])!
                df4 = df4[(df4["timestamp"] + pd.Timedelta(hours=4)) <= pd.Timestamp(now_dt)].sort_values("timestamp").reset_index(drop=True)
                if df4.empty:
                    stale_reasons.append(f"{sym}_no_closed_4h_bar")
                    continue
                bar_open_ts = df4["timestamp"].iloc[-1]
                bar_close_ts = bar_open_ts + pd.Timedelta(hours=4)
                bar_age_s = (now_dt - bar_close_ts.to_pydatetime()).total_seconds()
                if bar_age_s > 18_000.0:
                    stale_reasons.append(f"{sym}_4h_bar_stale_{int(bar_age_s)}s")
                    continue

                # BLOCKING-1 FIX: Fail closed if settled 8h funding is > 16h stale relative to evaluated bar open!
                latest_f_ts = max(fmap.keys())
                if (bar_open_ts - latest_f_ts).total_seconds() > 16.0 * 3600.0:
                    stale_reasons.append(f"{sym}_settled_funding_stale")
                    continue

                # BLOCKING-2 FIX: Verify latest closed bar has non-NaN pure-OKX `oi_chg_4h`!
                oi_match = oi_df[oi_df["timestamp"] == bar_open_ts]
                if oi_match.empty or not np.isfinite(float(oi_match["oi_chg_4h"].iloc[0])):
                    stale_reasons.append(f"{sym}_okx_4h_oi_chg_missing_for_latest_bar")
                    continue

                raw_4h[sym] = df4
                sym_fmaps[sym] = fmap
                per_sym_last_close.append(bar_close_ts)

            # BLOCKING-4 FIX: Use `min()` common closed 4h bar across ALL symbols (NEVER `max()`!)
            latest_common_bar_close_ts: pd.Timestamp | None = min(per_sym_last_close) if (not stale_reasons and len(per_sym_last_close) == len(CORE_PERP_SYMBOLS)) else None
            latest_common_bar_close_iso = latest_common_bar_close_ts.strftime("%Y-%m-%dT%H:%M:%SZ") if latest_common_bar_close_ts is not None else None

            port_summaries: list[dict[str, Any]] = []
            offline_shadow_reconstructions: list[dict[str, Any]] = []
            tot_emitted = 0
            overall_status = "DEGRADED_FAIL_CLOSED" if (stale_reasons or latest_common_bar_close_ts is None) else "OK"

            def _read_portfolio_audit_meta(pid_m: str) -> dict[str, Any]:
                con_m = _open_sqlite_readonly_wal_safe(ledger.db_path)
                if con_m is None:
                    return {}
                try:
                    act_r = con_m.execute(
                        "SELECT bar_close_utc, recorded_at_utc FROM p14b_paper_events "
                        "WHERE portfolio_id = ? AND event_type = 'PORTFOLIO_ACTIVATED' ORDER BY seq_id ASC LIMIT 1",
                        (pid_m,),
                    ).fetchone()
                    missed_n = int(con_m.execute(
                        "SELECT COUNT(*) FROM p14b_paper_events WHERE portfolio_id = ? AND event_type = 'MISSED_SIGNAL'",
                        (pid_m,),
                    ).fetchone()[0])
                    fwd_n = int(con_m.execute(
                        "SELECT COUNT(*) FROM p14b_paper_events WHERE portfolio_id = ? AND event_type IN ('OPEN_LONG', 'OPEN_SHORT')",
                        (pid_m,),
                    ).fetchone()[0])
                    act_wm = str(act_r[0]) if act_r else None
                    first_elig = (
                        (pd.Timestamp(to_utc(act_wm)) + pd.Timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if act_wm
                        else None
                    )
                    return {
                        "activation_bar_close_watermark_utc": act_wm,
                        "activation_recorded_at_utc": str(act_r[1]) if act_r else None,
                        "first_eligible_signal_bar_close_utc": first_elig,
                        "missed_signals_count": missed_n,
                        "actual_forward_fills_count": fwd_n,
                    }
                finally:
                    con_m.close()

            for spec in verified_portfolios:
                ledger.ensure_portfolio_initialized(spec)
                st = ledger.get_state(spec["portfolio_id"])
                assert st is not None

                # MAJOR-2 FIX: When degraded/fail-closed, DO NOT overwrite MTM/PeakDD/DB state! Preserve last valid ledger state!
                if overall_status == "DEGRADED_FAIL_CLOSED":
                    am = _read_portfolio_audit_meta(st["portfolio_id"])
                    port_summaries.append({
                        "portfolio_id": st["portfolio_id"],
                        "strategy_id": st["strategy_id"],
                        "exchange_leverage_x": st["exchange_leverage_x"],
                        "margin_allocation_pct": round(st["margin_allocation_fraction"] * 100.0, 1),
                        "wallet_balance_usdt": st["wallet_balance_usdt"],
                        "allocated_margin_usdt": st["allocated_margin_usdt"],
                        "realized_net_pnl_usdt": st["realized_net_pnl_usdt"],
                        "unrealized_mtm_pnl_usdt": st["unrealized_mtm_pnl_usdt"],
                        "total_mtm_pnl_usdt": st["total_mtm_pnl_usdt"],
                        "max_drawdown_pct": st["max_drawdown_pct"],
                        "effective_exposure_x": st["effective_exposure_x"],
                        "open_positions_count": len(st["positions"]),
                        "open_positions": st["positions"],
                        "settled_trades": st["settled_trades"],
                        "liquidation_count": st["liquidation_count"],
                        "last_bar_close_utc": st.get("last_bar_close_utc"),
                        "fail_closed_reason": ";".join(stale_reasons) if stale_reasons else "NO_COMMON_BAR",
                        **am,
                    })
                    continue

                fparams = spec["frozen_strategy_params"]
                soft_atr_mult = float(fparams["soft_close_confirmed_stop_atr_mult"])
                hard_cap_pct = float(fparams["hard_intrabar_catastrophe_stop_pct"])
                max_hold_bars = int(fparams["max_hold_bars"])
                lev = float(spec["exchange_leverage_x"])
                marg_f = float(spec["margin_allocation_fraction"])
                vol_target = bool(spec.get("vol_target_sizing", True))
                n_slots = len(CORE_PERP_SYMBOLS)

                # Build per-portfolio causal signal frames strictly from `spec["frozen_strategy_params"]`
                sym_frames = {
                    sym: compute_live_oi_funding_signal_frame(
                        raw_4h[sym], okx_oi_4h=okx_oi_4h[sym], settled_fmap=sym_fmaps[sym], frozen_params=fparams
                    )
                    for sym in CORE_PERP_SYMBOLS
                }

                evs: list[dict[str, Any]] = []

                def _apply_funding_up_to(sym_f: str, pos_f: dict[str, Any], up_to_ts: pd.Timestamp, ref_px_f: float) -> bool:
                    """Apply settled 8h funding strictly in `(last_funding_settled_utc, up_to_ts]` to isolated collateral
                    and recompute OKX maintenance-margin liquidation price. Returns True if funding depleted collateral."""
                    f_from = pd.Timestamp(to_utc(str(pos_f.get("last_funding_settled_utc") or pos_f["bar_close_utc"])))
                    if up_to_ts <= f_from:
                        return False
                    f_sum = _funding_sum_interval(sym_fmaps[sym_f], f_from, up_to_ts)
                    settled_in = [t for t in sym_fmaps[sym_f].keys() if f_from < t <= up_to_ts]
                    if settled_in:
                        pos_f["last_funding_settled_utc"] = max(settled_in).strftime("%Y-%m-%dT%H:%M:%SZ")
                    if f_sum == 0.0:
                        return False
                    side_sf = 1 if pos_f["side"] == "LONG" else -1
                    fc = -side_sf * abs(float(pos_f["qty_base"]) * ref_px_f) * f_sum
                    pos_f["accrued_funding_usdt"] = round(float(pos_f.get("accrued_funding_usdt", 0.0)) + fc, 4)
                    pos_f["isolated_collateral_usdt"] = round(max(0.0, float(pos_f["isolated_collateral_usdt"]) + fc), 4)
                    st["total_funding_pnl_usdt"] = round(float(st["total_funding_pnl_usdt"]) + fc, 4)
                    if float(pos_f["isolated_collateral_usdt"]) <= 0.0:
                        return True
                    new_liq, _, _ = compute_exact_isolated_liq_price(
                        symbol=sym_f, side=pos_f["side"], entry_fill_price=float(pos_f["entry_fill_price"]),
                        qty_base=float(pos_f["qty_base"]), isolated_collateral_usdt=float(pos_f["isolated_collateral_usdt"]),
                        liq_fee_rate=cp.liq_fee_rate, tier_schedules=tiers,
                    )
                    pos_f["liq_price_est"] = round(new_liq, 4)
                    return False

                def _close_live_pos(
                    sym_c: str,
                    pos_c: dict[str, Any],
                    exit_px_c: float,
                    reason_c: str,
                    bar_iso_c: str,
                    slip_usdt_c: float,
                    is_liq_c: bool,
                    fill_cls_c: str = "ACTUAL_FORWARD_PAPER_EXIT",
                    exit_observed_utc_c: str | None = None,
                ) -> None:
                    side_sc = 1 if pos_c["side"] == "LONG" else -1
                    iso_c = float(pos_c["isolated_collateral_usdt"])
                    liq_c = float(pos_c["liq_price_est"])
                    # BLOCKING-02 FIX: If executable exit price itself breaches or equals liquidation price,
                    # escalate conservatively to isolated liquidation (never pretend stop filled past liquidation!)
                    crossed_liq = (side_sc == 1 and exit_px_c <= liq_c) or (side_sc == -1 and exit_px_c >= liq_c)
                    if is_liq_c or crossed_liq:
                        st["liquidation_count"] += 1
                        if not is_liq_c:
                            reason_c = "LIQUIDATION_ISOLATED_STOP_SLIP_BREACH"
                        ret_cash = 0.0
                        ex_fee = abs(float(pos_c["qty_base"]) * exit_px_c) * cp.liq_fee_rate
                    else:
                        gross_c = side_sc * float(pos_c["qty_base"]) * (exit_px_c - float(pos_c["entry_fill_price"]))
                        ex_fee = abs(float(pos_c["qty_base"]) * exit_px_c) * cp.fee_rate
                        raw_rem = iso_c + gross_c - ex_fee
                        if raw_rem <= 0.0:
                            st["liquidation_count"] += 1
                            reason_c = "LIQUIDATION_ISOLATED_GAP"
                            ret_cash = 0.0
                        else:
                            ret_cash = raw_rem
                    st["wallet_balance_usdt"] = round(float(st["wallet_balance_usdt"]) + ret_cash, 4)
                    st["total_fees_usdt"] = round(float(st["total_fees_usdt"]) + ex_fee, 4)
                    st["total_slippage_usdt"] = round(float(st["total_slippage_usdt"]) + slip_usdt_c, 4)
                    net_trade = ret_cash - float(pos_c["allocated_margin_usdt"]) - float(pos_c["entry_fee_usdt"])
                    st["settled_trades"] += 1
                    if net_trade > 0.0:
                        st["winning_trades"] += 1
                    del st["positions"][sym_c]
                    obs_ex_iso = exit_observed_utc_c or bar_iso_c
                    evs.append({
                        "event_id": f"{spec['portfolio_id']}:EXIT:{sym_c}:{obs_ex_iso}:{reason_c}",
                        "portfolio_id": spec["portfolio_id"],
                        "strategy_id": spec["strategy_id"],
                        "event_type": reason_c,
                        "bar_close_utc": bar_iso_c,
                        "payload": {
                            "symbol": sym_c,
                            "side": pos_c["side"],
                            "exit_price": round(exit_px_c, 4),
                            "net_pnl_usdt": round(net_trade, 4),
                            "fill_classification": fill_cls_c,
                            "exit_observed_utc": obs_ex_iso,
                        },
                    })

                # BLOCKING-4 FIX: Forward-only inception! First run activates portfolio at `latest_common_bar_close_iso`
                # (historical closed-bar watermark) and NEVER trades pre-inception historical bars!
                if st.get("last_bar_close_utc") is None:
                    st["last_bar_close_utc"] = latest_common_bar_close_iso
                    evs.append({
                        "event_id": f"{spec['portfolio_id']}:PORTFOLIO_ACTIVATED:{latest_common_bar_close_iso}",
                        "portfolio_id": spec["portfolio_id"],
                        "strategy_id": spec["strategy_id"],
                        "event_type": "PORTFOLIO_ACTIVATED",
                        "bar_close_utc": latest_common_bar_close_iso,
                        "payload": {
                            "initial_capital_usdt": st["initial_capital_usdt"],
                            "frozen_strategy_params": fparams,
                            "activation_bar_close_watermark_utc": latest_common_bar_close_iso,
                            "first_eligible_signal_bar_close_utc": (latest_common_bar_close_ts + pd.Timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    })
                else:
                    # Sequential multi-bar catchup across ALL newly confirmed common 4h bars:
                    # - Open positions WERE exposed during downtime -> evaluate conservative risk/funding bounds across every bar.
                    # - NEW entries are STRICTLY FORBIDDEN on historical catchup bars (`not is_latest`) -> emit `MISSED_SIGNAL`!
                    last_proc_ts = pd.Timestamp(to_utc(str(st["last_bar_close_utc"])))
                    common_opens = sorted(set.intersection(*(set(sym_frames[s]["timestamp"]) for s in CORE_PERP_SYMBOLS)))
                    new_opens = [
                        t_op for t_op in common_opens
                        if (t_op + pd.Timedelta(hours=4)) > last_proc_ts and (t_op + pd.Timedelta(hours=4)) <= latest_common_bar_close_ts
                    ]

                    for bar_op in new_opens:
                        bar_cl = bar_op + pd.Timedelta(hours=4)
                        bar_cl_iso = bar_cl.strftime("%Y-%m-%dT%H:%M:%SZ")
                        is_latest = (bar_cl_iso == latest_common_bar_close_iso)
                        exit_cls = "ACTUAL_FORWARD_PAPER_EXIT" if is_latest else "DOWNTIME_CONSERVATIVE_EXIT_BOUND"

                        # 2A. Check confirmed bar OHLC for existing open positions with BLOCKING-02 conservative realism:
                        #     (1) Pre-bar/open 8h funding adjustment -> (2) Open-gap liq ->
                        #     (3) Conservative intrabar liq-before-stop bound (incl. mark/trade divergence) ->
                        #     (4) Uncapped gap/flash-crash hard stop -> (5) Bar-close 8h funding ->
                        #     (6) Close-confirmed soft trailing stop / max hold!
                        for sym in list(st["positions"].keys()):
                            pos = st["positions"][sym]
                            df_s = sym_frames[sym]
                            row_b = df_s[df_s["timestamp"] == bar_op].iloc[0]
                            o_px, h_px, l_px, c_px = float(row_b["open"]), float(row_b["high"]), float(row_b["low"]), float(row_b["close"])
                            side_s = 1 if pos["side"] == "LONG" else -1
                            pos["bars_held"] = int(pos.get("bars_held", 0)) + 1

                            # Step 1: Apply any settled 8h funding up to bar_op BEFORE intrabar stop/liq checks!
                            if _apply_funding_up_to(sym, pos, bar_op, o_px):
                                _close_live_pos(sym, pos, o_px, "LIQUIDATION_ISOLATED_FUNDING_PRE_BAR", bar_cl_iso, 0.0, True, exit_cls)
                                continue

                            # Step 2: Open-gap liquidation (incl. conservative mark-divergence bound)
                            liq_s = float(pos["liq_price_est"])
                            o_worst = o_px * (1.0 - LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT) if side_s == 1 else o_px * (1.0 + LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT)
                            if float(pos["isolated_collateral_usdt"]) <= 0.0 or (side_s == 1 and o_worst <= liq_s) or (side_s == -1 and o_worst >= liq_s):
                                _close_live_pos(sym, pos, o_px, "LIQUIDATION_ISOLATED_OPEN_GAP", bar_cl_iso, 0.0, True, exit_cls)
                                continue

                            # Step 3: Conservative intrabar ordering — if OHLC extreme + mark-divergence bound crosses
                            # `liq_price_est`, we CANNOT prove stop executed ahead of liquidation -> liquidate conservatively!
                            worst_mark_bound = l_px * (1.0 - LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT) if side_s == 1 else h_px * (1.0 + LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT)
                            if (side_s == 1 and worst_mark_bound <= liq_s) or (side_s == -1 and worst_mark_bound >= liq_s):
                                _close_live_pos(sym, pos, liq_s, "LIQUIDATION_ISOLATED_CONSERVATIVE_INTRABAR", bar_cl_iso, 0.0, True, exit_cls)
                                continue

                            # Step 4: Intrabar 4.5% hard catastrophe stop with UNCAPPED gap/flash-crash slippage!
                            hard_s = float(pos["hard_stop"])
                            if (side_s == 1 and l_px <= hard_s) or (side_s == -1 and h_px >= hard_s):
                                is_gap = (side_s == 1 and o_px <= hard_s) or (side_s == -1 and o_px >= hard_s)
                                base_px = o_px if is_gap else hard_s
                                br = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                                slip_r = cp.stop_slip_rate + 0.15 * br * cp.cost_mult  # UNCAPPED!
                                ex_px = base_px * (1.0 - side_s * slip_r)
                                slip_u = abs(float(pos["qty_base"]) * base_px) * slip_r
                                _close_live_pos(sym, pos, ex_px, "HARD_STOP_GAP_4P5" if is_gap else "HARD_CATASTROPHE_STOP_4P5", bar_cl_iso, slip_u, False, exit_cls)
                                continue

                            # Step 5: Bar-close 8h funding adjustment + liq recomputation
                            if _apply_funding_up_to(sym, pos, bar_cl, c_px):
                                _close_live_pos(sym, pos, c_px, "LIQUIDATION_ISOLATED_FUNDING", bar_cl_iso, 0.0, True, exit_cls)
                                continue

                            # Step 6: Close-confirmed soft trailing stop OR max hold (use live bid/ask on latest bar if available!)
                            soft_hit = (side_s == 1 and c_px <= float(pos["trail_stop"])) or (side_s == -1 and c_px >= float(pos["trail_stop"]))
                            time_hit = int(pos["bars_held"]) >= max_hold_bars
                            if soft_hit or time_hit:
                                reason = "CLOSE_CONFIRMED_SOFT_STOP" if soft_hit else f"MAX_HOLD_{max_hold_bars}_BARS"
                                base_ex = c_px
                                if is_latest:
                                    m_inf = live_marks.get(sym) or {}
                                    if not m_inf.get("orderbook_stale"):
                                        if side_s == 1 and m_inf.get("best_bid"):
                                            base_ex = float(m_inf["best_bid"])
                                        elif side_s == -1 and m_inf.get("best_ask"):
                                            base_ex = float(m_inf["best_ask"])
                                ex_px = base_ex * (1.0 - side_s * cp.exit_slip_rate)
                                slip_u = abs(float(pos["qty_base"]) * base_ex) * cp.exit_slip_rate
                                _close_live_pos(sym, pos, ex_px, reason, bar_cl_iso, slip_u, False, exit_cls)
                            else:
                                d_atr = float(pos["atr_dist"])
                                if side_s == 1:
                                    pos["trail_stop"] = round(max(float(pos["trail_stop"]), c_px - d_atr), 4)
                                else:
                                    pos["trail_stop"] = round(min(float(pos["trail_stop"]), c_px + d_atr), 4)

                        # 2B. Evaluate new causal entries from bar `bar_op` close (BLOCKING-01 STRICT ANTI-RETROSPECTIVE RULE!)
                        bar_marks = {s: {"mark_price": float(sym_frames[s][sym_frames[s]["timestamp"] == bar_op]["close"].iloc[0])} for s in CORE_PERP_SYMBOLS}
                        _recompute_p14b_mtm(st, bar_marks)
                        eq_now = float(st["initial_capital_usdt"]) + float(st["total_mtm_pnl_usdt"])
                        sig_exp_ts = bar_cl + pd.Timedelta(seconds=max_signal_entry_delay_seconds)
                        sig_exp_iso = sig_exp_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

                        for sym in CORE_PERP_SYMBOLS:
                            if sym in st["positions"]:
                                continue
                            df_s = sym_frames[sym]
                            row_b = df_s[df_s["timestamp"] == bar_op].iloc[0]
                            sg = int(row_b["signal"])
                            if sg == 0:
                                continue
                            side_str = "LONG" if sg == 1 else "SHORT"
                            sig_ref_close = float(row_b["close"])

                            # BLOCKING-01 RULE 1: Historical catchup bar (`not is_latest`) MUST NEVER generate a live paper fill!
                            if not is_latest:
                                evs.append({
                                    "event_id": f"{spec['portfolio_id']}:MISSED_SIGNAL:{sym}:{bar_cl_iso}:{side_str}",
                                    "portfolio_id": spec["portfolio_id"],
                                    "strategy_id": spec["strategy_id"],
                                    "event_type": "MISSED_SIGNAL",
                                    "bar_close_utc": bar_cl_iso,
                                    "payload": {
                                        "symbol": sym,
                                        "side": side_str,
                                        "fill_classification": "MISSED_SIGNAL",
                                        "missed_reason": "HISTORICAL_CATCHUP_BAR_DOWNTIME",
                                        "signal_bar_close_utc": bar_cl_iso,
                                        "signal_expiration_utc": sig_exp_iso,
                                        "observed_recovery_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                        "bar_close_reference_price": round(sig_ref_close, 4),
                                        "included_in_prospective_pnl": False,
                                    },
                                })
                                offline_shadow_reconstructions.append({
                                    "fill_classification": "HISTORICAL_RECONSTRUCTION",
                                    "excluded_from_prospective_pnl": True,
                                    "portfolio_id": spec["portfolio_id"],
                                    "symbol": sym,
                                    "side": side_str,
                                    "signal_bar_close_utc": bar_cl_iso,
                                    "historical_close_price": round(sig_ref_close, 4),
                                    "reason": "DOWNTIME_MISSED_SIGNAL_SHADOW_ONLY",
                                })
                                continue

                            # BLOCKING-01 RULE 2: Latest bar MUST be within signal validity/expiration window!
                            entry_delay_s = (now_dt - bar_cl.to_pydatetime()).total_seconds()
                            if entry_delay_s < 0.0 or entry_delay_s > max_signal_entry_delay_seconds:
                                evs.append({
                                    "event_id": f"{spec['portfolio_id']}:MISSED_SIGNAL:{sym}:{bar_cl_iso}:{side_str}",
                                    "portfolio_id": spec["portfolio_id"],
                                    "strategy_id": spec["strategy_id"],
                                    "event_type": "MISSED_SIGNAL",
                                    "bar_close_utc": bar_cl_iso,
                                    "payload": {
                                        "symbol": sym,
                                        "side": side_str,
                                        "fill_classification": "MISSED_SIGNAL",
                                        "missed_reason": "SIGNAL_EXPIRED_POST_RECOVERY",
                                        "signal_bar_close_utc": bar_cl_iso,
                                        "signal_expiration_utc": sig_exp_iso,
                                        "observed_recovery_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                        "entry_delay_seconds": round(entry_delay_s, 2),
                                        "max_allowed_delay_seconds": max_signal_entry_delay_seconds,
                                        "included_in_prospective_pnl": False,
                                    },
                                })
                                continue

                            # BLOCKING-01 RULE 3: Require fresh executable post-bar-close OKX L2 bid/ask quote!
                            m_inf = live_marks.get(sym) or {}
                            bb = m_inf.get("best_bid")
                            ba = m_inf.get("best_ask")
                            ob_ts_u = m_inf.get("orderbook_ts_utc")
                            ob_stale = bool(m_inf.get("orderbook_stale", True))
                            quote_after_bar = False
                            if ob_ts_u:
                                try:
                                    quote_after_bar = to_utc(str(ob_ts_u)) >= bar_cl.to_pydatetime()
                                except Exception:
                                    quote_after_bar = False
                            if ob_stale or bb is None or ba is None or float(bb) <= 0.0 or float(ba) < float(bb) or not quote_after_bar:
                                evs.append({
                                    "event_id": f"{spec['portfolio_id']}:MISSED_SIGNAL:{sym}:{bar_cl_iso}:{side_str}",
                                    "portfolio_id": spec["portfolio_id"],
                                    "strategy_id": spec["strategy_id"],
                                    "event_type": "MISSED_SIGNAL",
                                    "bar_close_utc": bar_cl_iso,
                                    "payload": {
                                        "symbol": sym,
                                        "side": side_str,
                                        "fill_classification": "MISSED_SIGNAL",
                                        "missed_reason": "EXECUTABLE_BID_ASK_UNAVAILABLE_OR_STALE",
                                        "signal_bar_close_utc": bar_cl_iso,
                                        "orderbook_ts_utc": ob_ts_u,
                                        "orderbook_stale": ob_stale,
                                        "quote_observed_after_bar_close": quote_after_bar,
                                        "included_in_prospective_pnl": False,
                                    },
                                })
                                continue

                            # BLOCKING-01 RULE 4: Executable bid/ask MUST lie within valid entry range (no stale chase)!
                            exec_quote = float(ba) if sg == 1 else float(bb)
                            adv_dev_bps = sg * ((exec_quote - sig_ref_close) / max(sig_ref_close, 1e-12)) * 10_000.0
                            if adv_dev_bps > max_entry_range_deviation_bps:
                                evs.append({
                                    "event_id": f"{spec['portfolio_id']}:MISSED_SIGNAL:{sym}:{bar_cl_iso}:{side_str}",
                                    "portfolio_id": spec["portfolio_id"],
                                    "strategy_id": spec["strategy_id"],
                                    "event_type": "MISSED_SIGNAL",
                                    "bar_close_utc": bar_cl_iso,
                                    "payload": {
                                        "symbol": sym,
                                        "side": side_str,
                                        "fill_classification": "MISSED_SIGNAL",
                                        "missed_reason": "PRICE_OUTSIDE_VALID_ENTRY_RANGE",
                                        "signal_bar_close_utc": bar_cl_iso,
                                        "bar_close_reference_price": round(sig_ref_close, 4),
                                        "executable_quote": round(exec_quote, 4),
                                        "adverse_dev_bps": round(adv_dev_bps, 2),
                                        "max_allowed_dev_bps": max_entry_range_deviation_bps,
                                        "included_in_prospective_pnl": False,
                                    },
                                })
                                continue

                            # ONLY NOW: Execute genuine `ACTUAL_FORWARD_PAPER_FILL` at executable post-bar-close bid/ask!
                            v_sc = float(row_b["vol_scale"]) if vol_target else 1.0
                            atr_v = float(row_b["atr_14"])
                            eff_entry = exec_quote * (1.0 + sg * cp.entry_slip_rate)
                            target_m = (eq_now * marg_f / n_slots) * v_sc
                            max_aff = float(st["wallet_balance_usdt"]) / (1.0 + lev * cp.fee_rate)
                            slot_m = min(target_m, max_aff)
                            if slot_m < 25.0:
                                continue
                            notional = slot_m * lev
                            qty = notional / eff_entry
                            ent_fee = notional * cp.fee_rate
                            ent_slip = notional * cp.entry_slip_rate
                            liq_px, _, _ = compute_exact_isolated_liq_price(
                                symbol=sym, side=side_str,
                                entry_fill_price=eff_entry, qty_base=qty,
                                isolated_collateral_usdt=slot_m, liq_fee_rate=cp.liq_fee_rate, tier_schedules=tiers,
                            )
                            atr_d = min(soft_atr_mult * max(atr_v, eff_entry * 0.005), eff_entry * hard_cap_pct)
                            hard_d = eff_entry * hard_cap_pct
                            st["wallet_balance_usdt"] = round(float(st["wallet_balance_usdt"]) - slot_m - ent_fee, 4)
                            st["total_fees_usdt"] = round(float(st["total_fees_usdt"]) + ent_fee, 4)
                            st["total_slippage_usdt"] = round(float(st["total_slippage_usdt"]) + ent_slip, 4)
                            exec_obs_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                            st["positions"][sym] = {
                                "symbol": sym, "side": side_str,
                                "fill_classification": "ACTUAL_FORWARD_PAPER_FILL",
                                "opened_at_utc": exec_obs_iso, "bar_close_utc": bar_cl_iso,
                                "signal_expiration_utc": sig_exp_iso,
                                "last_funding_settled_utc": bar_cl_iso,
                                "executable_quote_ts_utc": str(ob_ts_u),
                                "executable_bid": round(float(bb), 4), "executable_ask": round(float(ba), 4),
                                "entry_fill_price": round(eff_entry, 4), "qty_base": qty,
                                "notional_usdt": round(notional, 4), "allocated_margin_usdt": round(slot_m, 4),
                                "isolated_collateral_usdt": round(slot_m, 4), "entry_fee_usdt": round(ent_fee, 4),
                                "liq_price_est": round(liq_px, 4), "atr_dist": round(atr_d, 4),
                                "trail_stop": round(eff_entry - sg * atr_d, 4),
                                "hard_stop": round(eff_entry - sg * hard_d, 4),
                                "bars_held": 0, "accrued_funding_usdt": 0.0,
                            }
                            evs.append({
                                "event_id": f"{spec['portfolio_id']}:OPEN:{sym}:{bar_cl_iso}:{side_str}",
                                "portfolio_id": spec["portfolio_id"],
                                "strategy_id": spec["strategy_id"],
                                "event_type": "OPEN_LONG" if sg == 1 else "OPEN_SHORT",
                                "bar_close_utc": bar_cl_iso,
                                "payload": {
                                    "symbol": sym, "side": side_str,
                                    "fill_classification": "ACTUAL_FORWARD_PAPER_FILL",
                                    "signal_bar_close_utc": bar_cl_iso,
                                    "signal_expiration_utc": sig_exp_iso,
                                    "execution_observed_utc": exec_obs_iso,
                                    "entry_latency_seconds": round(entry_delay_s, 2),
                                    "executable_quote_ts_utc": str(ob_ts_u),
                                    "executable_bid": round(float(bb), 4),
                                    "executable_ask": round(float(ba), 4),
                                    "bar_close_reference_price": round(sig_ref_close, 4),
                                    "adverse_dev_vs_close_bps": round(adv_dev_bps, 2),
                                    "entry_fill_price": round(eff_entry, 4), "notional_usdt": round(notional, 2),
                                    "allocated_margin_usdt": round(slot_m, 2), "liq_price_est": round(liq_px, 4),
                                    "trail_stop": round(eff_entry - sg * atr_d, 4), "hard_stop": round(eff_entry - sg * hard_d, 4),
                                },
                            })

                        st["last_bar_close_utc"] = bar_cl_iso

                    # 2C. Continuous intrabar monitoring on currently forming bar using live mark, executable bid/ask & 1m extremes!
                    #     MAJOR-B2 / BLOCKING-02 FIX: Apply `LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT` to 1m swap trade OHLC extremes,
                    #     check conservative liquidation FIRST, add uncapped 0.15 * range_1m stop slippage, and record exact `exit_observed_utc`!
                    now_obs_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    for sym in list(st["positions"].keys()):
                        pos = st["positions"][sym]
                        side_s = 1 if pos["side"] == "LONG" else -1
                        m_inf = live_marks[sym]
                        m_px = float(m_inf["mark_price"])
                        exec_close_px = (
                            float(m_inf["best_bid"])
                            if (side_s == 1 and m_inf.get("best_bid") and not m_inf.get("orderbook_stale"))
                            else (
                                float(m_inf["best_ask"])
                                if (side_s == -1 and m_inf.get("best_ask") and not m_inf.get("orderbook_stale"))
                                else m_px
                            )
                        )
                        worst_px = min(m_px, exec_close_px) if side_s == 1 else max(m_px, exec_close_px)
                        worst_mark_est = worst_px
                        range_1m_pct = 0.0
                        m1_df = live_1m.get(sym)
                        if m1_df is not None and not m1_df.empty:
                            opened_ts = pd.Timestamp(to_utc(str(pos["opened_at_utc"])))
                            last_bar_ts = pd.Timestamp(to_utc(str(st["last_bar_close_utc"]))) if st.get("last_bar_close_utc") else opened_ts
                            since_ts = max(opened_ts, last_bar_ts)
                            sub_m1 = m1_df[m1_df["timestamp"] >= since_ts]
                            if not sub_m1.empty:
                                m1_lo = float(sub_m1["low"].min())
                                m1_hi = float(sub_m1["high"].max())
                                range_1m_pct = max(0.0, (m1_hi - m1_lo) / max(m_px, 1e-9))
                                if side_s == 1:
                                    worst_px = min(worst_px, m1_lo)
                                    worst_mark_est = min(worst_mark_est, m1_lo * (1.0 - LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT))
                                else:
                                    worst_px = max(worst_px, m1_hi)
                                    worst_mark_est = max(worst_mark_est, m1_hi * (1.0 + LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT))
                        hard_s = float(pos["hard_stop"])
                        liq_s = float(pos["liq_price_est"])
                        # Conservative liquidation priority if mark OR mark/trade-divergence-adjusted 1m extreme breached liq_s!
                        if (side_s == 1 and (m_px <= liq_s or worst_mark_est <= liq_s)) or (side_s == -1 and (m_px >= liq_s or worst_mark_est >= liq_s)):
                            _close_live_pos(
                                sym, pos, liq_s, "LIQUIDATION_ISOLATED_LIVE", latest_common_bar_close_iso, 0.0, True,
                                exit_observed_utc_c=now_obs_iso,
                            )
                        elif (side_s == 1 and worst_px <= hard_s) or (side_s == -1 and worst_px >= hard_s):
                            base_ex = min(hard_s, exec_close_px) if side_s == 1 else max(hard_s, exec_close_px)
                            stop_slip = cp.stop_slip_rate + 0.15 * range_1m_pct
                            ex_px = base_ex * (1.0 - side_s * stop_slip)
                            slip_u = abs(float(pos["qty_base"]) * base_ex) * stop_slip
                            _close_live_pos(
                                sym, pos, ex_px, "HARD_CATASTROPHE_STOP_4P5_LIVE", latest_common_bar_close_iso, slip_u, False,
                                exit_observed_utc_c=now_obs_iso,
                            )

                _recompute_p14b_mtm(st, live_marks)
                emitted = ledger.commit_atomic_update(st, evs)
                tot_emitted += len(emitted)
                am = _read_portfolio_audit_meta(st["portfolio_id"])
                port_summaries.append({
                    "portfolio_id": st["portfolio_id"],
                    "strategy_id": st["strategy_id"],
                    "exchange_leverage_x": st["exchange_leverage_x"],
                    "margin_allocation_pct": round(st["margin_allocation_fraction"] * 100.0, 1),
                    "wallet_balance_usdt": st["wallet_balance_usdt"],
                    "allocated_margin_usdt": st["allocated_margin_usdt"],
                    "realized_net_pnl_usdt": st["realized_net_pnl_usdt"],
                    "unrealized_mtm_pnl_usdt": st["unrealized_mtm_pnl_usdt"],
                    "total_mtm_pnl_usdt": st["total_mtm_pnl_usdt"],
                    "max_drawdown_pct": st["max_drawdown_pct"],
                    "effective_exposure_x": st["effective_exposure_x"],
                    "open_positions_count": len(st["positions"]),
                    "open_positions": st["positions"],
                    "settled_trades": st["settled_trades"],
                    "liquidation_count": st["liquidation_count"],
                    "last_bar_close_utc": st.get("last_bar_close_utc"),
                    "fail_closed_reason": None,
                    **am,
                })

            integ = Phase14BLivePaperLedger(p14b_dir, read_only=True).verify_integrity()
            now_u = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            status_doc = {
                "schema": "CRYPTO_PHASE14B_LIVE_STATUS_V3_REMEDIATED",
                "status": overall_status,
                "updated_at_utc": now_u,
                "updated_at_beijing": format_beijing(now_u),
                "safety_contract": safety,
                "preregistration_sha256": prereg.get("preregistration_sha256"),
                "preregistered_at_utc": prereg.get("preregistered_at_utc"),
                "execution_realism_policy": {
                    "retrospective_catchup_fills_forbidden": True,
                    "max_signal_entry_delay_seconds": max_signal_entry_delay_seconds,
                    "max_executable_quote_age_seconds": MAX_EXECUTABLE_QUOTE_AGE_SECONDS,
                    "max_entry_range_deviation_bps": max_entry_range_deviation_bps,
                    "conservative_liq_before_stop_on_intrabar_overlap": True,
                    "live_mark_trade_divergence_buffer_pct": LIVE_MARK_TRADE_DIVERGENCE_BUFFER_PCT,
                },
                "portfolios_count": len(port_summaries),
                "newly_emitted_events_count": tot_emitted,
                "stale_reasons": stale_reasons,
                "ledger_integrity": integ,
                "portfolios": port_summaries,
                "offline_downtime_shadow_reconstructions": offline_shadow_reconstructions,
            }
            _atomic_write_json(p14b_dir / "phase14b_live_status.json", status_doc)
            return status_doc
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
