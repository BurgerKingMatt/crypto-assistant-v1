"""Phase 14 Addendum — Preregistered Isolated 10x Leveraged Paper Portfolios & Immutable Ledger.

Strict Isolation Contract:
- Does NOT modify any Phase 13D live models, frozen parameter manifests, selection policies,
  or any of the 10 existing ledgers!
- Maintains its own immutable SQLite ledger (`artifacts/phase14/phase14_10x_paper_ledger.db`)
  with DB-level BEFORE UPDATE / BEFORE DELETE triggers, SHA-256 hash chaining, atomic event+state
  commits, and 3-stage WAL-safe probed read-only verification.
- Preregisters ONLY historically qualified 10x isolated challengers (`P14_LIVE_KELTNER_VT_10X_ISO_10PCT`
  and `P14_LIVE_KELTNER_VT_10X_ISO_5PCT`) plus a matched unleveraged 1x control baseline
  (`P14_LIVE_KELTNER_VT_1X_CONTROL`) for real-time prospective side-by-side comparison.
- Explicitly tracks exchange leverage, allocated margin, effective portfolio exposure,
  exact OKX mark-price estimated liquidation price, distance to liquidation, fees, funding,
  realized & unrealized net P&L, drawdown, and liquidation count.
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

from crypto_assistant_v1.backtest.margin import lookup_position_tier
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe, load_live_ohlcv_merged
from crypto_assistant_v1.phase13a.live_marketdata import load_phase13a_settled_funding_8h
from crypto_assistant_v1.phase13b.challengers import _compute_atr, _funding_lookup, _funding_sum_interval
from crypto_assistant_v1.phase14.entry_and_exit_models import CORE_PERP_SYMBOLS, generate_causal_entry_signals
from crypto_assistant_v1.phase14.leveraged_margin_engine import (
    LeveragedCostProfile,
    compute_exact_isolated_liq_price,
    load_okx_tiers_by_mode,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

PHASE14_PREREGISTERED_PORTFOLIOS: tuple[dict[str, Any], ...] = (
    {
        "portfolio_id": "P14_LIVE_KELTNER_VT_10X_ISO_10PCT",
        "strategy_id": "P14_KELTNER_VOLTARGET_4H",
        "role": "PRIMARY_QUALIFIED_10X_ISOLATED_RESEARCH",
        "display_name_zh": "10x逐仓·10%保证金·波动率目标压缩突破（4H）",
        "display_name_en": "10x Isolated / 10% Margin Keltner Vol-Target Breakout (4H)",
        "margin_mode": "ISOLATED",
        "exchange_leverage_x": 10.0,
        "margin_allocation_fraction": 0.10,
        "max_effective_exposure_x": 1.0,
        "isolated_capital_usdt": 10_000.0,
        "native_timeframe": "4h",
        "symbols": list(CORE_PERP_SYMBOLS),
        "vol_target_sizing": True,
        "frozen_train_exit_params": {
            "stop_atr_mult": 2.5,
            "tp_atr_mult": 6.0,
            "max_hold_bars": 24,
            "trailing_stop": False,
            "hard_stop_cap_pct": 0.045,
        },
        "qualification_evidence": "5y CAGR +9.91%, Sharpe 0.820, OOS Sharpe 0.382, MaxDD 16.49%, 0 liquidations (PAPER_RESEARCH_ONLY)",
    },
    {
        "portfolio_id": "P14_LIVE_KELTNER_VT_10X_ISO_5PCT",
        "strategy_id": "P14_KELTNER_VOLTARGET_4H",
        "role": "CONSERVATIVE_QUALIFIED_10X_ISOLATED_RESEARCH",
        "display_name_zh": "10x逐仓·5%保证金·低回撤压缩突破（4H）",
        "display_name_en": "10x Isolated / 5% Margin Keltner Vol-Target Breakout (4H)",
        "margin_mode": "ISOLATED",
        "exchange_leverage_x": 10.0,
        "margin_allocation_fraction": 0.05,
        "max_effective_exposure_x": 0.5,
        "isolated_capital_usdt": 10_000.0,
        "native_timeframe": "4h",
        "symbols": list(CORE_PERP_SYMBOLS),
        "vol_target_sizing": True,
        "frozen_train_exit_params": {
            "stop_atr_mult": 2.5,
            "tp_atr_mult": 6.0,
            "max_hold_bars": 24,
            "trailing_stop": False,
            "hard_stop_cap_pct": 0.045,
        },
        "qualification_evidence": "5y CAGR +5.05%, Sharpe 0.821, OOS Sharpe 0.381, MaxDD 8.51%, 0 liquidations (PAPER_RESEARCH_ONLY)",
    },
    {
        "portfolio_id": "P14_LIVE_KELTNER_VT_1X_CONTROL",
        "strategy_id": "P14_KELTNER_VOLTARGET_4H",
        "role": "UNLEVERAGED_1X_COMPARISON_CONTROL",
        "display_name_zh": "1x逐仓·100%保证金·对照基线（4H）",
        "display_name_en": "1x Unleveraged Control Baseline Keltner Vol-Target (4H)",
        "margin_mode": "ISOLATED",
        "exchange_leverage_x": 1.0,
        "margin_allocation_fraction": 1.00,
        "max_effective_exposure_x": 1.0,
        "isolated_capital_usdt": 10_000.0,
        "native_timeframe": "4h",
        "symbols": list(CORE_PERP_SYMBOLS),
        "vol_target_sizing": True,
        "frozen_train_exit_params": {
            "stop_atr_mult": 2.5,
            "tp_atr_mult": 6.0,
            "max_hold_bars": 24,
            "trailing_stop": False,
            "hard_stop_cap_pct": 0.045,
        },
        "qualification_evidence": "Matched 1x baseline for live prospective comparison against 10x isolated accounts",
    },
)

PHASE14_REJECTED_CANDIDATES_SUMMARY: tuple[dict[str, str], ...] = (
    {
        "candidate": "P14_KELTNER_VOLTARGET_4H @ 10x ISOLATED 20%/30%/50%/100% margin",
        "verdict": "REJECTED_UNACCEPTABLE_DRAWDOWN_RISK",
        "reason": "Max drawdown 30.90%–89.31% exceeds strict <=25% OOS / <=35% full drawdown cap.",
    },
    {
        "candidate": "ALL 20x ISOLATED & 20x CROSS configurations",
        "verdict": "REJECTED_UNACCEPTABLE_LIQUIDATION_RISK",
        "reason": "135–139 forced liquidations over 5y (20x isolated liq distance ~4.52% collides with volatility stops; 20x/100% suffers -98.8% ruin).",
    },
    {
        "candidate": "ALL CROSS-MARGIN 10x configurations",
        "verdict": "RESEARCH_ONLY_CROSS_MARGIN_DEFERRED",
        "reason": "Cross-margin exposes entire account wallet to correlated multi-asset flash-crash wipeout; isolated ring-fencing required for live paper.",
    },
    {
        "candidate": "P14_KELTNER_SQUEEZE_BREAKOUT_4H (unscaled equal-weight)",
        "verdict": "REJECTED_OOS_UNLEVERAGED_ALPHA_WEAK",
        "reason": "OOS 1x Sharpe 0.248 (<0.25 gate) and OOS MaxDD 33.33% (>25% gate) without volatility targeting.",
    },
    {
        "candidate": "P14_VOL_BREAKOUT_BOTH_4H / P14_EMA_PULLBACK_PRECISION_1H / P14_FUNDING_EXHAUSTION_4H",
        "verdict": "REJECTED_NO_UNLEVERAGED_ALPHA",
        "reason": "Negative or sub-threshold unleveraged 1x OOS net returns; leverage cannot manufacture alpha.",
    },
    {
        "candidate": "P14_TAKER_FLOW_CVD_PRECISION_1H (60d real taker flow) & P14_L2_ORDERBOOK_FLOW_PRECISION_5M (54h live L2)",
        "verdict": "RESEARCH_ONLY_INSUFFICIENT_HISTORY_OR_NEGATIVE_NET",
        "reason": "60d taker-flow OOS positive (+3.91%, Sharpe 1.75) but history too short for live deployment & 30.6% wick-stop rate; 5m L2 taker scalping negative (-3.98%) due to taker fee/slippage drag.",
    },
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def ensure_phase14_preregistration(
    cfg: AppConfig | None = None,
    *,
    write_root_deliverable: bool = False,
) -> dict[str, Any]:
    """Idempotently seal, verify SHA-256 integrity, and return the frozen Phase 14 10x preregistration manifest."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    target = cfg.artifacts_dir / "phase14" / "phase14_preregistered_10x_portfolios.json"
    is_prod_artifacts = cfg.artifacts_dir.resolve() == (PROJECT_ROOT / "artifacts").resolve()
    root_p = PROJECT_ROOT / "CRYPTO_PHASE14_PREREGISTERED_10X_PORTFOLIOS.json"
    if target.is_file():
        doc = json.loads(target.read_text(encoding="utf-8"))
        saved_sha = str(doc.get("preregistration_sha256") or "")
        body_check = {k: v for k, v in doc.items() if k != "preregistration_sha256"}
        calc_sha = hashlib.sha256(json.dumps(body_check, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if saved_sha != calc_sha:
            raise RuntimeError(f"PHASE14_PREREGISTRATION_SHA256_MISMATCH: expected={saved_sha} calc={calc_sha}")
        if write_root_deliverable and is_prod_artifacts and not root_p.is_file():
            _atomic_write_json(root_p, doc)
        return doc

    now_iso = utc_now_iso()
    body: dict[str, Any] = {
        "schema": "CRYPTO_PHASE14_PREREGISTERED_10X_PORTFOLIOS_V1",
        "sealed_at_utc": now_iso,
        "sealed_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "isolation_policy": (
            "Strictly isolated from Phase 13D live models, frozen parameter manifest, and all 10 existing ledgers. "
            "Every Phase 14 paper account starts with independent 10,000 USDT simulated equity and immutable ledger."
        ),
        "portfolios": list(PHASE14_PREREGISTERED_PORTFOLIOS),
        "rejected_candidates": list(PHASE14_REJECTED_CANDIDATES_SUMMARY),
    }
    sha = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    body["preregistration_sha256"] = sha
    _atomic_write_json(target, body)
    if write_root_deliverable and is_prod_artifacts:
        _atomic_write_json(root_p, body)
    return body


class Phase14LeveragedPaperLedger:
    """Dedicated immutable SHA-256 hash-chained SQLite ledger for Phase 14 10x leveraged paper portfolios."""

    def __init__(self, phase14_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase14_dir = assert_workspace_path(phase14_dir)
        self.db_path = self.phase14_dir / "phase14_10x_paper_ledger.db"
        self.read_only = bool(read_only)
        if not self.read_only:
            self.phase14_dir.mkdir(parents=True, exist_ok=True)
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
    def _compute_hash(prev_h: str, ev_id: str, pid: str, etype: str, bar_ts: str, rec_u: str, pjson: str) -> str:
        return hashlib.sha256("|".join([prev_h, ev_id, pid, etype, bar_ts, rec_u, pjson]).encode("utf-8")).hexdigest()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p14_ledger_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    portfolio_id TEXT NOT NULL,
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
                CREATE TABLE IF NOT EXISTS p14_portfolio_state (
                    portfolio_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p14_events_no_update
                BEFORE UPDATE ON p14_ledger_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE14_LEDGER_UPDATE_FORBIDDEN'); END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p14_events_no_delete
                BEFORE DELETE ON p14_ledger_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE14_LEDGER_DELETE_FORBIDDEN'); END;
                """
            )
            con.commit()
        finally:
            con.close()

    def load_state(self, portfolio_id: str) -> dict[str, Any] | None:
        if not self.db_path.is_file():
            return None
        con = self._connect()
        try:
            row = con.execute("SELECT state_json FROM p14_portfolio_state WHERE portfolio_id = ?", (portfolio_id,)).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            con.close()

    def commit_events_and_state(
        self,
        portfolio_id: str,
        events: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        assert not self.read_only
        emitted: list[dict[str, Any]] = []
        now_u = utc_now_iso()
        now_bj = format_beijing(now_u)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            last = con.execute("SELECT record_hash FROM p14_ledger_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_h = str(last[0]) if last else "GENESIS_PHASE14_10X"
            for ev in events:
                ev_id = str(ev["event_id"])
                if con.execute("SELECT 1 FROM p14_ledger_events WHERE event_id = ?", (ev_id,)).fetchone():
                    continue
                p_json = json.dumps(ev.get("payload") or {}, sort_keys=True, ensure_ascii=False)
                rec_h = self._compute_hash(prev_h, ev_id, portfolio_id, str(ev["event_type"]), str(ev["bar_close_utc"]), now_u, p_json)
                con.execute(
                    """
                    INSERT INTO p14_ledger_events (
                        event_id, portfolio_id, event_type, bar_close_utc,
                        recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ev_id, portfolio_id, str(ev["event_type"]), str(ev["bar_close_utc"]), now_u, now_bj, p_json, prev_h, rec_h),
                )
                prev_h = rec_h
                emitted.append({**ev, "recorded_at_utc": now_u, "record_hash": rec_h})
            con.execute(
                "INSERT OR REPLACE INTO p14_portfolio_state (portfolio_id, state_json, updated_at_utc) VALUES (?, ?, ?)",
                (portfolio_id, json.dumps(state, sort_keys=True, ensure_ascii=False), now_u),
            )
            con.commit()
            return emitted
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def verify_integrity(self) -> dict[str, Any]:
        if not self.db_path.is_file():
            prereg_p = self.phase14_dir / "phase14_preregistered_10x_portfolios.json"
            if prereg_p.is_file():
                return {"status": "FAIL", "events_checked": 0, "immutability_triggers_verified": False, "reason": "missing_db_after_preregistration"}
            return {"status": "PASS", "events_checked": 0, "immutability_triggers_verified": True, "tip_hash": "GENESIS_PHASE14_10X"}
        con: sqlite3.Connection | None = None
        try:
            con = self._connect()
            trg_rows = con.execute(
                "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='trigger'"
            ).fetchall()
            trgs_valid = {
                str(r[0])
                for r in trg_rows
                if str(r[1]) == "p14_ledger_events" and "RAISE(ABORT" in str(r[2] or "").upper()
            }
            trgs_ok = {"trg_p14_events_no_update", "trg_p14_events_no_delete"}.issubset(trgs_valid)
            rows = con.execute(
                """
                SELECT seq_id, event_id, portfolio_id, event_type, bar_close_utc, recorded_at_utc, payload_json, prev_hash, record_hash
                FROM p14_ledger_events ORDER BY seq_id ASC
                """
            ).fetchall()
        except Exception as exc:
            return {"status": "FAIL", "events_checked": 0, "immutability_triggers_verified": False, "reason": f"sqlite_error:{exc}"}
        finally:
            if con is not None:
                con.close()

        expected_prev = "GENESIS_PHASE14_10X"
        for seq_id, ev_id, pid, etype, bar_ts, rec_u, pjson, prev_h, rec_h in rows:
            if str(prev_h) != expected_prev:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            calc = self._compute_hash(expected_prev, str(ev_id), str(pid), str(etype), str(bar_ts), str(rec_u), str(pjson))
            if calc != str(rec_h):
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            expected_prev = str(rec_h)
        return {
            "status": "PASS" if trgs_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": trgs_ok,
            "tip_hash": expected_prev,
        }


def _load_live_okx_mark_prices(cfg: AppConfig) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
    """Read freshest live OKX mark prices + timestamps from `funding_and_basis_snapshots` (fallback `ohlcv_live` 1m)."""
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    if not ms_db.is_file():
        ms_db = PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db"
    prices: dict[str, float] = {}
    sources: dict[str, str] = {}
    ts_map: dict[str, str] = {}
    con = _open_sqlite_readonly_wal_safe(ms_db)
    if con is not None:
        try:
            for sym in CORE_PERP_SYMBOLS:
                row_m = con.execute(
                    """
                    SELECT mark_price, snapshot_ts_utc FROM funding_and_basis_snapshots
                    WHERE symbol = ? AND mark_price IS NOT NULL
                    ORDER BY id DESC LIMIT 1
                    """,
                    (sym,),
                ).fetchone()
                if row_m and row_m[0] is not None and float(row_m[0]) > 0.0:
                    prices[sym] = float(row_m[0])
                    sources[sym] = f"okx_live_mark_snapshot:{row_m[1]}"
                    ts_map[sym] = str(row_m[1])
                    continue
                row_o = con.execute(
                    """
                    SELECT close, timestamp_utc FROM ohlcv_live
                    WHERE symbol = ? AND market_type = 'swap' AND timeframe = '1m'
                    ORDER BY ts_ms DESC LIMIT 1
                    """,
                    (sym,),
                ).fetchone()
                if row_o and row_o[0] is not None and float(row_o[0]) > 0.0:
                    prices[sym] = float(row_o[0])
                    sources[sym] = f"okx_live_swap_1m_close:{row_o[1]}"
                    ts_map[sym] = str(row_o[1])
        finally:
            con.close()
    return prices, sources, ts_map


def _init_live_portfolio_state(spec: dict[str, Any], init_bar_close_iso: str) -> dict[str, Any]:
    cap = float(spec["isolated_capital_usdt"])
    return {
        "portfolio_id": spec["portfolio_id"],
        "strategy_id": spec["strategy_id"],
        "margin_mode": spec["margin_mode"],
        "exchange_leverage_x": float(spec["exchange_leverage_x"]),
        "margin_allocation_fraction": float(spec["margin_allocation_fraction"]),
        "max_effective_exposure_x": float(spec["max_effective_exposure_x"]),
        "initial_capital_usdt": cap,
        "wallet_balance_usdt": cap,
        "open_positions": {},  # sym -> dict
        "settled_trades": 0,
        "winning_trades": 0,
        "liquidation_count": 0,
        "realized_net_pnl_usdt": 0.0,
        "unrealized_net_pnl_usdt": 0.0,
        "total_mtm_pnl_usdt": 0.0,
        "mtm_equity_usdt": cap,
        "peak_mtm_equity_usdt": cap,
        "max_drawdown_pct": 0.0,
        "cumulative_fees_usdt": 0.0,
        "cumulative_slippage_usdt": 0.0,
        "cumulative_funding_pnl_usdt": 0.0,
        "last_processed_bar_close_utc": init_bar_close_iso,
        "activated_at_utc": utc_now_iso(),
        "fail_closed_reason": None,
    }


def _recompute_live_mtm(
    state: dict[str, Any],
    mark_prices: dict[str, float],
    iso_tiers: dict[str, Any],
    cp: LeveragedCostProfile,
) -> dict[str, Any]:
    """Recompute exact mark-to-market equity, effective exposure, allocated margin, and live liquidation prices.

    Enforces exact accounting identity:
        realized_net_pnl_usdt + unrealized_net_pnl_usdt == total_mtm_pnl_usdt
    """
    wallet = float(state["wallet_balance_usdt"])
    tot_init_alloc_margin = 0.0
    tot_curr_collateral = 0.0
    tot_pos_liq_value = 0.0
    tot_gross_notional = 0.0
    pos_details: list[dict[str, Any]] = []

    for sym, p in (state.get("open_positions") or {}).items():
        mpx = float(mark_prices.get(sym, p["entry_fill_price"]))
        q = float(p["qty_base"])
        side_s = int(p["side_sign"])
        ep = float(p["entry_fill_price"])
        init_alloc = float(p["allocated_margin_usdt"])
        ent_fee = float(p.get("entry_fee_usdt", 0.0))
        eff_col = max(0.0, float(p["isolated_collateral_usdt"]))
        liq_px, mmr_u, _ = compute_exact_isolated_liq_price(
            symbol=sym,
            side=str(p["side"]),
            entry_fill_price=ep,
            qty_base=q,
            isolated_collateral_usdt=eff_col,
            liq_fee_rate=cp.liq_fee_rate,
            tier_schedules=iso_tiers,
        )
        p["liq_price_est"] = round(liq_px, 6)
        p["mmr_used"] = mmr_u
        gross_u = side_s * q * (mpx - ep)
        est_ex_fee = abs(q * mpx) * cp.fee_rate
        est_ex_slip = abs(q * mpx) * cp.exit_slip_rate
        # Exact cash value realizable upon immediate mark-to-market close (isolated floor = 0.0)
        pos_liq_val = max(0.0, eff_col + gross_u - est_ex_fee - est_ex_slip)
        # Complete unrealized net P&L including accrued funding and entry fee (floored at -(init_alloc + ent_fee))
        pos_unr_net = pos_liq_val - init_alloc - ent_fee
        p["unrealized_net_pnl_usdt"] = round(pos_unr_net, 4)
        p["mark_price_latest"] = round(mpx, 4)
        liq_dist_pct = (
            max(0.0, (mpx - liq_px) / max(mpx, 1e-9) * 100.0)
            if side_s == 1
            else max(0.0, (liq_px - mpx) / max(mpx, 1e-9) * 100.0)
        )
        tot_init_alloc_margin += init_alloc
        tot_curr_collateral += eff_col
        tot_pos_liq_value += pos_liq_val
        tot_gross_notional += abs(q * mpx)
        pos_details.append(
            {
                "symbol": sym,
                "instrument": f"{sym}-USDT-SWAP",
                "side": p["side"],
                "exchange_leverage_x": p["exchange_leverage_x"],
                "allocated_margin_usdt": round(init_alloc, 2),
                "current_collateral_usdt": round(eff_col, 2),
                "notional_usdt": round(abs(q * mpx), 2),
                "entry_fill_price": round(ep, 4),
                "mark_price": round(mpx, 4),
                "stop_loss": round(float(p["stop_loss"]), 4) if p.get("stop_loss") else None,
                "take_profit": round(float(p["take_profit"]), 4) if p.get("take_profit") else None,
                "estimated_liquidation_price": round(liq_px, 4),
                "distance_to_liquidation_pct": round(liq_dist_pct, 2),
                "accrued_funding_usdt": round(float(p.get("accrued_funding_usdt", 0.0)), 4),
                "unrealized_net_pnl_usdt": round(pos_unr_net, 2),
                "opened_at_utc": p["opened_at_utc"],
            }
        )

    mtm_eq = max(0.0, wallet + tot_pos_liq_value)
    peak_eq = max(float(state.get("peak_mtm_equity_usdt", state["initial_capital_usdt"])), mtm_eq)
    dd_pct = ((peak_eq - mtm_eq) / max(peak_eq, 1e-9)) * 100.0
    mdd = max(float(state.get("max_drawdown_pct", 0.0)), dd_pct)
    eff_exp = (tot_gross_notional / mtm_eq) if mtm_eq > 1e-9 else 0.0
    alloc_pct = (tot_init_alloc_margin / mtm_eq) * 100.0 if mtm_eq > 1e-9 else 0.0

    total_mtm = round(mtm_eq - float(state["initial_capital_usdt"]), 4)
    realized_net = round(float(state.get("realized_net_pnl_usdt", 0.0)), 4)
    unrealized_net = round(total_mtm - realized_net, 4)

    state["realized_net_pnl_usdt"] = realized_net
    state["unrealized_net_pnl_usdt"] = unrealized_net
    state["total_mtm_pnl_usdt"] = total_mtm
    state["mtm_equity_usdt"] = round(mtm_eq, 4)
    state["peak_mtm_equity_usdt"] = round(peak_eq, 4)
    state["max_drawdown_pct"] = round(mdd, 4)
    return {
        "allocated_margin_usdt": round(tot_init_alloc_margin, 2),
        "current_collateral_usdt": round(tot_curr_collateral, 2),
        "allocated_margin_pct": round(alloc_pct, 2),
        "gross_notional_usdt": round(tot_gross_notional, 2),
        "effective_exposure_x": round(eff_exp, 3),
        "open_positions_detail": pos_details,
    }


def run_phase14_10x_live_paper_cycle(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
    max_4h_bar_age_seconds: float = 21_600.0,
    max_mark_age_seconds: float = 1_800.0,
) -> dict[str, Any]:
    """Advance all 3 preregistered Phase 14 isolated paper portfolios strictly causally on confirmed 4h OKX bars."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    p14_dir = assert_workspace_path(cfg.artifacts_dir / "phase14")
    p14_dir.mkdir(parents=True, exist_ok=True)
    lock_path = p14_dir / ".phase14_live.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            return _run_phase14_10x_live_paper_cycle_locked(
                cfg=cfg,
                safety=safety,
                now_dt=now_dt,
                now_iso=now_iso,
                p14_dir=p14_dir,
                max_4h_bar_age_seconds=max_4h_bar_age_seconds,
                max_mark_age_seconds=max_mark_age_seconds,
            )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _run_phase14_10x_live_paper_cycle_locked(
    *,
    cfg: AppConfig,
    safety: dict[str, Any],
    now_dt: datetime,
    now_iso: str,
    p14_dir: Path,
    max_4h_bar_age_seconds: float,
    max_mark_age_seconds: float,
) -> dict[str, Any]:
    prereg = ensure_phase14_preregistration(cfg, write_root_deliverable=False)
    ledger = Phase14LeveragedPaperLedger(p14_dir, read_only=False)
    specs_p = cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json"
    if not specs_p.is_file():
        specs_p = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"
    iso_tiers = load_okx_tiers_by_mode(specs_p, margin_mode="ISOLATED")
    cp = LeveragedCostProfile()

    # Load live merged confirmed 4h OKX swap bars + live OKX mark prices + 8h funding
    bars_4h: dict[str, pd.DataFrame] = {}
    fmaps: dict[str, dict[pd.Timestamp, float]] = {}
    sigs_4h: dict[str, pd.Series] = {}
    for sym in CORE_PERP_SYMBOLS:
        df = load_live_ohlcv_merged(cfg, sym, "swap", "4h")
        if df.empty:
            continue
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        # Strictly confirmed closed 4h bars only!
        df = df[(df["timestamp"] + pd.Timedelta(hours=4)) <= pd.Timestamp(now_dt)].sort_values("timestamp").reset_index(drop=True)
        if len(df) < 200:
            continue
        df["atr_14"] = _compute_atr(df, 14)
        df["ema_20"] = df["close"].astype(float).ewm(span=20, adjust=False, min_periods=20).mean()
        df["ema_50"] = df["close"].astype(float).ewm(span=50, adjust=False, min_periods=50).mean()
        df["ema_200"] = df["close"].astype(float).ewm(span=200, adjust=False, min_periods=120).mean()
        rv_ann_raw = (
            df["close"].astype(float).pct_change(1, fill_method=None).rolling(42, min_periods=20).std()
            * math.sqrt(6.0 * 365.0)
        ).to_numpy(dtype=np.float64)
        df["vol_scale"] = np.where(np.isfinite(rv_ann_raw), np.clip(0.25 / np.maximum(rv_ann_raw, 0.25), 0.25, 1.0), 0.5)
        bars_4h[sym] = df
        sigs_4h[sym] = generate_causal_entry_signals(df, "P14_KELTNER_VOLTARGET_4H")
        fdf = load_phase13a_settled_funding_8h(cfg, sym, include_binance_history=False)
        fmaps[sym] = _funding_lookup(fdf) if fdf is not None and not fdf.empty else {}

    live_marks, mark_sources, mark_ts_map = _load_live_okx_mark_prices(cfg)
    for sym, df in bars_4h.items():
        if sym not in live_marks:
            live_marks[sym] = float(df["close"].iloc[-1])
            mark_sources[sym] = "okx_4h_confirmed_close_fallback"

    def _persist_fail_closed(reason: str) -> dict[str, Any]:
        integ_fc = Phase14LeveragedPaperLedger(p14_dir, read_only=True).verify_integrity()
        fc_ports = [
            {
                "portfolio_id": str(sp["portfolio_id"]),
                "strategy_id": str(sp["strategy_id"]),
                "fail_closed_reason": reason,
            }
            for sp in prereg["portfolios"]
        ]
        fc_doc = {
            "schema": "CRYPTO_PHASE14_10X_LIVE_PAPER_STATUS_V1",
            "status": "DEGRADED_FAIL_CLOSED",
            "updated_at_utc": now_iso,
            "updated_at_beijing": format_beijing(now_iso),
            "reason": reason,
            "safety_contract": safety,
            "preregistration_sha256": prereg.get("preregistration_sha256"),
            "live_mark_prices": {k: round(v, 4) for k, v in live_marks.items()},
            "live_mark_price_sources": mark_sources,
            "portfolios_count": len(fc_ports),
            "newly_emitted_events_count": 0,
            "ledger_integrity": integ_fc,
            "portfolios": fc_ports,
            "isolation_note": "Strictly isolated from Phase 13D live models, frozen parameter manifest, and all 10 existing ledgers.",
        }
        _atomic_write_json(p14_dir / "phase14_10x_live_status.json", fc_doc)
        return fc_doc

    if len(bars_4h) < len(CORE_PERP_SYMBOLS):
        return _persist_fail_closed(f"incomplete_4h_bars:{sorted(bars_4h.keys())}")

    latest_common_bar_open = min(df["timestamp"].iloc[-1] for df in bars_4h.values())
    latest_common_bar_close = latest_common_bar_open + pd.Timedelta(hours=4)
    latest_bar_close_iso = latest_common_bar_close.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Explicit feed staleness fail-closed guards (4h bar freshness + live OKX mark freshness)
    bar_age_s = (now_dt - latest_common_bar_close.to_pydatetime()).total_seconds()
    if bar_age_s > max_4h_bar_age_seconds:
        return _persist_fail_closed(f"stale_4h_bar:age={round(bar_age_s, 1)}s>max={max_4h_bar_age_seconds}s")
    for sym_mk, ts_mk in mark_ts_map.items():
        try:
            mk_age_s = (now_dt - to_utc(ts_mk)).total_seconds()
            if mk_age_s > max_mark_age_seconds:
                return _persist_fail_closed(f"stale_live_mark:{sym_mk}:age={round(mk_age_s, 1)}s>max={max_mark_age_seconds}s")
        except Exception:
            pass

    portfolio_summaries: list[dict[str, Any]] = []
    total_new_events = 0

    for spec in prereg["portfolios"]:
        pid = str(spec["portfolio_id"])
        ex_p = spec["frozen_train_exit_params"]
        lev = float(spec["exchange_leverage_x"])
        m_alloc = float(spec["margin_allocation_fraction"])
        n_slots = len(CORE_PERP_SYMBOLS)

        state = ledger.load_state(pid)
        pending_events: list[dict[str, Any]] = []
        if state is None:
            # Strict forward-only prospective inception: NEVER backfill historical trades before activation!
            state = _init_live_portfolio_state(spec, latest_bar_close_iso)
            pending_events.append(
                {
                    "event_id": f"{pid}:INCEPTION:{latest_bar_close_iso}",
                    "event_type": "PORTFOLIO_ACTIVATED",
                    "bar_close_utc": latest_bar_close_iso,
                    "payload": {
                        "portfolio_id": pid,
                        "strategy_id": spec["strategy_id"],
                        "margin_mode": spec["margin_mode"],
                        "exchange_leverage_x": lev,
                        "margin_allocation_pct": round(m_alloc * 100.0, 1),
                        "max_effective_exposure_x": spec["max_effective_exposure_x"],
                        "initial_capital_usdt": spec["isolated_capital_usdt"],
                        "frozen_exit_params": ex_p,
                        "backfill_prohibited": True,
                    },
                }
            )
            mtm_info = _recompute_live_mtm(state, live_marks, iso_tiers, cp)
            emitted = ledger.commit_events_and_state(pid, pending_events, state)
            total_new_events += len(emitted)
        else:
            state["fail_closed_reason"] = None
            last_done = pd.Timestamp(state["last_processed_bar_close_utc"])
            if last_done.tzinfo is None:
                last_done = last_done.tz_localize("UTC")
            # Process strictly any NEW confirmed 4h bars since `last_done`!
            common_opens = sorted(set.intersection(*(set(df["timestamp"]) for df in bars_4h.values())))
            new_opens = [t for t in common_opens if (t + pd.Timedelta(hours=4)) > last_done]

            for bar_open in new_opens:
                bar_close = bar_open + pd.Timedelta(hours=4)
                bc_iso = bar_close.strftime("%Y-%m-%dT%H:%M:%SZ")
                open_pos_map: dict[str, dict[str, Any]] = state["open_positions"]

                def _settle_live_close(
                    sym_c: str,
                    p_c: dict[str, Any],
                    *,
                    exit_rsn_c: str,
                    exit_fill_c: float,
                    liquidated_c: bool,
                    ex_slip_usd_c: float,
                ) -> None:
                    side_sc = int(p_c["side_sign"])
                    qc = float(p_c["qty_base"])
                    epc = float(p_c["entry_fill_price"])
                    gross = side_sc * qc * (exit_fill_c - epc)
                    ex_fee = 0.0 if liquidated_c else abs(qc * exit_fill_c) * cp.fee_rate
                    liq_c = liquidated_c
                    rsn_c = exit_rsn_c
                    if liq_c:
                        ret_cash = 0.0
                        net_tr = -(float(p_c["allocated_margin_usdt"]) + float(p_c["entry_fee_usdt"]))
                        state["liquidation_count"] = int(state["liquidation_count"]) + 1
                    else:
                        rem = float(p_c["isolated_collateral_usdt"]) + gross - ex_fee
                        if rem <= 0.0:
                            ret_cash = 0.0
                            liq_c = True
                            rsn_c = "LIQUIDATION_ISOLATED_GAP"
                            net_tr = -(float(p_c["allocated_margin_usdt"]) + float(p_c["entry_fee_usdt"]))
                            state["liquidation_count"] = int(state["liquidation_count"]) + 1
                        else:
                            ret_cash = rem
                            net_tr = ret_cash - float(p_c["allocated_margin_usdt"]) - float(p_c["entry_fee_usdt"])
                    state["wallet_balance_usdt"] = round(float(state["wallet_balance_usdt"]) + ret_cash, 6)
                    state["realized_net_pnl_usdt"] = round(float(state["realized_net_pnl_usdt"]) + net_tr, 6)
                    state["settled_trades"] = int(state["settled_trades"]) + 1
                    if net_tr > 0.0:
                        state["winning_trades"] = int(state["winning_trades"]) + 1
                    state["cumulative_fees_usdt"] = round(float(state["cumulative_fees_usdt"]) + ex_fee, 6)
                    state["cumulative_slippage_usdt"] = round(float(state["cumulative_slippage_usdt"]) + ex_slip_usd_c, 6)
                    tot_slip_tr = float(p_c.get("entry_slippage_usdt", 0.0)) + ex_slip_usd_c
                    pending_events.append(
                        {
                            "event_id": f"{pid}:CLOSE:{sym_c}:{bc_iso}",
                            "event_type": "LIQUIDATION_ISOLATED" if liq_c else "POSITION_CLOSED",
                            "bar_close_utc": bc_iso,
                            "payload": {
                                "symbol": sym_c,
                                "side": p_c["side"],
                                "exit_reason": rsn_c,
                                "liquidated": liq_c,
                                "entry_fill_price": round(epc, 4),
                                "exit_fill_price": round(exit_fill_c, 4),
                                "net_pnl_usdt": round(net_tr, 4),
                                "fees_usdt": round(float(p_c["entry_fee_usdt"]) + ex_fee, 4),
                                "slippage_usdt": round(tot_slip_tr, 4),
                                "funding_pnl_usdt": round(float(p_c["accrued_funding_usdt"]), 4),
                            },
                        }
                    )

                # 1a. Intrabar open/stop/liquidation/TP exit checks FIRST (before bar-close 8h funding!)
                for sym in list(open_pos_map.keys()):
                    df = bars_4h[sym]
                    idx_matches = df.index[df["timestamp"] == bar_open]
                    if len(idx_matches) == 0:
                        continue
                    row = df.loc[idx_matches[0]]
                    p = open_pos_map[sym]
                    side_s = int(p["side_sign"])
                    q = float(p["qty_base"])
                    ep = float(p["entry_fill_price"])
                    o_px, h_px, l_px, c_px = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])

                    p["bars_held"] = int(p["bars_held"]) + 1
                    liq_px = float(p.get("liq_price_est", 0.0))
                    if liq_px <= 0.0:
                        liq_px, mmr_u, _ = compute_exact_isolated_liq_price(
                            symbol=sym,
                            side=str(p["side"]),
                            entry_fill_price=ep,
                            qty_base=q,
                            isolated_collateral_usdt=float(p["isolated_collateral_usdt"]),
                            liq_fee_rate=cp.liq_fee_rate,
                            tier_schedules=iso_tiers,
                        )
                        p["liq_price_est"] = round(liq_px, 6)
                        p["mmr_used"] = mmr_u

                    exit_rsn = None
                    exit_fill = c_px
                    liquidated = False
                    ex_slip_usd = 0.0
                    sl = p.get("stop_loss")
                    tp = p.get("take_profit")
                    bar_rng = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                    stop_slip = min(0.025, cp.stop_slip_rate + 0.08 * bar_rng)

                    if float(p["isolated_collateral_usdt"]) <= 0.0 or (side_s == 1 and o_px <= liq_px) or (side_s == -1 and o_px >= liq_px):
                        exit_rsn = "LIQUIDATION_ISOLATED"
                        exit_fill = o_px
                        liquidated = True
                    elif sl is not None and ((side_s == 1 and l_px <= float(sl)) or (side_s == -1 and h_px >= float(sl))):
                        stop_gap = (side_s == 1 and o_px <= float(sl)) or (side_s == -1 and o_px >= float(sl))
                        raw_s = o_px if stop_gap else float(sl)
                        s_fill = raw_s * (1.0 - side_s * stop_slip)
                        liq_hit = (side_s == 1 and l_px <= liq_px and s_fill <= liq_px) or (side_s == -1 and h_px >= liq_px and s_fill >= liq_px)
                        if liq_hit:
                            exit_rsn = "LIQUIDATION_ISOLATED"
                            exit_fill = liq_px
                            liquidated = True
                        else:
                            exit_rsn = "STOP_LOSS_GAP" if stop_gap else "STOP_LOSS"
                            exit_fill = s_fill
                            ex_slip_usd = abs(q * raw_s) * stop_slip
                    elif (side_s == 1 and l_px <= liq_px) or (side_s == -1 and h_px >= liq_px):
                        exit_rsn = "LIQUIDATION_ISOLATED"
                        exit_fill = liq_px
                        liquidated = True
                    elif tp is not None and ((side_s == 1 and h_px >= float(tp)) or (side_s == -1 and l_px <= float(tp))):
                        exit_rsn = "TAKE_PROFIT"
                        exit_fill = o_px if ((side_s == 1 and o_px >= float(tp)) or (side_s == -1 and o_px <= float(tp))) else float(tp)

                    if exit_rsn is not None:
                        open_pos_map.pop(sym)
                        _settle_live_close(
                            sym,
                            p,
                            exit_rsn_c=exit_rsn,
                            exit_fill_c=exit_fill,
                            liquidated_c=liquidated,
                            ex_slip_usd_c=ex_slip_usd,
                        )
                        continue

                    # 1b. Bar-close 8h funding settlement strictly for SURVIVING positions (parity with backtest!)
                    fr = _funding_sum_interval(fmaps.get(sym, {}), bar_open, bar_close)
                    if abs(fr) > 1e-12:
                        fp = (-side_s) * q * c_px * fr
                        p["accrued_funding_usdt"] = round(float(p["accrued_funding_usdt"]) + fp, 6)
                        p["isolated_collateral_usdt"] = round(float(p["isolated_collateral_usdt"]) + fp, 6)
                        state["cumulative_funding_pnl_usdt"] = round(float(state["cumulative_funding_pnl_usdt"]) + fp, 6)
                        liq_px_new, mmr_u, _ = compute_exact_isolated_liq_price(
                            symbol=sym,
                            side=str(p["side"]),
                            entry_fill_price=ep,
                            qty_base=q,
                            isolated_collateral_usdt=float(p["isolated_collateral_usdt"]),
                            liq_fee_rate=cp.liq_fee_rate,
                            tier_schedules=iso_tiers,
                        )
                        p["liq_price_est"] = round(liq_px_new, 6)
                        p["mmr_used"] = mmr_u
                        if (
                            float(p["isolated_collateral_usdt"]) <= 0.0
                            or (side_s == 1 and c_px <= liq_px_new)
                            or (side_s == -1 and c_px >= liq_px_new)
                        ):
                            open_pos_map.pop(sym)
                            _settle_live_close(
                                sym,
                                p,
                                exit_rsn_c="LIQUIDATION_ISOLATED",
                                exit_fill_c=c_px,
                                liquidated_c=True,
                                ex_slip_usd_c=0.0,
                            )
                            continue

                    # 1c. Bar-close TIME_EXIT (after bar-close funding settlement!)
                    if int(p["bars_held"]) >= int(ex_p["max_hold_bars"]):
                        t_fill = c_px * (1.0 - side_s * cp.exit_slip_rate)
                        open_pos_map.pop(sym)
                        _settle_live_close(
                            sym,
                            p,
                            exit_rsn_c="TIME_EXIT",
                            exit_fill_c=t_fill,
                            liquidated_c=False,
                            ex_slip_usd_c=abs(q * c_px) * cp.exit_slip_rate,
                        )

                # Recompute bar-close MTM equity BEFORE evaluating new entries so multi-bar catchup uses exact equity
                bar_close_marks: dict[str, float] = {}
                for sym_m in CORE_PERP_SYMBOLS:
                    df_m = bars_4h[sym_m]
                    im = df_m.index[df_m["timestamp"] == bar_open]
                    if len(im) > 0:
                        bar_close_marks[sym_m] = float(df_m.loc[im[0], "close"])
                _recompute_live_mtm(state, bar_close_marks, iso_tiers, cp)

                # 2. Check strictly causal new entries on confirmed bar_close
                for sym in CORE_PERP_SYMBOLS:
                    if sym in open_pos_map:
                        continue
                    df = bars_4h[sym]
                    idx_matches = df.index[df["timestamp"] == bar_open]
                    if len(idx_matches) == 0:
                        continue
                    r_idx = int(idx_matches[0])
                    s_val = int(sigs_4h[sym].iloc[r_idx])
                    if s_val not in (1, -1):
                        continue
                    row = df.iloc[r_idx]
                    c_px = float(row["close"])
                    atr_v = float(row["atr_14"]) if math.isfinite(float(row["atr_14"])) else c_px * 0.015
                    v_sc = float(row["vol_scale"]) if spec.get("vol_target_sizing") else 1.0
                    eq_now = float(state["mtm_equity_usdt"])
                    wallet_now = float(state["wallet_balance_usdt"])
                    target_m = ((eq_now * m_alloc) / float(n_slots)) * v_sc
                    alloc_m = min(target_m, wallet_now / (1.0 + lev * cp.fee_rate))
                    if alloc_m < 20.0:
                        continue
                    tier, _ = lookup_position_tier(sym, alloc_m * lev, c_px, iso_tiers)
                    eff_lev = min(lev, float(tier.max_leverage), 1.0 / max(float(tier.imr), 1e-4))
                    notional = alloc_m * eff_lev
                    ent_fill = c_px * (1.0 + s_val * cp.entry_slip_rate)
                    qty = notional / ent_fill
                    ent_fee = notional * cp.fee_rate
                    ent_slip = notional * cp.entry_slip_rate

                    sl_dist = min(float(ex_p["stop_atr_mult"]) * atr_v, float(ex_p["hard_stop_cap_pct"]) * ent_fill)
                    tp_dist = float(ex_p["tp_atr_mult"]) * atr_v if ex_p.get("tp_atr_mult") else None
                    sl_px = (ent_fill - sl_dist) if s_val == 1 else (ent_fill + sl_dist)
                    tp_px = ((ent_fill + tp_dist) if s_val == 1 else (ent_fill - tp_dist)) if tp_dist else None
                    liq_px, mmr_u, _ = compute_exact_isolated_liq_price(
                        symbol=sym,
                        side="LONG" if s_val == 1 else "SHORT",
                        entry_fill_price=ent_fill,
                        qty_base=qty,
                        isolated_collateral_usdt=alloc_m,
                        liq_fee_rate=cp.liq_fee_rate,
                        tier_schedules=iso_tiers,
                    )

                    state["wallet_balance_usdt"] = round(wallet_now - alloc_m - ent_fee, 6)
                    state["cumulative_fees_usdt"] = round(float(state["cumulative_fees_usdt"]) + ent_fee, 6)
                    state["cumulative_slippage_usdt"] = round(float(state["cumulative_slippage_usdt"]) + ent_slip, 6)
                    open_pos_map[sym] = {
                        "symbol": sym,
                        "side": "LONG" if s_val == 1 else "SHORT",
                        "side_sign": s_val,
                        "opened_at_utc": bc_iso,
                        "entry_fill_price": round(ent_fill, 6),
                        "qty_base": qty,
                        "entry_notional_usdt": round(notional, 4),
                        "exchange_leverage_x": eff_lev,
                        "allocated_margin_usdt": round(alloc_m, 6),
                        "isolated_collateral_usdt": round(alloc_m, 6),
                        "entry_fee_usdt": round(ent_fee, 6),
                        "entry_slippage_usdt": round(ent_slip, 6),
                        "stop_loss": round(sl_px, 6),
                        "take_profit": round(tp_px, 6) if tp_px is not None else None,
                        "liq_price_est": round(liq_px, 6),
                        "mmr_used": mmr_u,
                        "bars_held": 0,
                        "accrued_funding_usdt": 0.0,
                    }
                    pending_events.append(
                        {
                            "event_id": f"{pid}:OPEN:{sym}:{bc_iso}",
                            "event_type": "POSITION_OPENED",
                            "bar_close_utc": bc_iso,
                            "payload": {
                                "symbol": sym,
                                "side": "LONG" if s_val == 1 else "SHORT",
                                "exchange_leverage_x": eff_lev,
                                "allocated_margin_usdt": round(alloc_m, 2),
                                "notional_usdt": round(notional, 2),
                                "entry_fill_price": round(ent_fill, 4),
                                "stop_loss": round(sl_px, 4),
                                "take_profit": round(tp_px, 4) if tp_px is not None else None,
                                "estimated_liquidation_price": round(liq_px, 4),
                                "fees_usdt": round(ent_fee, 4),
                            },
                        }
                    )
                state["last_processed_bar_close_utc"] = bc_iso

            mtm_info = _recompute_live_mtm(state, live_marks, iso_tiers, cp)
            emitted = ledger.commit_events_and_state(pid, pending_events, state)
            total_new_events += len(emitted)

        win_rate = (
            round(100.0 * int(state["winning_trades"]) / int(state["settled_trades"]), 2)
            if int(state["settled_trades"]) > 0
            else None
        )
        portfolio_summaries.append(
            {
                "portfolio_id": pid,
                "strategy_id": spec["strategy_id"],
                "role": spec["role"],
                "display_name_zh": spec["display_name_zh"],
                "display_name_en": spec["display_name_en"],
                "margin_mode": spec["margin_mode"],
                "exchange_leverage_x": lev,
                "target_margin_allocation_pct": round(m_alloc * 100.0, 1),
                "max_effective_exposure_x": spec["max_effective_exposure_x"],
                "allocated_margin_usdt": mtm_info["allocated_margin_usdt"],
                "current_collateral_usdt": mtm_info["current_collateral_usdt"],
                "allocated_margin_pct": mtm_info["allocated_margin_pct"],
                "effective_exposure_x": mtm_info["effective_exposure_x"],
                "gross_notional_usdt": mtm_info["gross_notional_usdt"],
                "initial_capital_usdt": state["initial_capital_usdt"],
                "wallet_balance_usdt": round(float(state["wallet_balance_usdt"]), 2),
                "mtm_equity_usdt": round(float(state["mtm_equity_usdt"]), 2),
                "realized_net_pnl_usdt": round(float(state["realized_net_pnl_usdt"]), 2),
                "unrealized_net_pnl_usdt": round(float(state["unrealized_net_pnl_usdt"]), 2),
                "total_mtm_pnl_usdt": round(float(state["total_mtm_pnl_usdt"]), 2),
                "total_net_return_pct": round((float(state["total_mtm_pnl_usdt"]) / float(state["initial_capital_usdt"])) * 100.0, 4),
                "max_drawdown_pct": round(float(state["max_drawdown_pct"]), 4),
                "open_positions_count": len(state["open_positions"]),
                "open_positions_detail": mtm_info["open_positions_detail"],
                "settled_trades": int(state["settled_trades"]),
                "win_rate_pct": win_rate,
                "liquidation_count": int(state["liquidation_count"]),
                "cumulative_fees_usdt": round(float(state["cumulative_fees_usdt"]), 4),
                "cumulative_slippage_usdt": round(float(state["cumulative_slippage_usdt"]), 4),
                "cumulative_funding_pnl_usdt": round(float(state["cumulative_funding_pnl_usdt"]), 4),
                "last_processed_bar_close_utc": state["last_processed_bar_close_utc"],
                "activated_at_utc": state["activated_at_utc"],
                "fail_closed_reason": state.get("fail_closed_reason"),
                "prospective_validation_status": "PROSPECTIVE_OBSERVING_INSUFFICIENT_SAMPLE",
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
            }
        )

    integ = Phase14LeveragedPaperLedger(p14_dir, read_only=True).verify_integrity()
    status_doc = {
        "schema": "CRYPTO_PHASE14_10X_LIVE_PAPER_STATUS_V1",
        "status": "OK" if integ.get("status") == "PASS" else "ERROR",
        "updated_at_utc": now_iso,
        "updated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "preregistration_sha256": prereg.get("preregistration_sha256"),
        "live_mark_prices": {k: round(v, 4) for k, v in live_marks.items()},
        "live_mark_price_sources": mark_sources,
        "portfolios_count": len(portfolio_summaries),
        "newly_emitted_events_count": total_new_events,
        "ledger_integrity": integ,
        "portfolios": portfolio_summaries,
        "isolation_note": "Strictly isolated from Phase 13D live models, frozen parameter manifest, and all 10 existing ledgers.",
    }
    _atomic_write_json(p14_dir / "phase14_10x_live_status.json", status_doc)
    return status_doc
