"""Phase 13B Section 8: Isolated Live Paper Trading Engine & Immutable Ledger for Parity-Verified All-Regime Candidates.

Integrates ONLY genuinely qualifying AND 100% backtest-to-live parity-verified Phase 13B strategies
into isolated 10,000 USDT / 1x gross prospective paper portfolios:
  1. P13B_H_VOL_BREAKOUT_BOTH_4H (4H OKX Perp BTC/ETH/SOL bidirectional volatility compression breakout)

Explicit integrity discipline (ZERO unbacktested proxies):
  - Historically qualifying 7-sleeve portfolios (e.g., P13B_PORT_RISK_PARITY_1X,
    P13B_PORT_VOL_TARGET_1X, P13B_PORT_REGIME_DEPENDENT_1X) combine 14-coin perpetual cross-sectional
    sleeves (AVAX/LINK/LTC/DOT/ATOM/NEAR/UNI + 7 majors). Until a scheduled live 14-coin perpetual
    OHLCV + funding collector is built, we REFUSE to deploy unbacktested 3-coin proxies under 7-sleeve
    backtest statistics and explicitly report them as DEFERRED_PENDING_14PERP_LIVE_FEED.

Strict safety & isolation invariants:
  - Dedicated ledger: artifacts/phase13b/phase13b_paper_ledger.db (append-only SHA-256 hash chain + RAISE(ABORT) triggers)
  - NEVER touches V1, Phase 10, 10A, 10B, 11, 12, or 13A ledgers or frozen models.
  - Respects native 4h bar closes (zero artificial intraday signal forcing).
  - Exact MTM accounting identity: realized_net_pnl_usdt + unrealized_net_pnl_usdt == total_mtm_pnl_usdt.
  - Explicitly distinguishes NEW_PHASE13B_CHALLENGER from prospectively validated profitable signals.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.margin import (
    compute_isolated_liquidation_price,
    load_okx_mmr_tiers,
    lookup_mmr,
)
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile, OKX_SPECS_PATH
from crypto_assistant_v1.phase12.regime_detector import load_live_ohlcv_merged
from crypto_assistant_v1.phase13a.live_marketdata import (
    load_phase13a_live_swap_prices,
    load_phase13a_settled_funding_8h,
)
from crypto_assistant_v1.phase13a.live_paper_engine import _compute_daily_regime_series_live
from crypto_assistant_v1.phase13b.challengers import _compute_atr, _funding_lookup
from crypto_assistant_v1.phase13b.data_layer import _open_sqlite_readonly_wal_safe
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

PHASE13B_PROSPECTIVE_MIN_SAMPLE = 30
SHORT_BORROW_BUFFER_BPS_PER_DAY = 0.5  # Matches challengers.py exact short margin/borrow buffer!

DEFERRED_7SLEEVE_PORTFOLIOS_NOTE: dict[str, Any] = {
    "status": "DEFERRED_PENDING_14PERP_LIVE_FEED",
    "reason": (
        "Surviving 7-sleeve adaptive portfolios (P13B_PORT_RISK_PARITY_1X, P13B_PORT_VOL_TARGET_1X, "
        "P13B_PORT_REGIME_DEPENDENT_1X, P13B_PORT_DRAWDOWN_CONTROLLED_1X, P13B_PORT_EQUAL_WEIGHT_1X) "
        "require live scheduled 14-coin perpetual OHLCV + funding ingestion (AVAX/LINK/LTC/DOT/ATOM/NEAR/UNI "
        "in addition to the 7 majors). Deploying 3-coin proxies under 7-sleeve backtest stats is prohibited."
    ),
}

PHASE13B_LIVE_PREREGISTERED_STRATEGIES: list[dict[str, Any]] = [
    {
        "strategy_id": "P13B_H_VOL_BREAKOUT_BOTH_4H",
        "display_name_zh": "波动率压缩双向突破（4H·多空）",
        "display_name_en": "Volatility Compression Breakout Long-Short (4H)",
        "signal_origin": "NEW_PHASE13B_CHALLENGER",
        "strategy_kind": "FOUR_HOUR_VOL_BREAKOUT_LS",
        "portfolio_type": "PERPETUAL_FUTURES_LS",
        "native_timeframe": "4h",
        "regime_classifier_id": "NONE",
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "backtest_to_live_parity": "EXACT_3COIN_OKX_4H_PERP_PARITY",
        "parameters": {
            "symbols": ["BTC", "ETH", "SOL"],
            "compression_window_bars": 180,
            "compression_pct_thresh": 0.45,
            "ema_mid": 20,
            "ema_trend": 100,
            "keltner_atr_mult": 2.0,
            "trailing_stop_atr_mult": 2.5,
            "hard_stop_pct": 0.045,
            "target_ann_vol_per_sleeve": 0.25,
            "max_hold_bars": 60,
            "short_borrow_buffer_bps_per_day": SHORT_BORROW_BUFFER_BPS_PER_DAY,
            "isolated_liquidation_guard": True,
        },
    },
]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _load_dynamic_historical_reference(strategy_id: str) -> dict[str, Any]:
    """Read exact latest verified backtest summary from CRYPTO_PHASE13B_BACKTEST_RESULTS.json (zero stale literals)."""
    bt_path = PROJECT_ROOT / "CRYPTO_PHASE13B_BACKTEST_RESULTS.json"
    if bt_path.is_file():
        try:
            bt = json.loads(bt_path.read_text(encoding="utf-8"))
            st = (bt.get("strategies") or {}).get(strategy_id)
            if isinstance(st, dict) and st.get("available"):
                return {
                    "scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY",
                    "source_artifact": "CRYPTO_PHASE13B_BACKTEST_RESULTS.json",
                    "preregistration_sha256": bt.get("preregistration_sha256"),
                    "eval_window": st.get("eval_window"),
                    "net_pnl_10k_usdt": st.get("total_net_pnl_usdt"),
                    "net_pnl_30k_usdt": st.get("net_pnl_30k_usdt"),
                    "cagr_pct": st.get("cagr_pct"),
                    "max_drawdown_pct": st.get("max_drawdown_pct"),
                    "sharpe_ratio": st.get("sharpe_ratio"),
                    "cost_2x_net_pnl_10k_usdt": st.get("cost_2x_net_pnl_10k_usdt"),
                }
        except Exception:
            pass
    return {
        "scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY",
        "source_artifact": "UNAVAILABLE_AT_FREEZE_TIME",
    }


def ensure_phase13b_preregistration_manifest(phase13b_dir: Path) -> dict[str, Any]:
    assert_safety_contract()
    d = assert_workspace_path(phase13b_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "phase13b_preregistered_strategies.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    now_iso = utc_now_iso()
    strats_frozen: list[dict[str, Any]] = []
    for base_spec in PHASE13B_LIVE_PREREGISTERED_STRATEGIES:
        s_copy = json.loads(json.dumps(base_spec))
        s_copy["historical_backtest_reference"] = _load_dynamic_historical_reference(s_copy["strategy_id"])
        strats_frozen.append(s_copy)
    doc = {
        "schema": "CRYPTO_PHASE13B_LIVE_PREREGISTRATION_V2_STRICT_PARITY",
        "frozen_at_utc": now_iso,
        "frozen_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "prospective_min_sample_trades": PHASE13B_PROSPECTIVE_MIN_SAMPLE,
        "deferred_7sleeve_portfolios": DEFERRED_7SLEEVE_PORTFOLIOS_NOTE,
        "strategies": strats_frozen,
    }
    doc["preregistration_sha256"] = hashlib.sha256(
        json.dumps(doc["strategies"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    _atomic_write_json(p, doc)
    return doc


class Phase13BProspectiveLedger:
    """Isolated append-only SHA-256 hash-chained SQLite prospective paper ledger for Phase 13B."""

    def __init__(self, phase13b_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase13b_dir = assert_workspace_path(phase13b_dir)
        self.db_path = self.phase13b_dir / "phase13b_paper_ledger.db"
        self.read_only = bool(read_only)
        if not self.read_only:
            self.phase13b_dir.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            con = _open_sqlite_readonly_wal_safe(self.db_path)
            if con is None:
                raise sqlite3.OperationalError(f"Unable to open read-only WAL-safe connection: {self.db_path}")
            return con
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        return con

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
        raw = "|".join(
            [
                prev_hash,
                event_id,
                strategy_id,
                portfolio_type,
                timeframe,
                event_type,
                bar_close_utc,
                recorded_at_utc,
                recorded_at_beijing,
                payload_json,
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p13b_ledger_events (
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
                );
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p13b_strategy_state (
                    strategy_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p13b_events_no_update
                BEFORE UPDATE ON p13b_ledger_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE13B_LEDGER_UPDATE_FORBIDDEN'); END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p13b_events_no_delete
                BEFORE DELETE ON p13b_ledger_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE13B_LEDGER_DELETE_FORBIDDEN'); END;
                """
            )
            con.commit()
        finally:
            con.close()

    def load_state(self, strategy_id: str) -> dict[str, Any] | None:
        if not self.db_path.is_file():
            return None
        con = self._connect()
        try:
            row = con.execute("SELECT state_json FROM p13b_strategy_state WHERE strategy_id = ?", (strategy_id,)).fetchone()
            return json.loads(row[0]) if row else None
        finally:
            con.close()

    def commit_events_and_state(
        self,
        strategy_id: str,
        events: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Atomically append immutable events + persist strategy state in a SINGLE SQLite transaction."""
        assert not self.read_only
        emitted: list[dict[str, Any]] = []
        now_u = utc_now_iso()
        now_bj = format_beijing(now_u)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            row = con.execute("SELECT record_hash FROM p13b_ledger_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_h = str(row[0]) if row else "GENESIS_PHASE13B"

            for ev in events:
                ev_id = str(ev["event_id"])
                exists = con.execute("SELECT 1 FROM p13b_ledger_events WHERE event_id = ?", (ev_id,)).fetchone()
                if exists:
                    continue
                p_json = json.dumps(ev.get("payload") or {}, sort_keys=True, ensure_ascii=False)
                rec_h = self._compute_hash(
                    prev_h,
                    ev_id,
                    str(ev["strategy_id"]),
                    str(ev["portfolio_type"]),
                    str(ev["timeframe"]),
                    str(ev["event_type"]),
                    str(ev["bar_close_utc"]),
                    now_u,
                    now_bj,
                    p_json,
                )
                con.execute(
                    """
                    INSERT INTO p13b_ledger_events (
                        event_id, strategy_id, portfolio_type, timeframe, event_type,
                        bar_close_utc, recorded_at_utc, recorded_at_beijing,
                        payload_json, prev_hash, record_hash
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
                        p_json,
                        prev_h,
                        rec_h,
                    ),
                )
                prev_h = rec_h
                if ev.get("emit_alert"):
                    emitted.append(ev)

            con.execute(
                """
                INSERT INTO p13b_strategy_state (strategy_id, state_json, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(strategy_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (strategy_id, json.dumps(state, sort_keys=True, ensure_ascii=False), now_u),
            )
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
        return emitted

    def list_events(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT seq_id, event_id, strategy_id, portfolio_type, timeframe, event_type,
                       bar_close_utc, recorded_at_utc, payload_json
                FROM p13b_ledger_events ORDER BY seq_id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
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
                }
                for r in rows
            ]
        finally:
            con.close()

    def verify_integrity(self) -> dict[str, Any]:
        prereg_exists = (self.phase13b_dir / "phase13b_preregistered_strategies.json").is_file()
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
                "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='p13b_ledger_events'"
            ).fetchall()
            trig_map = {str(r[0]): str(r[1] or "").upper() for r in trig_rows}
            triggers_ok = (
                "trg_p13b_events_no_update" in trig_map
                and "trg_p13b_events_no_delete" in trig_map
                and "RAISE(ABORT" in trig_map["trg_p13b_events_no_update"]
                and "RAISE(ABORT" in trig_map["trg_p13b_events_no_delete"]
            )
            rows = con.execute(
                """
                SELECT seq_id, event_id, strategy_id, portfolio_type, timeframe, event_type,
                       bar_close_utc, recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                FROM p13b_ledger_events ORDER BY seq_id ASC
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

        expected_prev = "GENESIS_PHASE13B"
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


def _init_vol_breakout_4h_state(spec: dict[str, Any]) -> dict[str, Any]:
    cap = float(spec["isolated_capital_usdt"])
    syms = list(spec["parameters"]["symbols"])
    sl_cap = cap / float(len(syms))
    return {
        "strategy_id": spec["strategy_id"],
        "initial_capital_usdt": cap,
        "sleeves": {
            s: {
                "cash_usdt": sl_cap,
                "side": 0,
                "qty": 0.0,
                "entry_price": None,
                "entry_utc": None,
                "stop_px": None,
                "liq_px": None,
                "trail_dist": 0.0,
                "bars_held": 0,
                "entry_fee_usdt": 0.0,
                "entry_slip_usdt": 0.0,
                "accrued_funding_usdt": 0.0,
                "accrued_borrow_cost_usdt": 0.0,
                "last_confirmed_close": None,
                "realized_net_pnl_usdt": 0.0,
                "settled_trades": 0,
            }
            for s in syms
        },
        "cumulative_fees_usdt": 0.0,
        "cumulative_slippage_usdt": 0.0,
        "cumulative_funding_pnl_usdt": 0.0,
        "cumulative_borrow_cost_usdt": 0.0,
        "cumulative_traded_notional_usdt": 0.0,
        "liquidations_count": 0,
        "missing_funding_events": 0,
        "mtm_price_missing": False,
        "mtm_missing_symbols": [],
        "realized_net_pnl_usdt": 0.0,
        "unrealized_net_pnl_usdt": 0.0,
        "total_mtm_pnl_usdt": 0.0,
        "mtm_equity_usdt": cap,
        "peak_mtm_equity_usdt": cap,
        "max_drawdown_pct": 0.0,
        "last_processed_bar_close_utc": None,
        "last_signal_snapshot": None,
        "fail_closed_reason": None,
    }


def _mark_vol_breakout_4h_mtm(
    state: dict[str, Any],
    live_swap_px: dict[str, float],
    cp: ExecutionCostProfile,
) -> None:
    """Exact net-of-liquidation-cost MTM preserving realized + unrealized == total_mtm identically."""
    one_side = float(cp.perp_taker_fee + cp.perp_half_spread + cp.base_slippage)
    tot_eq = 0.0
    tot_real = 0.0
    missing_syms: list[str] = []

    for sym, sl in state["sleeves"].items():
        tot_real += float(sl.get("realized_net_pnl_usdt", 0.0))
        side = int(sl.get("side", 0))
        qty = float(sl.get("qty", 0.0))
        ep = sl.get("entry_price")
        if side != 0 and qty > 0 and ep is not None:
            if sym in live_swap_px and live_swap_px[sym] is not None and float(live_swap_px[sym]) > 0.0:
                px = float(live_swap_px[sym])
            else:
                missing_syms.append(sym)
                fallback_px = sl.get("last_confirmed_close")
                px = float(fallback_px) if (fallback_px is not None and float(fallback_px) > 0.0) else float(ep)
            gross_unr = side * qty * (px - float(ep))
            est_exit_friction = qty * px * one_side
            sl_eq = max(0.0, float(sl.get("cash_usdt", 0.0)) + gross_unr - est_exit_friction)
        else:
            sl_eq = max(0.0, float(sl.get("cash_usdt", 0.0)))
        tot_eq += sl_eq

    init_c = float(state["initial_capital_usdt"])
    mtm_eq = round(max(0.0, tot_eq), 4)
    real_r = round(tot_real, 4)
    total_mtm = round(mtm_eq - init_c, 4)
    # EXACT accounting identity: realized + unrealized == total_mtm (includes open entry friction,
    # open funding/borrow accrual, and estimated exit friction while position is open; == 0.0 when flat!)
    unreal_r = round(total_mtm - real_r, 4)

    state["mtm_price_missing"] = bool(len(missing_syms) > 0)
    state["mtm_missing_symbols"] = missing_syms
    state["realized_net_pnl_usdt"] = real_r
    state["unrealized_net_pnl_usdt"] = unreal_r
    state["mtm_equity_usdt"] = mtm_eq
    state["total_mtm_pnl_usdt"] = total_mtm
    state["peak_mtm_equity_usdt"] = round(max(float(state.get("peak_mtm_equity_usdt", init_c)), mtm_eq), 4)
    dd = ((state["peak_mtm_equity_usdt"] - mtm_eq) / max(state["peak_mtm_equity_usdt"], 1e-9)) * 100.0
    state["max_drawdown_pct"] = round(max(float(state.get("max_drawdown_pct", 0.0)), dd), 4)


def _process_vol_breakout_4h_live(
    spec: dict[str, Any],
    ledger: Phase13BProspectiveLedger,
    swap_4h_map: dict[str, pd.DataFrame],
    funding_map: dict[str, pd.DataFrame],
    live_swap_px: dict[str, float],
    observed_regime: str,
    cp: ExecutionCostProfile,
    now_dt: datetime,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Advance P13B_H_VOL_BREAKOUT_BOTH_4H with 100% signal/cost/funding/liquidation parity to backtest."""
    sid = spec["strategy_id"]
    state = ledger.load_state(sid) or _init_vol_breakout_4h_state(spec)
    syms = list(spec["parameters"]["symbols"])
    now_ts = pd.Timestamp(now_dt)
    one_side = float(cp.perp_taker_fee + cp.perp_half_spread + cp.base_slippage)
    fee_share = cp.perp_taker_fee / max(cp.perp_taker_fee + cp.perp_half_spread + cp.base_slippage, 1e-12)
    short_borrow_per_4h = (float(spec["parameters"].get("short_borrow_buffer_bps_per_day", SHORT_BORROW_BUFFER_BPS_PER_DAY)) / 10_000.0) / 6.0
    mmr_tiers = load_okx_mmr_tiers(OKX_SPECS_PATH)
    pending_events: list[dict[str, Any]] = []

    # Prepare strictly confirmed closed 4h bars per symbol (100% identical to challengers.py!)
    prepared: dict[str, pd.DataFrame] = {}
    for sym in syms:
        df = swap_4h_map.get(sym)
        if df is None or len(df) < 200:
            state["fail_closed_reason"] = f"FAIL_CLOSED_INSUFFICIENT_4H_BARS:{sym}"
            _mark_vol_breakout_4h_mtm(state, live_swap_px, cp)
            ledger.commit_events_and_state(sid, [], state)
            return state, []
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
        d = (
            d[(d["timestamp"] + pd.Timedelta(hours=4)) <= now_ts]
            .drop_duplicates("timestamp", keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        if len(d) < 200:
            state["fail_closed_reason"] = f"FAIL_CLOSED_INSUFFICIENT_CLOSED_4H_BARS:{sym}"
            _mark_vol_breakout_4h_mtm(state, live_swap_px, cp)
            ledger.commit_events_and_state(sid, [], state)
            return state, []
        atr = _compute_atr(d, 14)
        atr_pct = atr / d["close"].replace(0.0, np.nan)
        comp_thresh = atr_pct.rolling(180, min_periods=60).quantile(0.45).shift(1)
        d["was_compressed"] = (atr_pct.shift(1) <= comp_thresh).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        d["ema20"] = d["close"].ewm(span=20, adjust=False, min_periods=20).mean()
        d["ema100"] = d["close"].ewm(span=100, adjust=False, min_periods=100).mean()
        d["atr14"] = atr
        d["upper"] = d["ema20"] + 2.0 * atr
        d["lower"] = d["ema20"] - 2.0 * atr
        rv = d["close"].pct_change().rolling(42, min_periods=20).std() * np.sqrt(6.0 * 365.0)
        d["size_frac"] = (0.25 / rv.clip(lower=0.25)).clip(0.25, 1.0).fillna(0.5)
        prepared[sym] = d.set_index("timestamp")

    common_bars = prepared[syms[0]].index
    for s in syms[1:]:
        common_bars = common_bars.intersection(prepared[s].index)
    common_bars = common_bars.sort_values()
    if len(common_bars) == 0:
        state["fail_closed_reason"] = "FAIL_CLOSED_NO_COMMON_4H_BARS"
        _mark_vol_breakout_4h_mtm(state, live_swap_px, cp)
        ledger.commit_events_and_state(sid, [], state)
        return state, []

    latest_bar_open = common_bars[-1]
    latest_bar_close = latest_bar_open + pd.Timedelta(hours=4)
    if (now_ts - latest_bar_close).total_seconds() > 12 * 3600:
        state["fail_closed_reason"] = f"FAIL_CLOSED_STALE_4H_BAR:{latest_bar_close.isoformat()}"
        _mark_vol_breakout_4h_mtm(state, live_swap_px, cp)
        ledger.commit_events_and_state(sid, [], state)
        return state, []

    state["fail_closed_reason"] = None
    last_done_raw = state.get("last_processed_bar_close_utc")
    is_inception = last_done_raw is None
    if is_inception:
        bars_to_run = [latest_bar_open]
    else:
        ld = pd.Timestamp(last_done_raw)
        if ld.tzinfo is None:
            ld = ld.tz_localize("UTC")
        bars_to_run = [t for t in common_bars if (t + pd.Timedelta(hours=4)) > ld]

    fmaps = {s: _funding_lookup(funding_map.get(s, pd.DataFrame())) for s in syms}

    for bar_open in bars_to_run:
        bar_close = bar_open + pd.Timedelta(hours=4)
        bc_iso = bar_close.strftime("%Y-%m-%dT%H:%M:%SZ")
        nxt_iso = (bar_close + pd.Timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
        per_sym_snap: dict[str, Any] = {}
        active_actions: list[str] = []

        for sym in syms:
            row = prepared[sym].loc[bar_open]
            o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
            atr_v = float(row["atr14"]) if np.isfinite(row["atr14"]) else 0.0
            sl = state["sleeves"][sym]
            sl["last_confirmed_close"] = round(c, 6)
            side = int(sl["side"])
            closed_this = False

            if side != 0:
                # 1. Exact hourly-checked funding accrual (captures 1h/2h/4h/8h rates!) + 8h missing-evidence audit
                t_chk = bar_open.floor("1h") + pd.Timedelta(hours=1)
                while t_chk <= bar_close:
                    if t_chk > bar_open:
                        if t_chk in fmaps[sym]:
                            fp = (-side) * float(fmaps[sym][t_chk]) * (float(sl["qty"]) * c)
                            sl["accrued_funding_usdt"] = round(float(sl["accrued_funding_usdt"]) + fp, 6)
                            sl["cash_usdt"] = round(float(sl["cash_usdt"]) + fp, 6)
                            state["cumulative_funding_pnl_usdt"] = round(float(state["cumulative_funding_pnl_usdt"]) + fp, 6)
                        elif int(t_chk.hour) % 8 == 0:
                            state["missing_funding_events"] = int(state.get("missing_funding_events", 0)) + 1
                            pending_events.append(
                                {
                                    "event_id": f"{sid}:MISS_FUND:{sym}:{t_chk.strftime('%Y-%m-%dT%H:%M:%SZ')}",
                                    "strategy_id": sid,
                                    "portfolio_type": spec["portfolio_type"],
                                    "timeframe": "4h",
                                    "event_type": "FUNDING_EVIDENCE_MISSING",
                                    "bar_close_utc": bc_iso,
                                    "next_bar_close_utc": nxt_iso,
                                    "payload": {"symbol": sym, "funding_boundary_utc": t_chk.strftime("%Y-%m-%dT%H:%M:%SZ")},
                                    "emit_alert": False,
                                }
                            )
                    t_chk += pd.Timedelta(hours=1)

                # 2. Conservative short margin/borrow buffer (0.5 bps/day -> 0.5/6 bps per 4h bar, matching backtest!)
                if side == -1 and short_borrow_per_4h > 0.0:
                    bcost = float(sl["qty"]) * c * short_borrow_per_4h
                    sl["accrued_borrow_cost_usdt"] = round(float(sl.get("accrued_borrow_cost_usdt", 0.0)) + bcost, 6)
                    sl["cash_usdt"] = round(max(0.0, float(sl["cash_usdt"]) - bcost), 6)
                    state["cumulative_borrow_cost_usdt"] = round(float(state.get("cumulative_borrow_cost_usdt", 0.0)) + bcost, 6)

                sl["bars_held"] = int(sl.get("bars_held", 0)) + 1
                stp = float(sl["stop_px"]) if sl.get("stop_px") else 0.0
                liq = float(sl["liq_px"]) if sl.get("liq_px") else 0.0
                exit_px = 0.0
                exit_rsn = ""

                # 3. Check isolated 1x margin liquidation FIRST, then ATR/hard stop, then time-stop
                if side == 1 and liq > 0.0 and l <= liq:
                    exit_px = o if o <= liq else liq
                    exit_rsn = "liquidation"
                    state["liquidations_count"] = int(state.get("liquidations_count", 0)) + 1
                elif side == -1 and liq > 0.0 and h >= liq:
                    exit_px = o if o >= liq else liq
                    exit_rsn = "liquidation"
                    state["liquidations_count"] = int(state.get("liquidations_count", 0)) + 1
                elif side == 1 and stp > 0.0 and l <= stp:
                    exit_px = o if o <= stp else stp
                    exit_rsn = "stop_loss"
                elif side == -1 and stp > 0.0 and h >= stp:
                    exit_px = o if o >= stp else stp
                    exit_rsn = "stop_loss"
                elif sl["bars_held"] >= int(spec["parameters"]["max_hold_bars"]):
                    exit_px = c
                    exit_rsn = "time_exit"

                if exit_rsn:
                    qty = float(sl["qty"])
                    ep = float(sl["entry_price"])
                    gp = side * qty * (exit_px - ep)
                    out_not = qty * exit_px
                    tx_o = out_not * one_side
                    fo = tx_o * fee_share
                    so = tx_o - fo
                    borrow_tr = float(sl.get("accrued_borrow_cost_usdt", 0.0))
                    sl["cash_usdt"] = round(max(0.0, float(sl["cash_usdt"]) + gp - fo - so), 6)
                    net_tr = (
                        gp
                        + float(sl["accrued_funding_usdt"])
                        - float(sl["entry_fee_usdt"])
                        - fo
                        - float(sl["entry_slip_usdt"])
                        - so
                        - borrow_tr
                    )
                    sl["realized_net_pnl_usdt"] = round(float(sl["realized_net_pnl_usdt"]) + net_tr, 6)
                    sl["settled_trades"] = int(sl["settled_trades"]) + 1
                    state["cumulative_fees_usdt"] = round(float(state["cumulative_fees_usdt"]) + fo, 6)
                    state["cumulative_slippage_usdt"] = round(float(state["cumulative_slippage_usdt"]) + so, 6)
                    state["cumulative_traded_notional_usdt"] = round(float(state["cumulative_traded_notional_usdt"]) + out_not, 4)
                    pending_events.append(
                        {
                            "event_id": f"{sid}:CLOSE:{sym}:{bc_iso}",
                            "strategy_id": sid,
                            "portfolio_type": spec["portfolio_type"],
                            "timeframe": "4h",
                            "event_type": "POSITION_CLOSED",
                            "bar_close_utc": bc_iso,
                            "next_bar_close_utc": nxt_iso,
                            "payload": {
                                "symbol": sym,
                                "instrument": f"{sym}-USDT",
                                "side": "LONG" if side == 1 else "SHORT",
                                "entry_fill_price": round(ep, 6),
                                "exit_price": round(exit_px, 6),
                                "exit_reason": exit_rsn,
                                "actual_exit_utc": bc_iso,
                                "gross_pnl_usdt": round(gp, 4),
                                "total_friction_usdt": round(float(sl["entry_fee_usdt"]) + fo + float(sl["entry_slip_usdt"]) + so + borrow_tr, 4),
                                "funding_pnl_usdt": round(float(sl["accrued_funding_usdt"]), 4),
                                "borrow_cost_usdt": round(borrow_tr, 4),
                                "net_pnl_usdt": round(net_tr, 4),
                                "market_regime": observed_regime,
                                "signal_origin": spec["signal_origin"],
                            },
                            "emit_alert": True,
                        }
                    )
                    sl["side"] = 0
                    sl["qty"] = 0.0
                    sl["entry_price"] = None
                    sl["entry_utc"] = None
                    sl["stop_px"] = None
                    sl["liq_px"] = None
                    sl["accrued_funding_usdt"] = 0.0
                    sl["accrued_borrow_cost_usdt"] = 0.0
                    sl["bars_held"] = 0
                    closed_this = True
                    active_actions.append("CLOSE")
                else:
                    # Update ATR trailing stop monotonically
                    td = float(sl.get("trail_dist", 0.0))
                    if td > 0:
                        if side == 1:
                            sl["stop_px"] = round(max(stp, c - td), 6)
                        else:
                            sl["stop_px"] = round(min(stp, c + td) if stp > 0 else (c + td), 6)

            long_sig = bool(row["was_compressed"]) and (c > float(row["upper"])) and (c > float(row["ema100"]))
            short_sig = bool(row["was_compressed"]) and (c < float(row["lower"])) and (c < float(row["ema100"]))
            ent_side = 1 if long_sig else (-1 if short_sig else 0)
            sym_act = "NO_ACTION"

            if int(sl["side"]) == 0 and (not closed_this) and (not is_inception) and ent_side != 0 and float(sl["cash_usdt"]) > 25.0:
                sfrac = float(row["size_frac"])
                notional = float(sl["cash_usdt"]) * sfrac
                qty = notional / c
                tx_i = notional * one_side
                fi = tx_i * fee_share
                si = tx_i - fi
                mmr_val = lookup_mmr(sym, notional, c, mmr_tiers)
                liq_px = compute_isolated_liquidation_price(
                    side="LONG" if ent_side == 1 else "SHORT",
                    entry_price=c,
                    leverage=1.0,
                    mmr=mmr_val,
                    liquidation_fee_rate=float(cp.perp_taker_fee),
                )
                sl["cash_usdt"] = round(float(sl["cash_usdt"]) - fi - si, 6)
                sl["side"] = ent_side
                sl["qty"] = round(qty, 8)
                sl["entry_price"] = round(c, 6)
                sl["entry_utc"] = bc_iso
                sl["entry_fee_usdt"] = round(fi, 6)
                sl["entry_slip_usdt"] = round(si, 6)
                sl["accrued_funding_usdt"] = 0.0
                sl["accrued_borrow_cost_usdt"] = 0.0
                sl["bars_held"] = 0
                sl["trail_dist"] = round(2.5 * atr_v, 6)
                sl["liq_px"] = round(float(liq_px), 6)
                sl["stop_px"] = round(
                    max(c * 0.955, c - 2.5 * atr_v) if ent_side == 1 else min(c * 1.045, c + 2.5 * atr_v),
                    6,
                )
                state["cumulative_fees_usdt"] = round(float(state["cumulative_fees_usdt"]) + fi, 6)
                state["cumulative_slippage_usdt"] = round(float(state["cumulative_slippage_usdt"]) + si, 6)
                state["cumulative_traded_notional_usdt"] = round(float(state["cumulative_traded_notional_usdt"]) + notional, 4)
                sym_act = "LONG" if ent_side == 1 else "SHORT"
                active_actions.append(sym_act)
                pending_events.append(
                    {
                        "event_id": f"{sid}:OPEN:{sym}:{sym_act}:{bc_iso}",
                        "strategy_id": sid,
                        "portfolio_type": spec["portfolio_type"],
                        "timeframe": "4h",
                        "event_type": "POSITION_OPENED",
                        "bar_close_utc": bc_iso,
                        "next_bar_close_utc": nxt_iso,
                        "payload": {
                            "symbol": sym,
                            "instrument": f"{sym}-USDT",
                            "side": sym_act,
                            "entry_price": round(c, 6),
                            "stop_loss": sl["stop_px"],
                            "liq_price_isolated_1x": sl["liq_px"],
                            "take_profit": None,
                            "notional_usdt": round(notional, 2),
                            "size_fraction": round(sfrac, 4),
                            "market_regime": observed_regime,
                            "signal_origin": spec["signal_origin"],
                            "horizon": "4h",
                        },
                        "emit_alert": True,
                    }
                )
            elif int(sl["side"]) != 0:
                sym_act = "HOLD_OPEN_LONG" if int(sl["side"]) == 1 else "HOLD_OPEN_SHORT"

            per_sym_snap[sym] = {
                "instrument": f"{sym}-USDT",
                "observed_close": round(c, 4),
                "ema20": round(float(row["ema20"]), 4),
                "ema100": round(float(row["ema100"]), 4),
                "atr14": round(atr_v, 4),
                "upper_band": round(float(row["upper"]), 4),
                "lower_band": round(float(row["lower"]), 4),
                "was_compressed": bool(row["was_compressed"]),
                "in_position": int(sl["side"]) != 0,
                "side": "LONG" if int(sl["side"]) == 1 else ("SHORT" if int(sl["side"]) == -1 else "FLAT"),
                "stop_loss": sl.get("stop_px"),
                "liq_price_isolated_1x": sl.get("liq_px"),
                "action": sym_act,
            }

        top_act = active_actions[0] if active_actions else "NO_ACTION"
        sig_snap = {
            "bar_open_utc": bar_open.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bar_close_utc": bc_iso,
            "next_bar_close_utc": nxt_iso,
            "native_timeframe": "4h",
            "market_regime": "UNCONDITIONAL",
            "observed_market_regime": observed_regime,
            "action": top_act,
            "per_symbol": per_sym_snap,
            "signal_origin": spec["signal_origin"],
        }
        pending_events.append(
            {
                "event_id": f"{sid}:SIGNAL:{bc_iso}",
                "strategy_id": sid,
                "portfolio_type": spec["portfolio_type"],
                "timeframe": "4h",
                "event_type": "BAR_SIGNAL_FROZEN",
                "bar_close_utc": bc_iso,
                "next_bar_close_utc": nxt_iso,
                "payload": sig_snap,
                "emit_alert": False,
            }
        )
        state["last_signal_snapshot"] = sig_snap
        state["last_processed_bar_close_utc"] = bc_iso

    _mark_vol_breakout_4h_mtm(state, live_swap_px, cp)
    emitted = ledger.commit_events_and_state(sid, pending_events, state)
    return state, emitted


def run_phase13b_live_paper_cycle(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
    cost_profile: ExecutionCostProfile | None = None,
    swap_4h_override: dict[str, pd.DataFrame] | None = None,
    funding_override: dict[str, pd.DataFrame] | None = None,
    det_regime_override: pd.Series | None = None,
    live_swap_prices_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute one idempotent, strictly isolated Phase 13B live paper cycle for parity-verified candidates."""
    assert_safety_contract()
    cfg = cfg or load_config()
    cp = cost_profile or ExecutionCostProfile()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_ts = pd.Timestamp(now_dt)

    p13b_dir = assert_workspace_path(cfg.artifacts_dir / "phase13b")
    prereg = ensure_phase13b_preregistration_manifest(p13b_dir)
    ledger = Phase13BProspectiveLedger(p13b_dir, read_only=False)

    # Load live verified OKX swap 4h, settled funding, live swap mids, and causal daily regime
    if swap_4h_override is not None:
        swap_4h = swap_4h_override
    else:
        swap_4h = {s: load_live_ohlcv_merged(cfg, s, "swap", "4h") for s in ("BTC", "ETH", "SOL")}
    if funding_override is not None:
        fund_map = funding_override
    else:
        fund_map = {
            s: load_phase13a_settled_funding_8h(cfg, s, include_binance_history=True, now_utc=now_dt)
            for s in ("BTC", "ETH", "SOL")
        }
    if live_swap_prices_override is not None:
        live_sw_px = dict(live_swap_prices_override)
        live_sw_meta = {s: {"source": "override", "fresh": True} for s in live_sw_px}
    else:
        sw_raw = load_phase13a_live_swap_prices(cfg, ("BTC", "ETH", "SOL"), now_utc=now_dt)
        live_sw_px = {s: float(v["price"]) for s, v in sw_raw.items()}
        live_sw_meta = {s: {"source": v["source"], "fresh": bool(v["fresh"])} for s, v in sw_raw.items()}

    if det_regime_override is not None:
        det_reg = det_regime_override
    else:
        det_reg, _ = _compute_daily_regime_series_live(cfg, now_ts)

    latest_det = str(det_reg.iloc[-1]) if len(det_reg) else "UNKNOWN"

    strategies_summary: list[dict[str, Any]] = []
    all_emitted: list[dict[str, Any]] = []
    all_open_positions: list[dict[str, Any]] = []

    for spec in prereg["strategies"]:
        if spec["strategy_kind"] != "FOUR_HOUR_VOL_BREAKOUT_LS":
            continue
        st, em = _process_vol_breakout_4h_live(spec, ledger, swap_4h, fund_map, live_sw_px, latest_det, cp, now_dt)
        open_det = []
        for sym, sl in st["sleeves"].items():
            if int(sl["side"]) != 0:
                open_det.append(
                    {
                        "strategy_id": spec["strategy_id"],
                        "instrument": f"{sym}-USDT",
                        "side": "LONG" if int(sl["side"]) == 1 else "SHORT",
                        "entry_price": sl["entry_price"],
                        "stop_loss": sl["stop_px"],
                        "liq_price_isolated_1x": sl.get("liq_px"),
                        "opened_at_utc": sl["entry_utc"],
                        "signal_origin": spec["signal_origin"],
                    }
                )
        settled_cnt = sum(int(sl["settled_trades"]) for sl in st["sleeves"].values())

        all_emitted.extend(em)
        all_open_positions.extend(open_det)
        strategies_summary.append(
            {
                "strategy_id": spec["strategy_id"],
                "display_name_zh": spec["display_name_zh"],
                "display_name_en": spec["display_name_en"],
                "signal_origin": spec["signal_origin"],
                "strategy_kind": spec["strategy_kind"],
                "portfolio_type": spec["portfolio_type"],
                "native_timeframe": spec["native_timeframe"],
                "backtest_to_live_parity": spec.get("backtest_to_live_parity"),
                "isolated_capital_usdt": float(spec["isolated_capital_usdt"]),
                "max_exposure_x": float(spec["max_exposure_x"]),
                "realized_net_pnl_usdt": round(float(st["realized_net_pnl_usdt"]), 4),
                "unrealized_net_pnl_usdt": round(float(st["unrealized_net_pnl_usdt"]), 4),
                "total_mtm_pnl_usdt": round(float(st["total_mtm_pnl_usdt"]), 4),
                "mtm_equity_usdt": round(float(st["mtm_equity_usdt"]), 4),
                "mtm_roi_pct": round((float(st["total_mtm_pnl_usdt"]) / float(spec["isolated_capital_usdt"])) * 100.0, 2),
                "max_drawdown_pct": round(float(st["max_drawdown_pct"]), 2),
                "cumulative_fees_usdt": round(float(st["cumulative_fees_usdt"]), 4),
                "cumulative_slippage_usdt": round(float(st["cumulative_slippage_usdt"]), 4),
                "cumulative_funding_pnl_usdt": round(float(st["cumulative_funding_pnl_usdt"]), 4),
                "cumulative_borrow_cost_usdt": round(float(st.get("cumulative_borrow_cost_usdt", 0.0)), 4),
                "liquidations_count": int(st.get("liquidations_count", 0)),
                "missing_funding_events": int(st.get("missing_funding_events", 0)),
                "mtm_price_missing": bool(st.get("mtm_price_missing", False)),
                "mtm_missing_symbols": list(st.get("mtm_missing_symbols") or []),
                "settled_trades": settled_cnt,
                "prospective_sample_progress": f"{settled_cnt}/{PHASE13B_PROSPECTIVE_MIN_SAMPLE}",
                "open_positions": len(open_det),
                "open_positions_detail": open_det,
                "last_processed_bar_close_utc": st.get("last_processed_bar_close_utc"),
                "latest_signal": st.get("last_signal_snapshot"),
                "fail_closed_reason": st.get("fail_closed_reason"),
                "historical_backtest_reference": spec.get("historical_backtest_reference"),
                "prospective_validation_status": (
                    "PROSPECTIVE_OBSERVING_INSUFFICIENT_SAMPLE"
                    if settled_cnt < PHASE13B_PROSPECTIVE_MIN_SAMPLE
                    else "PROSPECTIVE_SAMPLE_READY_FOR_REVIEW"
                ),
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
                "operation_mode": "PAPER_RESEARCH_ONLY",
            }
        )

    integrity = ledger.verify_integrity()
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    fail_closed_list = [s["strategy_id"] for s in strategies_summary if s.get("fail_closed_reason")]
    status_doc = {
        "phase": "PHASE_13B_ALL_REGIME_CHALLENGERS_LIVE_STATUS",
        "status": "OK" if (integrity["status"] == "PASS" and not fail_closed_list) else "DEGRADED_FAIL_CLOSED",
        "updated_at_utc": now_iso,
        "updated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "preregistration_sha256": prereg.get("preregistration_sha256"),
        "ledger_integrity": integrity,
        "latest_det_regime": latest_det,
        "capital_isolation_note": (
            "Each Phase 13B challenger operates an isolated 10,000 USDT / 1x gross paper account; "
            "NEVER combine accounts, NEVER deploy unbacktested proxies, and NEVER present retrospective "
            "research as proven live profitability."
        ),
        "deferred_7sleeve_portfolios": DEFERRED_7SLEEVE_PORTFOLIOS_NOTE,
        "live_market_data_sources": {"swap_3_assets": live_sw_meta},
        "strategies_count": len(strategies_summary),
        "total_open_positions_across_isolated_accounts": len(all_open_positions),
        "newly_emitted_events_count": len(all_emitted),
        "newly_emitted_events": all_emitted,
        "open_positions": all_open_positions,
        "strategies": strategies_summary,
    }
    _atomic_write_json(p13b_dir / "phase13b_live_status.json", status_doc)
    return status_doc
