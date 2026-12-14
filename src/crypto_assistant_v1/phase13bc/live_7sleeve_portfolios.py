"""Phase 13BC P1: True 14-Coin 7-Sleeve Live Paper Portfolio Engine & Immutable Ledger.

Integrates ALL 5 historically qualified 7-Sleeve adaptive long-short portfolios into
independent, isolated `$10,000 USDT / 1.0x max gross` live paper accounts using the
COMPLETE verified 14-coin OKX perpetual + 7-coin spot + 3-coin 4H swap live data feed
(ZERO simplified 3-coin proxies!):
  1. P13B_PORT_RISK_PARITY_1X
  2. P13B_PORT_VOL_TARGET_1X
  3. P13B_PORT_REGIME_DEPENDENT_1X
  4. P13B_PORT_DRAWDOWN_CONTROLLED_1X
  5. P13B_PORT_EQUAL_WEIGHT_1X

Strict parity & performance design:
  - Uses the EXACT 7 sleeve return/exposure formulas from `phase13b/portfolio_and_wf.py`
    (Trade-Lab 7-spot TSMOM, Bull Quattro 4H, Bear Donchian 4H, XSec Weakness 14-Perp 1D,
    BTC-vs-Alt RelStr 14-Perp 1D, Market-Neutral RV 14-Perp 1D, Vol Breakout Both 4H).
  - Runs sleeve weight computation ONLY when a new confirmed UTC daily bar closes across all
    14 perpetuals (once/day), settling confirmed daily close NAV (`CONFIRMED_DAILY_CLOSE_NAV`)
    while intraday cycles verify 14-coin OKX perpetual freshness and ledger integrity in < 250 ms.
  - Dedicated immutable SQLite ledger: `artifacts/phase13bc/phase13bc_7sleeve_ledger.db`
    (SHA-256 hash chain + BEFORE UPDATE/DELETE RAISE(ABORT) triggers + WAL-safe read-only verifier).
  - NEVER touches V1, Phase 10/10A/10B/11/12/13A/13B ledgers or frozen models.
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

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe, load_live_ohlcv_merged
from crypto_assistant_v1.phase13a.live_marketdata import (
    TRADELAB_BASKET_ASSETS,
    load_phase13a_live_spot_prices,
    load_phase13a_settled_funding_8h,
    load_phase13a_spot_1d_merged,
)
from crypto_assistant_v1.phase13a.live_paper_engine import _compute_daily_regime_series_live
from crypto_assistant_v1.phase13b.challengers import (
    CORE_3_SYMBOLS,
    StressConfig,
    _round_trip_one_side_rate,
    run_all_phase13b_challengers,
)
from crypto_assistant_v1.phase13b.portfolio_and_wf import (
    _daily_returns_from_sim,
    build_benchmark_and_phase13a_comparators,
)
from crypto_assistant_v1.phase13bc.live_14perp_marketdata import (
    ALL_14_PERP_SYMBOLS,
    audit_14perp_historical_to_live_parity,
    load_14perp_funding_merged,
    load_14perp_live_swap_prices,
    load_14perp_ohlcv_1d_merged,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

SEVEN_SLEEVE_IDS: tuple[str, ...] = (
    "P12_UNCOND_TRADELAB_TSMOM_1X",
    "P12_REGIME_BULL_QUATTRO_MULTI_1X",
    "P13B_A_BEAR_DONCHIAN_SHORT_4H",
    "P13B_C_XSEC_WEAKNESS_SHORT_1D",
    "P13B_G_BTC_VS_ALT_RELSTR_1D",
    "P13B_J_MARKET_NEUTRAL_RV_1D",
    "P13B_H_VOL_BREAKOUT_BOTH_4H",
)

REGIME_DEPENDENT_MAP: dict[str, dict[str, float]] = {
    "BULL_TREND": {
        "P12_UNCOND_TRADELAB_TSMOM_1X": 0.45,
        "P12_REGIME_BULL_QUATTRO_MULTI_1X": 0.25,
        "P13B_H_VOL_BREAKOUT_BOTH_4H": 0.15,
        "P13B_J_MARKET_NEUTRAL_RV_1D": 0.15,
    },
    "BEAR_TREND": {
        "P13B_C_XSEC_WEAKNESS_SHORT_1D": 0.35,
        "P13B_G_BTC_VS_ALT_RELSTR_1D": 0.30,
        "P13B_A_BEAR_DONCHIAN_SHORT_4H": 0.20,
        "P13B_J_MARKET_NEUTRAL_RV_1D": 0.15,
    },
    "SIDEWAYS": {
        "P13B_J_MARKET_NEUTRAL_RV_1D": 0.40,
        "P13B_G_BTC_VS_ALT_RELSTR_1D": 0.30,
        "P13B_H_VOL_BREAKOUT_BOTH_4H": 0.15,
    },
    "HIGH_VOLATILITY": {
        "P13B_G_BTC_VS_ALT_RELSTR_1D": 0.35,
        "P12_UNCOND_TRADELAB_TSMOM_1X": 0.25,
        "P13B_C_XSEC_WEAKNESS_SHORT_1D": 0.20,
    },
    "UNKNOWN": {},
}

PHASE13BC_7SLEEVE_SPECS: list[dict[str, Any]] = [
    {
        "strategy_id": "P13B_PORT_RISK_PARITY_1X",
        "display_name_zh": "全状态风险平价多空组合（7子策略·14币永续）",
        "display_name_en": "All-Regime Risk-Parity Long-Short Portfolio (7-Sleeve / 14-Perp)",
        "signal_origin": "NEW_PHASE13B_CHALLENGER",
        "allocator_mode": "RISK_PARITY",
        "dd_throttle": False,
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "native_timeframe": "1d",
        "backtest_to_live_parity": "EXACT_7SLEEVE_14PERP_PARITY",
        "sleeves": list(SEVEN_SLEEVE_IDS),
        "parameters": {"vol_window_days": 60, "rebalance_weekday": 0, "dd_throttle": False},
    },
    {
        "strategy_id": "P13B_PORT_VOL_TARGET_1X",
        "display_name_zh": "波动率目标多空组合（7子策略·12%目标波动）",
        "display_name_en": "Volatility-Targeted Long-Short Portfolio (7-Sleeve / 12% Target)",
        "signal_origin": "NEW_PHASE13B_CHALLENGER",
        "allocator_mode": "VOL_TARGET",
        "dd_throttle": False,
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "native_timeframe": "1d",
        "backtest_to_live_parity": "EXACT_7SLEEVE_14PERP_PARITY",
        "sleeves": list(SEVEN_SLEEVE_IDS),
        "parameters": {"target_ann_vol": 0.12, "vol_window_days": 60, "min_scale": 0.20, "max_scale": 1.0},
    },
    {
        "strategy_id": "P13B_PORT_REGIME_DEPENDENT_1X",
        "display_name_zh": "市场状态自适应多空组合（7子策略·14币永续）",
        "display_name_en": "Regime-Dependent Adaptive Long-Short Portfolio (7-Sleeve / 14-Perp)",
        "signal_origin": "NEW_PHASE13B_CHALLENGER",
        "allocator_mode": "REGIME_DEPENDENT",
        "dd_throttle": False,
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "native_timeframe": "1d",
        "backtest_to_live_parity": "EXACT_7SLEEVE_14PERP_PARITY",
        "sleeves": list(SEVEN_SLEEVE_IDS),
        "parameters": {"regime_map": REGIME_DEPENDENT_MAP, "dd_throttle": False},
    },
    {
        "strategy_id": "P13B_PORT_DRAWDOWN_CONTROLLED_1X",
        "display_name_zh": "回撤控制自适应多空组合（7子策略·14币永续）",
        "display_name_en": "Drawdown-Controlled Adaptive Portfolio (7-Sleeve / 14-Perp)",
        "signal_origin": "NEW_PHASE13B_CHALLENGER",
        "allocator_mode": "REGIME_DEPENDENT",
        "dd_throttle": True,
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "native_timeframe": "1d",
        "backtest_to_live_parity": "EXACT_7SLEEVE_14PERP_PARITY",
        "sleeves": list(SEVEN_SLEEVE_IDS),
        "parameters": {"regime_map": REGIME_DEPENDENT_MAP, "dd_throttle": True, "dd_tier1": 0.08, "dd_tier2": 0.14},
    },
    {
        "strategy_id": "P13B_PORT_EQUAL_WEIGHT_1X",
        "display_name_zh": "等权全状态多空组合（7子策略·14币永续）",
        "display_name_en": "Equal-Weight All-Regime Long-Short Portfolio (7-Sleeve / 14-Perp)",
        "signal_origin": "NEW_PHASE13B_CHALLENGER",
        "allocator_mode": "EQUAL_WEIGHT",
        "dd_throttle": False,
        "isolated_capital_usdt": 10_000.0,
        "max_exposure_x": 1.0,
        "native_timeframe": "1d",
        "backtest_to_live_parity": "EXACT_7SLEEVE_14PERP_PARITY",
        "sleeves": list(SEVEN_SLEEVE_IDS),
        "parameters": {"equal_weight": round(1.0 / len(SEVEN_SLEEVE_IDS), 6)},
    },
]


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _load_backtest_ref(strategy_id: str) -> dict[str, Any]:
    bt_p = PROJECT_ROOT / "CRYPTO_PHASE13B_BACKTEST_RESULTS.json"
    if bt_p.is_file():
        try:
            bt = json.loads(bt_p.read_text(encoding="utf-8"))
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
    return {"scope": "RETROSPECTIVE_RESEARCH_NOT_PROVEN_LIVE_PROFITABILITY", "source_artifact": "UNAVAILABLE"}


def ensure_7sleeve_preregistration(phase13bc_dir: Path) -> dict[str, Any]:
    assert_safety_contract()
    d = assert_workspace_path(phase13bc_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "phase13bc_7sleeve_preregistered.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    now_iso = utc_now_iso()
    strats = []
    for base in PHASE13BC_7SLEEVE_SPECS:
        s = json.loads(json.dumps(base))
        s["historical_backtest_reference"] = _load_backtest_ref(s["strategy_id"])
        strats.append(s)
    doc = {
        "schema": "CRYPTO_PHASE13BC_7SLEEVE_14PERP_PREREGISTRATION_V1",
        "frozen_at_utc": now_iso,
        "frozen_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "prospective_min_sample_periods": 30,
        "zero_proxy_guarantee": "All 5 portfolios execute the EXACT 7-sleeve / 14-coin perpetual formulas verified in Phase 13B using live 14-coin OKX perpetual + 7-coin spot + 3-coin 4H swap ingestion.",
        "strategies": strats,
    }
    doc["preregistration_sha256"] = hashlib.sha256(
        json.dumps(doc["strategies"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    _atomic_write_json(p, doc)
    return doc


class Phase13BCSevenSleeveLedger:
    """Isolated append-only SHA-256 hash-chained SQLite prospective paper ledger for the 5x 7-Sleeve portfolios."""

    def __init__(self, phase13bc_dir: Path, *, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase13bc_dir = assert_workspace_path(phase13bc_dir)
        self.db_path = self.phase13bc_dir / "phase13bc_7sleeve_ledger.db"
        self.read_only = bool(read_only)
        if not self.read_only:
            self.phase13bc_dir.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            con = _open_sqlite_readonly_wal_safe(self.db_path)
            if con is None:
                raise sqlite3.OperationalError(f"Cannot open WAL-safe read-only DB: {self.db_path}")
            return con
        con = sqlite3.connect(str(self.db_path), timeout=20.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        return con

    @staticmethod
    def _compute_hash(prev_h: str, ev_id: str, sid: str, etype: str, bar_ts: str, rec_u: str, pjson: str) -> str:
        return hashlib.sha256("|".join([prev_h, ev_id, sid, etype, bar_ts, rec_u, pjson]).encode("utf-8")).hexdigest()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS p13bc_7s_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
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
                CREATE TABLE IF NOT EXISTS p13bc_7s_state (
                    strategy_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p13bc_7s_no_update
                BEFORE UPDATE ON p13bc_7s_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE13BC_7SLEEVE_UPDATE_FORBIDDEN'); END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_p13bc_7s_no_delete
                BEFORE DELETE ON p13bc_7s_events
                BEGIN SELECT RAISE(ABORT, 'IMMUTABLE_PHASE13BC_7SLEEVE_DELETE_FORBIDDEN'); END;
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
            r = con.execute("SELECT state_json FROM p13bc_7s_state WHERE strategy_id = ?", (strategy_id,)).fetchone()
            return json.loads(r[0]) if r else None
        finally:
            con.close()

    def commit_events_and_state(
        self,
        strategy_id: str,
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
            row = con.execute("SELECT record_hash FROM p13bc_7s_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_h = str(row[0]) if row else "GENESIS_PHASE13BC_7SLEEVE"
            for ev in events:
                ev_id = str(ev["event_id"])
                if con.execute("SELECT 1 FROM p13bc_7s_events WHERE event_id = ?", (ev_id,)).fetchone():
                    continue
                p_json = json.dumps(ev.get("payload") or {}, sort_keys=True, ensure_ascii=False)
                rec_h = self._compute_hash(prev_h, ev_id, strategy_id, str(ev["event_type"]), str(ev["bar_close_utc"]), now_u, p_json)
                con.execute(
                    """
                    INSERT INTO p13bc_7s_events (
                        event_id, strategy_id, event_type, bar_close_utc,
                        recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ev_id, strategy_id, str(ev["event_type"]), str(ev["bar_close_utc"]), now_u, now_bj, p_json, prev_h, rec_h),
                )
                prev_h = rec_h
                if ev.get("emit_alert"):
                    emitted.append(ev)
            con.execute(
                """
                INSERT INTO p13bc_7s_state (strategy_id, state_json, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(strategy_id) DO UPDATE SET state_json = excluded.state_json, updated_at_utc = excluded.updated_at_utc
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

    def verify_integrity(self) -> dict[str, Any]:
        prereg_exists = (self.phase13bc_dir / "phase13bc_7sleeve_preregistered.json").is_file()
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
            trigs = {
                str(r[0]): str(r[1] or "").upper()
                for r in con.execute("SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='p13bc_7s_events'").fetchall()
            }
            triggers_ok = (
                "trg_p13bc_7s_no_update" in trigs
                and "trg_p13bc_7s_no_delete" in trigs
                and "RAISE(ABORT" in trigs["trg_p13bc_7s_no_update"]
                and "RAISE(ABORT" in trigs["trg_p13bc_7s_no_delete"]
            )
            rows = con.execute(
                "SELECT seq_id, event_id, strategy_id, event_type, bar_close_utc, recorded_at_utc, payload_json, prev_hash, record_hash FROM p13bc_7s_events ORDER BY seq_id ASC"
            ).fetchall()
        except sqlite3.Error as exc:
            return {"status": "FAIL", "events_checked": 0, "immutability_triggers_verified": False, "reason": f"sqlite_error:{exc}"}
        finally:
            if con is not None:
                con.close()

        expected_prev = "GENESIS_PHASE13BC_7SLEEVE"
        for seq_id, ev_id, sid, etype, bar_ts, rec_u, pjson, prev_h, rec_h in rows:
            if prev_h != expected_prev:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            if self._compute_hash(prev_h, ev_id, sid, etype, bar_ts, rec_u, pjson) != rec_h:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            expected_prev = rec_h
        return {
            "status": "PASS" if triggers_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": triggers_ok,
            "tip_hash": expected_prev,
        }


def _filter_closed_bars(df: pd.DataFrame, bar_delta: pd.Timedelta, now_ts: pd.Timestamp) -> pd.DataFrame:
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame()
    d = df.copy()
    ts = pd.to_datetime(d["timestamp"], utc=True)
    d = d.loc[(ts + bar_delta) <= now_ts].sort_values("timestamp").reset_index(drop=True)
    return d


def _build_live_merged_14perp_universe(cfg: AppConfig, now_dt: datetime) -> dict[str, Any]:
    """Assemble strictly confirmed closed-bar live universe combining 14-coin OKX perpetuals + 7-coin spot + 3-coin 4H swaps + causal daily regime."""
    now_ts = pd.Timestamp(now_dt)
    tradelab_spot = {s: _filter_closed_bars(load_phase13a_spot_1d_merged(cfg, s), pd.Timedelta(days=1), now_ts) for s in TRADELAB_BASKET_ASSETS}
    okx_4h = {s: _filter_closed_bars(load_live_ohlcv_merged(cfg, s, "swap", "4h"), pd.Timedelta(hours=4), now_ts) for s in CORE_3_SYMBOLS}
    okx_1d = {s: _filter_closed_bars(load_live_ohlcv_merged(cfg, s, "swap", "1d"), pd.Timedelta(days=1), now_ts) for s in CORE_3_SYMBOLS}
    okx_1h = {s: _filter_closed_bars(load_live_ohlcv_merged(cfg, s, "swap", "1h"), pd.Timedelta(hours=1), now_ts) for s in CORE_3_SYMBOLS}
    okx_15m = {s: _filter_closed_bars(load_live_ohlcv_merged(cfg, s, "swap", "15m"), pd.Timedelta(minutes=15), now_ts) for s in CORE_3_SYMBOLS}

    # All 14 perpetuals stitched with strictly closed live OKX 1D OHLCV & settled funding!
    perp_14_1d = {s: _filter_closed_bars(load_14perp_ohlcv_1d_merged(cfg, s, now_utc=now_dt), pd.Timedelta(days=1), now_ts) for s in ALL_14_PERP_SYMBOLS}
    perp_14_fund = {s: load_14perp_funding_merged(cfg, s, now_utc=now_dt) for s in ALL_14_PERP_SYMBOLS}
    det_reg, stat_reg = _compute_daily_regime_series_live(cfg, now_ts)

    return {
        "tradelab_spot_1d": tradelab_spot,
        "okx_swap_4h": okx_4h,
        "okx_swap_1d": okx_1d,
        "okx_swap_1h": okx_1h,
        "okx_swap_15m": okx_15m,
        "binance_swap_15m": {},
        "funding_8h": perp_14_fund,  # Complete 14-coin settled 8h funding (Binance hist + OKX live)
        "perp_1d": perp_14_1d,       # Complete 14-coin confirmed 1D perp OHLCV (Binance hist + OKX live)
        "bybit_oi_4h": {},
        "bybit_oi_1d": {},
        "delisted_spot_1d": {},
        "det_regime": det_reg,
        "stat_regime": stat_reg,
    }


def _compute_7sleeve_daily_panel(
    live_universe: dict[str, Any],
    cp: ExecutionCostProfile,
    *,
    eval_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Compute EXACT 7-sleeve daily returns & active exposures matching `portfolio_and_wf.py` 100%,
    rolling dynamically past 2026-12-14 as new confirmed daily UTC bars close."""
    ch_10k = run_all_phase13b_challengers(
        live_universe,
        cp=cp,
        stress=StressConfig(cost_mult=1.0),
        initial_capital=10_000.0,
        include_survivorship_delisted_check=False,
        eval_end=eval_end,
        only_strategy_ids=set(SEVEN_SLEEVE_IDS),
    )
    bm_10k = build_benchmark_and_phase13a_comparators(
        live_universe,
        cp=cp,
        stress=StressConfig(cost_mult=1.0),
        initial_capital=10_000.0,
        eval_end=eval_end,
    )
    all_sleeves = {**bm_10k, **ch_10k}
    base_idx = pd.DatetimeIndex(
        pd.to_datetime(all_sleeves["P13B_BENCH_CASH_ZERO"]["equity_df"]["timestamp"], utc=True).dt.normalize()
    ).sort_values()

    ret_df = pd.DataFrame({sid: _daily_returns_from_sim(all_sleeves[sid], base_idx) for sid in SEVEN_SLEEVE_IDS}, index=base_idx)
    exp_df = pd.DataFrame(
        {
            sid: (
                all_sleeves[sid]["exposure_series"].reindex(base_idx).fillna(0.0).clip(0.0, 1.0)
                if all_sleeves[sid].get("exposure_series") is not None
                else pd.Series(0.5, index=base_idx)
            )
            for sid in SEVEN_SLEEVE_IDS
        },
        index=base_idx,
    )
    det_reg = live_universe["det_regime"].copy()
    det_reg.index = pd.DatetimeIndex(pd.to_datetime(det_reg.index, utc=True)).normalize()
    det_reg = det_reg[~det_reg.index.duplicated(keep="last")].reindex(base_idx).ffill().fillna("UNKNOWN")
    return ret_df, exp_df, det_reg


def _compute_target_weights_for_day(
    mode: str,
    dt: pd.Timestamp,
    ret_df: pd.DataFrame,
    det_reg: pd.Series,
    prev_rp_weights: dict[str, float] | None,
) -> dict[str, float]:
    """Compute exact causal target weights decided at close of day `dt` (matching `portfolio_and_wf.py`!)."""
    n_sl = len(SEVEN_SLEEVE_IDS)
    if mode == "EQUAL_WEIGHT":
        return {sid: round(1.0 / n_sl, 6) for sid in SEVEN_SLEEVE_IDS}

    sub_r = ret_df.loc[:dt].tail(60)
    if mode == "VOL_TARGET":
        ew_r = sub_r.mean(axis=1)
        ew_vol = float(ew_r.std() * np.sqrt(365.0)) if len(ew_r) >= 20 else 0.24
        sc = float(np.clip(0.12 / max(ew_vol, 0.06), 0.20, 1.0)) if np.isfinite(ew_vol) else 0.50
        return {sid: round(sc / n_sl, 6) for sid in SEVEN_SLEEVE_IDS}

    if mode == "RISK_PARITY":
        if prev_rp_weights and dt.weekday() != 0:
            return dict(prev_rp_weights)
        if len(sub_r) < 20:
            return {sid: round(1.0 / n_sl, 6) for sid in SEVEN_SLEEVE_IDS}
        vols = (sub_r.std() * np.sqrt(365.0)).clip(lower=0.05)
        inv_v = 1.0 / vols
        w_s = inv_v / float(inv_v.sum())
        return {sid: round(float(w_s[sid]), 6) for sid in SEVEN_SLEEVE_IDS}

    # REGIME_DEPENDENT
    r_lbl = str(det_reg.loc[dt]) if dt in det_reg.index else "UNKNOWN"
    alloc = REGIME_DEPENDENT_MAP.get(r_lbl, {})
    return {sid: round(float(alloc.get(sid, 0.0)), 6) for sid in SEVEN_SLEEVE_IDS}


def _init_7sleeve_state(spec: dict[str, Any]) -> dict[str, Any]:
    cap = float(spec["isolated_capital_usdt"])
    return {
        "strategy_id": spec["strategy_id"],
        "initial_capital_usdt": cap,
        "equity_usdt": cap,
        "peak_equity_usdt": cap,
        "max_drawdown_pct": 0.0,
        "active_weights": {sid: 0.0 for sid in SEVEN_SLEEVE_IDS},
        "pending_next_day_weights": {sid: 0.0 for sid in SEVEN_SLEEVE_IDS},
        "last_rp_weights": None,
        "last_confirmed_14perp_closes": {},
        "cumulative_rebal_fees_usdt": 0.0,
        "cumulative_rebal_slippage_usdt": 0.0,
        "cumulative_traded_notional_usdt": 0.0,
        "realized_net_pnl_usdt": 0.0,
        "unrealized_net_pnl_usdt": 0.0,
        "total_mtm_pnl_usdt": 0.0,
        "mtm_equity_usdt": cap,
        "settled_daily_cycles": 0,
        "rebalance_count": 0,
        "last_processed_bar_close_utc": None,
        "last_signal_snapshot": None,
        "fail_closed_reason": None,
    }


def run_phase13bc_7sleeve_live_cycle(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
    cost_profile: ExecutionCostProfile | None = None,
    sleeve_panel_override: tuple[pd.DataFrame, pd.DataFrame, pd.Series] | None = None,
    live_14perp_prices_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute one idempotent, strictly isolated live paper cycle for ALL 5x 7-Sleeve portfolios."""
    assert_safety_contract()
    cfg = cfg or load_config()
    cp = cost_profile or ExecutionCostProfile()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_ts = pd.Timestamp(now_dt)

    p13bc_dir = assert_workspace_path(cfg.artifacts_dir / "phase13bc")
    prereg = ensure_7sleeve_preregistration(p13bc_dir)
    ledger = Phase13BCSevenSleeveLedger(p13bc_dir, read_only=False)

    # Check 14-coin OKX perpetual live coverage & latest confirmed UTC day!
    if live_14perp_prices_override is not None:
        live_14_px = dict(live_14perp_prices_override)
        parity_info = {"status": "PASS_OVERRIDE", "covered_count": len(live_14_px), "total_instruments": 14, "previously_missing_7_covered": True}
    else:
        parity_info = audit_14perp_historical_to_live_parity(cfg, now_utc=now_dt)
        raw_14 = load_14perp_live_swap_prices(cfg, ALL_14_PERP_SYMBOLS, now_utc=now_dt)
        live_14_px = {s: float(v["price"]) for s, v in raw_14.items() if v.get("price")}

    # Determine latest confirmed daily bar across ALL 14 perpetuals cleanly BEFORE running heavy 7-sleeve engine!
    if sleeve_panel_override is not None:
        ret_df, exp_df, det_reg = sleeve_panel_override
        latest_bar_open = ret_df.index[-1]
        panel_computed = True
    else:
        # Check minimum latest confirmed 1D bar across ALL 14 perpetuals (never rely solely on BTC!)
        all_14_latest: list[pd.Timestamp] = []
        for sym_chk in ALL_14_PERP_SYMBOLS:
            df_chk = load_14perp_ohlcv_1d_merged(cfg, sym_chk, now_utc=now_dt)
            if not df_chk.empty:
                all_14_latest.append(pd.Timestamp(df_chk["timestamp"].iloc[-1]).normalize())
        latest_bar_open = min(all_14_latest) if len(all_14_latest) == 14 else None

        # Check if ANY of the 5 portfolios needs a new daily bar processed!
        need_daily = False
        if latest_bar_open is not None:
            latest_bc_iso = (latest_bar_open + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            for spec in prereg["strategies"]:
                st_cur = ledger.load_state(spec["strategy_id"])
                if st_cur is None or str(st_cur.get("last_processed_bar_close_utc") or "") < latest_bc_iso:
                    need_daily = True
                    break
        if need_daily and latest_bar_open is not None and parity_info.get("covered_count", 0) == 14:
            live_uni = _build_live_merged_14perp_universe(cfg, now_dt)
            # `dyn_eval_end` is the EXACT confirmed UTC bar-close boundary (`now_ts.normalize()`, e.g. 2026-12-14T00:00Z
            # on Dec 14, 2026-12-16T00:00Z on Dec 16), ensuring ALL 7 sleeves (including Trade-Lab 1D, Bull Quattro 4H,
            # Bear Donchian 4H, Vol Breakout 4H, and all 14-Perp 1D sleeves) include 100% of bars closing <= cutoff
            # with ZERO 1-day Trade-Lab lag and ZERO 20-hour 4H bar truncation!
            dyn_eval_end = now_ts.normalize()
            ret_df, exp_df, det_reg = _compute_7sleeve_daily_panel(live_uni, cp, eval_end=dyn_eval_end)
            # Belt-and-suspenders: drop any bar whose close > now_ts
            ret_df = ret_df.loc[(ret_df.index + pd.Timedelta(days=1)) <= now_ts]
            exp_df = exp_df.reindex(ret_df.index).fillna(0.0)
            det_reg = det_reg.reindex(ret_df.index).ffill().fillna("UNKNOWN")
            latest_bar_open = ret_df.index[-1] if not ret_df.empty else None
            panel_computed = not ret_df.empty
        else:
            ret_df = exp_df = det_reg = None
            panel_computed = False

    rebal_one_side = _round_trip_one_side_rate(cp, is_spot=False)
    fee_share = cp.perp_taker_fee / max(rebal_one_side, 1e-12)

    strategies_out: list[dict[str, Any]] = []
    all_emitted: list[dict[str, Any]] = []

    for spec in prereg["strategies"]:
        sid = spec["strategy_id"]
        state = ledger.load_state(sid) or _init_7sleeve_state(spec)
        pending_events: list[dict[str, Any]] = []

        if parity_info.get("covered_count", 0) < 14 or latest_bar_open is None:
            state["fail_closed_reason"] = f"FAIL_CLOSED_INCOMPLETE_14PERP_LIVE_DATA:{parity_info.get('covered_count', 0)}/14"
            ledger.commit_events_and_state(sid, [], state)
        else:
            latest_bar_close = latest_bar_open + pd.Timedelta(days=1)
            if (now_ts - latest_bar_close).total_seconds() > 48 * 3600:
                state["fail_closed_reason"] = f"FAIL_CLOSED_STALE_14PERP_1D_BAR:{latest_bar_close.isoformat()}"
                ledger.commit_events_and_state(sid, [], state)
            else:
                state["fail_closed_reason"] = None
                last_done_raw = state.get("last_processed_bar_close_utc")
                is_inception = last_done_raw is None
                bars_to_run: list[pd.Timestamp] = []
                if panel_computed and ret_df is not None:
                    if is_inception:
                        bars_to_run = [latest_bar_open]
                    else:
                        ld = pd.Timestamp(last_done_raw)
                        if ld.tzinfo is None:
                            ld = ld.tz_localize("UTC")
                        bars_to_run = [t for t in ret_df.index if (t + pd.Timedelta(days=1)) > ld]

                for bar_open in bars_to_run:
                    bar_close = bar_open + pd.Timedelta(days=1)
                    bc_iso = bar_close.strftime("%Y-%m-%dT%H:%M:%SZ")
                    nxt_iso = (bar_close + pd.Timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    reg_lbl = str(det_reg.loc[bar_open]) if (det_reg is not None and bar_open in det_reg.index) else "UNKNOWN"

                    # Compute exact causal target weights decided at close of `bar_open` (to apply next day!)
                    next_w_map = _compute_target_weights_for_day(
                        spec["allocator_mode"], bar_open, ret_df, det_reg, state.get("last_rp_weights")
                    )
                    if spec["allocator_mode"] == "RISK_PARITY":
                        state["last_rp_weights"] = dict(next_w_map)

                    if is_inception:
                        # Inception: record initial frozen target allocation without retroactive day-0 PnL
                        state["active_weights"] = {k: 0.0 for k in SEVEN_SLEEVE_IDS}
                        state["pending_next_day_weights"] = next_w_map
                        act_lbl = "NO_ACTION"
                    else:
                        # Apply strictly causal prior-day target weights (`pending_next_day_weights`) to `bar_open` returns!
                        cw_map = dict(state.get("pending_next_day_weights") or {k: 0.0 for k in SEVEN_SLEEVE_IDS})
                        cw = np.array([float(cw_map.get(k, 0.0)) for k in SEVEN_SLEEVE_IDS], dtype=np.float64)
                        # Cap gross <= 1.0x
                        w_sum = float(np.sum(np.abs(cw)))
                        if w_sum > 1.0:
                            cw = cw / w_sum
                        # Drawdown throttle if enabled
                        if spec.get("dd_throttle"):
                            dd_cur = (float(state["peak_equity_usdt"]) - float(state["equity_usdt"])) / max(float(state["peak_equity_usdt"]), 1e-9)
                            if dd_cur >= 0.14:
                                cw = cw * 0.25
                            elif dd_cur >= 0.08:
                                cw = cw * 0.50

                        prev_w = np.array([float((state.get("active_weights") or {}).get(k, 0.0)) for k in SEVEN_SLEEVE_IDS], dtype=np.float64)
                        rv = ret_df.loc[bar_open, list(SEVEN_SLEEVE_IDS)].to_numpy(dtype=np.float64)
                        ev = exp_df.loc[bar_open, list(SEVEN_SLEEVE_IDS)].to_numpy(dtype=np.float64)

                        eff_turn = float(np.dot(np.abs(cw - prev_w), np.maximum(ev, 0.25)))
                        eq_now = float(state["equity_usdt"])
                        notional = eff_turn * eq_now
                        tx = notional * rebal_one_side
                        fc = tx * fee_share
                        sc = tx - fc
                        port_ret = float(np.dot(cw, rv))
                        eq_next = max(0.0, eq_now * (1.0 + port_ret) - tx)
                        day_net_pnl = round(eq_next - eq_now, 4)

                        state["equity_usdt"] = round(eq_next, 4)
                        state["peak_equity_usdt"] = round(max(float(state["peak_equity_usdt"]), eq_next), 4)
                        dd_pct = ((state["peak_equity_usdt"] - eq_next) / max(state["peak_equity_usdt"], 1e-9)) * 100.0
                        state["max_drawdown_pct"] = round(max(float(state["max_drawdown_pct"]), dd_pct), 4)
                        state["cumulative_rebal_fees_usdt"] = round(float(state["cumulative_rebal_fees_usdt"]) + fc, 4)
                        state["cumulative_rebal_slippage_usdt"] = round(float(state["cumulative_rebal_slippage_usdt"]) + sc, 4)
                        state["cumulative_traded_notional_usdt"] = round(float(state["cumulative_traded_notional_usdt"]) + notional, 2)
                        state["realized_net_pnl_usdt"] = round(eq_next - float(state["initial_capital_usdt"]), 4)
                        state["unrealized_net_pnl_usdt"] = 0.0
                        state["total_mtm_pnl_usdt"] = state["realized_net_pnl_usdt"]
                        state["mtm_equity_usdt"] = eq_next
                        state["settled_daily_cycles"] = int(state["settled_daily_cycles"]) + 1
                        state["active_weights"] = {k: round(float(v), 6) for k, v in zip(SEVEN_SLEEVE_IDS, cw)}
                        state["pending_next_day_weights"] = next_w_map

                        # Emit explicit per-day settlement event so multi-window monitors compute exact rolling WR/PF/costs/PnL!
                        pending_events.append(
                            {
                                "event_id": f"{sid}:SETTLE:{bc_iso}",
                                "strategy_id": sid,
                                "event_type": "DAILY_SETTLEMENT",
                                "bar_close_utc": bc_iso,
                                "payload": {
                                    "market_regime": reg_lbl,
                                    "active_weights": state["active_weights"],
                                    "gross_weight_x": round(float(np.sum(np.abs(cw))), 4),
                                    "effective_turnover": round(eff_turn, 4),
                                    "daily_return_pct": round(port_ret * 100.0, 4),
                                    "net_pnl_usdt": day_net_pnl,
                                    "fee_usdt": round(fc, 4),
                                    "slippage_usdt": round(sc, 4),
                                    "total_friction_usdt": round(tx, 4),
                                    "funding_pnl_usdt": 0.0,  # Already embedded in net sleeve daily returns
                                    "pre_equity_usdt": round(eq_now, 4),
                                    "post_equity_usdt": round(eq_next, 4),
                                },
                                "emit_alert": False,
                            }
                        )

                        changed = eff_turn > 0.05
                        if changed:
                            state["rebalance_count"] = int(state["rebalance_count"]) + 1
                            act_lbl = "REBALANCED"
                            pending_events.append(
                                {
                                    "event_id": f"{sid}:REBAL:{bc_iso}",
                                    "strategy_id": sid,
                                    "event_type": "PORTFOLIO_REBALANCED",
                                    "bar_close_utc": bc_iso,
                                    "payload": {
                                        "market_regime": reg_lbl,
                                        "active_weights": state["active_weights"],
                                        "gross_weight_x": round(float(np.sum(np.abs(cw))), 4),
                                        "effective_turnover": round(eff_turn, 4),
                                        "tx_cost_usdt": round(tx, 4),
                                        "daily_return_pct": round(port_ret * 100.0, 4),
                                        "net_pnl_usdt": day_net_pnl,
                                        "post_equity_usdt": eq_next,
                                    },
                                    "emit_alert": False,  # Routine rebalance -> MEDIUM digest (no noisy spam!)
                                }
                            )
                        else:
                            act_lbl = "HOLD_ALLOCATION"

                    snap = {
                        "bar_open_utc": bar_open.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "bar_close_utc": bc_iso,
                        "next_bar_close_utc": nxt_iso,
                        "native_timeframe": "1d",
                        "market_regime": reg_lbl,
                        "active_sleeve_weights": state["active_weights"],
                        "next_day_target_sleeve_weights": state["pending_next_day_weights"],
                        "gross_target_weight_x": round(sum(abs(v) for v in state["pending_next_day_weights"].values()), 4),
                        "action": act_lbl,
                    }
                    pending_events.append(
                        {
                            "event_id": f"{sid}:SIGNAL:{bc_iso}",
                            "strategy_id": sid,
                            "event_type": "DAILY_ALLOCATION_FROZEN",
                            "bar_close_utc": bc_iso,
                            "payload": snap,
                            "emit_alert": False,
                        }
                    )
                    state["last_signal_snapshot"] = snap
                    state["last_processed_bar_close_utc"] = bc_iso

                # Ensure exact realized + unrealized == total_mtm identity on every cycle
                state["mtm_equity_usdt"] = round(float(state["equity_usdt"]), 4)
                state["total_mtm_pnl_usdt"] = round(state["mtm_equity_usdt"] - float(state["initial_capital_usdt"]), 4)
                state["unrealized_net_pnl_usdt"] = round(state["total_mtm_pnl_usdt"] - float(state["realized_net_pnl_usdt"]), 4)
                em = ledger.commit_events_and_state(sid, pending_events, state)
                all_emitted.extend(em)

        active_sleeves_cnt = sum(1 for v in (state.get("active_weights") or {}).values() if abs(float(v)) > 1e-4)
        strategies_out.append(
            {
                "strategy_id": sid,
                "display_name_zh": spec["display_name_zh"],
                "display_name_en": spec["display_name_en"],
                "signal_origin": spec["signal_origin"],
                "backtest_to_live_parity": spec["backtest_to_live_parity"],
                "native_timeframe": "1d",
                "isolated_capital_usdt": float(spec["isolated_capital_usdt"]),
                "max_exposure_x": float(spec["max_exposure_x"]),
                "realized_net_pnl_usdt": round(float(state["realized_net_pnl_usdt"]), 4),
                "unrealized_net_pnl_usdt": round(float(state["unrealized_net_pnl_usdt"]), 4),
                "total_mtm_pnl_usdt": round(float(state["total_mtm_pnl_usdt"]), 4),
                "mtm_equity_usdt": round(float(state["mtm_equity_usdt"]), 4),
                "mtm_roi_pct": round((float(state["total_mtm_pnl_usdt"]) / float(spec["isolated_capital_usdt"])) * 100.0, 2),
                "max_drawdown_pct": round(float(state["max_drawdown_pct"]), 2),
                "cumulative_fees_usdt": round(float(state.get("cumulative_rebal_fees_usdt", 0.0)), 4),
                "cumulative_slippage_usdt": round(float(state.get("cumulative_rebal_slippage_usdt", 0.0)), 4),
                "cumulative_funding_pnl_usdt": 0.0,
                "open_positions": active_sleeves_cnt,
                "settled_trades": int(state.get("settled_daily_cycles", 0)),
                "rebalance_count": int(state.get("rebalance_count", 0)),
                "prospective_sample_progress": f"{int(state.get('settled_daily_cycles', 0))}/30",
                "last_processed_bar_close_utc": state.get("last_processed_bar_close_utc"),
                "latest_signal": state.get("last_signal_snapshot"),
                "fail_closed_reason": state.get("fail_closed_reason"),
                "historical_backtest_reference": spec.get("historical_backtest_reference"),
                "prospective_validation_status": "PROSPECTIVE_OBSERVING_INSUFFICIENT_SAMPLE",
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
                "operation_mode": "PAPER_RESEARCH_ONLY",
            }
        )

    integrity = ledger.verify_integrity()
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    fc_list = [s["strategy_id"] for s in strategies_out if s.get("fail_closed_reason")]
    status_doc = {
        "phase": "PHASE_13BC_7SLEEVE_14PERP_LIVE_PORTFOLIOS_STATUS",
        "status": "OK" if (integrity["status"] == "PASS" and not fc_list) else "DEGRADED_FAIL_CLOSED",
        "updated_at_utc": now_iso,
        "updated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "preregistration_sha256": prereg.get("preregistration_sha256"),
        "ledger_integrity": integrity,
        "marketdata_14perp_parity": {
            "status": parity_info.get("status"),
            "covered_count": parity_info.get("covered_count"),
            "total_instruments": parity_info.get("total_instruments"),
            "previously_missing_7_covered": parity_info.get("previously_missing_7_covered"),
        },
        "zero_proxy_guarantee": "All 5 portfolios execute true 7-sleeve / 14-coin perpetual formulas in isolated 10,000 USDT / 1x paper accounts.",
        "strategies_count": len(strategies_out),
        "strategies": strategies_out,
    }
    _atomic_write_json(p13bc_dir / "phase13bc_7sleeve_live_status.json", status_doc)
    return status_doc
