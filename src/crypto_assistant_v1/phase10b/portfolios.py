"""Phase 10B Section 3: Capital-Constrained Isolated Paper Portfolios & Append-Only Ledger.

Implements:
1. Preregistered Phase 10B protocol seal (`artifacts/phase10b/phase10b_preregistration.json`) with SHA-256
   separating `HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS` (`frozen_at_utc < sealed_at_utc`) from
   `STRICTLY_PROSPECTIVE_LIVE_PAPER` (`frozen_at_utc >= sealed_at_utc`).
2. Isolated capital-constrained paper portfolios across:
   - Primary Validation Baseline (1x): 10,000 USDT, 30,000 USDT, 100,000 USDT.
   - Separately Preregistered Hypothetical Leveraged Research Scenarios (2x, 3x): 10k, 30k, 100k USDT.
3. Strict enforcement of:
   - No overlapping positions on the same instrument within each portfolio.
   - No capital over-allocation (equal 1/3 instrument slot cap + causal free-margin floor).
   - No retrospective signal selection and no future information leakage.
   - Deterministic admission and rejection with full reason logging.
   - Exact OKX contract-tier MMR & isolated liquidation-risk accounting for leveraged scenarios.
   - Exact algebraic cost-decomposition identity (gross - spread - slippage - latency - fees + funding === net).
   - Strictly causal minute-by-minute MTM equity curve & drawdown (zero `.bfill()`, zero end-of-grid cliff).
4. Append-only, trigger-protected, SHA-256 hash-chained SQLite ledger (`artifacts/phase10b/capital_constrained_portfolios.db`)
   for live strictly-prospective admissions, settlements, and cycle snapshots.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.margin import (
    check_liquidation_triggered,
    compute_isolated_liquidation_price,
    lookup_position_tier,
)
from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.phase10b.execution_realism import (
    EXECUTION_LATENCY_SECONDS,
    STOP_OR_LIQ_EXIT_STRESS_MULT,
    ObservableMarketEvidence,
    simulate_order_execution,
)
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

MAX_SLOTS_PER_PORTFOLIO = 3  # 1 slot each for BTC, ETH, SOL
MIN_ORDER_NOTIONAL_USDT = 100.0
LIQUIDATION_PROXIMITY_WARNING_PCT = 5.0


@dataclass(frozen=True)
class PortfolioConfig:
    portfolio_id: str
    initial_capital_usdt: float
    leverage: float
    role: str  # "PRIMARY_VALIDATION_BASELINE_1X" | "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO"
    max_slots: int = MAX_SLOTS_PER_PORTFOLIO


PREREGISTERED_PORTFOLIO_CONFIGS: tuple[PortfolioConfig, ...] = (
    # Primary validation baseline: 1x exposure
    PortfolioConfig("PORTFOLIO_10K_1X", 10_000.0, 1.0, "PRIMARY_VALIDATION_BASELINE_1X"),
    PortfolioConfig("PORTFOLIO_30K_1X", 30_000.0, 1.0, "PRIMARY_VALIDATION_BASELINE_1X"),
    PortfolioConfig("PORTFOLIO_100K_1X", 100_000.0, 1.0, "PRIMARY_VALIDATION_BASELINE_1X"),
    # Separately preregistered hypothetical leveraged research scenarios: 2x & 3x
    PortfolioConfig("PORTFOLIO_10K_2X", 10_000.0, 2.0, "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO"),
    PortfolioConfig("PORTFOLIO_30K_2X", 30_000.0, 2.0, "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO"),
    PortfolioConfig("PORTFOLIO_100K_2X", 100_000.0, 2.0, "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO"),
    PortfolioConfig("PORTFOLIO_10K_3X", 10_000.0, 3.0, "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO"),
    PortfolioConfig("PORTFOLIO_30K_3X", 30_000.0, 3.0, "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO"),
    PortfolioConfig("PORTFOLIO_100K_3X", 100_000.0, 3.0, "PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO"),
)

PRIMARY_1X_PORTFOLIO_CONFIGS: tuple[PortfolioConfig, ...] = tuple(
    p for p in PREREGISTERED_PORTFOLIO_CONFIGS if p.leverage == 1.0
)

# Deterministic cross-cohort priority (alphabetical cohort letter — zero retrospective ranking!)
STRATEGY_PRIORITY_ORDER: dict[str, int] = {
    "V1_LONG": 1,
    "V1_SHORT": 2,
    "V1_12H_SHORT": 3,
    "COHORT_A_SHORT_SQUEEZE_CONT": 10,
    "COHORT_B_SHORT_SQUEEZE_EXHAUST": 11,
    "COHORT_C_LONG_LIQ_CASCADE_EXHAUST": 12,
    "COHORT_D_SPOT_PERP_DIVERGENCE": 13,
    "COHORT_E_BREAKOUT_RETEST": 14,
    "COHORT_F_RESISTANCE_REJECTION": 15,
    "COHORT_G_PERSISTENT_OB_IMBALANCE": 16,
    "COHORT_H_LIQ_WALL_ABSORB_CANCEL": 17,
}

HORIZON_PRIORITY_ORDER: dict[str, int] = {
    "15m": 1,
    "1h": 2,
    "4h": 3,
    "8h": 4,
    "12h": 5,
    "24h": 6,
}


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _canonical_hash(payload: dict[str, Any], prev_hash: str) -> str:
    raw = json.dumps({"prev_hash": prev_hash, "payload": payload}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def create_phase10b_preregistration(
    cfg: AppConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Seal Phase 10B capital-constrained portfolio & execution protocol BEFORE live prospective admission."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase10b")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "phase10b_preregistration.json"
    if target.is_file() and not overwrite:
        return json.loads(target.read_text(encoding="utf-8"))

    now_iso = utc_now_iso()
    body = {
        "protocol_version": "CRYPTO_ASSISTANT_V1_PHASE10B_CAPITAL_CONSTRAINED_PREREG_V1",
        "sealed_at_utc": now_iso,
        "sealed_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "primary_validation_baseline_leverage": 1.0,
        "hypothetical_leveraged_research_leverages": [2.0, 3.0],
        "capital_tiers_usdt": [10_000.0, 30_000.0, 100_000.0],
        "portfolios": [
            {
                "portfolio_id": p.portfolio_id,
                "initial_capital_usdt": p.initial_capital_usdt,
                "leverage": p.leverage,
                "role": p.role,
                "max_slots": p.max_slots,
                "slot_margin_cap_fraction": round(1.0 / p.max_slots, 6),
                "max_gross_exposure_usdt": p.initial_capital_usdt * p.leverage,
            }
            for p in PREREGISTERED_PORTFOLIO_CONFIGS
        ],
        "admission_and_anti_leakage_rules": {
            "same_instrument_overlap_prohibited": True,
            "capital_over_allocation_prohibited": True,
            "retrospective_signal_selection_prohibited": True,
            "future_information_leakage_prohibited": True,
            "deterministic_tie_breaking": "(frozen_at_utc ASC, strategy_priority ASC, horizon_priority ASC, signal_id ASC)",
            "min_order_notional_usdt": MIN_ORDER_NOTIONAL_USDT,
            "free_margin_rule": "max(0, cash_equity - locked_margin + min(0, causal_unrealized_pnl))",
            "slot_margin_rule": "min(initial_capital / 3, max(0, cash_equity) / 3, free_margin)",
            "execution_latency_seconds": EXECUTION_LATENCY_SECONDS,
            "stop_or_liq_exit_stress_mult": STOP_OR_LIQ_EXIT_STRESS_MULT,
            "intrabar_exit_priority": ["LIQUIDATION", "STOP_LOSS", "TAKE_PROFIT", "HORIZON_EXPIRED"],
            "replay_vs_prospective_boundary": "frozen_at_utc < sealed_at_utc => HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS; >= sealed_at_utc => STRICTLY_PROSPECTIVE_LIVE_PAPER",
        },
        "governance_rules": {
            "engineering_pass_is_never_profitability_pass": True,
            "retrospective_best_config_selection_prohibited": True,
            "minimum_n_eff_for_provisional_inference": 30,
            "minimum_n_eff_for_cohort_decision_floor": {"15m_1h_4h": 60, "12h_24h": 45},
        },
    }
    proto_sha = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    body["protocol_sha256"] = proto_sha
    _atomic_write_json(target, body)
    return body


@dataclass
class NormalizedSignal:
    signal_id: str
    source_ledger: str  # "V1_PAPER" | "PHASE10_COHORTS"
    strategy_id: str
    symbol: str
    horizon: str
    side: str  # "LONG" | "SHORT"
    frozen_at_utc: str
    resolve_after_utc: str
    reference_price: float
    invalidation_price: float
    take_profit_price: float
    expected_net_return: float
    calibrated_prob: float | None = None
    execution_mode_tag: str = "HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS"
    raw_ledger_settled: bool = False
    raw_ledger_net_pnl_per_10k: float | None = None


def _causal_mark_price(
    bars_1m: pd.DataFrame,
    at_ts: pd.Timestamp,
    entry_causal_bar_ts: pd.Timestamp,
    fallback_price: float,
) -> float:
    """Strictly causal 1m close at or before `at_ts`, never using a bar closed before `entry_causal_bar_ts`."""
    if bars_1m.empty:
        return float(fallback_price)
    eligible = bars_1m[(bars_1m["bar_close"] >= entry_causal_bar_ts) & (bars_1m["bar_close"] <= at_ts)]
    if eligible.empty:
        return float(fallback_price)
    px = float(eligible["close"].iloc[-1])
    return px if (np.isfinite(px) and px > 0) else float(fallback_price)


def _simulate_single_position_path(
    sig: NormalizedSignal,
    entry_fill_px: float,
    filled_notional: float,
    locked_margin: float,
    leverage: float,
    mmr: float,
    liq_fee_rate: float,
    evidence: ObservableMarketEvidence,
    as_of_ts: pd.Timestamp,
) -> dict[str, Any]:
    """Simulate exact minute-by-minute causal path (8h funding + Liq -> SL -> TP -> Horizon Expiry)."""
    f_ts = pd.Timestamp(to_utc(sig.frozen_at_utc))
    r_ts = pd.Timestamp(to_utc(sig.resolve_after_utc))
    entry_exec_ts = f_ts + pd.Timedelta(seconds=EXECUTION_LATENCY_SECONDS)
    bars = evidence.bars_1m.get(sig.symbol, pd.DataFrame())
    end_scan = min(r_ts, as_of_ts)

    # Dynamic liquidation tracking (funding updates shift isolated liquidation price!)
    cur_liq_px = (
        compute_isolated_liquidation_price(sig.side, entry_fill_px, leverage, mmr, liq_fee_rate, 0.0)
        if leverage > 1.0
        else 0.0
    )
    initial_liq_px = cur_liq_px
    initial_liq_dist_pct = (
        round(abs(entry_fill_px - initial_liq_px) / max(entry_fill_px, 1e-9) * 100.0, 3)
        if initial_liq_px > 0
        else None
    )
    min_liq_buffer_pct: float | None = initial_liq_dist_pct
    margin_warning_triggered = False

    win = pd.DataFrame()
    if not bars.empty:
        win = bars[(bars["timestamp"] >= entry_exec_ts.ceil("min")) & (bars["bar_close"] <= end_scan)]

    exit_reason: str | None = None
    exit_ref_px: float | None = None
    actual_exit_ts: pd.Timestamp = as_of_ts
    is_settled = False

    # Pre-enumerate 8h boundaries inside (entry_exec_ts, end_scan]
    first_b = entry_exec_ts.floor("8h") + pd.Timedelta(hours=8)
    next_b = first_b
    accrued_funding = 0.0

    qty_base_local = filled_notional / max(entry_fill_px, 1e-12)
    for row in win.itertuples(index=False):
        b_close = pd.Timestamp(row.bar_close)
        # Apply any 8h funding boundary crossed up to this bar close before checking liquidation
        while next_b <= b_close:
            f_step = evidence.compute_funding_cashflows_in_window(
                sig.symbol,
                sig.side,
                filled_notional,
                next_b - pd.Timedelta(seconds=1),
                next_b,
                qty_base=qty_base_local,
                fallback_price=entry_fill_px,
            )
            accrued_funding += float(f_step["funding_pnl_usdt"])
            if leverage > 1.0:
                cur_liq_px = compute_isolated_liquidation_price(
                    sig.side,
                    entry_fill_px,
                    leverage,
                    mmr,
                    liq_fee_rate,
                    accrued_funding / max(filled_notional, 1e-9),
                )
            next_b = next_b + pd.Timedelta(hours=8)

        b_open = float(row.open)
        b_high = float(row.high)
        b_low = float(row.low)

        # Track minimum liquidation buffer on leveraged positions
        if cur_liq_px > 0:
            buf_pct = (
                ((b_low - cur_liq_px) / max(entry_fill_px, 1e-9) * 100.0)
                if sig.side == "LONG"
                else ((cur_liq_px - b_high) / max(entry_fill_px, 1e-9) * 100.0)
            )
            if min_liq_buffer_pct is None or buf_pct < min_liq_buffer_pct:
                min_liq_buffer_pct = round(max(0.0, buf_pct), 3)
            if buf_pct < LIQUIDATION_PROXIMITY_WARNING_PCT:
                margin_warning_triggered = True

        # 1. LIQUIDATION check (highest priority on leveraged scenarios)
        if leverage > 1.0 and check_liquidation_triggered(sig.side, b_high, b_low, cur_liq_px):
            exit_reason = "LIQUIDATED"
            exit_ref_px = min(b_open, cur_liq_px) if sig.side == "LONG" else max(b_open, cur_liq_px)
            actual_exit_ts = b_close
            is_settled = True
            min_liq_buffer_pct = 0.0
            margin_warning_triggered = True
            break

        # 2. STOP_LOSS check (conservative SL-before-TP)
        if sig.side == "LONG":
            if b_low <= sig.invalidation_price:
                exit_reason = "STOP_LOSS"
                exit_ref_px = min(b_open, sig.invalidation_price)
                actual_exit_ts = b_close
                is_settled = True
                break
            if b_high >= sig.take_profit_price:
                exit_reason = "TAKE_PROFIT"
                exit_ref_px = max(b_open, sig.take_profit_price)
                actual_exit_ts = b_close
                is_settled = True
                break
        else:
            if b_high >= sig.invalidation_price:
                exit_reason = "STOP_LOSS"
                exit_ref_px = max(b_open, sig.invalidation_price)
                actual_exit_ts = b_close
                is_settled = True
                break
            if b_low <= sig.take_profit_price:
                exit_reason = "TAKE_PROFIT"
                exit_ref_px = min(b_open, sig.take_profit_price)
                actual_exit_ts = b_close
                is_settled = True
                break

    # 3. HORIZON_EXPIRED check if not already exited and maturity reached with complete 1m bar evidence
    missing_path_flag: str | None = None
    if not is_settled and r_ts <= as_of_ts:
        if not bars.empty:
            cand = bars[bars["bar_close"] <= r_ts]
            max_gap = 60.0 if sig.horizon == "15m" else 120.0
            exp_bars = max(1, int((r_ts - entry_exec_ts.ceil("min")).total_seconds() // 60))
            if (
                not cand.empty
                and abs((r_ts - cand["bar_close"].iloc[-1]).total_seconds()) <= max_gap
                and len(win) >= max(1, int(exp_bars * 0.90))
            ):
                exit_reason = "HORIZON_EXPIRED"
                exit_ref_px = float(cand["close"].iloc[-1])
                actual_exit_ts = r_ts
                is_settled = True
            else:
                missing_path_flag = "MISSING_1M_PATH_DATA_AWAITING_SETTLEMENT"
        else:
            missing_path_flag = "MISSING_1M_PATH_DATA_AWAITING_SETTLEMENT"

    return {
        "is_settled": is_settled,
        "exit_reason": exit_reason,
        "exit_ref_px": exit_ref_px,
        "actual_exit_ts": actual_exit_ts,
        "initial_liq_px": round(initial_liq_px, 6) if initial_liq_px > 0 else None,
        "terminal_liq_px": round(cur_liq_px, 6) if cur_liq_px > 0 else None,
        "initial_liq_distance_pct": initial_liq_dist_pct,
        "min_liq_buffer_pct": min_liq_buffer_pct,
        "margin_warning_triggered": margin_warning_triggered,
        "missing_path_flag": missing_path_flag,
    }


def simulate_capital_constrained_portfolio(
    signals: list[NormalizedSignal],
    portfolio_cfg: PortfolioConfig,
    evidence: ObservableMarketEvidence,
    as_of_utc: datetime | pd.Timestamp | str | None = None,
    window_start_utc: datetime | pd.Timestamp | str | None = None,
    eval_start_utc: datetime | pd.Timestamp | str | None = None,
    locked_admissions: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically simulate an isolated capital-constrained paper portfolio with L2 costs, funding, and margin.

    Guarantees:
    - Chronological event-driven admission & settlement (zero look-ahead leakage).
    - Strict no-overlap per symbol within the portfolio.
    - Strict no capital over-allocation (equal 1/3 slot cap + causal free-margin floor).
    - Exact algebraic PnL identity: gross_ref_pnl - fees - spread - slippage - latency + funding == net_pnl.
    - Strictly causal minute-by-minute MTM equity curve & drawdown (zero `.bfill()`, zero end-of-grid cliff).
    - Optional `locked_admissions` map (keyed by `signal_id`) preserves immutable live committed admission/rejection
      state so live admissions & subsequent settlements NEVER drift across cycles.
    """
    as_of_ts = pd.Timestamp(to_utc(as_of_utc)) if as_of_utc is not None else pd.Timestamp(utc_now())
    win_start_ts = pd.Timestamp(to_utc(window_start_utc)) if window_start_utc is not None else None
    eval_start_ts = (
        pd.Timestamp(to_utc(eval_start_utc))
        if eval_start_utc is not None
        else win_start_ts
    )
    locked_map = locked_admissions or {}

    # Deterministic causal sort: never depends on outcomes!
    ordered = sorted(
        signals,
        key=lambda s: (
            pd.Timestamp(to_utc(s.frozen_at_utc)),
            STRATEGY_PRIORITY_ORDER.get(s.strategy_id, 99),
            HORIZON_PRIORITY_ORDER.get(s.horizon, 99),
            s.signal_id,
        ),
    )
    if win_start_ts is not None:
        ordered = [s for s in ordered if pd.Timestamp(to_utc(s.frozen_at_utc)) >= win_start_ts]
    ordered = [s for s in ordered if pd.Timestamp(to_utc(s.frozen_at_utc)) <= as_of_ts]

    init_cap = float(portfolio_cfg.initial_capital_usdt)
    lev = float(portfolio_cfg.leverage)
    liq_fee_rate = float(evidence.cost_model.params.liquidation_fee_rate)
    cash_equity = init_cap

    # Active positions keyed by symbol: strictly max 1 position per symbol!
    open_positions: dict[str, dict[str, Any]] = {}
    admitted_trades: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []

    def _release_matured_before(ts_now: pd.Timestamp) -> None:
        nonlocal cash_equity
        to_close = [
            (sym, pos)
            for sym, pos in open_positions.items()
            if pos["is_settled"] and pos["actual_exit_ts"] <= ts_now
        ]
        # Settle in exact exit chronological order
        to_close.sort(key=lambda kv: kv[1]["actual_exit_ts"])
        for sym, pos in to_close:
            cash_equity += float(pos["net_pnl_usdt"])
            del open_positions[sym]

    def _causal_open_unrealized_at(ts_now: pd.Timestamp) -> float:
        total_neg = 0.0
        for sym, pos in open_positions.items():
            px_now = _causal_mark_price(
                evidence.bars_1m.get(sym, pd.DataFrame()),
                ts_now,
                pos["entry_causal_bar_ts"],
                pos["entry_fill_price"],
            )
            qty = pos["qty_base"]
            mark_pnl = qty * (px_now - pos["entry_fill_price"]) if pos["side"] == "LONG" else qty * (pos["entry_fill_price"] - px_now)
            f_so_far = evidence.compute_funding_cashflows_in_window(
                sym,
                pos["side"],
                pos["filled_notional_usdt"],
                pos["entry_exec_ts"],
                ts_now,
                qty_base=qty,
                fallback_price=pos["entry_fill_price"],
            )["funding_pnl_usdt"]
            unrl = mark_pnl - pos["entry_fee_usdt"] + f_so_far
            if unrl < 0.0:
                total_neg += unrl
        return total_neg

    for sig in ordered:
        f_ts = pd.Timestamp(to_utc(sig.frozen_at_utc))
        _release_matured_before(f_ts)

        # Honor immutable locked admission/rejection record from live ledger if already committed (zero replay drift!)
        locked_rec = locked_map.get(sig.signal_id)
        if locked_rec is not None:
            l_dec = str(locked_rec.get("decision", ""))
            if l_dec == "REJECTED":
                rejections.append(
                    {
                        "signal_id": sig.signal_id,
                        "strategy_id": sig.strategy_id,
                        "symbol": sig.symbol,
                        "horizon": sig.horizon,
                        "side": sig.side,
                        "frozen_at_utc": sig.frozen_at_utc,
                        "execution_mode_tag": sig.execution_mode_tag,
                        "rejection_code": str(locked_rec.get("rejection_code") or "LOCKED_REJECTION"),
                        "detail": str(locked_rec.get("detail") or "Preserved immutable live ledger rejection"),
                    }
                )
                continue
            if l_dec.startswith("ADMITTED"):
                filled_notional = float(locked_rec["filled_notional_usdt"])
                locked_margin = float(locked_rec["locked_margin_usdt"])
                entry_fill_px = float(locked_rec["entry_fill_price"])
                desired_notional = float(locked_rec.get("desired_notional_usdt", filled_notional))
                fill_status = l_dec.replace("ADMITTED_", "", 1) if "_" in l_dec else "FULL_FILL"
                fill_ratio = float(locked_rec.get("fill_ratio", filled_notional / max(desired_notional, 1e-9)))
                qty_base = filled_notional / max(entry_fill_px, 1e-12)
                entry_exec_ts = f_ts + pd.Timedelta(seconds=EXECUTION_LATENCY_SECONDS)
                exact_tier, qty_contracts = lookup_position_tier(
                    sig.symbol, filled_notional, entry_fill_px, evidence.tier_schedules
                )
                mmr = float(exact_tier.mmr)
                entry_px_diff_usdt = (
                    qty_base * (entry_fill_px - sig.reference_price)
                    if sig.side == "LONG"
                    else qty_base * (sig.reference_price - entry_fill_px)
                )
                e_spread_u = float(locked_rec.get("entry_spread_usdt", 0.0))
                e_walk_u = float(locked_rec.get("entry_slippage_usdt", 0.0))
                e_lat_u = entry_px_diff_usdt - e_spread_u - e_walk_u
                entry_fee_u = float(locked_rec.get("entry_fee_usdt", filled_notional * evidence.cost_model.entry_fee_rate))
                entry_ev_src = str(locked_rec.get("entry_evidence_source") or "LOCKED_LIVE_ADMISSION")
                entry_ob_utc = locked_rec.get("entry_ob_snapshot_utc")
                entry_ob_delta = locked_rec.get("entry_ob_delta_seconds")
                entry_avail_top20 = locked_rec.get("entry_available_top20_usdt")
                entry_missing_flags = list(locked_rec.get("missing_evidence_flags") or [])
            else:
                locked_rec = None

        if locked_rec is None:
            # Rule 1: Strict no-overlap per symbol
            if sig.symbol in open_positions:
                rejections.append(
                    {
                        "signal_id": sig.signal_id,
                        "strategy_id": sig.strategy_id,
                        "symbol": sig.symbol,
                        "horizon": sig.horizon,
                        "side": sig.side,
                        "frozen_at_utc": sig.frozen_at_utc,
                        "execution_mode_tag": sig.execution_mode_tag,
                        "rejection_code": "REJECTED_OVERLAPPING_SAME_INSTRUMENT",
                        "detail": f"Active open position {open_positions[sig.symbol]['signal_id']} on {sig.symbol}",
                    }
                )
                continue

            # Rule 2: Strict causal free-margin & slot allocation check (zero over-allocation)
            locked_margin_now = sum(p["locked_margin_usdt"] for p in open_positions.values())
            adverse_unrl_now = _causal_open_unrealized_at(f_ts)
            free_margin = max(0.0, cash_equity - locked_margin_now + adverse_unrl_now)
            slot_cap = min(init_cap / float(portfolio_cfg.max_slots), max(0.0, cash_equity) / float(portfolio_cfg.max_slots))
            alloc_margin = min(slot_cap, free_margin)
            desired_notional = alloc_margin * lev

            if alloc_margin <= 0.0 or desired_notional < MIN_ORDER_NOTIONAL_USDT:
                rejections.append(
                    {
                        "signal_id": sig.signal_id,
                        "strategy_id": sig.strategy_id,
                        "symbol": sig.symbol,
                        "horizon": sig.horizon,
                        "side": sig.side,
                        "frozen_at_utc": sig.frozen_at_utc,
                        "execution_mode_tag": sig.execution_mode_tag,
                        "rejection_code": "REJECTED_INSUFFICIENT_FREE_MARGIN",
                        "detail": f"free_margin={free_margin:.2f}, alloc_margin={alloc_margin:.2f}, desired_notional={desired_notional:.2f}",
                    }
                )
                continue

            # Rule 3: OKX contract-denominated position tier validation
            tier, qty_contracts_est = lookup_position_tier(
                sig.symbol, desired_notional, sig.reference_price, evidence.tier_schedules
            )
            if lev > tier.max_leverage or (1.0 / lev) < tier.imr:
                rejections.append(
                    {
                        "signal_id": sig.signal_id,
                        "strategy_id": sig.strategy_id,
                        "symbol": sig.symbol,
                        "horizon": sig.horizon,
                        "side": sig.side,
                        "frozen_at_utc": sig.frozen_at_utc,
                        "execution_mode_tag": sig.execution_mode_tag,
                        "rejection_code": "REJECTED_OKX_MARGIN_TIER_LIMIT",
                        "detail": f"leverage={lev} exceeds tier max_leverage={tier.max_leverage} or imr={tier.imr}",
                    }
                )
                continue

            # Rule 4: Observable L2 order-book execution, spread, slippage, latency, and liquidity partial/unfilled check
            entry_exec_side = "BUY" if sig.side == "LONG" else "SELL"
            entry_fill = simulate_order_execution(
                evidence=evidence,
                symbol=sig.symbol,
                exec_side=entry_exec_side,
                desired_notional_usdt=desired_notional,
                reference_signal_price=sig.reference_price,
                event_ts=f_ts,
                is_entry=True,
                stress_multiplier=1.0,
                latency_seconds=EXECUTION_LATENCY_SECONDS,
                max_obs_ts=as_of_ts,
            )
            if entry_fill.status == "UNFILLED" or entry_fill.filled_notional_usdt < MIN_ORDER_NOTIONAL_USDT:
                rejections.append(
                    {
                        "signal_id": sig.signal_id,
                        "strategy_id": sig.strategy_id,
                        "symbol": sig.symbol,
                        "horizon": sig.horizon,
                        "side": sig.side,
                        "frozen_at_utc": sig.frozen_at_utc,
                        "execution_mode_tag": sig.execution_mode_tag,
                        "rejection_code": "REJECTED_UNFILLED_LIQUIDITY_OR_SPREAD",
                        "detail": entry_fill.unfilled_reason or "BELOW_MIN_NOTIONAL_AFTER_PARTIAL_CAP",
                    }
                )
                continue

            filled_notional = float(entry_fill.filled_notional_usdt)
            locked_margin = filled_notional / lev
            entry_fill_px = float(entry_fill.fill_price)
            fill_status = entry_fill.status
            fill_ratio = entry_fill.fill_ratio
            qty_base = filled_notional / max(entry_fill_px, 1e-12)
            entry_exec_ts = f_ts + pd.Timedelta(seconds=EXECUTION_LATENCY_SECONDS)

            # Re-verify OKX tier at exact filled notional & entry fill price
            exact_tier, qty_contracts = lookup_position_tier(
                sig.symbol, filled_notional, entry_fill_px, evidence.tier_schedules
            )
            mmr = float(exact_tier.mmr)

            # Exact direct entry friction decomposition (ZERO division by bps sum -> immune to cancellation/sign-flip!)
            entry_px_diff_usdt = (
                qty_base * (entry_fill_px - sig.reference_price)
                if sig.side == "LONG"
                else qty_base * (sig.reference_price - entry_fill_px)
            )
            entry_unit = qty_base * sig.reference_price / 10_000.0
            e_spread_u = entry_unit * entry_fill.half_spread_bps
            e_walk_u = entry_unit * entry_fill.book_walk_slippage_bps
            e_lat_u = entry_px_diff_usdt - e_spread_u - e_walk_u
            entry_fee_u = filled_notional * entry_fill.fee_rate
            entry_ev_src = entry_fill.evidence_source
            entry_ob_utc = entry_fill.matched_ob_snapshot_utc
            entry_ob_delta = entry_fill.matched_ob_delta_seconds
            entry_avail_top20 = entry_fill.available_top20_notional_usdt
            entry_missing_flags = list(entry_fill.missing_evidence_flags)

        # Simulate intrabar path (Liq -> SL -> TP -> Horizon Expiry)
        path = _simulate_single_position_path(
            sig=sig,
            entry_fill_px=entry_fill_px,
            filled_notional=filled_notional,
            locked_margin=locked_margin,
            leverage=lev,
            mmr=mmr,
            liq_fee_rate=liq_fee_rate,
            evidence=evidence,
            as_of_ts=as_of_ts,
        )

        missing_flags = list(entry_missing_flags)
        if path["missing_path_flag"]:
            missing_flags.append(path["missing_path_flag"])

        # Compute exact funding (boundary mark-notional) & exit fills if settled
        if path["is_settled"]:
            actual_exit_ts = path["actual_exit_ts"]
            exit_reason = str(path["exit_reason"])
            exit_ref_px = float(path["exit_ref_px"])
            fund_res = evidence.compute_funding_cashflows_in_window(
                sig.symbol,
                sig.side,
                filled_notional,
                entry_exec_ts,
                actual_exit_ts,
                qty_base=qty_base,
                fallback_price=entry_fill_px,
            )
            funding_pnl_u = float(fund_res["funding_pnl_usdt"])
            missing_flags.extend(fund_res["missing_evidence_flags"])

            exit_exec_side = "SELL" if sig.side == "LONG" else "BUY"
            stress = STOP_OR_LIQ_EXIT_STRESS_MULT if exit_reason in ("STOP_LOSS", "LIQUIDATED") else 1.0
            exit_notional_est = qty_base * exit_ref_px
            exit_fill = simulate_order_execution(
                evidence=evidence,
                symbol=sig.symbol,
                exec_side=exit_exec_side,
                desired_notional_usdt=exit_notional_est,
                reference_signal_price=exit_ref_px,
                event_ts=actual_exit_ts,
                is_entry=False,
                stress_multiplier=stress,
                latency_seconds=EXECUTION_LATENCY_SECONDS,
                max_obs_ts=as_of_ts,
            )
            missing_flags.extend(exit_fill.missing_evidence_flags)
            exit_fill_px = float(exit_fill.fill_price)

            # Exact direct algebraic decomposition on qty_base (zero division by bps sum!)
            gross_ref_pnl_u = (
                qty_base * (exit_ref_px - sig.reference_price)
                if sig.side == "LONG"
                else qty_base * (sig.reference_price - exit_ref_px)
            )
            exit_px_diff_usdt = (
                qty_base * (exit_ref_px - exit_fill_px)
                if sig.side == "LONG"
                else qty_base * (exit_fill_px - exit_ref_px)
            )
            exit_unit = qty_base * exit_ref_px / 10_000.0
            x_spread_u = exit_unit * exit_fill.half_spread_bps
            x_walk_u = exit_unit * exit_fill.book_walk_slippage_bps
            x_lat_u = exit_px_diff_usdt - x_spread_u - x_walk_u

            exit_fee_u = (qty_base * exit_fill_px) * exit_fill.fee_rate
            liq_fee_u = (qty_base * exit_fill_px) * liq_fee_rate if exit_reason == "LIQUIDATED" else 0.0
            total_fees_u = entry_fee_u + exit_fee_u + liq_fee_u
            total_spread_u = e_spread_u + x_spread_u
            total_slip_u = e_walk_u + x_walk_u
            total_lat_u = e_lat_u + x_lat_u

            fill_to_fill_pnl_u = (
                qty_base * (exit_fill_px - entry_fill_px)
                if sig.side == "LONG"
                else qty_base * (entry_fill_px - exit_fill_px)
            )
            raw_net_u = fill_to_fill_pnl_u - total_fees_u + funding_pnl_u
            # Isolated margin loss floor: on liquidation, isolated position cannot lose more than locked_margin
            isolated_cap_adj_u = 0.0
            if exit_reason == "LIQUIDATED" and raw_net_u < -locked_margin:
                isolated_cap_adj_u = (-locked_margin) - raw_net_u
                net_pnl_u = -locked_margin
            else:
                net_pnl_u = raw_net_u

            exit_evidence_src = exit_fill.evidence_source
            exit_ob_utc = exit_fill.matched_ob_snapshot_utc
            funding_events = fund_res["events"]
            funding_boundaries_crossed = fund_res["boundaries_crossed"]
            funding_missing_boundaries = fund_res["missing_boundaries"]
        else:
            actual_exit_ts = as_of_ts
            exit_reason = None
            exit_ref_px = None
            exit_fill_px = None
            fund_res = evidence.compute_funding_cashflows_in_window(
                sig.symbol,
                sig.side,
                filled_notional,
                entry_exec_ts,
                as_of_ts,
                qty_base=qty_base,
                fallback_price=entry_fill_px,
            )
            funding_pnl_u = float(fund_res["funding_pnl_usdt"])
            missing_flags.extend(fund_res["missing_evidence_flags"])
            gross_ref_pnl_u = 0.0
            total_fees_u = entry_fee_u
            total_spread_u = e_spread_u
            total_slip_u = e_walk_u
            total_lat_u = e_lat_u
            liq_fee_u = 0.0
            isolated_cap_adj_u = 0.0
            net_pnl_u = 0.0
            exit_evidence_src = None
            exit_ob_utc = None
            funding_events = fund_res["events"]
            funding_boundaries_crossed = fund_res["boundaries_crossed"]
            funding_missing_boundaries = fund_res["missing_boundaries"]

        pos_rec: dict[str, Any] = {
            "signal_id": sig.signal_id,
            "source_ledger": sig.source_ledger,
            "strategy_id": sig.strategy_id,
            "symbol": sig.symbol,
            "horizon": sig.horizon,
            "side": sig.side,
            "frozen_at_utc": sig.frozen_at_utc,
            "resolve_after_utc": sig.resolve_after_utc,
            "execution_mode_tag": sig.execution_mode_tag,
            "entry_exec_ts": entry_exec_ts,
            "entry_causal_bar_ts": entry_exec_ts.ceil("min"),
            "reference_signal_price": sig.reference_price,
            "entry_fill_price": round(entry_fill_px, 6),
            "desired_notional_usdt": round(desired_notional, 4),
            "filled_notional_usdt": round(filled_notional, 4),
            "fill_status": fill_status,
            "fill_ratio": fill_ratio,
            "locked_margin_usdt": round(locked_margin, 4),
            "leverage": lev,
            "qty_base": qty_base,
            "qty_contracts": round(qty_contracts, 4),
            "mmr": mmr,
            "initial_liq_price": path["initial_liq_px"],
            "terminal_liq_price": path["terminal_liq_px"],
            "initial_liq_distance_pct": path["initial_liq_distance_pct"],
            "min_liq_buffer_pct": path["min_liq_buffer_pct"],
            "margin_warning_triggered": path["margin_warning_triggered"],
            "is_settled": path["is_settled"],
            "exit_reason": exit_reason,
            "exit_ref_price": round(exit_ref_px, 6) if exit_ref_px is not None else None,
            "exit_fill_price": round(exit_fill_px, 6) if exit_fill_px is not None else None,
            "actual_exit_ts": actual_exit_ts,
            "actual_exit_utc": actual_exit_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "entry_fee_usdt": round(entry_fee_u, 6),
            "entry_spread_usdt": round(e_spread_u, 6),
            "entry_slippage_usdt": round(e_walk_u, 6),
            "entry_latency_usdt": round(e_lat_u, 6),
            "exchange_fees_usdt": round(total_fees_u, 6),
            "liquidation_fee_usdt": round(liq_fee_u, 6),
            "bid_ask_spread_cost_usdt": round(total_spread_u, 6),
            "orderbook_slippage_usdt": round(total_slip_u, 6),
            "latency_cost_usdt": round(total_lat_u, 6),
            "funding_pnl_usdt": round(funding_pnl_u, 6),
            "funding_boundaries_crossed": funding_boundaries_crossed,
            "funding_missing_boundaries": funding_missing_boundaries,
            "funding_events": funding_events,
            "gross_ref_pnl_usdt": round(gross_ref_pnl_u, 6),
            "isolated_margin_cap_adj_usdt": round(isolated_cap_adj_u, 6),
            "net_pnl_usdt": round(net_pnl_u, 6),
            "entry_evidence_source": entry_ev_src,
            "entry_ob_snapshot_utc": entry_ob_utc,
            "entry_ob_delta_seconds": entry_ob_delta,
            "entry_available_top20_usdt": entry_avail_top20,
            "exit_evidence_source": exit_evidence_src,
            "exit_ob_snapshot_utc": exit_ob_utc,
            "missing_evidence_flags": sorted(set(missing_flags)),
        }
        admitted_trades.append(pos_rec)
        open_positions[sig.symbol] = pos_rec

    # Release any remaining positions settled at or before as_of_ts
    _release_matured_before(as_of_ts)

    # Minute-by-minute strictly causal MTM equity, margin, utilization, and max drawdown
    mtm_stats = _compute_causal_portfolio_mtm(
        admitted_trades, init_cap, lev, evidence, as_of_ts, eval_start_ts=eval_start_ts
    )

    settled = [t for t in admitted_trades if t["is_settled"]]
    pending = [t for t in admitted_trades if not t["is_settled"]]
    wins = [t for t in settled if t["net_pnl_usdt"] > 0.0]
    losses = [t for t in settled if t["net_pnl_usdt"] < 0.0]
    sum_wins = sum(t["net_pnl_usdt"] for t in wins)
    sum_losses_abs = abs(sum(t["net_pnl_usdt"] for t in losses))
    if sum_losses_abs > 1e-9:
        profit_factor: float | None = round(sum_wins / sum_losses_abs, 4)
        pf_note = "FINITE"
    elif sum_wins > 0.0:
        profit_factor = None
        pf_note = "NO_LOSING_TRADES_INSUFFICIENT_SAMPLE"
    else:
        profit_factor = None
        pf_note = "NO_SETTLED_PROFITABLE_TRADES"

    # Rejection counts by reason
    rej_counts: dict[str, int] = {}
    for r in rejections:
        code = r["rejection_code"]
        rej_counts[code] = rej_counts.get(code, 0) + 1

    # Cost & missing evidence breakdown across settled trades (+ open entry fees/funding)
    settled_gross = sum(t["gross_ref_pnl_usdt"] for t in settled)
    settled_fees = sum(t["exchange_fees_usdt"] for t in settled)
    settled_liq_fees = sum(t["liquidation_fee_usdt"] for t in settled)
    settled_spread = sum(t["bid_ask_spread_cost_usdt"] for t in settled)
    settled_slip = sum(t["orderbook_slippage_usdt"] for t in settled)
    settled_lat = sum(t["latency_cost_usdt"] for t in settled)
    settled_fund = sum(t["funding_pnl_usdt"] for t in settled)
    settled_cap_adj = sum(t["isolated_margin_cap_adj_usdt"] for t in settled)
    settled_net = sum(t["net_pnl_usdt"] for t in settled)
    total_exec_friction = settled_fees + settled_spread + settled_slip + settled_lat

    all_missing_flags: dict[str, int] = {}
    trades_with_missing_ev = 0
    for t in admitted_trades:
        if t["missing_evidence_flags"]:
            trades_with_missing_ev += 1
            for fl in t["missing_evidence_flags"]:
                all_missing_flags[fl] = all_missing_flags.get(fl, 0) + 1

    partial_fills = sum(1 for t in admitted_trades if t["fill_status"] == "PARTIAL_FILL")
    liquidations = sum(1 for t in settled if t["exit_reason"] == "LIQUIDATED")
    margin_warnings = sum(1 for t in admitted_trades if t["margin_warning_triggered"])
    buf_vals = [t["min_liq_buffer_pct"] for t in admitted_trades if t["min_liq_buffer_pct"] is not None]

    # Split counts by replay vs strictly prospective live paper
    replay_admitted = sum(1 for t in admitted_trades if t["execution_mode_tag"] == "HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS")
    prosp_admitted = sum(1 for t in admitted_trades if t["execution_mode_tag"] == "STRICTLY_PROSPECTIVE_LIVE_PAPER")
    replay_settled_net = sum(
        t["net_pnl_usdt"] for t in settled if t["execution_mode_tag"] == "HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS"
    )
    prosp_settled_net = sum(
        t["net_pnl_usdt"] for t in settled if t["execution_mode_tag"] == "STRICTLY_PROSPECTIVE_LIVE_PAPER"
    )

    clean_trades = [
        {k: v for k, v in t.items() if k not in ("entry_exec_ts", "entry_causal_bar_ts", "actual_exit_ts")}
        for t in admitted_trades
    ]

    return {
        "portfolio_id": portfolio_cfg.portfolio_id,
        "role": portfolio_cfg.role,
        "initial_capital_usdt": init_cap,
        "leverage": lev,
        "max_slots": portfolio_cfg.max_slots,
        "max_gross_exposure_cap_usdt": init_cap * lev,
        "signals_considered": len(ordered),
        "executable_trades_admitted": len(admitted_trades),
        "settled_executable_trades": len(settled),
        "pending_executable_trades": len(pending),
        "partial_fill_trades": partial_fills,
        "rejected_signals_total": len(rejections),
        "rejections_by_reason": rej_counts,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(settled) * 100.0, 2) if settled else None,
        "profit_factor": profit_factor,
        "profit_factor_status": pf_note,
        "pnl_summary": {
            "realized_gross_ref_pnl_usdt": round(settled_gross, 4),
            "realized_net_pnl_usdt": round(settled_net, 4),
            "unrealized_open_mtm_pnl_usdt": mtm_stats["open_unrealized_mtm_pnl_usdt"],
            "total_mtm_pnl_usdt": mtm_stats["total_mtm_pnl_usdt"],
            "terminal_curve_mtm_pnl_usdt": mtm_stats["terminal_curve_mtm_pnl_usdt"],
            "realized_roi_pct": round(settled_net / init_cap * 100.0, 4),
            "mtm_roi_pct": round(mtm_stats["total_mtm_pnl_usdt"] / init_cap * 100.0, 4),
            "ending_realized_equity_usdt": round(init_cap + settled_net, 4),
            "ending_mtm_equity_usdt": round(init_cap + mtm_stats["total_mtm_pnl_usdt"], 4),
        },
        "cost_and_funding_breakdown_settled": {
            "exchange_fees_usdt": round(settled_fees, 4),
            "liquidation_fees_usdt": round(settled_liq_fees, 4),
            "bid_ask_spread_cost_usdt": round(settled_spread, 4),
            "orderbook_slippage_usdt": round(settled_slip, 4),
            "latency_cost_usdt": round(settled_lat, 4),
            "total_execution_friction_usdt": round(total_exec_friction, 4),
            "funding_pnl_usdt": round(settled_fund, 4),
            "isolated_margin_cap_adj_usdt": round(settled_cap_adj, 4),
            "algebraic_reconciliation_residual_usdt": round(
                (settled_gross - settled_fees - settled_spread - settled_slip - settled_lat + settled_fund + settled_cap_adj)
                - settled_net,
                6,
            ),
            "turnover_notional_usdt": round(sum(t["filled_notional_usdt"] * 2.0 for t in settled), 2),
        },
        "risk_and_margin_accounting": {
            "mtm_max_drawdown_usdt": mtm_stats["mtm_max_drawdown_usdt"],
            "mtm_max_drawdown_pct": mtm_stats["mtm_max_drawdown_pct"],
            "peak_concurrent_positions": mtm_stats["peak_concurrent_positions"],
            "peak_concurrent_gross_exposure_usdt": mtm_stats["peak_concurrent_gross_exposure_usdt"],
            "peak_locked_margin_usdt": mtm_stats["peak_locked_margin_usdt"],
            "peak_margin_utilization_pct": mtm_stats["peak_margin_utilization_pct"],
            "mean_margin_utilization_pct": mtm_stats["mean_margin_utilization_pct"],
            "capital_utilization_pct": mtm_stats["mean_margin_utilization_pct"],
            "active_span_utilization_pct": mtm_stats["active_span_utilization_pct"],
            "mean_gross_exposure_usdt": mtm_stats["mean_gross_exposure_usdt"],
            "liquidation_events_count": liquidations,
            "margin_proximity_warnings_count": margin_warnings,
            "min_observed_liquidation_buffer_pct": round(min(buf_vals), 3) if buf_vals else None,
            "over_allocation_detected": bool(mtm_stats["peak_locked_margin_usdt"] > init_cap + 1e-3),
            "same_instrument_overlap_detected": bool(mtm_stats["max_per_symbol_concurrent"] > 1),
            "timeline_minutes_evaluated": mtm_stats["timeline_minutes_evaluated"],
        },
        "execution_evidence_audit": {
            "trades_with_missing_evidence_count": trades_with_missing_ev,
            "missing_evidence_flag_counts": all_missing_flags,
            "historical_replay_admitted_trades": replay_admitted,
            "historical_replay_settled_net_pnl_usdt": round(replay_settled_net, 4),
            "strictly_prospective_live_admitted_trades": prosp_admitted,
            "strictly_prospective_live_settled_net_pnl_usdt": round(prosp_settled_net, 4),
        },
        "trades": clean_trades,
        "rejections": rejections,
    }


def _compute_causal_portfolio_mtm(
    trades: list[dict[str, Any]],
    init_cap: float,
    leverage: float,
    evidence: ObservableMarketEvidence,
    as_of_ts: pd.Timestamp,
    eval_start_ts: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Strictly causal minute-by-minute MTM equity curve, drawdown, exposure, and margin utilization."""
    if not trades:
        return {
            "peak_concurrent_positions": 0,
            "max_per_symbol_concurrent": 0,
            "peak_concurrent_gross_exposure_usdt": 0.0,
            "mean_gross_exposure_usdt": 0.0,
            "peak_locked_margin_usdt": 0.0,
            "peak_margin_utilization_pct": 0.0,
            "mean_margin_utilization_pct": 0.0,
            "active_span_utilization_pct": 0.0,
            "open_unrealized_mtm_pnl_usdt": 0.0,
            "total_mtm_pnl_usdt": 0.0,
            "terminal_curve_mtm_pnl_usdt": 0.0,
            "mtm_max_drawdown_usdt": 0.0,
            "mtm_max_drawdown_pct": 0.0,
            "timeline_minutes_evaluated": 0,
        }

    first_trade_min = min(t["entry_causal_bar_ts"].floor("min") for t in trades)
    start_min = min(first_trade_min, eval_start_ts.floor("min")) if eval_start_ts is not None else first_trade_min
    settled_exits = [t["actual_exit_ts"].ceil("min") for t in trades if t["is_settled"]]
    end_min = max([as_of_ts.floor("min")] + settled_exits)
    if end_min < start_min:
        end_min = start_min
    grid = pd.date_range(start_min, end_min, freq="1min", tz="UTC")
    n_t = len(grid)
    grid_ns = grid.asi8

    # Strictly causal 1m close alignment (ffill ONLY; NEVER .bfill(); guard source bar >= entry_causal_bar!)
    close_series: dict[str, np.ndarray] = {}
    close_src_ns: dict[str, np.ndarray] = {}
    for sym in sorted({t["symbol"] for t in trades}):
        bdf = evidence.bars_1m.get(sym, pd.DataFrame())
        if not bdf.empty:
            s = bdf.set_index("bar_close")["close"].astype(float)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            aligned = s.reindex(grid, method="ffill")
            src_ns = pd.Series(s.index.asi8, index=s.index).reindex(grid, method="ffill")
            close_series[sym] = aligned.to_numpy(dtype=float)
            close_src_ns[sym] = src_ns.fillna(-1).to_numpy(dtype=np.int64)
        else:
            close_series[sym] = np.full(n_t, np.nan, dtype=float)
            close_src_ns[sym] = np.full(n_t, -1, dtype=np.int64)

    open_cnt = np.zeros(n_t, dtype=int)
    open_by_sym: dict[str, np.ndarray] = {s: np.zeros(n_t, dtype=int) for s in close_series}
    gross_exp_arr = np.zeros(n_t, dtype=float)
    locked_mgn_arr = np.zeros(n_t, dtype=float)
    mtm_pnl_curve = np.zeros(n_t, dtype=float)
    open_unrl_now = 0.0

    for t in trades:
        sym = t["symbol"]
        side = t["side"]
        entry_fill_px = float(t["entry_fill_price"])
        qty_base = float(t["qty_base"])
        notional = float(t["filled_notional_usdt"])
        locked_m = float(t["locked_margin_usdt"])
        entry_fee_u = float(t["entry_fee_usdt"])

        # Strictly causal entry tick: entry_exec_ts.ceil("min") prevents pre-entry fee booking and
        # prevents minute-boundary double counting between consecutive non-overlapping trades!
        f_causal_ns = t["entry_causal_bar_ts"].value
        f_open_ns = min(f_causal_ns, grid_ns[-1]) if n_t > 0 else f_causal_ns

        if t["is_settled"]:
            ex_ns = t["actual_exit_ts"].ceil("min").value
            open_mask = (grid_ns >= f_open_ns) & (grid_ns < ex_ns)
        else:
            ex_ns = None
            open_mask = grid_ns >= f_open_ns

        open_cnt += open_mask.astype(int)
        open_by_sym[sym] += open_mask.astype(int)
        gross_exp_arr += np.where(open_mask, notional, 0.0)
        locked_mgn_arr += np.where(open_mask, locked_m, 0.0)

        raw_px = close_series[sym]
        src_ns = close_src_ns[sym]
        px_arr = np.where((src_ns >= f_causal_ns) & np.isfinite(raw_px), raw_px, entry_fill_px)
        mark_pnl = qty_base * (px_arr - entry_fill_px) if side == "LONG" else qty_base * (entry_fill_px - px_arr)

        # Accrue realized 8h funding events causally at each exact boundary crossed while open
        fund_acc = np.zeros(n_t, dtype=float)
        for ev in t.get("funding_events") or []:
            b_ns = pd.Timestamp(to_utc(ev["boundary_utc"])).value
            fund_acc += np.where(grid_ns >= b_ns, float(ev["cashflow_usdt"]), 0.0)

        trade_open_pnl = mark_pnl - entry_fee_u + fund_acc
        # Enforce isolated margin loss floor in open MTM too
        if leverage > 1.0:
            trade_open_pnl = np.maximum(trade_open_pnl, -locked_m)

        mtm_pnl_curve += np.where(open_mask, trade_open_pnl, 0.0)
        if t["is_settled"] and ex_ns is not None:
            closed_mask = grid_ns >= ex_ns
            mtm_pnl_curve += np.where(closed_mask, float(t["net_pnl_usdt"]), 0.0)
        elif n_t > 0 and open_mask[-1]:
            open_unrl_now += float(trade_open_pnl[-1])

    realized_net = float(sum(t["net_pnl_usdt"] for t in trades if t["is_settled"]))
    total_mtm_now = realized_net + open_unrl_now

    eq_curve = init_cap + mtm_pnl_curve
    peak_eq = np.maximum.accumulate(np.insert(eq_curve, 0, init_cap))[1:]
    dd_usdt_arr = peak_eq - eq_curve
    dd_pct_arr = (dd_usdt_arr / np.maximum(peak_eq, 1.0)) * 100.0
    mdd_usdt = float(np.max(dd_usdt_arr)) if n_t > 0 else 0.0
    mdd_pct = float(np.max(dd_pct_arr)) if n_t > 0 else 0.0

    mean_mgn = float(np.mean(locked_mgn_arr)) if n_t > 0 else 0.0
    active_mask = grid_ns >= first_trade_min.value
    active_mean_mgn = float(np.mean(locked_mgn_arr[active_mask])) if np.any(active_mask) else 0.0

    # Exact continuous-time sweep-line for concurrent positions, per-symbol overlap, gross exposure, and locked margin
    sweep_events: list[tuple[pd.Timestamp, int, str, float, float]] = []
    for t in trades:
        t_start = pd.Timestamp(to_utc(t["frozen_at_utc"]))
        t_end = t["actual_exit_ts"] if t["is_settled"] else (as_of_ts + pd.Timedelta(microseconds=1))
        sweep_events.append((t_start, 1, t["symbol"], float(t["filled_notional_usdt"]), float(t["locked_margin_usdt"])))
        sweep_events.append((t_end, -1, t["symbol"], float(t["filled_notional_usdt"]), float(t["locked_margin_usdt"])))
    sweep_events.sort(key=lambda e: (e[0], e[1]))

    cur_tot = 0
    cur_sym: dict[str, int] = {}
    cur_gross = 0.0
    cur_mgn = 0.0
    exact_peak_pos = 0
    exact_max_sym = 0
    exact_peak_gross = 0.0
    exact_peak_mgn = 0.0
    for _, delta, sym, notl, mgn in sweep_events:
        cur_tot += delta
        cur_sym[sym] = cur_sym.get(sym, 0) + delta
        cur_gross += delta * notl
        cur_mgn += delta * mgn
        if cur_tot > exact_peak_pos:
            exact_peak_pos = cur_tot
        if cur_sym[sym] > exact_max_sym:
            exact_max_sym = cur_sym[sym]
        if cur_gross > exact_peak_gross:
            exact_peak_gross = cur_gross
        if cur_mgn > exact_peak_mgn:
            exact_peak_mgn = cur_mgn

    return {
        "peak_concurrent_positions": int(exact_peak_pos),
        "max_per_symbol_concurrent": int(exact_max_sym),
        "peak_concurrent_gross_exposure_usdt": round(float(exact_peak_gross), 2),
        "mean_gross_exposure_usdt": round(float(np.mean(gross_exp_arr)), 2) if n_t > 0 else 0.0,
        "peak_locked_margin_usdt": round(float(exact_peak_mgn), 2),
        "peak_margin_utilization_pct": round(float(exact_peak_mgn) / max(init_cap, 1.0) * 100.0, 2),
        "mean_margin_utilization_pct": round(mean_mgn / max(init_cap, 1.0) * 100.0, 2),
        "active_span_utilization_pct": round(active_mean_mgn / max(init_cap, 1.0) * 100.0, 2),
        "open_unrealized_mtm_pnl_usdt": round(open_unrl_now, 4),
        "total_mtm_pnl_usdt": round(total_mtm_now, 4),
        "terminal_curve_mtm_pnl_usdt": round(float(mtm_pnl_curve[-1]), 4) if n_t > 0 else 0.0,
        "mtm_max_drawdown_usdt": round(mdd_usdt, 4),
        "mtm_max_drawdown_pct": round(mdd_pct, 4),
        "timeline_minutes_evaluated": n_t,
    }


# ---------------------------------------------------------------------------
# Append-Only SHA-256 Hash-Chained Live Portfolio Ledger
# ---------------------------------------------------------------------------

REQUIRED_P10B_TRIGGERS: tuple[str, ...] = (
    "trg_p10b_adm_no_upd",
    "trg_p10b_adm_no_del",
    "trg_p10b_set_no_upd",
    "trg_p10b_set_no_del",
    "trg_p10b_snap_no_upd",
    "trg_p10b_snap_no_del",
)


_P10B_THREAD_LOCKS_GUARD = threading.Lock()
_P10B_THREAD_LOCKS: dict[str, threading.RLock] = {}


def _get_p10b_thread_lock(lock_path: Path) -> threading.RLock:
    key = str(lock_path.resolve())
    with _P10B_THREAD_LOCKS_GUARD:
        lk = _P10B_THREAD_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _P10B_THREAD_LOCKS[key] = lk
        return lk


class Phase10BPortfolioLedger:
    """Append-only, trigger-protected, SHA-256 hash-chained SQLite + fsynced JSONL ledger for Phase 10B portfolios."""

    def __init__(self, ledger_dir: Path, read_only: bool = False) -> None:
        assert_safety_contract()
        self.ledger_dir = assert_workspace_path(ledger_dir)
        self.read_only = bool(read_only)
        if not self.read_only:
            self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.ledger_dir / "capital_constrained_portfolios.db"
        self.jsonl_path = self.ledger_dir / "portfolio_events.jsonl"
        self.write_lock_path = self.ledger_dir / ".ledger_write.lock"
        if not self.read_only:
            self._init_db()

    @contextmanager
    def _ledger_lock(self, *, exclusive: bool) -> Iterator[bool]:
        """Blocking cross-process (fcntl.flock) + intra-process (RLock) concurrency guard.
        - Writers (`exclusive=True`): blocking LOCK_EX (never crashes with LOCK_NB when a reader holds LOCK_SH!).
        - Verifiers (`exclusive=False`): strictly read-only `"rb"` blocking LOCK_SH when lockfile exists.
        """
        if exclusive and self.read_only:
            raise RuntimeError("Cannot acquire exclusive write lock on Phase10BPortfolioLedger opened with read_only=True")
        tlock = _get_p10b_thread_lock(self.write_lock_path)
        if exclusive:
            with tlock:
                self.ledger_dir.mkdir(parents=True, exist_ok=True)
                with self.write_lock_path.open("a+b") as fh:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    try:
                        yield True
                    finally:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return

        with tlock:
            if self.write_lock_path.is_file():
                try:
                    with self.write_lock_path.open("rb") as fh:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                        try:
                            yield True
                        finally:
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    return
                except OSError:
                    pass
            elif not self.read_only:
                self.ledger_dir.mkdir(parents=True, exist_ok=True)
                with self.write_lock_path.open("a+b") as fh:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
                    try:
                        yield True
                    finally:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return
            yield False

    def _connect(self, force_read_only: bool = False) -> sqlite3.Connection:
        ro = self.read_only or force_read_only
        if ro:
            # 3-stage WAL-safe probed read-only open so cleanly-checkpointed WAL DBs without -shm NEVER crash!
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
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA busy_timeout = 30000;")
                    conn.execute("PRAGMA query_only = ON;")
                    conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
                    return conn
                except Exception as exc:
                    last_exc = exc
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
            raise last_exc if last_exc is not None else sqlite3.OperationalError(f"Unable to open {self.db_path}")
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA synchronous = FULL;")
        return conn

    def _init_db(self) -> None:
        with self._ledger_lock(exclusive=True):
            with closing(self._connect()) as conn:
                conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS portfolio_admissions (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    admission_key TEXT UNIQUE NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    portfolio_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    signal_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    side TEXT NOT NULL,
                    frozen_at_utc TEXT NOT NULL,
                    execution_mode_tag TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    rejection_code TEXT,
                    filled_notional_usdt REAL NOT NULL,
                    locked_margin_usdt REAL NOT NULL,
                    entry_fill_price REAL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT UNIQUE NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_settlements (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    settlement_key TEXT UNIQUE NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    portfolio_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    signal_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    exit_reason TEXT NOT NULL,
                    actual_exit_utc TEXT NOT NULL,
                    gross_ref_pnl_usdt REAL NOT NULL,
                    total_friction_usdt REAL NOT NULL,
                    funding_pnl_usdt REAL NOT NULL,
                    net_pnl_usdt REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT UNIQUE NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portfolio_cycle_snapshots (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_id TEXT UNIQUE NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    protocol_sha256 TEXT NOT NULL,
                    newly_recorded_admissions INTEGER NOT NULL,
                    newly_recorded_settlements INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT UNIQUE NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS trg_p10b_adm_no_upd BEFORE UPDATE ON portfolio_admissions
                BEGIN SELECT RAISE(ABORT, 'APPEND_ONLY_IMMUTABLE'); END;
                CREATE TRIGGER IF NOT EXISTS trg_p10b_adm_no_del BEFORE DELETE ON portfolio_admissions
                BEGIN SELECT RAISE(ABORT, 'APPEND_ONLY_IMMUTABLE'); END;

                CREATE TRIGGER IF NOT EXISTS trg_p10b_set_no_upd BEFORE UPDATE ON portfolio_settlements
                BEGIN SELECT RAISE(ABORT, 'APPEND_ONLY_IMMUTABLE'); END;
                CREATE TRIGGER IF NOT EXISTS trg_p10b_set_no_del BEFORE DELETE ON portfolio_settlements
                BEGIN SELECT RAISE(ABORT, 'APPEND_ONLY_IMMUTABLE'); END;

                CREATE TRIGGER IF NOT EXISTS trg_p10b_snap_no_upd BEFORE UPDATE ON portfolio_cycle_snapshots
                BEGIN SELECT RAISE(ABORT, 'APPEND_ONLY_IMMUTABLE'); END;
                CREATE TRIGGER IF NOT EXISTS trg_p10b_snap_no_del BEFORE DELETE ON portfolio_cycle_snapshots
                BEGIN SELECT RAISE(ABORT, 'APPEND_ONLY_IMMUTABLE'); END;
                """
            )

    def _last_hash(self, conn: sqlite3.Connection, table: str) -> str:
        row = conn.execute(f"SELECT record_hash FROM {table} ORDER BY seq DESC LIMIT 1").fetchone()
        return str(row["record_hash"]) if row is not None else "GENESIS_PHASE10B"

    def _append_jsonl(self, table: str, record_hash: str, prev_hash: str, payload: dict[str, Any]) -> None:
        line = json.dumps(
            {"table": table, "prev_hash": prev_hash, "record_hash": record_hash, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
        )
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def _heal_jsonl_if_prefix(self, conn: sqlite3.Connection) -> None:
        """If a crash committed SQLite before JSONL append finished, append missing committed hashes safely."""
        existing_hashes: set[str] = set()
        if self.jsonl_path.is_file():
            for raw in self.jsonl_path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw)
                    existing_hashes.add(f"{obj.get('table')}|{obj.get('record_hash')}")
                except Exception:
                    return
        for tbl in ("portfolio_admissions", "portfolio_settlements", "portfolio_cycle_snapshots"):
            rows = conn.execute(f"SELECT prev_hash, record_hash, payload_json FROM {tbl} ORDER BY seq ASC").fetchall()
            for r in rows:
                k = f"{tbl}|{r['record_hash']}"
                if k not in existing_hashes:
                    self._append_jsonl(tbl, str(r["record_hash"]), str(r["prev_hash"]), json.loads(str(r["payload_json"])))
                    existing_hashes.add(k)

    def load_admissions_for(self, portfolio_id: str, strategy_id: str) -> dict[str, dict[str, Any]]:
        """Load committed immutable admission/rejection payloads keyed by `signal_id` for zero-drift live continuity."""
        if not self.db_path.is_file():
            return {}
        out: dict[str, dict[str, Any]] = {}
        with closing(self._connect(force_read_only=True)) as conn:
            rows = conn.execute(
                """
                SELECT signal_id, payload_json
                FROM portfolio_admissions
                WHERE portfolio_id = ? AND strategy_id = ?
                ORDER BY seq ASC
                """,
                (portfolio_id, strategy_id),
            ).fetchall()
            for r in rows:
                out[str(r["signal_id"])] = json.loads(str(r["payload_json"]))
        return out

    def record_admission_if_new(self, record: dict[str, Any]) -> bool:
        """Idempotently append an admission or rejection decision under write-lock + BEGIN IMMEDIATE."""
        if self.read_only:
            raise RuntimeError("Cannot write to Phase10BPortfolioLedger opened with read_only=True")
        key = str(record["admission_key"])
        with self._ledger_lock(exclusive=True):
            conn = self._connect()
            try:
                self._heal_jsonl_if_prefix(conn)
                conn.execute("BEGIN IMMEDIATE")
                exists = conn.execute("SELECT 1 FROM portfolio_admissions WHERE admission_key = ?", (key,)).fetchone()
                if exists is not None:
                    conn.execute("ROLLBACK")
                    return False
                prev_h = self._last_hash(conn, "portfolio_admissions")
                rec_h = _canonical_hash(record, prev_h)
                conn.execute(
                    """
                    INSERT INTO portfolio_admissions (
                        admission_key, recorded_at_utc, portfolio_id, strategy_id, signal_id, symbol, horizon, side,
                        frozen_at_utc, execution_mode_tag, decision, rejection_code,
                        filled_notional_usdt, locked_margin_usdt, entry_fill_price,
                        payload_json, prev_hash, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        str(record["recorded_at_utc"]),
                        str(record["portfolio_id"]),
                        str(record["strategy_id"]),
                        str(record["signal_id"]),
                        str(record["symbol"]),
                        str(record["horizon"]),
                        str(record["side"]),
                        str(record["frozen_at_utc"]),
                        str(record["execution_mode_tag"]),
                        str(record["decision"]),
                        record.get("rejection_code"),
                        float(record.get("filled_notional_usdt", 0.0)),
                        float(record.get("locked_margin_usdt", 0.0)),
                        record.get("entry_fill_price"),
                        json.dumps(record, sort_keys=True, ensure_ascii=False),
                        prev_h,
                        rec_h,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
            self._append_jsonl("portfolio_admissions", rec_h, prev_h, record)
            return True

    def record_settlement_if_new(self, record: dict[str, Any]) -> bool:
        """Idempotently append a settled portfolio trade outcome; enforces existing ADMITTED_* admission row!"""
        if self.read_only:
            raise RuntimeError("Cannot write to Phase10BPortfolioLedger opened with read_only=True")
        key = str(record["settlement_key"])
        with self._ledger_lock(exclusive=True):
            conn = self._connect()
            try:
                self._heal_jsonl_if_prefix(conn)
                conn.execute("BEGIN IMMEDIATE")
                exists = conn.execute("SELECT 1 FROM portfolio_settlements WHERE settlement_key = ?", (key,)).fetchone()
                if exists is not None:
                    conn.execute("ROLLBACK")
                    return False
                # Referential integrity guard: settlement MUST match an existing ADMITTED_* row!
                adm = conn.execute(
                    """
                    SELECT decision FROM portfolio_admissions
                    WHERE portfolio_id = ? AND strategy_id = ? AND signal_id = ?
                    LIMIT 1
                    """,
                    (str(record["portfolio_id"]), str(record["strategy_id"]), str(record["signal_id"])),
                ).fetchone()
                if adm is None or not str(adm["decision"]).startswith("ADMITTED"):
                    conn.execute("ROLLBACK")
                    raise ValueError(
                        f"Cannot record settlement {key}: missing or non-ADMITTED admission row "
                        f"(found decision={adm['decision'] if adm is not None else None})"
                    )
                prev_h = self._last_hash(conn, "portfolio_settlements")
                rec_h = _canonical_hash(record, prev_h)
                conn.execute(
                    """
                    INSERT INTO portfolio_settlements (
                        settlement_key, recorded_at_utc, portfolio_id, strategy_id, signal_id, symbol,
                        exit_reason, actual_exit_utc, gross_ref_pnl_usdt, total_friction_usdt,
                        funding_pnl_usdt, net_pnl_usdt, payload_json, prev_hash, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        str(record["recorded_at_utc"]),
                        str(record["portfolio_id"]),
                        str(record["strategy_id"]),
                        str(record["signal_id"]),
                        str(record["symbol"]),
                        str(record["exit_reason"]),
                        str(record["actual_exit_utc"]),
                        float(record["gross_ref_pnl_usdt"]),
                        float(record["total_friction_usdt"]),
                        float(record["funding_pnl_usdt"]),
                        float(record["net_pnl_usdt"]),
                        json.dumps(record, sort_keys=True, ensure_ascii=False),
                        prev_h,
                        rec_h,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
            self._append_jsonl("portfolio_settlements", rec_h, prev_h, record)
            return True

    def record_cycle_snapshot_if_new(self, record: dict[str, Any]) -> tuple[str, bool]:
        """Idempotently append an immutable live cycle snapshot under write-lock + BEGIN IMMEDIATE."""
        if self.read_only:
            raise RuntimeError("Cannot write to Phase10BPortfolioLedger opened with read_only=True")
        snap_id = str(record["snapshot_id"])
        with self._ledger_lock(exclusive=True):
            conn = self._connect()
            try:
                self._heal_jsonl_if_prefix(conn)
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT record_hash FROM portfolio_cycle_snapshots WHERE snapshot_id = ?", (snap_id,)
                ).fetchone()
                if existing is not None:
                    conn.execute("ROLLBACK")
                    return str(existing["record_hash"]), False
                prev_h = self._last_hash(conn, "portfolio_cycle_snapshots")
                rec_h = _canonical_hash(record, prev_h)
                conn.execute(
                    """
                    INSERT INTO portfolio_cycle_snapshots (
                        snapshot_id, recorded_at_utc, protocol_sha256,
                        newly_recorded_admissions, newly_recorded_settlements,
                        payload_json, prev_hash, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snap_id,
                        str(record["recorded_at_utc"]),
                        str(record["protocol_sha256"]),
                        int(record["newly_recorded_admissions"]),
                        int(record["newly_recorded_settlements"]),
                        json.dumps(record, sort_keys=True, ensure_ascii=False),
                        prev_h,
                        rec_h,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
            self._append_jsonl("portfolio_cycle_snapshots", rec_h, prev_h, record)
            return rec_h, True

    def record_cycle_snapshot(self, record: dict[str, Any]) -> str:
        """Backward-compatible wrapper returning record_hash idempotently."""
        rec_h, _ = self.record_cycle_snapshot_if_new(record)
        return rec_h

    def verify_integrity(self) -> dict[str, Any]:
        """Read-only verification of all 6 immutability triggers, SHA-256 chains, typed columns, referential integrity & JSONL parity."""
        errors: list[str] = []
        counts: dict[str, int] = {}
        if not self.db_path.is_file():
            return {"status": "FAIL", "db_path": str(self.db_path), "counts": {}, "errors": ["missing_sqlite_db"]}

        sql_mirror: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
        admitted_triples: set[tuple[str, str, str]] = set()
        col_checks: dict[str, tuple[str, ...]] = {
            "portfolio_admissions": (
                "admission_key",
                "recorded_at_utc",
                "portfolio_id",
                "strategy_id",
                "signal_id",
                "symbol",
                "horizon",
                "side",
                "frozen_at_utc",
                "execution_mode_tag",
                "decision",
            ),
            "portfolio_settlements": (
                "settlement_key",
                "recorded_at_utc",
                "portfolio_id",
                "strategy_id",
                "signal_id",
                "symbol",
                "exit_reason",
                "actual_exit_utc",
            ),
            "portfolio_cycle_snapshots": (
                "snapshot_id",
                "recorded_at_utc",
                "protocol_sha256",
                "newly_recorded_admissions",
                "newly_recorded_settlements",
            ),
        }
        real_col_checks: dict[str, tuple[str, ...]] = {
            "portfolio_admissions": ("filled_notional_usdt", "locked_margin_usdt", "entry_fill_price"),
            "portfolio_settlements": ("gross_ref_pnl_usdt", "total_friction_usdt", "funding_pnl_usdt", "net_pnl_usdt"),
            "portfolio_cycle_snapshots": (),
        }

        # Capture atomic SQLite + raw JSONL snapshot under blocking read-only LOCK_SH, then release immediately!
        raw_table_rows: dict[str, list[dict[str, Any]]] = {}
        with self._ledger_lock(exclusive=False):
            with closing(self._connect(force_read_only=True)) as conn:
                trgs = {
                    str(r["name"])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
                }
                for tbl in col_checks:
                    raw_table_rows[tbl] = [dict(r) for r in conn.execute(f"SELECT * FROM {tbl} ORDER BY seq ASC").fetchall()]
            jsonl_exists = self.jsonl_path.is_file()
            raw_jsonl_lines = (
                [ln for ln in self.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if jsonl_exists
                else []
            )

        # 1. Verify all 6 immutability triggers exist in sqlite_master
        for req_trg in REQUIRED_P10B_TRIGGERS:
            if req_trg not in trgs:
                errors.append(f"missing_immutability_trigger:{req_trg}")

        # 2. Verify SHA-256 chains + typed-column-to-payload_json parity across all 3 tables
        for tbl, cols in col_checks.items():
            rows = raw_table_rows[tbl]
            counts[tbl] = len(rows)
            expected_prev = "GENESIS_PHASE10B"
            for r in rows:
                if str(r["prev_hash"]) != expected_prev:
                    errors.append(f"{tbl}:seq={r['seq']}:prev_hash_mismatch")
                payload = json.loads(str(r["payload_json"]))
                recomputed = _canonical_hash(payload, expected_prev)
                if recomputed != str(r["record_hash"]):
                    errors.append(f"{tbl}:seq={r['seq']}:record_hash_mismatch")
                for c in cols:
                    if str(r[c]) != str(payload.get(c)):
                        errors.append(f"{tbl}:seq={r['seq']}:column_payload_mismatch:{c}")
                if tbl == "portfolio_admissions":
                    if (r["rejection_code"] is None) != (payload.get("rejection_code") is None) or (
                        r["rejection_code"] is not None and str(r["rejection_code"]) != str(payload.get("rejection_code"))
                    ):
                        errors.append(f"{tbl}:seq={r['seq']}:column_payload_mismatch:rejection_code")
                for rc in real_col_checks[tbl]:
                    sql_v = r[rc]
                    pl_v = payload.get(rc)
                    if (sql_v is None) != (pl_v is None):
                        errors.append(f"{tbl}:seq={r['seq']}:real_column_null_mismatch:{rc}")
                    elif sql_v is not None and abs(float(sql_v) - float(pl_v)) > 1e-6:
                        errors.append(f"{tbl}:seq={r['seq']}:real_column_payload_mismatch:{rc}")
                if tbl == "portfolio_admissions" and str(r["decision"]).startswith("ADMITTED"):
                    admitted_triples.add((str(r["portfolio_id"]), str(r["strategy_id"]), str(r["signal_id"])))
                if tbl == "portfolio_settlements":
                    triple = (str(r["portfolio_id"]), str(r["strategy_id"]), str(r["signal_id"]))
                    if triple not in admitted_triples:
                        errors.append(f"{tbl}:seq={r['seq']}:orphan_settlement_without_admitted_row")
                sql_mirror[(tbl, str(r["record_hash"]))] = (str(r["prev_hash"]), payload)
                expected_prev = str(r["record_hash"])

        # 3. Verify portfolio_events.jsonl existence, JSON validity, exact row count, and line-by-line parity
        total_sql_rows = sum(counts.values())
        if total_sql_rows > 0:
            if not jsonl_exists:
                errors.append("missing_portfolio_events_jsonl")
            else:
                if len(raw_jsonl_lines) != total_sql_rows:
                    errors.append(f"jsonl_row_count_mismatch:jsonl={len(raw_jsonl_lines)}_vs_sql={total_sql_rows}")
                seen_jsonl: set[tuple[str, str]] = set()
                for idx, ln in enumerate(raw_jsonl_lines, start=1):
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        errors.append(f"jsonl_line_{idx}:invalid_json")
                        continue
                    k = (str(obj.get("table", "")), str(obj.get("record_hash", "")))
                    if k in seen_jsonl:
                        errors.append(f"jsonl_line_{idx}:duplicate_hash")
                        continue
                    seen_jsonl.add(k)
                    if k not in sql_mirror:
                        errors.append(f"jsonl_line_{idx}:hash_not_in_sqlite")
                        continue
                    sql_prev, sql_pl = sql_mirror[k]
                    if str(obj.get("prev_hash", "")) != sql_prev or obj.get("payload") != sql_pl:
                        errors.append(f"jsonl_line_{idx}:payload_or_prev_hash_mismatch")

        return {
            "status": "PASS" if not errors else "FAIL",
            "db_path": str(self.db_path),
            "jsonl_path": str(self.jsonl_path),
            "counts": counts,
            "triggers_verified": len(REQUIRED_P10B_TRIGGERS),
            "errors": errors,
        }
