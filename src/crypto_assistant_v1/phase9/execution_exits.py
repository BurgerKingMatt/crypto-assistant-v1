"""Phase 9 Section 5: Execution, Exit Architecture, Intrabar Ordering, Abstention, and Sizing Research.

Evaluates fixed vs ATR stops, fixed targets vs causal trailing stops, genuine time-based exits,
partial profit-taking with conservative intrabar ordering & gap-through stop fills, target-before-stop
probability, EV abstention thresholds, and risk-based / inverse-volatility sizing at strictly 1x leverage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.backtest.margin import (
    DEFAULT_TIER_SCHEDULES,
    InstrumentTierSchedule,
    check_liquidation_triggered,
    compute_isolated_liquidation_price,
    load_okx_mmr_tiers,
    lookup_position_tier,
)
from crypto_assistant_v1.backtest.metrics import evaluate_backtest_metrics
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase9.challengers import _load_dev_panels, generate_challenger_signals
from crypto_assistant_v1.phase9.preregistration import CHALLENGER_REGISTRY
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


@dataclass(frozen=True)
class ExitSizingPolicy:
    name: str
    stop_mode: str = "atr"  # "fixed", "atr", or "none" (genuine time-exit-only!)
    stop_value: float = 1.5
    target_mode: str = "fixed_atr"  # "fixed_atr", "fixed_pct", "trailing_atr", "time_only"
    target_value: float = 2.5
    horizon_bars: int = 12
    partial_tp_enabled: bool = False
    partial_tp_fraction: float = 0.50
    partial_tp_atr_mult: float = 1.0
    move_stop_to_be_after_partial: bool = True
    intrabar_ordering: str = "conservative"  # "conservative" (LIQ->SL->Partial->TP) or "optimistic" (LIQ->TP->SL)
    sizing_mode: str = "fixed_notional"  # "fixed_notional", "risk_based_stop", "inverse_vol"
    risk_per_trade_pct: float = 0.005
    target_ann_vol: float = 0.12
    max_position_fraction: float = 0.30
    min_net_ev: float | None = None
    abstain_rv_pct_above: float | None = None  # e.g. 0.92 matches V1 STRESS_VOL; 0.80 = HIGH+STRESS


def run_exit_policy_backtest(
    asset_signals: dict[str, pd.DataFrame],
    policy: ExitSizingPolicy,
    cost_params: CostParameters,
    mmr_tiers: dict[str, InstrumentTierSchedule] | None = None,
    initial_capital: float = 50_000.0,
) -> dict[str, Any]:
    """Causal portfolio simulator supporting gap-through fills, partial profit-taking, causal trailing stops, and sizing.

    Invariants enforced:
    1. Every raw fill price lies strictly within the bar's `[low, high]` range (gap-through SL fills at
       `min(open, sl_px)` for LONG / `max(open, sl_px)` for SHORT; TP fills at `max(open, tp)` / `min(open, tp)`).
    2. On explosive non-SL bars that traverse both `partial_px` and `tp_px` (or hit horizon expiry),
       partial TP executes sequentially FIRST for `partial_tp_fraction`, and remaining qty STILL evaluates
       `tp_px` / `horizon_bars` on that bar (zero skipped partials, zero bypassed horizon exits).
    3. Breakeven stop moves and trailing stop ratchets update STRICTLY at bar close -> active NEXT bar only.
    4. 8h funding mark notional uses bar `open` (zero 1h-ahead `close` look-ahead).
    5. `STOP_LOSS` exits apply `1.5x` slippage multiplier and taker fee matching `backtest/engine.py`.
    """
    cost_model = TransactionCostModel(cost_params)
    tiers = mmr_tiers or DEFAULT_TIER_SCHEDULES

    all_ts_set: set[pd.Timestamp] = set()
    frames: dict[str, pd.DataFrame] = {}
    for sym, df in asset_signals.items():
        if df.empty:
            continue
        sub = df.copy()
        sub["timestamp"] = pd.to_datetime(sub["timestamp"], utc=True)
        sub = sub.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        if "rv_24" in sub.columns:
            sub["causal_rv_baseline"] = sub["rv_24"].expanding(min_periods=1).median().clip(lower=0.15).fillna(0.55)
            sub["causal_rv_pct"] = sub["rv_24"].rolling(720, min_periods=72).rank(pct=True).fillna(0.5)
        else:
            sub["causal_rv_baseline"] = 0.55
            sub["causal_rv_pct"] = 0.5
        if "atr_pct_14" not in sub.columns:
            tr = pd.concat(
                [
                    (sub["high"] - sub["low"]).abs(),
                    (sub["high"] - sub["close"].shift(1)).abs(),
                    (sub["low"] - sub["close"].shift(1)).abs(),
                ],
                axis=1,
            ).max(axis=1)
            sub["atr_pct_14"] = (tr.rolling(14, min_periods=5).mean() / sub["close"].replace(0.0, np.nan)).fillna(0.015)
        frames[sym] = sub.set_index("timestamp")
        all_ts_set.update(sub["timestamp"])

    timeline = sorted(all_ts_set)
    pending: dict[str, dict[str, Any]] = {}
    open_pos: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    eq_curve: list[dict[str, Any]] = []
    free_cash = float(initial_capital)

    ambiguous_bars_count = 0
    out_of_bar_range_fills = 0

    for ts in timeline:
        # 1. Execute pending entries at bar open
        for sym in list(pending.keys()):
            if sym in open_pos or sym not in frames or ts not in frames[sym].index:
                pending.pop(sym, None)
                continue
            if len(open_pos) >= 3:
                pending.pop(sym, None)
                continue
            sig = pending.pop(sym)
            row = frames[sym].loc[ts]
            side = sig["action"]
            raw_open = float(row["open"])
            if not np.isfinite(raw_open) or raw_open <= 0:
                continue

            ct_val = tiers[sym].ct_val if sym in tiers else 1.0
            bar_qvol = (
                float(row["vol_quote"])
                if "vol_quote" in row and np.isfinite(row["vol_quote"]) and float(row["vol_quote"]) > 0
                else float(row["volume"]) * ct_val * raw_open
            )
            rv_base = float(row["causal_rv_baseline"])
            rv_now = float(row["rv_24"]) if "rv_24" in row and np.isfinite(row["rv_24"]) else rv_base
            vol_mult = rv_now / max(rv_base, 0.15)
            atr_pct = float(np.clip(sig["atr_pct"], 0.004, 0.10))

            if policy.stop_mode == "none":
                sl_pct: float | None = None
            elif policy.stop_mode == "fixed":
                sl_pct = float(policy.stop_value)
            else:
                sl_pct = float(np.clip(atr_pct * policy.stop_value, 0.006, 0.15))

            if policy.target_mode == "fixed_pct":
                tp_pct: float | None = float(policy.target_value)
            elif policy.target_mode == "fixed_atr":
                tp_pct = float(np.clip(atr_pct * policy.target_value, 0.010, 0.25))
            else:
                tp_pct = None

            total_eq = free_cash + sum(p["margin_usdt"] for p in open_pos.values())
            if total_eq <= 10.0 or free_cash <= 10.0:
                continue

            if policy.sizing_mode == "risk_based_stop":
                risk_usdt = total_eq * policy.risk_per_trade_pct
                eff_sl = sl_pct if sl_pct is not None else max(atr_pct * 1.5, 0.01)
                target_notional = risk_usdt / max(eff_sl, 0.005)
                notional = min(target_notional, total_eq * policy.max_position_fraction, free_cash * 0.95)
            elif policy.sizing_mode == "inverse_vol":
                safe_rv = max(rv_now, 0.15)
                vol_weight = min(policy.max_position_fraction, (policy.target_ann_vol / safe_rv) * 0.33)
                notional = min(total_eq * vol_weight, free_cash * 0.95)
            else:
                notional = min(total_eq * policy.max_position_fraction, free_cash * 0.95)

            if notional < 50.0:
                continue

            slip_in = cost_model.one_way_slippage_rate(notional, bar_qvol, vol_mult)
            entry_px = raw_open * (1.0 + slip_in) if side == "LONG" else raw_open * (1.0 - slip_in)
            fee_in = notional * cost_model.entry_fee_rate
            if free_cash < notional + fee_in:
                continue
            free_cash -= (notional + fee_in)

            qty = notional / entry_px
            tier, _ = lookup_position_tier(sym, notional, entry_px, tiers)
            liq_px = compute_isolated_liquidation_price(side=side, entry_price=entry_px, leverage=1.0, mmr=tier.mmr)

            sl_px = (
                (entry_px * (1.0 - sl_pct) if side == "LONG" else entry_px * (1.0 + sl_pct))
                if sl_pct is not None
                else None
            )
            tp_px = (
                (entry_px * (1.0 + tp_pct) if side == "LONG" else entry_px * (1.0 - tp_pct))
                if tp_pct is not None
                else None
            )
            partial_px = None
            if policy.partial_tp_enabled:
                p_dist = float(np.clip(atr_pct * policy.partial_tp_atr_mult, 0.006, 0.12))
                partial_px = entry_px * (1.0 + p_dist) if side == "LONG" else entry_px * (1.0 - p_dist)

            open_pos[sym] = {
                "symbol": sym,
                "side": side,
                "entry_ts": ts,
                "entry_raw_px": raw_open,
                "entry_px": entry_px,
                "init_notional": notional,
                "rem_qty": qty,
                "margin_usdt": notional,
                "fee_usdt": fee_in,
                "slip_usdt": qty * abs(entry_px - raw_open),
                "funding_usdt": 0.0,
                "realized_partial_post_slip": 0.0,
                "realized_partial_gross_raw": 0.0,
                "sl_px": sl_px,
                "tp_px": tp_px,
                "partial_px": partial_px,
                "partial_done": False,
                "trail_dist_pct": float(np.clip(atr_pct * policy.target_value, 0.008, 0.15)) if policy.target_mode == "trailing_atr" else None,
                "best_extreme_px": entry_px,
                "liq_px": liq_px,
                "bars_held": 0,
                "entry_vol_regime": str(sig.get("vol_regime", "NORMAL_VOL")),
                "entry_trend_regime": str(sig.get("trend_regime", "UNKNOWN")),
            }

        # 2. Evaluate open positions on bar [open, high, low, close]
        for sym in list(open_pos.keys()):
            if sym not in frames or ts not in frames[sym].index:
                continue
            pos = open_pos[sym]
            row = frames[sym].loc[ts]
            bar_open = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
            side = pos["side"]
            ct_val = tiers[sym].ct_val if sym in tiers else 1.0
            bar_qvol = (
                float(row["vol_quote"])
                if "vol_quote" in row and np.isfinite(row["vol_quote"]) and float(row["vol_quote"]) > 0
                else float(row["volume"]) * ct_val * bar_open
            )
            rv_base = float(row["causal_rv_baseline"])
            rv_now = float(row["rv_24"]) if "rv_24" in row and np.isfinite(row["rv_24"]) else rv_base
            vol_mult = rv_now / max(rv_base, 0.15)

            # Strictly causal 8h funding mark notional at bar OPEN (no 1h-ahead close leakage!)
            if ts.hour in (0, 8, 16) and ts.minute == 0 and pos["bars_held"] > 0:
                fr = float(row["funding_rate"]) if "funding_rate" in row and np.isfinite(row["funding_rate"]) else 0.0
                f_cost = (pos["rem_qty"] * bar_open) * fr if side == "LONG" else -(pos["rem_qty"] * bar_open) * fr
                pos["funding_usdt"] += f_cost
                free_cash -= f_cost

            pos["bars_held"] += 1

            hit_liq = check_liquidation_triggered(side, high, low, pos["liq_px"])
            hit_sl = False
            if pos["sl_px"] is not None:
                hit_sl = (low <= pos["sl_px"]) if side == "LONG" else (high >= pos["sl_px"])
            hit_tp = False
            if pos["tp_px"] is not None:
                hit_tp = (high >= pos["tp_px"]) if side == "LONG" else (low <= pos["tp_px"])
            hit_partial = False
            if pos["partial_px"] is not None and not pos["partial_done"]:
                hit_partial = (high >= pos["partial_px"]) if side == "LONG" else (low <= pos["partial_px"])

            if hit_sl and (hit_tp or hit_partial):
                ambiguous_bars_count += 1

            exit_reason: str | None = None
            raw_exit_px: float | None = None
            be_move_after_bar = False

            if hit_liq:
                exit_reason = "LIQUIDATION"
                raw_exit_px = pos["liq_px"]
            elif policy.intrabar_ordering == "conservative":
                # Conservative: SL ALWAYS wins over Partial/Full TP in same bar
                if hit_sl:
                    exit_reason = "STOP_LOSS"
                    # Exact gap-through fill inside [low, high] (mirrors backtest/engine.py)
                    raw_exit_px = min(bar_open, pos["sl_px"]) if side == "LONG" else max(bar_open, pos["sl_px"])
                else:
                    # Sequential partial TP on non-SL bars (never skipped even if full TP or horizon also hits!)
                    if hit_partial:
                        raw_part_px = (
                            max(bar_open, pos["partial_px"]) if side == "LONG" else min(bar_open, pos["partial_px"])
                        )
                        if raw_part_px < low - 1e-9 or raw_part_px > high + 1e-9:
                            out_of_bar_range_fills += 1
                        frac = policy.partial_tp_fraction
                        p_qty = pos["rem_qty"] * frac
                        p_notional_raw = p_qty * raw_part_px
                        slip_p = cost_model.one_way_slippage_rate(p_notional_raw, bar_qvol, vol_mult)
                        exec_p = raw_part_px * (1.0 - slip_p) if side == "LONG" else raw_part_px * (1.0 + slip_p)
                        post_slip_p = (
                            (exec_p - pos["entry_px"]) * p_qty if side == "LONG" else (pos["entry_px"] - exec_p) * p_qty
                        )
                        gross_raw_p = (
                            (raw_part_px - pos["entry_raw_px"]) * p_qty
                            if side == "LONG"
                            else (pos["entry_raw_px"] - raw_part_px) * p_qty
                        )
                        fee_p = (p_qty * exec_p) * cost_model.exit_fee_rate
                        rel_margin = pos["margin_usdt"] * frac
                        free_cash += rel_margin + post_slip_p - fee_p
                        pos["margin_usdt"] -= rel_margin
                        pos["rem_qty"] -= p_qty
                        pos["fee_usdt"] += fee_p
                        pos["slip_usdt"] += p_qty * abs(raw_part_px - exec_p)
                        pos["realized_partial_post_slip"] += post_slip_p
                        pos["realized_partial_gross_raw"] += gross_raw_p
                        pos["partial_done"] = True
                        if policy.move_stop_to_be_after_partial:
                            be_move_after_bar = True

                    # Still evaluate full TP and horizon expiry for remaining quantity on this same bar!
                    if hit_tp:
                        exit_reason = "TAKE_PROFIT"
                        raw_exit_px = max(bar_open, pos["tp_px"]) if side == "LONG" else min(bar_open, pos["tp_px"])
                    elif pos["bars_held"] >= policy.horizon_bars:
                        exit_reason = "HORIZON_TIME_EXIT"
                        raw_exit_px = close
            else:
                # Optimistic (diagnostic bias comparison ONLY!): TP checked before SL
                if hit_tp:
                    exit_reason = "TAKE_PROFIT"
                    raw_exit_px = max(bar_open, pos["tp_px"]) if side == "LONG" else min(bar_open, pos["tp_px"])
                elif hit_sl:
                    exit_reason = "STOP_LOSS"
                    raw_exit_px = min(bar_open, pos["sl_px"]) if side == "LONG" else max(bar_open, pos["sl_px"])
                elif pos["bars_held"] >= policy.horizon_bars:
                    exit_reason = "HORIZON_TIME_EXIT"
                    raw_exit_px = close

            if exit_reason is not None and raw_exit_px is not None:
                if exit_reason != "LIQUIDATION" and (raw_exit_px < low - 1e-9 or raw_exit_px > high + 1e-9):
                    out_of_bar_range_fills += 1

                is_sl = exit_reason == "STOP_LOSS"
                slip_mult = 1.5 if is_sl else 1.0
                exit_notional_raw = pos["rem_qty"] * raw_exit_px
                slip_out = cost_model.one_way_slippage_rate(exit_notional_raw, bar_qvol, vol_mult * slip_mult)
                exec_out = raw_exit_px * (1.0 - slip_out) if side == "LONG" else raw_exit_px * (1.0 + slip_out)
                exit_fee_rate = (
                    cost_params.liquidation_fee_rate
                    if exit_reason == "LIQUIDATION"
                    else (cost_params.taker_fee_rate if is_sl else cost_model.exit_fee_rate)
                )
                fee_out = (pos["rem_qty"] * exec_out) * exit_fee_rate
                post_slip_rem = (
                    (exec_out - pos["entry_px"]) * pos["rem_qty"]
                    if side == "LONG"
                    else (pos["entry_px"] - exec_out) * pos["rem_qty"]
                )
                gross_raw_rem = (
                    (raw_exit_px - pos["entry_raw_px"]) * pos["rem_qty"]
                    if side == "LONG"
                    else (pos["entry_raw_px"] - raw_exit_px) * pos["rem_qty"]
                )
                total_post_slip = post_slip_rem + pos["realized_partial_post_slip"]
                total_gross_raw = gross_raw_rem + pos["realized_partial_gross_raw"]
                total_fee = pos["fee_usdt"] + fee_out
                total_slip = pos["slip_usdt"] + pos["rem_qty"] * abs(raw_exit_px - exec_out)
                net_pnl = total_post_slip - total_fee - pos["funding_usdt"]
                free_cash += max(0.0, pos["margin_usdt"] + post_slip_rem - fee_out)
                trades.append(
                    {
                        "symbol": sym,
                        "side": side,
                        "entry_ts": pos["entry_ts"],
                        "exit_ts": ts,
                        "bars_held": pos["bars_held"],
                        "exit_reason": exit_reason,
                        "partial_tp_filled": pos["partial_done"],
                        "init_notional_usdt": pos["init_notional"],
                        "raw_exit_px": raw_exit_px,
                        "gross_pnl_raw_usdt": total_gross_raw,
                        "fee_usdt": total_fee,
                        "funding_usdt": pos["funding_usdt"],
                        "slippage_usdt": total_slip,
                        "net_pnl_usdt": net_pnl,
                        "return_on_margin": net_pnl / max(pos["init_notional"], 1e-9),
                        "entry_vol_regime": pos["entry_vol_regime"],
                        "entry_trend_regime": pos["entry_trend_regime"],
                    }
                )
                open_pos.pop(sym, None)
            else:
                # Causal post-close stop ratchets -> active strictly starting NEXT bar
                if be_move_after_bar:
                    if side == "LONG":
                        pos["sl_px"] = max(pos["sl_px"], pos["entry_px"]) if pos["sl_px"] is not None else pos["entry_px"]
                    else:
                        pos["sl_px"] = min(pos["sl_px"], pos["entry_px"]) if pos["sl_px"] is not None else pos["entry_px"]
                if pos["trail_dist_pct"] is not None:
                    td = pos["trail_dist_pct"]
                    if side == "LONG":
                        pos["best_extreme_px"] = max(pos["best_extreme_px"], high)
                        cand_sl = pos["best_extreme_px"] * (1.0 - td)
                        pos["sl_px"] = max(pos["sl_px"], cand_sl) if pos["sl_px"] is not None else cand_sl
                    else:
                        pos["best_extreme_px"] = min(pos["best_extreme_px"], low)
                        cand_sl = pos["best_extreme_px"] * (1.0 + td)
                        pos["sl_px"] = min(pos["sl_px"], cand_sl) if pos["sl_px"] is not None else cand_sl

        # 3. Record equity curve
        unreal = 0.0
        locked = 0.0
        for sym, pos in open_pos.items():
            locked += pos["margin_usdt"]
            if sym in frames and ts in frames[sym].index:
                c_px = float(frames[sym].loc[ts]["close"])
                unreal += (c_px - pos["entry_px"]) * pos["rem_qty"] if pos["side"] == "LONG" else (pos["entry_px"] - c_px) * pos["rem_qty"]
        eq_curve.append({"timestamp": ts, "equity_usdt": free_cash + locked + unreal})

        # 4. Schedule new signals at bar close for next bar open
        for sym, df in frames.items():
            if sym in open_pos or ts not in df.index:
                continue
            row = df.loc[ts]
            act = str(row.get("action", "NO_ACTION"))
            if act not in ("LONG", "SHORT"):
                continue
            if policy.min_net_ev is not None:
                ev_val = float(row.get("decision_net_ev", row.get("net_ev_after_cost", 0.0)))
                if not np.isfinite(ev_val) or ev_val < policy.min_net_ev:
                    continue
            if policy.abstain_rv_pct_above is not None and float(row["causal_rv_pct"]) >= policy.abstain_rv_pct_above:
                continue
            pending[sym] = {
                "action": act,
                "atr_pct": float(row["atr_pct_14"]),
                "vol_regime": str(row.get("vol_regime", "NORMAL_VOL")),
                "trend_regime": "TREND" if abs(float(row.get("ret_24", 0.0))) > 0.02 else "RANGE",
            }

    eq_df = pd.DataFrame(eq_curve)
    if not eq_df.empty:
        eq_df["date_utc"] = pd.to_datetime(eq_df["timestamp"], utc=True).dt.floor("D")
        daily_eq = eq_df.groupby("date_utc", as_index=False)["equity_usdt"].last()
        daily_eq["daily_pnl_usdt"] = daily_eq["equity_usdt"].diff()
        daily_eq.loc[daily_eq.index[0], "daily_pnl_usdt"] = daily_eq.loc[daily_eq.index[0], "equity_usdt"] - initial_capital
        prev_eq = daily_eq["equity_usdt"].shift(1).fillna(initial_capital)
        daily_eq["daily_return"] = daily_eq["daily_pnl_usdt"] / prev_eq.clip(lower=1.0)
        final_eq = float(eq_df["equity_usdt"].iloc[-1])
    else:
        daily_eq = pd.DataFrame(columns=["date_utc", "equity_usdt", "daily_pnl_usdt", "daily_return"])
        final_eq = float(initial_capital)

    total_fees_val = float(sum(t["fee_usdt"] for t in trades))
    total_slip_val = float(sum(t["slippage_usdt"] for t in trades))
    total_fund_cost_val = float(sum(t["funding_usdt"] for t in trades))
    liq_cnt = sum(1 for t in trades if t["exit_reason"] == "LIQUIDATION")
    bt_stub = {
        "trades": trades,
        "daily_equity": daily_eq,
        "summary_raw": {
            "market_type": "perp",
            "leverage": 1.0,
            "is_stress_test_unauthorized": False,
            "initial_capital_usdt": initial_capital,
            "final_equity_usdt": round(final_eq, 2),
            "total_fees_usdt": round(total_fees_val, 2),
            "total_slippage_usdt": round(total_slip_val, 2),
            "total_funding_pnl_usdt": round(-total_fund_cost_val, 2),
            "liquidation_count": liq_cnt,
            "liquidity_capped_entries": 0,
            "tier_rejected_entries": 0,
        },
    }
    m = evaluate_backtest_metrics(bt_stub, daily_profit_target_usdt=200.0, bootstrap_iterations=1000, bootstrap_block_days=5)
    tp_hits = sum(1 for t in trades if t["exit_reason"] == "TAKE_PROFIT")
    sl_hits = sum(1 for t in trades if t["exit_reason"] == "STOP_LOSS")
    part_hits = sum(1 for t in trades if t["partial_tp_filled"])
    tbs_rate = tp_hits / max(tp_hits + sl_hits, 1) if (tp_hits + sl_hits) > 0 else None
    calmar = (float(m.get("roi_pct", 0.0)) / max(float(m.get("max_drawdown_pct", 0.0)), 0.1)) if trades else 0.0
    return {
        "policy": policy.name,
        "trade_count": int(m.get("trade_count", 0)),
        "net_profit_usdt": float(m.get("net_profit_usdt", 0.0)),
        "roi_pct": float(m.get("roi_pct", 0.0)),
        "sharpe_ratio": float(m.get("sharpe_ratio", 0.0)),
        "sortino_ratio": float(m.get("sortino_ratio", 0.0)),
        "profit_factor": float(m.get("profit_factor", 0.0)),
        "max_drawdown_pct": float(m.get("max_drawdown_pct", 0.0)),
        "calmar_ratio": round(float(calmar), 4),
        "win_rate": round(float(m.get("win_rate_pct", 0.0)) / 100.0, 4),
        "tp_hits": tp_hits,
        "sl_hits": sl_hits,
        "partial_tp_fills": part_hits,
        "target_before_stop_rate": round(float(tbs_rate), 4) if tbs_rate is not None else None,
        "ambiguous_same_bar_sl_tp_events": int(ambiguous_bars_count),
        "out_of_bar_range_fills": int(out_of_bar_range_fills),
        "avg_bars_held": round(float(np.mean([t["bars_held"] for t in trades])), 2) if trades else 0.0,
        "total_costs_usdt": round(total_fees_val + total_fund_cost_val + total_slip_val, 2),
    }


def run_phase9_execution_exit_research(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Run Section 5 systematic execution, exit, intrabar ordering, abstention, and sizing experiments."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)

    p4 = json.loads((cfg.artifacts_dir / "backtest" / "phase4_backtest_report.json").read_text(encoding="utf-8"))
    perp_params = CostParameters(**p4["cost_assumptions"]["perp"])
    mmr_tiers = load_okx_mmr_tiers(cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json")

    v1_wf_12h = {
        sym: pd.read_parquet(cfg.artifacts_dir / "backtest" / f"wf_oos_signals_{sym}_12h.parquet")
        for sym in cfg.core_instruments
    }
    dev_panels = _load_dev_panels(cfg)
    chal_f_sigs = {
        sym: generate_challenger_signals("CHAL_F_FUNDING_BASIS_DISLOC", p, CHALLENGER_REGISTRY[5]["frozen_params"])
        for sym, p in dev_panels.items()
    }

    # Experiment Group A: Fixed vs ATR Stops, Trailing, Genuine Time-Exit-Only (stop_mode="none"), Partial TP
    exit_policies = [
        ExitSizingPolicy("FIXED_SL_1.5PCT_TP_2.5PCT", stop_mode="fixed", stop_value=0.015, target_mode="fixed_pct", target_value=0.025, horizon_bars=12),
        ExitSizingPolicy("FIXED_SL_2.5PCT_TP_4.0PCT", stop_mode="fixed", stop_value=0.025, target_mode="fixed_pct", target_value=0.040, horizon_bars=24),
        ExitSizingPolicy("ATR_SL_1.0x_TP_2.0x", stop_mode="atr", stop_value=1.0, target_mode="fixed_atr", target_value=2.0, horizon_bars=12),
        ExitSizingPolicy("ATR_SL_1.5x_TP_2.5x", stop_mode="atr", stop_value=1.5, target_mode="fixed_atr", target_value=2.5, horizon_bars=12),
        ExitSizingPolicy("ATR_SL_2.0x_TP_3.0x", stop_mode="atr", stop_value=2.0, target_mode="fixed_atr", target_value=3.0, horizon_bars=24),
        ExitSizingPolicy("TRAILING_STOP_1.5x_ATR_H24", stop_mode="atr", stop_value=1.5, target_mode="trailing_atr", target_value=1.5, horizon_bars=24),
        ExitSizingPolicy("TIME_EXIT_ONLY_4H", stop_mode="none", stop_value=0.0, target_mode="time_only", target_value=0.0, horizon_bars=4),
        ExitSizingPolicy("TIME_EXIT_ONLY_12H", stop_mode="none", stop_value=0.0, target_mode="time_only", target_value=0.0, horizon_bars=12),
        ExitSizingPolicy("TIME_EXIT_ONLY_24H", stop_mode="none", stop_value=0.0, target_mode="time_only", target_value=0.0, horizon_bars=24),
        ExitSizingPolicy("TIME_EXIT_ONLY_48H", stop_mode="none", stop_value=0.0, target_mode="time_only", target_value=0.0, horizon_bars=48),
        ExitSizingPolicy(
            "PARTIAL_TP_50PCT_AT_1ATR_PLUS_BE",
            stop_mode="atr",
            stop_value=1.5,
            target_mode="fixed_atr",
            target_value=2.5,
            horizon_bars=24,
            partial_tp_enabled=True,
            partial_tp_fraction=0.50,
            partial_tp_atr_mult=1.0,
            move_stop_to_be_after_partial=True,
        ),
    ]
    exit_exp_v1 = [run_exit_policy_backtest(v1_wf_12h, pol, perp_params, mmr_tiers) for pol in exit_policies]
    exit_exp_chal_f = [run_exit_policy_backtest(chal_f_sigs, pol, perp_params, mmr_tiers) for pol in exit_policies]

    # Experiment Group B: Conservative vs Optimistic Intrabar Ordering Audit
    intrabar_audit = {
        "v1_wf_12h_conservative_sl_first": run_exit_policy_backtest(
            v1_wf_12h,
            ExitSizingPolicy("INTRABAR_CONSERVATIVE_SL_FIRST", stop_mode="atr", stop_value=1.0, target_mode="fixed_atr", target_value=1.5, horizon_bars=12, intrabar_ordering="conservative"),
            perp_params,
            mmr_tiers,
        ),
        "v1_wf_12h_optimistic_tp_first_bias_check": run_exit_policy_backtest(
            v1_wf_12h,
            ExitSizingPolicy("INTRABAR_OPTIMISTIC_TP_FIRST", stop_mode="atr", stop_value=1.0, target_mode="fixed_atr", target_value=1.5, horizon_bars=12, intrabar_ordering="optimistic"),
            perp_params,
            mmr_tiers,
        ),
    }
    intrabar_audit["phantom_optimism_pnl_bias_usdt"] = round(
        intrabar_audit["v1_wf_12h_optimistic_tp_first_bias_check"]["net_profit_usdt"]
        - intrabar_audit["v1_wf_12h_conservative_sl_first"]["net_profit_usdt"],
        2,
    )

    # Experiment Group C: Trade Abstention Thresholds (starting at Phase-4 pre-gated 10 bps floor + STRESS_VOL P92 & HIGH+STRESS P80)
    abstention_exp = [
        run_exit_policy_backtest(
            v1_wf_12h,
            ExitSizingPolicy(f"ABSTAIN_MIN_EV_{int(ev*10000)}BPS", stop_mode="atr", stop_value=1.5, target_mode="fixed_atr", target_value=2.5, horizon_bars=12, min_net_ev=ev),
            perp_params,
            mmr_tiers,
        )
        for ev in (0.0010, 0.0020, 0.0040, 0.0060)
    ]
    abstention_exp.append(
        run_exit_policy_backtest(
            v1_wf_12h,
            ExitSizingPolicy("ABSTAIN_MIN_EV_20BPS_PLUS_NO_STRESS_VOL_P92", stop_mode="atr", stop_value=1.5, target_mode="fixed_atr", target_value=2.5, horizon_bars=12, min_net_ev=0.0020, abstain_rv_pct_above=0.92),
            perp_params,
            mmr_tiers,
        )
    )
    abstention_exp.append(
        run_exit_policy_backtest(
            v1_wf_12h,
            ExitSizingPolicy("ABSTAIN_MIN_EV_20BPS_PLUS_NO_HIGH_STRESS_VOL_P80", stop_mode="atr", stop_value=1.5, target_mode="fixed_atr", target_value=2.5, horizon_bars=12, min_net_ev=0.0020, abstain_rv_pct_above=0.80),
            perp_params,
            mmr_tiers,
        )
    )

    # Experiment Group D: Position Sizing Robustness (1x leverage ONLY!)
    sizing_policies = [
        ExitSizingPolicy("SIZE_FIXED_NOTIONAL_30PCT", sizing_mode="fixed_notional", max_position_fraction=0.30, horizon_bars=12),
        ExitSizingPolicy("SIZE_RISK_BASED_0.5PCT_PER_TRADE", sizing_mode="risk_based_stop", risk_per_trade_pct=0.005, max_position_fraction=0.30, horizon_bars=12),
        ExitSizingPolicy("SIZE_RISK_BASED_0.25PCT_PER_TRADE", sizing_mode="risk_based_stop", risk_per_trade_pct=0.0025, max_position_fraction=0.30, horizon_bars=12),
        ExitSizingPolicy("SIZE_INVERSE_VOL_12PCT_TARGET", sizing_mode="inverse_vol", target_ann_vol=0.12, max_position_fraction=0.30, horizon_bars=12),
    ]
    sizing_exp_v1 = [run_exit_policy_backtest(v1_wf_12h, pol, perp_params, mmr_tiers) for pol in sizing_policies]
    sizing_exp_chal_f = [run_exit_policy_backtest(chal_f_sigs, pol, perp_params, mmr_tiers) for pol in sizing_policies]

    now_utc = utc_now_iso()
    report = {
        "section": "PHASE_9_SECTION_5_EXECUTION_AND_EXIT_RESEARCH",
        "generated_at_utc": now_utc,
        "generated_at_beijing": format_beijing(now_utc),
        "safety_contract": safety,
        "leverage_policy": "STRICTLY_1X_ROBUSTNESS_ONLY (never optimizing leverage or headline ROI)",
        "exit_architecture_experiments": {
            "v1_wf_12h_signal_stream": exit_exp_v1,
            "challenger_f_funding_basis_stream": exit_exp_chal_f,
        },
        "intrabar_ordering_audit": intrabar_audit,
        "trade_abstention_ev_threshold_sweep": abstention_exp,
        "position_sizing_robustness": {
            "v1_wf_12h_signal_stream": sizing_exp_v1,
            "challenger_f_funding_basis_stream": sizing_exp_chal_f,
        },
    }
    (out_dir / "execution_exit_research.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
