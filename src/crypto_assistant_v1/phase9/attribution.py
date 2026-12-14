"""Phase 9 Section 2: Deep Loss Attribution across all 30 rejected Phase 4 strategies.

Quantifies gross vs net PnL, exact decomposition of fees / funding / bid-ask spread / impact slippage,
directional accuracy, calibration, target-before-stop accuracy, holding periods, turnover,
long vs short, BTC vs ETH vs SOL, weekday vs weekend, trend / range / volatility regimes,
realized MFE/MAE, stop-then-recover diagnostics, and root-cause loss share attribution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.backtest.engine import BacktestConfig
from crypto_assistant_v1.backtest.margin import (
    DEFAULT_TIER_SCHEDULES,
    InstrumentTierSchedule,
    check_liquidation_triggered,
    compute_isolated_liquidation_price,
    load_okx_mmr_tiers,
    lookup_position_tier,
)
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.features.engineering import build_causal_feature_frame
from crypto_assistant_v1.models.calibration import compute_calibration_metrics
from crypto_assistant_v1.models.targets import build_horizon_targets, horizon_to_bars
from crypto_assistant_v1.models.training import _fit_and_predict_split, _load_parquet_safe, _re_gate_for_spot
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def _split_spread_and_impact_rate(
    cost_model: TransactionCostModel,
    order_notional_usdt: float,
    bar_quote_volume_usdt: float,
    vol_multiplier: float,
) -> tuple[float, float, float]:
    """Decompose `one_way_slippage_rate` identically into (half_spread_rate, impact_rate, total_rate)."""
    vol_mult = float(np.clip(vol_multiplier if np.isfinite(vol_multiplier) else 1.0, 0.8, 4.0))
    half_spread_bps = cost_model.params.base_half_spread_bps * vol_mult
    safe_vol = max(float(bar_quote_volume_usdt) if np.isfinite(bar_quote_volume_usdt) else 1e6, 10_000.0)
    participation = max(0.0, float(order_notional_usdt) / safe_vol)
    impact_bps = cost_model.params.impact_coefficient_bps * np.sqrt(participation) * vol_mult
    raw_total = half_spread_bps + impact_bps
    capped_total = min(raw_total, 250.0)
    if raw_total > 1e-12:
        scale = capped_total / raw_total
        spread_rate = (half_spread_bps * scale) / 10000.0
        impact_rate = (impact_bps * scale) / 10000.0
    else:
        spread_rate, impact_rate = 0.0, 0.0
    return float(spread_rate), float(impact_rate), float(capped_total / 10000.0)


def run_attributed_backtest(
    asset_signals: dict[str, pd.DataFrame],
    bt_cfg: BacktestConfig,
    mmr_tiers: dict[str, InstrumentTierSchedule] | None = None,
) -> dict[str, Any]:
    """Mirror `run_portfolio_backtest` identically while logging exact per-trade cost, regime, and MFE/MAE attribution."""
    cost_model = TransactionCostModel(bt_cfg.cost_params)
    tier_schedules = mmr_tiers or DEFAULT_TIER_SCHEDULES
    allow_short = bt_cfg.allow_short and (bt_cfg.market_type == "perp")

    all_ts_set: set[pd.Timestamp] = set()
    indexed_frames: dict[str, pd.DataFrame] = {}
    for sym, df in asset_signals.items():
        if df.empty:
            continue
        sub = df.copy()
        sub["timestamp"] = pd.to_datetime(sub["timestamp"], utc=True)
        sub = sub.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        if "rv_24" in sub.columns:
            sub["causal_rv_baseline"] = sub["rv_24"].expanding(min_periods=1).median().clip(lower=0.15).fillna(0.55)
        else:
            sub["causal_rv_baseline"] = 0.55
        sub = sub.set_index("timestamp")
        indexed_frames[sym] = sub
        all_ts_set.update(sub.index)

    timeline = sorted(all_ts_set)
    pending_orders: dict[str, dict[str, Any]] = {}
    open_positions: dict[str, dict[str, Any]] = {}
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []

    free_cash = float(bt_cfg.initial_capital_usdt)

    for ts in timeline:
        # 1. Execute pending orders at bar open
        for sym in list(pending_orders.keys()):
            if sym in open_positions or sym not in indexed_frames or ts not in indexed_frames[sym].index:
                pending_orders.pop(sym, None)
                continue
            if len(open_positions) >= bt_cfg.max_concurrent_positions:
                pending_orders.pop(sym, None)
                continue

            sig = pending_orders.pop(sym)
            row = indexed_frames[sym].loc[ts]
            side = sig["action"]
            if side == "SHORT" and not allow_short:
                continue

            raw_open = float(row["open"])
            if not np.isfinite(raw_open) or raw_open <= 0:
                continue

            ct_val = tier_schedules[sym].ct_val if (bt_cfg.market_type == "perp" and sym in tier_schedules) else 1.0
            bar_qvol = (
                float(row["vol_quote"])
                if "vol_quote" in row and np.isfinite(row["vol_quote"]) and float(row["vol_quote"]) > 0
                else float(row["volume"]) * ct_val * raw_open
            )
            rv_base = float(row["causal_rv_baseline"])
            rv_now = float(row["rv_24"]) if "rv_24" in row and np.isfinite(row["rv_24"]) else rv_base
            vol_mult = rv_now / max(rv_base, 0.15)

            current_equity = free_cash + sum(p["initial_margin_usdt"] for p in open_positions.values())
            if current_equity <= bt_cfg.initial_capital_usdt * 0.05:
                continue

            sl_dist = float(np.clip(sig["sl_dist"], 0.005, 0.10))
            tp_dist = float(np.clip(sig["tp_dist"], 0.006, 0.15))

            slot_margin_cap = min(free_cash * 0.95, (current_equity / bt_cfg.max_concurrent_positions) * 0.95)
            lev_notional_cap = slot_margin_cap * bt_cfg.leverage
            if bt_cfg.stress_full_leverage_utilization:
                desired_notional = slot_margin_cap * 0.80 * bt_cfg.leverage
            else:
                risk_notional = (current_equity * bt_cfg.max_risk_per_trade_fraction * bt_cfg.leverage) / sl_dist
                desired_notional = min(risk_notional, lev_notional_cap)

            capped_notional = cost_model.cap_notional_by_liquidity(desired_notional, bar_qvol)
            if capped_notional < 50.0:
                continue

            if bt_cfg.market_type == "perp":
                tier, _ = lookup_position_tier(sym, capped_notional, raw_open, tier_schedules)
                mmr = tier.mmr
                if bt_cfg.leverage > tier.max_leverage or (1.0 / bt_cfg.leverage) < max(
                    tier.imr, mmr + bt_cfg.cost_params.liquidation_fee_rate + 0.005
                ):
                    continue
            else:
                mmr = 0.0

            entry_margin = capped_notional / bt_cfg.leverage
            spr_r, imp_r, slip_rate = _split_spread_and_impact_rate(cost_model, capped_notional, bar_qvol, vol_mult)
            entry_fee = capped_notional * cost_model.entry_fee_rate
            if entry_margin + entry_fee > free_cash:
                continue

            if side == "LONG":
                fill_px = raw_open * (1.0 + slip_rate)
                tp_px = fill_px * (1.0 + tp_dist)
                sl_px = fill_px * (1.0 - sl_dist)
            else:
                fill_px = raw_open * (1.0 - slip_rate)
                tp_px = fill_px * (1.0 - tp_dist)
                sl_px = fill_px * (1.0 + sl_dist)

            qty = capped_notional / fill_px
            free_cash -= (entry_margin + entry_fee)

            open_positions[sym] = {
                "symbol": sym,
                "side": side,
                "entry_time": ts,
                "entry_price_raw": raw_open,
                "entry_price_fill": fill_px,
                "qty": qty,
                "notional_usdt": capped_notional,
                "initial_margin_usdt": entry_margin,
                "leverage": bt_cfg.leverage,
                "mmr": mmr,
                "tp_price": tp_px,
                "sl_price": sl_px,
                "max_hold_bars": bt_cfg.horizon_bars,
                "bars_held": 0,
                "entry_fee_usdt": entry_fee,
                "entry_spread_usdt": qty * raw_open * spr_r,
                "entry_impact_usdt": qty * raw_open * imp_r,
                "funding_pnl_usdt": 0.0,
                "vol_regime": sig["vol_regime"],
                "trend_regime": sig["trend_regime"],
                "range_regime": sig["range_regime"],
                "is_weekend_entry": bool(ts.dayofweek >= 5),
                "prob": sig["prob"],
                "p_up_cal": sig["p_up_cal"],
                "p_tp_cal": sig["p_tp_cal"],
                "y_dir_actual": sig["y_dir_actual"],
                "y_tp_actual": sig["y_tp_actual"],
                "fwd_ret_exec": sig["fwd_ret_exec"],
                "max_hi": float("-inf"),
                "min_lo": float("inf"),
            }

        # 2. Update open positions
        for sym in list(open_positions.keys()):
            if sym not in indexed_frames or ts not in indexed_frames[sym].index:
                continue
            pos = open_positions[sym]
            row = indexed_frames[sym].loc[ts]
            bar_hi = float(row["high"])
            bar_lo = float(row["low"])
            bar_cl = float(row["close"])
            pos["max_hi"] = max(pos["max_hi"], bar_hi)
            pos["min_lo"] = min(pos["min_lo"], bar_lo)

            ct_val = tier_schedules[sym].ct_val if (bt_cfg.market_type == "perp" and sym in tier_schedules) else 1.0
            bar_qvol = (
                float(row["vol_quote"])
                if "vol_quote" in row and np.isfinite(row["vol_quote"]) and float(row["vol_quote"]) > 0
                else float(row["volume"]) * ct_val * bar_cl
            )
            rv_base = float(row["causal_rv_baseline"])
            rv_now = float(row["rv_24"]) if "rv_24" in row and np.isfinite(row["rv_24"]) else rv_base
            vol_mult = rv_now / max(rv_base, 0.15)

            if bt_cfg.market_type == "perp" and ts.minute == 0 and ts.hour in (0, 8, 16) and pos["bars_held"] > 0:
                fr = float(row["funding_rate"]) if "funding_rate" in row and np.isfinite(row["funding_rate"]) else 0.0
                mark_notional = pos["qty"] * float(row["open"])
                pos["funding_pnl_usdt"] += cost_model.funding_cashflow_usdt(pos["side"], mark_notional, fr)

            exit_reason: str | None = None
            exit_raw_px = bar_cl
            is_liquidated = False

            if bt_cfg.market_type == "perp":
                net_fund_rate = pos["funding_pnl_usdt"] / max(pos["notional_usdt"], 1e-9)
                liq_px = compute_isolated_liquidation_price(
                    side=pos["side"],
                    entry_price=pos["entry_price_fill"],
                    leverage=pos["leverage"],
                    mmr=pos["mmr"],
                    liquidation_fee_rate=bt_cfg.cost_params.liquidation_fee_rate,
                    net_funding_cashflow_rate=net_fund_rate,
                )
                if check_liquidation_triggered(pos["side"], bar_hi, bar_lo, liq_px):
                    is_liquidated = True
                    exit_reason = "LIQUIDATION"
                    exit_raw_px = liq_px

            if exit_reason is None:
                if pos["side"] == "LONG":
                    if bar_lo <= pos["sl_price"]:
                        exit_reason = "STOP_LOSS"
                        exit_raw_px = min(float(row["open"]), pos["sl_price"]) if float(row["open"]) <= pos["sl_price"] else pos["sl_price"]
                    elif bar_hi >= pos["tp_price"]:
                        exit_reason = "TAKE_PROFIT"
                        exit_raw_px = max(float(row["open"]), pos["tp_price"]) if float(row["open"]) >= pos["tp_price"] else pos["tp_price"]
                else:
                    if bar_hi >= pos["sl_price"]:
                        exit_reason = "STOP_LOSS"
                        exit_raw_px = max(float(row["open"]), pos["sl_price"]) if float(row["open"]) >= pos["sl_price"] else pos["sl_price"]
                    elif bar_lo <= pos["tp_price"]:
                        exit_reason = "TAKE_PROFIT"
                        exit_raw_px = min(float(row["open"]), pos["tp_price"]) if float(row["open"]) <= pos["tp_price"] else pos["tp_price"]

            pos["bars_held"] += 1
            if exit_reason is None and pos["bars_held"] >= pos["max_hold_bars"]:
                exit_reason = "HORIZON_EXIT"
                exit_raw_px = bar_cl

            if exit_reason is not None:
                if is_liquidated:
                    exit_fee = (pos["qty"] * exit_raw_px) * bt_cfg.cost_params.liquidation_fee_rate
                    net_pnl = -(pos["initial_margin_usdt"] + pos["entry_fee_usdt"])
                    gross_pnl_raw = pos["qty"] * (exit_raw_px - pos["entry_price_raw"]) if pos["side"] == "LONG" else pos["qty"] * (pos["entry_price_raw"] - exit_raw_px)
                    exit_spread_usdt = 0.0
                    exit_impact_usdt = 0.0
                else:
                    exit_notional = pos["qty"] * exit_raw_px
                    is_sl = exit_reason == "STOP_LOSS"
                    slip_mult = 1.5 if is_sl else 1.0
                    spr_r, imp_r, slip_rate = _split_spread_and_impact_rate(
                        cost_model, exit_notional, bar_qvol, vol_mult * slip_mult
                    )
                    if pos["side"] == "LONG":
                        exit_fill_px = exit_raw_px * (1.0 - slip_rate)
                        gross_pnl_raw = pos["qty"] * (exit_raw_px - pos["entry_price_raw"])
                        post_slip_pnl = pos["qty"] * (exit_fill_px - pos["entry_price_fill"])
                    else:
                        exit_fill_px = exit_raw_px * (1.0 + slip_rate)
                        gross_pnl_raw = pos["qty"] * (pos["entry_price_raw"] - exit_raw_px)
                        post_slip_pnl = pos["qty"] * (pos["entry_price_fill"] - exit_fill_px)

                    exit_fee_rate = bt_cfg.cost_params.taker_fee_rate if is_sl else cost_model.exit_fee_rate
                    exit_fee = (pos["qty"] * exit_fill_px) * exit_fee_rate
                    exit_spread_usdt = exit_notional * spr_r
                    exit_impact_usdt = exit_notional * imp_r

                    margin_returned = max(0.0, pos["initial_margin_usdt"] + post_slip_pnl + pos["funding_pnl_usdt"] - exit_fee)
                    free_cash += margin_returned
                    net_pnl = margin_returned - pos["initial_margin_usdt"] - pos["entry_fee_usdt"]

                # Trade-level realized MFE & MAE relative to raw entry
                if pos["side"] == "LONG":
                    mfe_pct = (pos["max_hi"] / pos["entry_price_raw"] - 1.0) * 100.0
                    mae_pct = (pos["min_lo"] / pos["entry_price_raw"] - 1.0) * 100.0
                    dir_correct = int(pos["y_dir_actual"] == 1.0) if np.isfinite(pos["y_dir_actual"]) else int(gross_pnl_raw > 0)
                    horizon_dir_favorable = bool(np.isfinite(pos["fwd_ret_exec"]) and pos["fwd_ret_exec"] > 0.0)
                else:
                    mfe_pct = (1.0 - pos["min_lo"] / pos["entry_price_raw"]) * 100.0
                    mae_pct = (1.0 - pos["max_hi"] / pos["entry_price_raw"]) * 100.0
                    dir_correct = int(pos["y_dir_actual"] == 0.0) if np.isfinite(pos["y_dir_actual"]) else int(gross_pnl_raw > 0)
                    horizon_dir_favorable = bool(np.isfinite(pos["fwd_ret_exec"]) and pos["fwd_ret_exec"] < 0.0)

                trades.append(
                    {
                        "symbol": pos["symbol"],
                        "side": pos["side"],
                        "entry_time_utc": pos["entry_time"].isoformat(),
                        "exit_time_utc": ts.isoformat(),
                        "bars_held": int(pos["bars_held"]),
                        "notional_usdt": float(pos["notional_usdt"]),
                        "initial_margin_usdt": float(pos["initial_margin_usdt"]),
                        "exit_reason": exit_reason,
                        "gross_pnl_raw_usdt": float(gross_pnl_raw),
                        "fees_usdt": float(pos["entry_fee_usdt"] + exit_fee),
                        "spread_usdt": float(pos["entry_spread_usdt"] + exit_spread_usdt),
                        "impact_slippage_usdt": float(pos["entry_impact_usdt"] + exit_impact_usdt),
                        "funding_pnl_usdt": float(pos["funding_pnl_usdt"]),
                        "net_pnl_usdt": float(net_pnl),
                        "vol_regime": pos["vol_regime"],
                        "trend_regime": pos["trend_regime"],
                        "range_regime": pos["range_regime"],
                        "day_type": "WEEKEND" if pos["is_weekend_entry"] else "WEEKDAY",
                        "prob_chosen": float(pos["prob"]),
                        "p_tp_cal": float(pos["p_tp_cal"]),
                        "dir_correct": dir_correct,
                        "tp_hit": int(exit_reason == "TAKE_PROFIT"),
                        "sl_hit": int(exit_reason == "STOP_LOSS"),
                        "horizon_exit": int(exit_reason == "HORIZON_EXIT"),
                        "stopped_out_but_horizon_favorable": int(exit_reason == "STOP_LOSS" and horizon_dir_favorable),
                        "mfe_pct": float(mfe_pct),
                        "mae_pct": float(mae_pct),
                    }
                )
                del open_positions[sym]

        mtm_equity = free_cash
        for sym, pos in open_positions.items():
            if sym in indexed_frames and ts in indexed_frames[sym].index:
                cl = float(indexed_frames[sym].loc[ts]["close"])
                unreal = pos["qty"] * (cl - pos["entry_price_fill"]) if pos["side"] == "LONG" else pos["qty"] * (pos["entry_price_fill"] - cl)
                mtm_equity += max(0.0, pos["initial_margin_usdt"] + unreal + pos["funding_pnl_usdt"])
            else:
                mtm_equity += pos["initial_margin_usdt"]
        equity_curve.append({"timestamp": ts, "equity_usdt": mtm_equity})

        # 4. Signal generation at bar close -> next bar open
        for sym, df_sym in indexed_frames.items():
            if sym in open_positions or ts not in df_sym.index:
                continue
            row = df_sym.loc[ts]
            act = str(row.get("action", "NO_ACTION"))
            if act in ("LONG", "SHORT"):
                ret_168 = float(row["ret_168"]) if "ret_168" in row and np.isfinite(row["ret_168"]) else 0.0
                trend_rg = "BULL" if ret_168 > 0.02 else ("BEAR" if ret_168 < -0.02 else "SIDEWAYS")
                er24 = abs(float(row["er_24"])) if "er_24" in row and np.isfinite(row["er_24"]) else 0.25
                range_rg = "TRENDING" if er24 >= 0.30 else "RANGING"
                p_tp = float(row["p_long_tp_before_sl_cal"]) if act == "LONG" else float(row["p_short_tp_before_sl_cal"])
                y_tp = float(row["y_long_tp_before_sl"]) if act == "LONG" else float(row["y_short_tp_before_sl"])
                pending_orders[sym] = {
                    "action": act,
                    "tp_dist": float(row.get("tp_dist", 0.02)),
                    "sl_dist": float(row.get("sl_dist", 0.015)),
                    "vol_regime": str(row.get("vol_regime", "NORMAL_VOL")),
                    "trend_regime": trend_rg,
                    "range_regime": range_rg,
                    "prob": float(row.get("decision_calibrated_prob", 0.5)),
                    "p_up_cal": float(row.get("p_up_calibrated", 0.5)),
                    "p_tp_cal": p_tp,
                    "y_dir_actual": float(row.get("y_dir", np.nan)),
                    "y_tp_actual": y_tp,
                    "fwd_ret_exec": float(row.get("fwd_ret_exec", np.nan)),
                }

    eq_df = pd.DataFrame(equity_curve)
    n_days = int(eq_df["timestamp"].dt.floor("D").nunique()) if not eq_df.empty else 0
    final_eq = float(eq_df["equity_usdt"].iloc[-1]) if not eq_df.empty else bt_cfg.initial_capital_usdt
    return {
        "trades": trades,
        "n_days": n_days,
        "initial_capital_usdt": bt_cfg.initial_capital_usdt,
        "final_equity_usdt": final_eq,
    }


def summarize_strategy_attribution(res: dict[str, Any], name: str) -> dict[str, Any]:
    """Compute complete deep loss attribution breakdown for a single strategy."""
    trades = res["trades"]
    init_cap = float(res["initial_capital_usdt"])
    n_days = max(1, int(res["n_days"]))
    net_total = float(res["final_equity_usdt"] - init_cap)

    if not trades:
        return {"strategy": name, "trade_count": 0, "net_pnl_usdt": round(net_total, 2)}

    tdf = pd.DataFrame(trades)
    gross_raw = float(tdf["gross_pnl_raw_usdt"].sum())
    fees = float(tdf["fees_usdt"].sum())
    spread = float(tdf["spread_usdt"].sum())
    impact = float(tdf["impact_slippage_usdt"].sum())
    funding = float(tdf["funding_pnl_usdt"].sum())
    trade_net_sum = float(tdf["net_pnl_usdt"].sum())
    total_friction = fees + spread + impact

    # Trading frequency & turnover
    trades_per_day = len(tdf) / n_days
    mean_hold_h = float(tdf["bars_held"].mean())
    median_hold_h = float(tdf["bars_held"].median())
    total_notional_two_way = float(tdf["notional_usdt"].sum() * 2.0)
    ann_turnover_x = (total_notional_two_way / init_cap) * (365.0 / n_days)

    # Prediction & calibration diagnostics on executed trades
    dir_acc = float(tdf["dir_correct"].mean() * 100.0)
    tp_hit_rate = float(tdf["tp_hit"].mean() * 100.0)
    sl_hit_rate = float(tdf["sl_hit"].mean() * 100.0)
    horizon_exit_rate = float(tdf["horizon_exit"].mean() * 100.0)
    pred_tp_mean = float(tdf["p_tp_cal"].mean() * 100.0)
    cal_on_trades = compute_calibration_metrics(tdf["dir_correct"].to_numpy(), tdf["prob_chosen"].to_numpy())
    sl_df = tdf[tdf["sl_hit"] == 1]
    sl_recovered_pct = float(sl_df["stopped_out_but_horizon_favorable"].mean() * 100.0) if len(sl_df) else 0.0

    def _slice_stats(col: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for val, g in tdf.groupby(col):
            p = g["net_pnl_usdt"].to_numpy()
            w = float(np.sum(p[p > 0]))
            l = float(np.abs(np.sum(p[p < 0])))
            out[str(val)] = {
                "trades": int(len(g)),
                "gross_pnl_usdt": round(float(g["gross_pnl_raw_usdt"].sum()), 2),
                "friction_usdt": round(float((g["fees_usdt"] + g["spread_usdt"] + g["impact_slippage_usdt"]).sum()), 2),
                "funding_usdt": round(float(g["funding_pnl_usdt"].sum()), 2),
                "net_pnl_usdt": round(float(g["net_pnl_usdt"].sum()), 2),
                "win_rate_pct": round(float(np.mean(p > 0) * 100.0), 2),
                "dir_acc_pct": round(float(g["dir_correct"].mean() * 100.0), 2),
                "profit_factor": round(w / l if l > 1e-9 else (999.0 if w > 0 else 0.0), 3),
                "avg_hold_h": round(float(g["bars_held"].mean()), 2),
            }
        return out

    # Root-cause classification
    total_loss = max(0.0, -trade_net_sum)
    neg_edge_component = max(0.0, -gross_raw)
    if total_loss > 1e-6:
        share_neg_raw_edge = min(100.0, neg_edge_component / total_loss * 100.0)
        share_friction = min(100.0, total_friction / total_loss * 100.0)
        share_funding_drag = min(100.0, max(0.0, -funding) / total_loss * 100.0)
    else:
        share_neg_raw_edge = share_friction = share_funding_drag = 0.0

    if gross_raw < 0 and abs(gross_raw) >= total_friction:
        primary_cause = "NEGATIVE_PREDICTIVE_EDGE_DOMINANT (amplified by costs & stress regimes)"
    elif gross_raw < 0:
        primary_cause = "COMBINED_NEGATIVE_EDGE_AND_EXECUTION_FRICTION"
    elif gross_raw >= 0 and trade_net_sum < 0:
        primary_cause = "WEAK_GROSS_EDGE_OVERWHELMED_BY_FEES_SPREAD_SLIPPAGE_AND_TURNOVER"
    else:
        primary_cause = "POSITIVE_IN_WINDOW"

    return {
        "strategy": name,
        "days": n_days,
        "trade_count": int(len(tdf)),
        "gross_pnl_before_costs_usdt": round(gross_raw, 2),
        "gross_roi_pct": round(gross_raw / init_cap * 100.0, 3),
        "net_pnl_after_costs_usdt": round(net_total, 2),
        "net_roi_pct": round(net_total / init_cap * 100.0, 3),
        "closed_trades_net_sum_usdt": round(trade_net_sum, 2),
        "cost_decomposition_usdt": {
            "fees_usdt": round(fees, 2),
            "bid_ask_spread_usdt": round(spread, 2),
            "impact_slippage_usdt": round(impact, 2),
            "total_execution_friction_usdt": round(total_friction, 2),
            "funding_net_pnl_usdt": round(funding, 2),
            "friction_as_pct_of_init_cap": round(total_friction / init_cap * 100.0, 2),
        },
        "turnover_and_holding": {
            "trades_per_day": round(trades_per_day, 3),
            "mean_hold_hours": round(mean_hold_h, 2),
            "median_hold_hours": round(median_hold_h, 2),
            "annualized_two_way_turnover_x": round(ann_turnover_x, 2),
        },
        "prediction_and_exit_quality": {
            "directional_accuracy_on_trades_pct": round(dir_acc, 2),
            "trade_calibration_ece": cal_on_trades.get("ece"),
            "trade_calibration_brier": cal_on_trades.get("brier_score"),
            "mean_predicted_tp_prob_pct": round(pred_tp_mean, 2),
            "actual_tp_before_sl_hit_rate_pct": round(tp_hit_rate, 2),
            "actual_sl_hit_rate_pct": round(sl_hit_rate, 2),
            "actual_horizon_exit_rate_pct": round(horizon_exit_rate, 2),
            "stopped_out_trades_later_favorable_at_horizon_pct": round(sl_recovered_pct, 2),
        },
        "excursion_distributions_pct": {
            "mfe_median_pct": round(float(tdf["mfe_pct"].median()), 3),
            "mfe_p75_pct": round(float(tdf["mfe_pct"].quantile(0.75)), 3),
            "mfe_p90_pct": round(float(tdf["mfe_pct"].quantile(0.90)), 3),
            "mae_median_pct": round(float(tdf["mae_pct"].median()), 3),
            "mae_p25_pct": round(float(tdf["mae_pct"].quantile(0.25)), 3),
            "mae_p10_pct": round(float(tdf["mae_pct"].quantile(0.10)), 3),
        },
        "by_side": _slice_stats("side"),
        "by_asset": _slice_stats("symbol"),
        "by_day_type": _slice_stats("day_type"),
        "by_trend_regime": _slice_stats("trend_regime"),
        "by_range_regime": _slice_stats("range_regime"),
        "by_vol_regime": _slice_stats("vol_regime"),
        "root_cause_diagnosis": {
            "primary_cause": primary_cause,
            "gross_edge_loss_share_of_net_loss_pct": round(share_neg_raw_edge, 1),
            "execution_friction_share_of_net_loss_pct": round(share_friction, 1),
            "funding_drag_share_of_net_loss_pct": round(share_funding_drag, 1),
        },
    }


def _reconstruct_dev_and_opened_holdout_signals(cfg: AppConfig) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, dict[str, pd.DataFrame]]]:
    """Load saved WF OOS signals and reconstruct opened-holdout signals (strictly as development attribution data)."""
    core_dir = cfg.data_dir / "core"
    intel_dir = cfg.data_dir / "intelligence"
    bt_dir = cfg.artifacts_dir / "backtest"
    macro_panel = _load_parquet_safe(intel_dir / "macro_panel_lag_safe.parquet")
    p4 = json.loads((bt_dir / "phase4_backtest_report.json").read_text(encoding="utf-8"))
    perp_cm = TransactionCostModel(CostParameters(**p4["cost_assumptions"]["perp"]))
    min_net_ev = float(cfg.backtest.get("min_net_ev_threshold", 0.0010))
    tp_mult = float(cfg.modeling.get("barrier_atr_multiple_tp", 1.5))
    sl_mult = float(cfg.modeling.get("barrier_atr_multiple_sl", 1.0))
    wf_cfg = cfg.modeling.get("walk_forward", {})
    seed = int(cfg.project.get("random_seed", 42))
    dev_ratio = 1.0 - float(cfg.modeling.get("chronological_split", {}).get("oos_test_ratio", 0.25))

    # Build 1h causal frames once to enrich WF signals with `er_24` (range regime) and reconstruct opened holdout
    feat_1h: dict[str, pd.DataFrame] = {}
    for sym in cfg.core_instruments:
        f1h = build_causal_feature_frame(
            ohlcv_perp=pd.read_parquet(core_dir / "ohlcv" / f"{sym}_swap_1h.parquet"),
            ohlcv_spot=pd.read_parquet(core_dir / "ohlcv" / f"{sym}_spot_1h.parquet"),
            basis_df=_load_parquet_safe(core_dir / "derivatives" / f"{sym}_basis_1h.parquet"),
            funding_df=_load_parquet_safe(core_dir / "derivatives" / f"{sym}_funding_8h_combined.parquet"),
            oi_df=_load_parquet_safe(core_dir / "derivatives" / f"{sym}_oi_1h.parquet"),
            spot_taker_df=_load_parquet_safe(core_dir / "derivatives" / f"{sym}_spot_taker_1h.parquet"),
            perp_taker_df=_load_parquet_safe(core_dir / "derivatives" / f"{sym}_perp_taker_1h.parquet"),
            macro_panel_df=macro_panel,
            timeframe="1h",
        )
        feat_1h[sym] = f1h

    wf_map: dict[str, dict[str, pd.DataFrame]] = {}
    uh_map: dict[str, dict[str, pd.DataFrame]] = {}

    for horizon in ("4h", "12h", "24h"):
        wf_map[horizon] = {}
        uh_map[horizon] = {}
        h_bars = horizon_to_bars(horizon, "1h")
        purge = max(h_bars + 2, int(wf_cfg.get("purge_bars_1h", 24)))
        h_hours = float(h_bars)

        for sym, df_f in feat_1h.items():
            # Attach er_24 to saved WF parquet
            wf_df = pd.read_parquet(bt_dir / f"wf_oos_signals_{sym}_{horizon}.parquet")
            wf_df["timestamp"] = pd.to_datetime(wf_df["timestamp"], utc=True)
            wf_df = wf_df.merge(df_f[["timestamp", "er_24"]], on="timestamp", how="left")
            wf_map[horizon][sym] = wf_df

            # Reconstruct the previously opened 25% holdout identically (deterministic seed=42)
            targets = build_horizon_targets(df_f, horizon=horizon, timeframe="1h", tp_atr_mult=tp_mult, sl_atr_mult=sl_mult)
            valid_idx = np.where((targets["y_dir"].notna() & df_f["atr_pct_14"].notna()).to_numpy())[0]
            valid_idx = valid_idx[valid_idx >= 200]
            dev_end_pos = int(len(valid_idx) * dev_ratio)
            val_len = max(120, int(dev_end_pos * 0.25))
            tr_end_pos = dev_end_pos - val_len - purge
            te_start_pos = dev_end_pos + purge
            _, pred_df, _ = _fit_and_predict_split(
                df_feat=df_f,
                targets=targets,
                train_idx=valid_idx[:tr_end_pos],
                val_idx=valid_idx[tr_end_pos + purge : dev_end_pos],
                test_idx=valid_idx[te_start_pos:],
                cost_model=perp_cm,
                horizon_hours=h_hours,
                min_net_ev=min_net_ev,
                purge_bars=purge,
                random_state=seed,
            )
            comb = pd.concat(
                [
                    df_f.loc[
                        pred_df.index,
                        ["timestamp", "open", "high", "low", "close", "volume", "vol_quote", "funding_rate", "rv_24", "vol_regime", "ret_168", "er_24"],
                    ],
                    targets.loc[pred_df.index],
                    pred_df,
                ],
                axis=1,
            )
            uh_map[horizon][sym] = comb

    return wf_map, uh_map


def run_phase9_deep_loss_attribution(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute Section 2 Deep Loss Attribution across all 30 rejected Phase 4 strategies."""
    assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)

    p4 = json.loads((cfg.artifacts_dir / "backtest" / "phase4_backtest_report.json").read_text(encoding="utf-8"))
    mmr_tiers = load_okx_mmr_tiers(cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json")
    perp_params = CostParameters(**p4["cost_assumptions"]["perp"])
    spot_params = CostParameters(**p4["cost_assumptions"]["spot"])
    spot_cm = TransactionCostModel(spot_params)
    min_net_ev = float(cfg.backtest.get("min_net_ev_threshold", 0.0010))

    wf_map, uh_map = _reconstruct_dev_and_opened_holdout_signals(cfg)

    strategies_attr: dict[str, Any] = {}
    reproduction_parity_errors: list[str] = []

    for split_lbl, p4_key, sig_dict in (
        ("WF_OOS_0_75", "walk_forward_oos_by_horizon_and_leverage", wf_map),
        ("OPENED_HOLDOUT_75_100_DEV_ONLY", "untouched_holdout_oos_verification", uh_map),
    ):
        for horizon in ("4h", "12h", "24h"):
            h_bars = horizon_to_bars(horizon, "1h")
            smap_perp = sig_dict[horizon]
            smap_spot = {s: _re_gate_for_spot(df, spot_cm, min_net_ev) for s, df in smap_perp.items()}
            for mtype, lev, allow_s, cparams, smap in (
                ("spot", 1.0, False, spot_params, smap_spot),
                ("perp", 1.0, True, perp_params, smap_perp),
                ("perp", 2.0, True, perp_params, smap_perp),
                ("perp", 3.0, True, perp_params, smap_perp),
                ("perp", 5.0, True, perp_params, smap_perp),
            ):
                lbl = f"{mtype}_{int(lev)}x"
                key = f"{split_lbl}|{horizon}|{lbl}"
                res = run_attributed_backtest(
                    smap,
                    BacktestConfig(
                        initial_capital_usdt=50_000.0,
                        market_type=mtype,
                        leverage=lev,
                        horizon_bars=h_bars,
                        allow_short=allow_s,
                        cost_params=cparams,
                    ),
                    mmr_tiers=mmr_tiers,
                )
                attr = summarize_strategy_attribution(res, key)
                ref = p4[p4_key][horizon][lbl]
                diff = abs(attr["net_pnl_after_costs_usdt"] - float(ref["net_profit_usdt"]))
                attr["phase4_net_parity_diff_usdt"] = round(diff, 4)
                if diff > 0.05 or attr["trade_count"] != int(ref["trade_count"]):
                    reproduction_parity_errors.append(
                        f"{key}: attr_net={attr['net_pnl_after_costs_usdt']} vs p4={ref['net_profit_usdt']}, tr={attr['trade_count']} vs {ref['trade_count']}"
                    )
                strategies_attr[key] = attr

    # Cross-strategy synthesis
    causes: dict[str, int] = {}
    neg_gross_cnt = 0
    pos_gross_neg_net_cnt = 0
    for a in strategies_attr.values():
        c = a.get("root_cause_diagnosis", {}).get("primary_cause", "UNKNOWN")
        causes[c] = causes.get(c, 0) + 1
        if a.get("gross_pnl_before_costs_usdt", 0.0) < 0:
            neg_gross_cnt += 1
        elif a.get("net_pnl_after_costs_usdt", 0.0) < 0:
            pos_gross_neg_net_cnt += 1

    now_utc = utc_now_iso()
    report = {
        "section": "PHASE_9_SECTION_2_DEEP_LOSS_ATTRIBUTION",
        "generated_at_utc": now_utc,
        "generated_at_beijing": format_beijing(now_utc),
        "strategies_attributed": len(strategies_attr),
        "phase4_parity_status": "PASS" if not reproduction_parity_errors else "FAIL",
        "phase4_parity_errors": reproduction_parity_errors,
        "cross_strategy_synthesis": {
            "total_rejected_strategies_analyzed": len(strategies_attr),
            "strategies_with_negative_gross_edge_before_costs": neg_gross_cnt,
            "strategies_with_positive_gross_killed_by_costs": pos_gross_neg_net_cnt,
            "root_cause_counts": causes,
        },
        "strategies": strategies_attr,
    }
    (out_dir / "loss_attribution_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
