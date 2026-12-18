"""Chronological leak-free portfolio backtester for Spot (1x) and Perpetual (1x..5x + Stress Tests)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.backtest.margin import (
    DEFAULT_TIER_SCHEDULES,
    InstrumentTierSchedule,
    check_liquidation_triggered,
    compute_isolated_liquidation_price,
    lookup_position_tier,
)


@dataclass
class OpenPosition:
    symbol: str
    side: str  # "LONG" or "SHORT"
    entry_time: pd.Timestamp
    entry_price_raw: float
    entry_price_fill: float
    qty: float
    notional_usdt: float
    initial_margin_usdt: float
    leverage: float
    mmr: float
    tp_price: float
    sl_price: float
    max_hold_bars: int
    bars_held: int = 0
    entry_fee_usdt: float = 0.0
    entry_slippage_usdt: float = 0.0
    funding_pnl_usdt: float = 0.0
    entry_regime: str = "NORMAL_VOL"
    entry_trend_regime: str = "NEUTRAL"
    entry_prob: float = 0.5
    entry_ev: float = 0.0


@dataclass
class BacktestConfig:
    initial_capital_usdt: float = 50_000.0
    market_type: str = "perp"  # "spot" or "perp"
    leverage: float = 1.0
    max_concurrent_positions: int = 3
    max_risk_per_trade_fraction: float = 0.015
    execution_delay_bars: int = 1
    horizon_bars: int = 12
    allow_short: bool = True
    is_stress_test_unauthorized: bool = False
    stress_full_leverage_utilization: bool = False
    strict_funding_required: bool = False
    cost_params: CostParameters = field(default_factory=CostParameters)


def run_portfolio_backtest(
    asset_signals: dict[str, pd.DataFrame],
    bt_cfg: BacktestConfig,
    mmr_tiers: dict[str, InstrumentTierSchedule] | None = None,
    *, funding_provider=None,
) -> dict[str, Any]:
    """Simulate chronological portfolio trading with execution delay, fees, funding, slippage, and exact tiered liquidation."""
    from crypto_assistant_v1 import integrity18 as i18
    i18.check(0<i18.scalar(bt_cfg.leverage)<=1,"EXPOSURE_CAP")
    if bt_cfg.market_type=="perp":
        i18.check(callable(funding_provider),"BACKTEST_REQUIRES_SETTLEMENT_EVIDENCE")
    cost_model = TransactionCostModel(bt_cfg.cost_params)
    tier_schedules = mmr_tiers or DEFAULT_TIER_SCHEDULES
    allow_short = bt_cfg.allow_short and (bt_cfg.market_type == "perp")

    all_ts_set: set[pd.Timestamp] = set()
    indexed_frames: dict[str, pd.DataFrame] = {}
    for sym, df in asset_signals.items():
        if df.empty:
            continue
        sub = df.copy()
        sub["timestamp"] = sub["timestamp"].map(i18.ts)
        i18.check(sub["timestamp"].is_unique,"DUPLICATE_BAR")
        sub = sub.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        # Strictly causal expanding median of rv_24 (zero future-volatility look-ahead!)
        if "rv_24" in sub.columns:
            sub["causal_rv_baseline"] = sub["rv_24"].expanding(min_periods=1).median().clip(lower=0.15).fillna(0.55)
        else:
            sub["causal_rv_baseline"] = 0.55
        if "bar_close_utc" in sub:
            i18.check(sub["bar_close_utc"].map(i18.ts).iloc[:-1].tolist()==sub.timestamp.iloc[1:].tolist(),"COVERAGE")
        else:raise ValueError("MISSING_BAR_CLOSE")
        if "confirmed" in sub.columns:
            i18.check(
                sub["confirmed"].map(lambda v: v is True or (type(v) is int and v == 1)).all(),
                "UNCONFIRMED_BAR",
            )
        for r in sub.itertuples():
            o_v, h_v, l_v, c_v = map(i18.scalar, (r.open, r.high, r.low, r.close))
            i18.check(0 < l_v <= min(o_v, c_v) <= max(o_v, c_v) <= h_v, "INVALID_CANDLE")
        for k in ("vol_quote","volume","rv_24","causal_rv_baseline"):
            if k in sub:sub["prior_"+k]=sub[k].shift(1)
        sub = sub.set_index("timestamp")
        indexed_frames[sym] = sub
        all_ts_set.update(sub.index)

    timeline = sorted(all_ts_set)
    if len(timeline) < 3:
        return {
            "trades": [],
            "daily_equity": pd.DataFrame(),
            "summary_raw": {"initial_capital_usdt": bt_cfg.initial_capital_usdt, "final_equity_usdt": bt_cfg.initial_capital_usdt},
        }

    pending_orders: dict[str, dict[str, Any]] = {}
    open_positions: dict[str, OpenPosition] = {}
    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []

    free_cash = float(bt_cfg.initial_capital_usdt)
    total_fees = 0.0
    total_slippage = 0.0
    total_funding = 0.0
    liquidation_count = 0
    liquidity_capped_count = 0
    tier_rejected_entries = 0
    missing_funding_intervals_count = 0

    for index, ts in enumerate(timeline):
        ends = {i18.ts(frame.loc[ts, "bar_close_utc"]) for frame in indexed_frames.values()
                if ts in frame.index}
        i18.check(len(ends) == 1 and min(ends) > ts, "UNALIGNED_BAR_CLOSE")
        marked_at = min(ends)
        i18.check(index+1 == len(timeline) or marked_at <= timeline[index+1], "OVERLAPPING_BARS")
        # 1. Execute pending orders generated at prior bar close (enforcing 1-bar execution delay!)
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
                float(row["prior_vol_quote"])
                if "vol_quote" in row and np.isfinite(row["prior_vol_quote"]) and float(row["prior_vol_quote"]) > 0
                else float(row["prior_volume"]) * ct_val * raw_open
            )
            rv_base = float(row["prior_causal_rv_baseline"])
            rv_now = float(row["prior_rv_24"]) if "rv_24" in row and np.isfinite(row["prior_rv_24"]) else rv_base
            vol_mult = rv_now / max(rv_base, 0.15)

            current_equity = free_cash + sum(p.initial_margin_usdt for p in open_positions.values())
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
            if capped_notional < desired_notional * 0.99:
                liquidity_capped_count += 1
            if capped_notional < 50.0:
                continue

            # Exact contract-denominated OKX position-tier lookup at execution price
            if bt_cfg.market_type == "perp":
                tier, _ = lookup_position_tier(sym, capped_notional, raw_open, tier_schedules)
                mmr = tier.mmr
                if bt_cfg.leverage > tier.max_leverage or (1.0 / bt_cfg.leverage) < max(
                    tier.imr, mmr + bt_cfg.cost_params.liquidation_fee_rate + 0.005
                ):
                    tier_rejected_entries += 1
                    continue
            else:
                mmr = 0.0

            entry_margin = capped_notional / bt_cfg.leverage
            slip_rate = cost_model.one_way_slippage_rate(capped_notional, bar_qvol, vol_mult)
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
            total_fees += entry_fee
            entry_slip_usdt = qty * abs(fill_px - raw_open)
            total_slippage += entry_slip_usdt

            open_positions[sym] = OpenPosition(
                symbol=sym,
                side=side,
                entry_time=ts,
                entry_price_raw=raw_open,
                entry_price_fill=fill_px,
                qty=qty,
                notional_usdt=capped_notional,
                initial_margin_usdt=entry_margin,
                leverage=bt_cfg.leverage,
                mmr=mmr,
                tp_price=tp_px,
                sl_price=sl_px,
                max_hold_bars=bt_cfg.horizon_bars,
                bars_held=0,
                entry_fee_usdt=entry_fee,
                entry_slippage_usdt=entry_slip_usdt,
                funding_pnl_usdt=0.0,
                entry_regime=str(sig.get("vol_regime", "NORMAL_VOL")),
                entry_trend_regime=str(sig.get("trend_regime", "NEUTRAL")),
                entry_prob=float(sig.get("prob", 0.5)),
                entry_ev=float(sig.get("ev", 0.0)),
            )

        # 2. Update open positions for current bar (funding, liquidation, SL/TP, time-exit)
        for sym in list(open_positions.keys()):
            if sym not in indexed_frames or ts not in indexed_frames[sym].index:
                continue
            pos = open_positions[sym]
            row = indexed_frames[sym].loc[ts]
            bar_hi = float(row["high"])
            bar_lo = float(row["low"])
            bar_cl = float(row["close"])
            ct_val = tier_schedules[sym].ct_val if (bt_cfg.market_type == "perp" and sym in tier_schedules) else 1.0
            bar_qvol = (
                float(row["prior_vol_quote"])
                if "vol_quote" in row and np.isfinite(row["prior_vol_quote"]) and float(row["prior_vol_quote"]) > 0
                else float(row["prior_volume"]) * ct_val * float(row["open"])
            )
            rv_base = float(row["prior_causal_rv_baseline"])
            rv_now = float(row["prior_rv_24"]) if "rv_24" in row and np.isfinite(row["prior_rv_24"]) else rv_base
            vol_mult = rv_now / max(rv_base, 0.15)

            # Historical bars require authoritative interval bounds. Intrabar settlement
            # overlapping an exit is unresolved without finer evidence.
            if bt_cfg.market_type=="perp":
                end=i18.ts(row["bar_close_utc"])
                i18.check(end>ts,"BAR_INTERVAL")
                key=f"{sym}:{pos.entry_time.isoformat()}"
                instrument=sym if sym.endswith("-USDT-SWAP") else sym+"-USDT-SWAP"
                # Only certify bars without interior settlement when an exit is possible.
                hit=bar_lo<=min(pos.sl_price,pos.tp_price) or bar_hi>=max(pos.sl_price,pos.tp_price)
                cf=i18.bar_funding(funding_provider,key,instrument,pos.side,pos.entry_time,
                     ts,end,i18.ts(row["accounting_asof_utc"]),pos.qty,hit,pos.bars_held+1>=pos.max_hold_bars)
                pos.funding_pnl_usdt+=cf
                total_funding+=cf

            # 2b. Check isolated liquidation FIRST (incorporating accrued funding impact on margin!)
            exit_reason: str | None = None
            exit_raw_px = bar_cl
            is_liquidated = False

            if bt_cfg.market_type == "perp":
                net_fund_rate = pos.funding_pnl_usdt / max(pos.notional_usdt, 1e-9)
                liq_px = compute_isolated_liquidation_price(
                    side=pos.side,
                    entry_price=pos.entry_price_fill,
                    leverage=pos.leverage,
                    mmr=pos.mmr,
                    liquidation_fee_rate=bt_cfg.cost_params.liquidation_fee_rate,
                    net_funding_cashflow_rate=net_fund_rate,
                )
                if check_liquidation_triggered(pos.side, bar_hi, bar_lo, liq_px):
                    raise ValueError("LIQUIDATION_ORDER_UNPROVEN")
                    is_liquidated = True
                    exit_reason = "LIQUIDATION"
                    exit_raw_px = liq_px

            # The open resolves a gap. OHLC alone cannot order two later touches.
            lower, upper = sorted((pos.sl_price, pos.tp_price))
            i18.check(not (bar_lo <= lower < float(row["open"]) < upper <= bar_hi),
                      "AMBIGUOUS_BARRIERS")
            if exit_reason is None:
                if pos.side == "LONG":
                    if float(row["open"])>=pos.tp_price:
                        exit_reason,exit_raw_px="TAKE_PROFIT",pos.tp_price
                    elif bar_lo <= pos.sl_price:
                        exit_reason = "STOP_LOSS"
                        exit_raw_px = min(float(row["open"]), pos.sl_price) if float(row["open"]) <= pos.sl_price else pos.sl_price
                    elif bar_hi >= pos.tp_price:
                        exit_reason = "TAKE_PROFIT"
                        exit_raw_px = max(float(row["open"]), pos.tp_price) if float(row["open"]) >= pos.tp_price else pos.tp_price
                else:
                    if float(row["open"])<=pos.tp_price:
                        exit_reason,exit_raw_px="TAKE_PROFIT",pos.tp_price
                    elif bar_hi >= pos.sl_price:
                        exit_reason = "STOP_LOSS"
                        exit_raw_px = max(float(row["open"]), pos.sl_price) if float(row["open"]) >= pos.sl_price else pos.sl_price
                    elif bar_lo <= pos.tp_price:
                        exit_reason = "TAKE_PROFIT"
                        exit_raw_px = min(float(row["open"]), pos.tp_price) if float(row["open"]) <= pos.tp_price else pos.tp_price

            pos.bars_held += 1
            if exit_reason is None and pos.bars_held >= pos.max_hold_bars:
                exit_reason = "HORIZON_EXIT"
                exit_raw_px = bar_cl

            if exit_reason is not None:
                if is_liquidated:
                    liquidation_count += 1
                    exit_notional = pos.qty * exit_raw_px
                    liq_fee = exit_notional * bt_cfg.cost_params.liquidation_fee_rate
                    total_fees += liq_fee
                    net_pnl = -(pos.initial_margin_usdt + pos.entry_fee_usdt)
                    gross_pnl_raw = net_pnl
                    exit_slip_usdt = 0.0
                    exit_fee = liq_fee
                else:
                    exit_notional = pos.qty * exit_raw_px
                    is_sl = exit_reason == "STOP_LOSS"
                    slip_mult = 1.5 if is_sl else 1.0
                    slip_rate = cost_model.one_way_slippage_rate(exit_notional, bar_qvol, vol_mult * slip_mult)
                    if pos.side == "LONG":
                        exit_fill_px = exit_raw_px * (1.0 - slip_rate)
                        gross_pnl_raw = pos.qty * (exit_raw_px - pos.entry_price_raw)
                        post_slip_pnl = pos.qty * (exit_fill_px - pos.entry_price_fill)
                    else:
                        exit_fill_px = exit_raw_px * (1.0 + slip_rate)
                        gross_pnl_raw = pos.qty * (pos.entry_price_raw - exit_raw_px)
                        post_slip_pnl = pos.qty * (pos.entry_price_fill - exit_fill_px)

                    exit_fee_rate = bt_cfg.cost_params.taker_fee_rate if is_sl else cost_model.exit_fee_rate
                    exit_fee = (pos.qty * exit_fill_px) * exit_fee_rate
                    exit_slip_usdt = exit_notional * slip_rate
                    total_fees += exit_fee
                    total_slippage += exit_slip_usdt

                    margin_returned = max(0.0, pos.initial_margin_usdt + post_slip_pnl + pos.funding_pnl_usdt - exit_fee)
                    free_cash += margin_returned
                    net_pnl = margin_returned - pos.initial_margin_usdt - pos.entry_fee_usdt

                exit_start,exit_end=i18.exit_time_bounds(exit_reason,ts,i18.ts(row["bar_close_utc"]),
                    float(row["open"]),pos.sl_price,pos.tp_price)
                trades.append(
                    {
                        "symbol": pos.symbol,
                        "side": pos.side,
                        "entry_time_utc": pos.entry_time.isoformat(),
                        "exit_time_utc": exit_end.isoformat(),
                        "exit_time_bounds_utc":[exit_start.isoformat(),exit_end.isoformat()],
                        "exit_time_precision":"EXACT_MODEL" if exit_start==exit_end else "UPPER_BOUND",
                        "bars_held": pos.bars_held,
                        "leverage": pos.leverage,
                        "mmr_applied": pos.mmr,
                        "notional_usdt": round(pos.notional_usdt, 2),
                        "initial_margin_usdt": round(pos.initial_margin_usdt, 2),
                        "entry_price_fill": round(pos.entry_price_fill, 6),
                        "exit_price_raw": round(exit_raw_px, 6),
                        "exit_reason": exit_reason,
                        "gross_pnl_raw_usdt": round(gross_pnl_raw, 4),
                        "funding_pnl_usdt": round(pos.funding_pnl_usdt, 4),
                        "fees_usdt": round(pos.entry_fee_usdt + exit_fee, 4),
                        "slippage_usdt": round(pos.entry_slippage_usdt + exit_slip_usdt, 4),
                        "net_pnl_usdt": round(net_pnl, 4),
                        "return_on_margin": round(net_pnl / max(pos.initial_margin_usdt, 1e-9), 6),
                        "entry_vol_regime": pos.entry_regime,
                        "entry_trend_regime": pos.entry_trend_regime,
                        "entry_calibrated_prob": round(pos.entry_prob, 4),
                        "entry_net_ev": round(pos.entry_ev, 5),
                    }
                )
                del open_positions[sym]

        # 3. Mark-to-market total equity at bar close
        mtm_equity = free_cash
        for sym, pos in open_positions.items():
            if sym in indexed_frames and ts in indexed_frames[sym].index:
                cl = float(indexed_frames[sym].loc[ts]["close"])
                unreal = pos.qty * (cl - pos.entry_price_fill) if pos.side == "LONG" else pos.qty * (pos.entry_price_fill - cl)
                mtm_equity += max(0.0, pos.initial_margin_usdt + unreal + pos.funding_pnl_usdt)
            else:
                raise ValueError("MISSING_POSITION_MARK")

        equity_curve.append({"timestamp": marked_at, "equity_usdt": mtm_equity})

        # 4. Generate signals from bar `ts` close -> queued for NEXT bar (`t+1`) open
        for sym, df_sym in indexed_frames.items():
            if sym in open_positions or ts not in df_sym.index:
                continue
            row = df_sym.loc[ts]
            act = str(row.get("action", "NO_ACTION"))
            if act in ("LONG", "SHORT"):
                ret_168 = float(row["ret_168"]) if "ret_168" in row and np.isfinite(row["ret_168"]) else 0.0
                trend_rg = "BULL" if ret_168 > 0.02 else ("BEAR" if ret_168 < -0.02 else "SIDEWAYS")
                pending_orders[sym] = {
                    "action": act,
                    "tp_dist": float(row.get("tp_dist", 0.02)),
                    "sl_dist": float(row.get("sl_dist", 0.015)),
                    "vol_regime": str(row.get("vol_regime", "NORMAL_VOL")),
                    "trend_regime": trend_rg,
                    "prob": float(row.get("decision_calibrated_prob", 0.5)),
                    "ev": float(row.get("decision_net_ev", 0.0)),
                }

    eq_df = pd.DataFrame(equity_curve)
    eq_df["date_utc"] = eq_df["timestamp"].dt.floor("D")
    daily_eq = eq_df.groupby("date_utc", as_index=False)["equity_usdt"].last()
    daily_eq["daily_pnl_usdt"] = daily_eq["equity_usdt"].diff()
    if not daily_eq.empty:
        daily_eq.loc[daily_eq.index[0], "daily_pnl_usdt"] = daily_eq.loc[daily_eq.index[0], "equity_usdt"] - bt_cfg.initial_capital_usdt
        prev_eq = daily_eq["equity_usdt"].shift(1).fillna(bt_cfg.initial_capital_usdt)
        daily_eq["daily_return"] = daily_eq["daily_pnl_usdt"] / prev_eq.clip(lower=1.0)

    final_eq = float(eq_df["equity_usdt"].iloc[-1]) if not eq_df.empty else bt_cfg.initial_capital_usdt

    return {
        "trades": trades,
        "daily_equity": daily_eq,
        "summary_raw": {
            "market_type": bt_cfg.market_type,
            "leverage": bt_cfg.leverage,
            "is_stress_test_unauthorized": bt_cfg.is_stress_test_unauthorized,
            "initial_capital_usdt": bt_cfg.initial_capital_usdt,
            "final_equity_usdt": round(final_eq, 2),
            "total_fees_usdt": round(total_fees, 2),
            "total_slippage_usdt": round(total_slippage, 2),
            "total_funding_pnl_usdt": round(total_funding, 2),
            "liquidation_count": liquidation_count,
            "liquidity_capped_entries": liquidity_capped_count,
            "tier_rejected_entries": tier_rejected_entries,
            "missing_funding_intervals_count": missing_funding_intervals_count,
        },
    }
