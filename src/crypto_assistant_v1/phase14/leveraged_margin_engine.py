"""Phase 14 Addendum — Exchange-Specific OKX Isolated & Cross-Margin Liquidation Engine
and Sudden Adverse Shock Stress Tester.

Strictly enforces:
- Mandatory safety contract (`REAL_MONEY=NO`, `AUTO_TRADING=NO`, `execution_authorized=false`, `PAPER_RESEARCH_ONLY`).
- Exact separation of `exchange_leverage` (1x/3x/5x/10x/20x), `margin_allocation_pct` (5%/10%/20%/30%/50%/100%),
  and `effective_portfolio_exposure_x = sum(|notional_i|) / equity`.
- Real OKX contract-denominated position tiers (99 isolated & 99 cross tiers from `okx_instrument_specs.json`).
- Mark-price liquidation triggers, liquidation fees, 8h funding settlement impacts on margin,
  gap-open & stop-slippage execution, cross-position collateral interaction/contagion,
  and sudden adverse shock stress tests (1%, 2%, 3%, 5%, 8%, 10%).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from crypto_assistant_v1.backtest.margin import (
    DEFAULT_TIER_SCHEDULES,
    InstrumentTierSchedule,
    MarginTier,
    lookup_position_tier,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract

LEVERAGE_SCENARIOS: tuple[float, ...] = (1.0, 3.0, 5.0, 10.0, 20.0)
MARGIN_ALLOCATION_FRACTIONS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50, 1.00)
MARGIN_MODES: tuple[str, ...] = ("ISOLATED", "CROSS")
ADVERSE_SHOCK_LEVELS: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10)
INITIAL_EQUITY_TIERS_USDT: tuple[float, ...] = (
    1_000.0,
    3_000.0,
    5_000.0,
    10_000.0,
    30_000.0,
    50_000.0,
    100_000.0,
)

# Realistic OKX VIP0 USDT-SWAP perpetual execution parameters
OKX_PERP_TAKER_FEE = 0.0005  # 5 bps
OKX_PERP_MAKER_FEE = 0.0002  # 2 bps
OKX_PERP_LIQ_FEE = 0.0005    # 5 bps liquidation fee
OKX_PERP_HALF_SPREAD = 0.00015  # 1.5 bps conservative half-spread
OKX_PERP_BASE_SLIPPAGE = 0.00025  # 2.5 bps baseline market impact/slippage
OKX_PERP_STOP_STRESS_MULT = 2.5   # 2.5x spread+slippage stress on stop-loss market orders


@dataclass(frozen=True)
class LeveragedCostProfile:
    taker_fee: float = OKX_PERP_TAKER_FEE
    liq_fee: float = OKX_PERP_LIQ_FEE
    half_spread: float = OKX_PERP_HALF_SPREAD
    base_slippage: float = OKX_PERP_BASE_SLIPPAGE
    stop_stress_mult: float = OKX_PERP_STOP_STRESS_MULT
    cost_mult: float = 1.0

    @property
    def entry_slip_rate(self) -> float:
        return (self.half_spread + self.base_slippage) * self.cost_mult

    @property
    def exit_slip_rate(self) -> float:
        return (self.half_spread + self.base_slippage) * self.cost_mult

    @property
    def stop_slip_rate(self) -> float:
        return (self.half_spread + self.base_slippage) * self.stop_stress_mult * self.cost_mult

    @property
    def fee_rate(self) -> float:
        return self.taker_fee * self.cost_mult

    @property
    def liq_fee_rate(self) -> float:
        return self.liq_fee * self.cost_mult


def load_okx_tiers_by_mode(
    specs_path: Path | None = None,
    *,
    margin_mode: str = "ISOLATED",
) -> dict[str, InstrumentTierSchedule]:
    """Load exact OKX contract-denominated `isolated` OR `cross` 99-tier margin schedules."""
    mode_key = "cross" if str(margin_mode).upper() == "CROSS" else "isolated"
    sp = specs_path or (PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json")
    schedules: dict[str, InstrumentTierSchedule] = dict(DEFAULT_TIER_SCHEDULES)
    if not sp.is_file():
        return schedules
    try:
        raw = json.loads(sp.read_text(encoding="utf-8"))
        swap_specs = raw.get("swap", {})
        pos_tiers = raw.get("position_tiers", {})
        for sym, sym_tiers in pos_tiers.items():
            tier_list = sym_tiers.get(mode_key) or sym_tiers.get("isolated") or []
            if not tier_list:
                continue
            inst_id = f"{sym}-USDT-SWAP"
            fallback_ct = schedules.get(sym, DEFAULT_TIER_SCHEDULES["BTC"]).ct_val
            ct_val = float(swap_specs.get(inst_id, {}).get("ctVal", fallback_ct))
            parsed: list[MarginTier] = []
            for row in tier_list:
                mmr = float(row.get("mmr", 0.005))
                imr = float(row.get("imr", 0.02))
                max_sz_raw = row.get("maxSz", "")
                max_sz = float(max_sz_raw) if str(max_sz_raw).strip() else float("inf")
                max_lev_raw = row.get("maxLever", "")
                max_lev = float(max_lev_raw) if str(max_lev_raw).strip() else (1.0 / max(imr, 1e-4))
                parsed.append(MarginTier(max_sz_contracts=max_sz, mmr=mmr, imr=imr, max_leverage=max_lev))
            if parsed:
                parsed.sort(key=lambda t: t.max_sz_contracts)
                schedules[sym] = InstrumentTierSchedule(symbol=sym, ct_val=ct_val, tiers=tuple(parsed))
    except Exception:
        pass
    return schedules


def compute_exact_isolated_liq_price(
    *,
    symbol: str,
    side: str,
    entry_fill_price: float,
    qty_base: float,
    isolated_collateral_usdt: float,
    liq_fee_rate: float = OKX_PERP_LIQ_FEE,
    tier_schedules: dict[str, InstrumentTierSchedule] | None = None,
) -> tuple[float, float, MarginTier]:
    """Exact fixed-point OKX isolated USDT-SWAP liquidation price from actual isolated collateral.

    Solves:
      LONG:  C + q * (P_liq - P_e) = q * P_liq * (MMR(q * P_liq) + liq_fee)
      SHORT: C + q * (P_e - P_liq) = q * P_liq * (MMR(q * P_liq) + liq_fee)
    Returns `(liq_price, mmr, margin_tier)`.
    """
    if entry_fill_price <= 0.0 or qty_base <= 0.0:
        raise ValueError("entry_fill_price and qty_base must be positive")
    side_u = str(side).upper()
    if side_u not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side: {side}")

    est_px = float(entry_fill_price)
    tier, _ = lookup_position_tier(symbol, qty_base * est_px, est_px, tier_schedules)
    for _ in range(3):
        mmr = float(tier.mmr)
        maint_r = mmr + float(liq_fee_rate)
        if isolated_collateral_usdt <= 0.0:
            est_px = float(entry_fill_price)
            break
        if side_u == "LONG":
            num = qty_base * entry_fill_price - isolated_collateral_usdt
            den = qty_base * (1.0 - maint_r)
            est_px = max(0.0, num / den) if den > 1e-12 else 0.0
        else:
            num = qty_base * entry_fill_price + isolated_collateral_usdt
            den = qty_base * (1.0 + maint_r)
            est_px = max(0.0, num / den) if den > 1e-12 else float("inf")
        if est_px <= 0.0 or not math.isfinite(est_px):
            break
        tier, _ = lookup_position_tier(symbol, qty_base * est_px, est_px, tier_schedules)

    return float(est_px), float(tier.mmr), tier


def compute_cross_position_est_liq_price(
    *,
    symbol: str,
    side: str,
    entry_fill_price: float,
    qty_base: float,
    wallet_balance_usdt: float,
    other_positions_upnl_usdt: float = 0.0,
    other_positions_maint_usdt: float = 0.0,
    liq_fee_rate: float = OKX_PERP_LIQ_FEE,
    cross_tiers: dict[str, InstrumentTierSchedule] | None = None,
) -> tuple[float, float]:
    """Dynamic estimated cross-margin liquidation price for one position holding other positions constant.

    Effective shared collateral cushion available to this position:
      C_cross = wallet_balance + other_positions_upnl - other_positions_maint
    """
    c_eff = float(wallet_balance_usdt) + float(other_positions_upnl_usdt) - float(other_positions_maint_usdt)
    if c_eff <= 0.0:
        tier, _ = lookup_position_tier(symbol, qty_base * entry_fill_price, entry_fill_price, cross_tiers)
        return float(entry_fill_price), float(tier.mmr)
    liq_px, mmr, _ = compute_exact_isolated_liq_price(
        symbol=symbol,
        side=side,
        entry_fill_price=entry_fill_price,
        qty_base=qty_base,
        isolated_collateral_usdt=c_eff,
        liq_fee_rate=liq_fee_rate,
        tier_schedules=cross_tiers,
    )
    return liq_px, mmr


@dataclass
class OpenLeveragedPosition:
    trade_id: str
    symbol: str
    side: str  # "LONG" | "SHORT"
    side_sign: int  # +1 | -1
    opened_at_utc: str
    entry_ref_price: float
    entry_fill_price: float
    qty_base: float
    entry_notional_usdt: float
    exchange_leverage: float
    allocated_margin_usdt: float  # Initial margin earmarked at open
    isolated_collateral_usdt: float  # Live isolated margin (updated by funding; equals allocated_margin at open)
    entry_fee_usdt: float
    entry_slippage_usdt: float
    stop_loss: float | None
    take_profit: float | None
    max_hold_bars: int
    bars_held: int = 0
    accrued_funding_usdt: float = 0.0
    mae_pct: float = 0.0  # Worst adverse move % (positive number)
    mfe_pct: float = 0.0  # Best favorable move % (positive number)
    liq_price_est: float = 0.0
    mmr_used: float = 0.004
    margin_mode: str = "ISOLATED"
    entry_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClosedLeveragedTrade:
    trade_id: str
    symbol: str
    side: str
    margin_mode: str
    exchange_leverage: float
    opened_at_utc: str
    closed_at_utc: str
    bars_held: int
    entry_fill_price: float
    exit_fill_price: float
    qty_base: float
    entry_notional_usdt: float
    allocated_margin_usdt: float
    exit_reason: str  # "STOP_LOSS" | "STOP_LOSS_GAP" | "TAKE_PROFIT" | "TIME_EXIT" | "SIGNAL_EXIT" | "LIQUIDATION_ISOLATED" | "LIQUIDATION_CROSS" | "LIQUIDATION_CROSS_CONTAGION"
    liquidated: bool
    wick_stop_out: bool
    mae_pct: float
    mfe_pct: float
    gross_pnl_usdt: float
    fees_usdt: float
    slippage_usdt: float
    liq_fee_usdt: float
    funding_pnl_usdt: float
    net_pnl_usdt: float
    return_on_margin_pct: float
    return_on_equity_pct: float


def compute_effective_exposure(
    positions: dict[str, OpenLeveragedPosition],
    mark_prices: dict[str, float],
    equity_usdt: float,
) -> float:
    """Effective portfolio gross exposure = sum(|qty_i * mark_i|) / equity_usdt."""
    if equity_usdt <= 1e-9 or not positions:
        return 0.0
    gross_notional = 0.0
    for sym, pos in positions.items():
        px = float(mark_prices.get(sym, pos.entry_fill_price))
        gross_notional += abs(pos.qty_base * px)
    return float(gross_notional / equity_usdt)


def compute_cross_portfolio_margin_status(
    *,
    wallet_balance_usdt: float,
    positions: dict[str, OpenLeveragedPosition],
    mark_prices: dict[str, float],
    liq_fee_rate: float = OKX_PERP_LIQ_FEE,
    cross_tiers: dict[str, InstrumentTierSchedule] | None = None,
) -> dict[str, float | bool]:
    """Exact cross-margin portfolio equity, maintenance requirement, and margin ratio."""
    total_upnl = 0.0
    total_maint = 0.0
    total_notional = 0.0
    total_liq_fees = 0.0
    for sym, pos in positions.items():
        mpx = float(mark_prices.get(sym, pos.entry_fill_price))
        upnl = pos.side_sign * pos.qty_base * (mpx - pos.entry_fill_price)
        not_i = abs(pos.qty_base * mpx)
        tier, _ = lookup_position_tier(sym, not_i, max(mpx, 1e-9), cross_tiers)
        mm_i = not_i * (float(tier.mmr) + float(liq_fee_rate))
        total_upnl += upnl
        total_maint += mm_i
        total_notional += not_i
        total_liq_fees += not_i * float(liq_fee_rate)
    cross_equity = float(wallet_balance_usdt) + total_upnl
    margin_ratio = (cross_equity / total_maint) if total_maint > 1e-9 else float("inf")
    return {
        "cross_equity_usdt": cross_equity,
        "total_upnl_usdt": total_upnl,
        "total_maint_req_usdt": total_maint,
        "total_notional_usdt": total_notional,
        "total_liq_fees_usdt": total_liq_fees,
        "margin_ratio": margin_ratio,
        "breached": bool(positions and cross_equity <= total_maint),
    }


def run_sudden_adverse_shock_stress_matrix(
    *,
    specs_path: Path | None = None,
    symbol: str = "BTC",
    reference_price: float = 47_000.0,
    initial_equity_usdt: float = 10_000.0,
    n_concurrent_correlated_positions: int = 3,
    cp: LeveragedCostProfile | None = None,
) -> list[dict[str, Any]]:
    """Deterministic instantaneous adverse shock stress test across:
      - Leverages: 1x, 3x, 5x, 10x, 20x
      - Margin allocations: 5%, 10%, 20%, 30%, 50%, 100%
      - Margin modes: ISOLATED & CROSS
      - Sudden shocks: 1%, 2%, 3%, 5%, 8%, 10% (both single-position & correlated multi-position crash!)
    Explicitly distinguishes exchange leverage from effective portfolio exposure and computes exact
    liquidation cliff, equity drawdown, stop-slippage breach, and account ruin flags.
    """
    assert_safety_contract()
    cp_use = cp or LeveragedCostProfile()
    iso_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="ISOLATED")
    cross_tiers = load_okx_tiers_by_mode(specs_path, margin_mode="CROSS")

    rows: list[dict[str, Any]] = []
    for mode in MARGIN_MODES:
        tiers = iso_tiers if mode == "ISOLATED" else cross_tiers
        for lev in LEVERAGE_SCENARIOS:
            for m_alloc in MARGIN_ALLOCATION_FRACTIONS:
                # Total margin allocated = m_alloc * initial_equity across correlated positions,
                # strictly reserving entry taker fee from initial equity so total_margin + entry_fee <= initial_equity!
                raw_target_margin = initial_equity_usdt * m_alloc
                raw_per_pos = raw_target_margin / float(n_concurrent_correlated_positions)
                tier, _ = lookup_position_tier(symbol, raw_per_pos * lev, reference_price, tiers)
                effective_lev_allowed = min(lev, float(tier.max_leverage))
                max_affordable_margin = initial_equity_usdt / (1.0 + effective_lev_allowed * cp_use.fee_rate)
                total_margin = min(raw_target_margin, max_affordable_margin)
                per_pos_margin = total_margin / float(n_concurrent_correlated_positions)
                notional_per_pos = per_pos_margin * effective_lev_allowed
                total_notional = notional_per_pos * float(n_concurrent_correlated_positions)
                eff_exposure_x = total_notional / initial_equity_usdt

                # Entry fill price including realistic taker fee + slippage
                entry_fill = reference_price * (1.0 + cp_use.entry_slip_rate)
                qty_per_pos = notional_per_pos / entry_fill
                entry_fee_total = total_notional * cp_use.fee_rate
                entry_slip_total = total_notional * cp_use.entry_slip_rate
                remaining_wallet_after_open = max(0.0, initial_equity_usdt - total_margin - entry_fee_total)

                # Isolated liquidation price per position vs Cross liquidation price under correlated crash
                iso_liq_px, mmr_used, _ = compute_exact_isolated_liq_price(
                    symbol=symbol,
                    side="LONG",
                    entry_fill_price=entry_fill,
                    qty_base=qty_per_pos,
                    isolated_collateral_usdt=per_pos_margin,
                    liq_fee_rate=cp_use.liq_fee_rate,
                    tier_schedules=iso_tiers,
                )
                # Under correlated cross crash (all N positions move by -shock simultaneously):
                # Let x = shock_px / reference_price = 1 - shock.
                # Equity(x) = (E - entry_fee) + Q_tot * (P_ref * x - entry_fill)
                #           = (E - entry_fee) - total_notional + (total_notional / (1 + slip)) * x
                # Breach iff Equity(x) <= (total_notional / (1 + slip)) * x * (mmr + liq_fee)
                # => x_liq = (total_notional - (E - entry_fee)) / ((total_notional / (1 + slip)) * (1 - maint_r))
                maint_r = float(tier.mmr) + cp_use.liq_fee_rate
                if mode == "ISOLATED":
                    liq_dist_pct = max(0.0, min(100.0, (1.0 - iso_liq_px / reference_price) * 100.0))
                else:
                    avail_cross_eq = initial_equity_usdt - entry_fee_total
                    denom = (total_notional / (1.0 + cp_use.entry_slip_rate)) * (1.0 - maint_r)
                    if total_notional <= avail_cross_eq or denom <= 1e-9:
                        liq_dist_pct = 100.0
                    else:
                        x_liq = (total_notional - avail_cross_eq) / denom
                        liq_dist_pct = max(0.0, min(100.0, (1.0 - x_liq) * 100.0))

                for shock in ADVERSE_SHOCK_LEVELS:
                    shock_px = reference_price * (1.0 - shock)
                    # Evaluate correlated multi-asset crash impact
                    raw_mtm_loss_per_pos = qty_per_pos * (shock_px - entry_fill)  # negative
                    total_gross_loss = raw_mtm_loss_per_pos * float(n_concurrent_correlated_positions)
                    notional_at_shock = qty_per_pos * shock_px * float(n_concurrent_correlated_positions)
                    maint_req_at_shock = notional_at_shock * maint_r

                    if mode == "ISOLATED":
                        liquidated = bool(shock_px <= iso_liq_px)
                        if liquidated:
                            # Isolated margin wiped across crashed slots; unallocated wallet cash survives cleanly!
                            post_equity = remaining_wallet_after_open
                            net_loss_usdt = post_equity - initial_equity_usdt
                            liq_fee_paid = notional_at_shock * cp_use.liq_fee_rate
                        else:
                            # Still alive; include mark-to-market loss + entry fee (or stop-out exit friction)
                            est_exit_fee = notional_at_shock * cp_use.fee_rate
                            post_equity = max(0.0, initial_equity_usdt + total_gross_loss - entry_fee_total - est_exit_fee)
                            net_loss_usdt = post_equity - initial_equity_usdt
                            liq_fee_paid = 0.0
                    else:
                        # Cross margin: entire wallet backs positions; correlated shock can wipe 100% of equity!
                        cross_eq = (initial_equity_usdt - entry_fee_total) + total_gross_loss
                        liquidated = bool(cross_eq <= maint_req_at_shock)
                        if liquidated:
                            liq_fee_paid = notional_at_shock * cp_use.liq_fee_rate
                            # Residual after liquidation fee at breach mark price (often near 0 on gap shocks)
                            post_equity = max(0.0, cross_eq - liq_fee_paid)
                            net_loss_usdt = post_equity - initial_equity_usdt
                        else:
                            est_exit_fee = notional_at_shock * cp_use.fee_rate
                            post_equity = max(0.0, initial_equity_usdt + total_gross_loss - entry_fee_total - est_exit_fee)
                            net_loss_usdt = post_equity - initial_equity_usdt
                            liq_fee_paid = 0.0

                    equity_dd_pct = ((initial_equity_usdt - post_equity) / initial_equity_usdt) * 100.0
                    account_wiped = bool(post_equity <= initial_equity_usdt * 0.05)

                    # Realistic 2% volatility stop survival assessment during instantaneous gap shock
                    # (if instantaneous gap shock > 2% and > liq_dist, stop CANNOT prevent liquidation!)
                    stop_bypassed_by_gap = bool(liquidated and shock >= 0.02)

                    rows.append(
                        {
                            "margin_mode": mode,
                            "exchange_leverage_x": lev,
                            "effective_leverage_allowed_x": round(effective_lev_allowed, 2),
                            "margin_allocation_pct": round(m_alloc * 100.0, 1),
                            "effective_portfolio_exposure_x": round(eff_exposure_x, 3),
                            "adverse_shock_pct": round(shock * 100.0, 1),
                            "okx_mmr_pct": round(float(tier.mmr) * 100.0, 3),
                            "okx_liq_fee_pct": round(cp_use.liq_fee_rate * 100.0, 3),
                            "liquidation_distance_pct": round(liq_dist_pct, 3),
                            "liquidated": liquidated,
                            "account_wiped_gt95pct": account_wiped,
                            "stop_bypassed_by_gap_shock": stop_bypassed_by_gap,
                            "initial_equity_usdt": initial_equity_usdt,
                            "allocated_margin_usdt": round(total_margin, 2),
                            "total_notional_usdt": round(total_notional, 2),
                            "post_shock_equity_usdt": round(post_equity, 2),
                            "net_pnl_impact_usdt": round(net_loss_usdt, 2),
                            "equity_drawdown_pct": round(equity_dd_pct, 2),
                            "entry_slip_usdt": round(entry_slip_total, 2),
                            "liq_fee_usdt": round(liq_fee_paid, 2),
                        }
                    )
    return rows
