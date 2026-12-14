"""Exact OKX-aligned contract-denominated perpetual margin tiers and isolated liquidation mechanics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MarginTier:
    max_sz_contracts: float
    mmr: float
    imr: float
    max_leverage: float


@dataclass(frozen=True)
class InstrumentTierSchedule:
    symbol: str
    ct_val: float  # Base asset units per 1 swap contract (e.g., 0.01 BTC, 0.1 ETH, 1.0 SOL)
    tiers: tuple[MarginTier, ...]


# Fallback OKX USDT-SWAP contract-denominated tiers (overridden by live OKX position-tiers JSON)
DEFAULT_TIER_SCHEDULES: dict[str, InstrumentTierSchedule] = {
    "BTC": InstrumentTierSchedule(
        symbol="BTC",
        ct_val=0.01,
        tiers=(
            MarginTier(1000.0, 0.004, 0.01, 100.0),
            MarginTier(5000.0, 0.005, 0.02, 50.0),
            MarginTier(20000.0, 0.010, 0.05, 20.0),
            MarginTier(float("inf"), 0.020, 0.10, 10.0),
        ),
    ),
    "ETH": InstrumentTierSchedule(
        symbol="ETH",
        ct_val=0.1,
        tiers=(
            MarginTier(5000.0, 0.004, 0.01, 100.0),
            MarginTier(20000.0, 0.005, 0.02, 50.0),
            MarginTier(50000.0, 0.010, 0.05, 20.0),
            MarginTier(float("inf"), 0.020, 0.10, 10.0),
        ),
    ),
    "SOL": InstrumentTierSchedule(
        symbol="SOL",
        ct_val=1.0,
        tiers=(
            MarginTier(5000.0, 0.004, 0.02, 50.0),
            MarginTier(10000.0, 0.005, 0.025, 40.0),
            MarginTier(25000.0, 0.0075, 0.05, 20.0),
            MarginTier(float("inf"), 0.020, 0.10, 10.0),
        ),
    ),
}


def load_okx_mmr_tiers(specs_path: Path | None = None) -> dict[str, InstrumentTierSchedule]:
    """Load exact OKX contract-denominated position tiers (maxSz, mmr, imr, maxLever, ctVal)."""
    schedules: dict[str, InstrumentTierSchedule] = dict(DEFAULT_TIER_SCHEDULES)
    if specs_path is None or not specs_path.exists():
        return schedules
    try:
        raw = json.loads(specs_path.read_text(encoding="utf-8"))
        swap_specs = raw.get("swap", {})
        pos_tiers = raw.get("position_tiers", {})
        for sym, sym_tiers in pos_tiers.items():
            iso_list = sym_tiers.get("isolated") or []
            if not iso_list:
                continue
            inst_id = f"{sym}-USDT-SWAP"
            ct_val = float(swap_specs.get(inst_id, {}).get("ctVal", schedules.get(sym, DEFAULT_TIER_SCHEDULES["BTC"]).ct_val))
            parsed: list[MarginTier] = []
            for row in iso_list:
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


def lookup_position_tier(
    symbol: str,
    notional_usdt: float,
    price: float,
    schedules: dict[str, InstrumentTierSchedule] | None = None,
) -> tuple[MarginTier, float]:
    """Return exact OKX MarginTier and contract count at the actual trade execution price."""
    sched = (schedules or DEFAULT_TIER_SCHEDULES).get(
        symbol,
        InstrumentTierSchedule(symbol=symbol, ct_val=1.0, tiers=(MarginTier(float("inf"), 0.01, 0.05, 20.0),)),
    )
    if price <= 0:
        raise ValueError("price must be positive for contract-tier lookup")
    qty_base = notional_usdt / price
    qty_contracts = qty_base / max(sched.ct_val, 1e-12)
    for tier in sched.tiers:
        if qty_contracts <= tier.max_sz_contracts:
            return tier, qty_contracts
    return sched.tiers[-1], qty_contracts


def lookup_mmr(
    symbol: str,
    notional_usdt: float,
    price: float,
    schedules: dict[str, InstrumentTierSchedule] | None = None,
) -> float:
    """Return exact maintenance margin rate (MMR) for a symbol, notional, and execution price."""
    tier, _ = lookup_position_tier(symbol, notional_usdt, price, schedules)
    return float(tier.mmr)


def compute_isolated_liquidation_price(
    side: str,
    entry_price: float,
    leverage: float,
    mmr: float,
    liquidation_fee_rate: float = 0.0005,
    net_funding_cashflow_rate: float = 0.0,
) -> float:
    """Compute exact isolated USDT-margined perpetual liquidation price.

    Derivation (USDT-margined linear swap):
        Initial margin per unit notional = 1 / L.
        Effective margin ratio after accrued funding = (1 / L) + net_funding_cashflow_rate
        (where net_funding_cashflow_rate < 0 means funding was paid out of margin).

        For LONG:
            (1/L + f) + (P_liq / P_entry - 1) = (P_liq / P_entry) * (mmr + liq_fee)
            => P_liq = P_entry * (1 - 1/L - f) / (1 - mmr - liq_fee)

        For SHORT:
            (1/L + f) + (1 - P_liq / P_entry) = (P_liq / P_entry) * (mmr + liq_fee)
            => P_liq = P_entry * (1 + 1/L + f) / (1 + mmr + liq_fee)
    """
    if entry_price <= 0:
        raise ValueError("entry_price must be positive")
    if leverage <= 0:
        raise ValueError("leverage must be positive")
    eff_margin_ratio = (1.0 / leverage) + net_funding_cashflow_rate
    maint_total = mmr + liquidation_fee_rate
    if maint_total >= 0.95:
        raise ValueError(f"Invalid maintenance margin + liq fee: {maint_total}")

    if side == "LONG":
        if eff_margin_ratio >= 1.0:
            return 0.0
        if eff_margin_ratio <= maint_total:
            return float(entry_price)
        num = 1.0 - eff_margin_ratio
        den = 1.0 - maint_total
        return float(max(0.0, entry_price * (num / den)))

    if side == "SHORT":
        if eff_margin_ratio <= maint_total:
            return float(entry_price)
        num = 1.0 + eff_margin_ratio
        den = 1.0 + maint_total
        return float(entry_price * (num / den))

    raise ValueError(f"Unsupported side: {side}")


def check_liquidation_triggered(side: str, bar_high: float, bar_low: float, liq_price: float) -> bool:
    """Check whether intrabar price range breached the isolated liquidation price."""
    if liq_price <= 0:
        return False
    if side == "LONG":
        return bool(bar_low <= liq_price)
    if side == "SHORT":
        return bool(bar_high >= liq_price)
    return False
