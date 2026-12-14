"""Realistic transaction-cost, spread, slippage, liquidity-impact, and 8h funding model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostParameters:
    market_type: str = "perp"  # "spot" or "perp"
    maker_fee_rate: float = 0.0002
    taker_fee_rate: float = 0.0005
    entry_is_maker: bool = False  # Conservative default: 100% taker execution
    exit_is_maker: bool = False
    base_half_spread_bps: float = 1.5
    impact_coefficient_bps: float = 15.0
    max_bar_volume_participation: float = 0.02
    liquidation_fee_rate: float = 0.0005


class TransactionCostModel:
    """Computes realistic trading frictions including volatility-scaled spread and sqrt impact."""

    def __init__(self, params: CostParameters) -> None:
        self.params = params

    @property
    def entry_fee_rate(self) -> float:
        return self.params.maker_fee_rate if self.params.entry_is_maker else self.params.taker_fee_rate

    @property
    def exit_fee_rate(self) -> float:
        return self.params.maker_fee_rate if self.params.exit_is_maker else self.params.taker_fee_rate

    def one_way_slippage_rate(
        self,
        order_notional_usdt: float,
        bar_quote_volume_usdt: float,
        vol_multiplier: float = 1.0,
    ) -> float:
        """One-way half-spread + square-root market impact slippage as a decimal rate."""
        vol_mult = float(np.clip(vol_multiplier if np.isfinite(vol_multiplier) else 1.0, 0.8, 4.0))
        half_spread_bps = self.params.base_half_spread_bps * vol_mult
        safe_vol = max(float(bar_quote_volume_usdt) if np.isfinite(bar_quote_volume_usdt) else 1e6, 10_000.0)
        participation = max(0.0, float(order_notional_usdt) / safe_vol)
        impact_bps = self.params.impact_coefficient_bps * np.sqrt(participation) * vol_mult
        total_bps = min(half_spread_bps + impact_bps, 250.0)
        return float(total_bps / 10000.0)

    def cap_notional_by_liquidity(
        self,
        desired_notional_usdt: float,
        bar_quote_volume_usdt: float,
    ) -> float:
        """Enforce realistic liquidity participation cap against observed bar quote volume."""
        if not np.isfinite(bar_quote_volume_usdt) or bar_quote_volume_usdt <= 0:
            return min(desired_notional_usdt, 50_000.0)
        cap = float(bar_quote_volume_usdt) * self.params.max_bar_volume_participation
        return float(max(0.0, min(desired_notional_usdt, cap)))

    def estimate_round_trip_rate(
        self,
        typical_notional_usdt: float = 25_000.0,
        typical_bar_volume_usdt: float = 20_000_000.0,
        vol_multiplier: float = 1.0,
    ) -> float:
        """Conservative round-trip fee + slippage estimate used for pre-trade EV gating."""
        slip = self.one_way_slippage_rate(typical_notional_usdt, typical_bar_volume_usdt, vol_multiplier)
        return self.entry_fee_rate + self.exit_fee_rate + 2.0 * slip

    @staticmethod
    def funding_cashflow_usdt(
        side: str,
        position_notional_usdt: float,
        funding_rate: float,
    ) -> float:
        """Compute signed PnL cashflow at an 8h funding settlement (+ received, - paid).

        When funding_rate > 0: LONG pays SHORT.
        When funding_rate < 0: SHORT pays LONG.
        """
        if not np.isfinite(funding_rate) or position_notional_usdt <= 0:
            return 0.0
        if side == "LONG":
            return -float(position_notional_usdt * funding_rate)
        if side == "SHORT":
            return float(position_notional_usdt * funding_rate)
        return 0.0
