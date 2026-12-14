"""Phase 13A: Isolated Live Paper Integration for Historically Profitable Phase 12 Candidates.

Strictly PAPER_RESEARCH_ONLY (REAL_MONEY=NO, AUTO_TRADING=NO, execution_authorized=false,
PROMOTION=false, PROFITABILITY_NOT_PROVEN). Preserves V1, Phase 10, Phase 10B, Phase 11,
and Phase 12 ledgers and frozen models untouched.
"""

from crypto_assistant_v1.phase13a.live_marketdata import (
    TRADELAB_BASKET_ASSETS,
    collect_phase13a_market_data,
    load_phase13a_live_spot_prices,
    load_phase13a_settled_funding_8h,
    load_phase13a_spot_1d_merged,
)
from crypto_assistant_v1.phase13a.live_paper_engine import (
    PHASE13A_STRATEGY_SPECS,
    PHASE13A_TARGET_STRATEGY_IDS,
    Phase13AProspectiveLedger,
    ensure_phase13a_preregistration,
    load_phase13a_live_status,
    run_phase13a_live_paper_cycle,
)

__all__ = [
    "PHASE13A_STRATEGY_SPECS",
    "PHASE13A_TARGET_STRATEGY_IDS",
    "TRADELAB_BASKET_ASSETS",
    "Phase13AProspectiveLedger",
    "collect_phase13a_market_data",
    "ensure_phase13a_preregistration",
    "load_phase13a_live_spot_prices",
    "load_phase13a_live_status",
    "load_phase13a_settled_funding_8h",
    "load_phase13a_spot_1d_merged",
    "run_phase13a_live_paper_cycle",
]
