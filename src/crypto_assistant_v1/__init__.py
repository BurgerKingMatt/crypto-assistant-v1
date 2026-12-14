"""CRYPTO_ASSISTANT_V1 — Independent Cryptocurrency Quantitative Research System.

MANDATORY SAFETY CONTRACT:
    REAL_MONEY = "NO"
    AUTO_TRADING = "NO"
    EXECUTION_AUTHORIZED = False
    execution_authorized = False
    PROMOTION = False
    PROFITABILITY_STATUS = "PROFITABILITY_NOT_PROVEN"
"""

from crypto_assistant_v1.safety import (
    AUTO_TRADING,
    EXECUTION_AUTHORIZED,
    PROFITABILITY_STATUS,
    PROMOTION,
    REAL_MONEY,
    assert_safety_contract,
    execution_authorized,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "REAL_MONEY",
    "AUTO_TRADING",
    "EXECUTION_AUTHORIZED",
    "execution_authorized",
    "PROMOTION",
    "PROFITABILITY_STATUS",
    "assert_safety_contract",
]
