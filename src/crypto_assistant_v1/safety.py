"""Hard-enforced safety contract, secret redaction, public-endpoint allowlist, and workspace isolation."""

from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

# MANDATORY SAFETY CONTRACT CONSTANTS — IMMUTABLE
REAL_MONEY: str = "NO"
AUTO_TRADING: str = "NO"
EXECUTION_AUTHORIZED: bool = False
execution_authorized: bool = False
PROMOTION: bool = False
PROFITABILITY_STATUS: str = "PROFITABILITY_NOT_PROVEN"

ALLOWED_OPERATION_MODE: str = "PAPER_RESEARCH_ONLY"

# Project workspace root (two levels up from src/crypto_assistant_v1/safety.py)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Defense-in-depth denylist for private exchange endpoints
FORBIDDEN_ENDPOINT_PATTERNS: tuple[str, ...] = (
    "/api/v5/trade/",
    "/api/v5/account/",
    "/api/v5/asset/",
    "/api/v5/subaccount/",
    "/api/v5/users/",
    "/api/v3/order",
    "/api/v3/account",
    "/sapi/",
    "/fapi/v1/order",
    "/fapi/v2/account",
    "/fapi/v2/balance",
    "/v5/order/",
    "/v5/position/",
    "/v5/account/",
    "/v5/asset/",
)

# Strict public market-data prefix allowlist for exchange hosts
ALLOWED_EXCHANGE_PUBLIC_PREFIXES: dict[str, tuple[str, ...]] = {
    "www.okx.com": ("/api/v5/public/", "/api/v5/market/", "/api/v5/rubik/"),
    "api.binance.com": ("/api/v3/time", "/api/v3/ticker/", "/api/v3/klines", "/api/v3/depth"),
    "data.binance.vision": ("/data/",),
    "data-api.binance.vision": ("/api/v3/time", "/api/v3/ticker/", "/api/v3/klines", "/api/v3/depth"),
    "fapi.binance.com": (
        "/fapi/v1/time",
        "/fapi/v1/ticker/",
        "/fapi/v1/premiumIndex",
        "/fapi/v1/openInterest",
        "/fapi/v1/klines",
        "/fapi/v1/fundingRate",
    ),
    "api.bybit.com": ("/v5/market/",),
}

FORBIDDEN_ENV_TRADING_VARS: tuple[str, ...] = (
    "OKX_API_KEY",
    "OKX_SECRET_KEY",
    "OKX_PASSPHRASE",
    "BINANCE_API_KEY",
    "BINANCE_SECRET_KEY",
    "BYBIT_API_KEY",
    "BYBIT_SECRET_KEY",
)

FORBIDDEN_SIBLING_PROJECTS: tuple[str, ...] = (
    "Original",
    "V1",
    "V2",
    "C7",
    "Football",
    "Basketball",
)


class SafetyViolationError(RuntimeError):
    """Raised whenever any mandatory safety or isolation invariant is violated."""


def assert_public_endpoint(url: str) -> None:
    """Reject any URL targeting private trading/account endpoints and enforce exchange public allowlist."""
    lower = url.lower()
    for pattern in FORBIDDEN_ENDPOINT_PATTERNS:
        if pattern in lower:
            raise SafetyViolationError(
                f"Blocked forbidden non-public exchange endpoint in URL: {url}"
            )
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    norm_path = posixpath.normpath(parsed.path or "/")
    for pattern in FORBIDDEN_ENDPOINT_PATTERNS:
        if pattern in norm_path.lower():
            raise SafetyViolationError(
                f"Blocked forbidden normalized non-public endpoint '{norm_path}' in URL: {url}"
            )
    if host in ALLOWED_EXCHANGE_PUBLIC_PREFIXES:
        allowed_prefixes = ALLOWED_EXCHANGE_PUBLIC_PREFIXES[host]
        if not any(norm_path.startswith(pfx) for pfx in allowed_prefixes):
            raise SafetyViolationError(
                f"Blocked non-allowlisted exchange path '{norm_path}' on host '{host}'"
            )


def assert_workspace_path(path: str | Path) -> Path:
    """Ensure every read/write target remains strictly inside the isolated Crypto workspace."""
    resolved = Path(path).resolve()
    root = PROJECT_ROOT.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise SafetyViolationError(
            f"Workspace isolation violation: path {resolved} is outside {root}"
        ) from exc
    return resolved


def assert_safety_contract(config_path: Path | None = None) -> dict[str, Any]:
    """Validate immutable code, environment, and YAML safety contract invariants (fail-closed)."""
    if REAL_MONEY != "NO":
        raise SafetyViolationError("REAL_MONEY must be 'NO'")
    if AUTO_TRADING != "NO":
        raise SafetyViolationError("AUTO_TRADING must be 'NO'")
    if EXECUTION_AUTHORIZED is not False or execution_authorized is not False:
        raise SafetyViolationError("EXECUTION_AUTHORIZED / execution_authorized must be False")
    if PROMOTION is not False:
        raise SafetyViolationError("PROMOTION must be False")
    if PROFITABILITY_STATUS != "PROFITABILITY_NOT_PROVEN":
        raise SafetyViolationError("PROFITABILITY_STATUS must be 'PROFITABILITY_NOT_PROVEN'")

    # Enforce zero exchange trading credentials in environment
    for var_name in FORBIDDEN_ENV_TRADING_VARS:
        if os.environ.get(var_name, "").strip():
            raise SafetyViolationError(
                f"Forbidden exchange trading credential environment variable detected: {var_name}"
            )

    # Guard against unsafe environment variable overrides (both upper and lower case)
    env_real = os.environ.get("REAL_MONEY", "NO").strip().upper()
    env_auto = os.environ.get("AUTO_TRADING", "NO").strip().upper()
    env_exec_u = os.environ.get("EXECUTION_AUTHORIZED", "false").strip().lower()
    env_exec_l = os.environ.get("execution_authorized", "false").strip().lower()
    env_promo = os.environ.get("PROMOTION", "false").strip().lower()
    env_prof = os.environ.get("PROFITABILITY_STATUS", "PROFITABILITY_NOT_PROVEN").strip().upper()
    if (
        env_real != "NO"
        or env_auto != "NO"
        or env_exec_u != "false"
        or env_exec_l != "false"
        or env_promo != "false"
        or env_prof != "PROFITABILITY_NOT_PROVEN"
    ):
        raise SafetyViolationError(
            "Environment attempted to override safety contract to live/authorized/proven state."
        )

    # Fail-closed YAML safety contract verification
    cfg_path = assert_workspace_path(config_path or (PROJECT_ROOT / "configs" / "safety_contract.yaml"))
    if not cfg_path.exists():
        raise SafetyViolationError(f"Mandatory safety contract YAML missing (fail-closed): {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if (
        data.get("REAL_MONEY") != "NO"
        or data.get("AUTO_TRADING") != "NO"
        or data.get("EXECUTION_AUTHORIZED") is not False
        or data.get("execution_authorized") is not False
        or data.get("PROMOTION") is not False
        or data.get("PROFITABILITY_STATUS") != "PROFITABILITY_NOT_PROVEN"
    ):
        raise SafetyViolationError(f"Safety contract YAML violated: {cfg_path}")

    return {
        "REAL_MONEY": REAL_MONEY,
        "AUTO_TRADING": AUTO_TRADING,
        "EXECUTION_AUTHORIZED": EXECUTION_AUTHORIZED,
        "execution_authorized": execution_authorized,
        "PROMOTION": PROMOTION,
        "PROFITABILITY_STATUS": PROFITABILITY_STATUS,
        "OPERATION_MODE": ALLOWED_OPERATION_MODE,
        "PROJECT_ROOT": str(PROJECT_ROOT),
    }


_SECRET_RE = re.compile(
    r"(bot[0-9]{6,}:[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{16,}|SCT[A-Za-z0-9_-]{10,}|(?i:sctp)[0-9]+t[A-Za-z0-9_-]{10,}|(?<=ftqq\.com/)[^/\s.\"'?]+(?=\.send)|(?<=ft07\.com/send/)[^/\s.\"'?]+(?=\.send)|Bearer\s+[A-Za-z0-9._\-]{12,}|(?<=[?&]key=)[^&\s]+)"
)


def redact_secrets(text: str) -> str:
    """Scrub Telegram tokens, Gemini API keys, ServerChan SendKeys, Bearer headers, and query keys from logs/reports."""
    redacted = _SECRET_RE.sub("[REDACTED_SECRET]", text)
    for env_key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "GEMINI_API_KEY", "SERVERCHAN_SENDKEY"):
        val = os.environ.get(env_key, "")
        if val and len(val) >= 4:
            redacted = redacted.replace(val, f"[REDACTED_{env_key}]")
    return redacted
