"""Tests for mandatory safety contract, public-only API enforcement, secret redaction, and workspace isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from crypto_assistant_v1.safety import (
    AUTO_TRADING,
    EXECUTION_AUTHORIZED,
    FORBIDDEN_ENDPOINT_PATTERNS,
    PROFITABILITY_STATUS,
    PROJECT_ROOT,
    PROMOTION,
    REAL_MONEY,
    SafetyViolationError,
    assert_public_endpoint,
    assert_safety_contract,
    assert_workspace_path,
    execution_authorized,
    redact_secrets,
)


def test_mandatory_safety_constants() -> None:
    assert REAL_MONEY == "NO"
    assert AUTO_TRADING == "NO"
    assert EXECUTION_AUTHORIZED is False
    assert execution_authorized is False
    assert PROMOTION is False
    assert PROFITABILITY_STATUS == "PROFITABILITY_NOT_PROVEN"
    state = assert_safety_contract()
    assert state["OPERATION_MODE"] == "PAPER_RESEARCH_ONLY"


def test_env_override_safety_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REAL_MONEY", "YES")
    with pytest.raises(SafetyViolationError):
        assert_safety_contract()
    monkeypatch.setenv("REAL_MONEY", "NO")
    monkeypatch.setenv("EXECUTION_AUTHORIZED", "true")
    with pytest.raises(SafetyViolationError):
        assert_safety_contract()
    monkeypatch.setenv("EXECUTION_AUTHORIZED", "false")
    monkeypatch.setenv("execution_authorized", "true")
    with pytest.raises(SafetyViolationError):
        assert_safety_contract()
    monkeypatch.setenv("execution_authorized", "false")
    monkeypatch.setenv("OKX_API_KEY", "dummy-forbidden-key")
    with pytest.raises(SafetyViolationError):
        assert_safety_contract()


def test_forbidden_private_exchange_endpoints_blocked() -> None:
    for pat in FORBIDDEN_ENDPOINT_PATTERNS:
        with pytest.raises(SafetyViolationError):
            assert_public_endpoint(f"https://www.okx.com{pat}place")
    # Non-allowlisted exchange path and dot-dot path traversal blocked
    with pytest.raises(SafetyViolationError):
        assert_public_endpoint("https://www.okx.com/api/v5/rfq/create")
    with pytest.raises(SafetyViolationError):
        assert_public_endpoint("https://www.okx.com/api/v5/public/../trade/order")
    with pytest.raises(SafetyViolationError):
        assert_public_endpoint("https://www.okx.com/api/v5/public/../rfq/create")
    # Public endpoints allowed
    assert_public_endpoint("https://www.okx.com/api/v5/market/candles")
    assert_public_endpoint("https://api.binance.com/api/v3/klines")
    assert_public_endpoint("https://api.bybit.com/v5/market/tickers")


def test_no_private_trading_endpoints_in_source_code() -> None:
    """Static audit: verify no source file under src/ or scripts/ calls private trading endpoints."""
    for folder in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
        for py_file in folder.rglob("*.py"):
            if py_file.name == "safety.py":
                continue
            content = py_file.read_text(encoding="utf-8").lower()
            for pat in FORBIDDEN_ENDPOINT_PATTERNS:
                assert pat not in content, f"Forbidden private endpoint {pat} found in {py_file}"


def test_workspace_isolation_blocks_sibling_projects() -> None:
    parent = PROJECT_ROOT.parent
    for sibling in ("Original", "V1", "V2", "C7", "Football", "Basketball"):
        with pytest.raises(SafetyViolationError):
            assert_workspace_path(parent / sibling / "anything.txt")
    # Paths inside Crypto workspace are allowed
    valid = assert_workspace_path(PROJECT_ROOT / "data" / "core")
    assert str(valid).startswith(str(PROJECT_ROOT.resolve()))


def test_secret_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "99999999:AAFakeTokenValue1234567890")
    raw = (
        "Failed calling https://api.telegram.org/bot99999999:AAFakeTokenValue1234567890/sendMessage "
        "key=AIzaSyDummyKey12345678901234567 Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret ?key=mysecret123"
    )
    scrubbed = redact_secrets(raw)
    assert "AAFakeTokenValue1234567890" not in scrubbed
    assert "AIzaSyDummyKey" not in scrubbed
    assert "eyJhbGciOiJIUzI1NiJ9" not in scrubbed
    assert "mysecret123" not in scrubbed
    assert "[REDACTED" in scrubbed
