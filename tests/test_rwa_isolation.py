"""Tests for Phase 7 RWA & SOXL strict isolation, mid-week holiday gaps, and DST-aware basis alignment."""

from __future__ import annotations

import re

import pandas as pd

from crypto_assistant_v1.rwa.cybersecurity import (
    CYBER_SYMBOLS,
    analyze_equity_weekend_and_gap_risk,
    compute_okx_vs_equity_basis_stats,
)
from crypto_assistant_v1.safety import PROJECT_ROOT


def test_rwa_module_strictly_isolated_from_core_models() -> None:
    """ALL non-RWA core packages must NEVER import or reference RWA/SOXL datasets or tickers."""
    forbidden_ci_patterns = (
        r"\brwa\b",
        r"data/rwa",
        r"artifacts/rwa",
        r"\bsoxl\b",
        r"\bcrwd\b",
        r"\bpanw\b",
        r"\bokta\b",
    )
    forbidden_cs_patterns = (r"\bNET\b",)
    for pkg in ("data", "features", "intelligence", "models", "backtest", "paper", "notifications"):
        folder = PROJECT_ROOT / "src" / "crypto_assistant_v1" / pkg
        for py_file in folder.rglob("*.py"):
            txt = py_file.read_text(encoding="utf-8")
            for pat in forbidden_ci_patterns:
                assert not re.search(pat, txt, flags=re.IGNORECASE), f"Core module {py_file} matches forbidden RWA pattern {pat}"
            for pat in forbidden_cs_patterns:
                assert not re.search(pat, txt), f"Core module {py_file} matches forbidden RWA ticker {pat}"

    # Also enforce strict RWA/SOXL isolation across quantitative modules in phase9, phase10, phase10a, phase10b, phase11, phase12
    # (allowlisting ONLY the 3 read-only operational telemetry/reconciliation files; ZERO allowlist for phase10b/phase11/phase12!).
    ops_telemetry_allowlist = {"ops_service.py", "dynamic_reporting.py", "ops_reconciliation.py"}
    for pkg in ("phase9", "phase10", "phase10a", "phase10b", "phase11", "phase12"):
        folder = PROJECT_ROOT / "src" / "crypto_assistant_v1" / pkg
        if not folder.is_dir():
            continue
        for py_file in folder.rglob("*.py"):
            if pkg not in ("phase10b", "phase11", "phase12") and py_file.name in ops_telemetry_allowlist:
                continue
            txt = py_file.read_text(encoding="utf-8")
            for pat in forbidden_ci_patterns:
                assert not re.search(pat, txt, flags=re.IGNORECASE), f"Quant module {py_file} matches forbidden RWA pattern {pat}"
            for pat in forbidden_cs_patterns:
                assert not re.search(pat, txt), f"Quant module {py_file} matches forbidden RWA ticker {pat}"

    assert "SOXL" not in CYBER_SYMBOLS


def test_weekend_and_midweek_holiday_gap_risk_calculation() -> None:
    dates = list(pd.bdate_range("2026-01-02", periods=45, tz="UTC"))
    # Remove one Wednesday (2026-01-14) to simulate a mid-week US holiday (days_gap == 2)
    dates = [d for d in dates if d != pd.Timestamp("2026-01-14", tz="UTC")]
    dates_idx = pd.DatetimeIndex(dates)
    closes = [100.0 + i * 0.5 for i in range(len(dates_idx))]
    opens = list(closes)
    for i in range(1, len(dates_idx)):
        gap = (dates_idx[i] - dates_idx[i - 1]).days
        if gap >= 3:
            opens[i] = closes[i - 1] * 1.04
        elif gap == 2:
            opens[i] = closes[i - 1] * 1.025
        else:
            opens[i] = closes[i - 1] * 1.001
    df = pd.DataFrame({"trade_date": dates_idx, "open": opens, "high": closes, "low": closes, "close": closes})
    stats = analyze_equity_weekend_and_gap_risk(df, "CRWD")
    assert stats["available"] is True
    assert stats["midweek_holiday_gap_stats_pct"]["count"] == 1
    assert stats["weekend_holiday_gap_stats_pct"]["count"] >= 7
    assert stats["total_transitions_accounted"] == len(dates_idx) - 1


def test_dst_aware_simultaneous_close_and_full_weekend_basis() -> None:
    """Regression test (Auditor B Finding #13): bar_close_utc == 21:00Z EST close yields ~0 bps simultaneous basis."""
    # EST December Friday (2026-12-04) & Monday (2026-12-07)
    eq = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-12-04", "2026-12-07"], utc=True),
            "close": [200.0, 210.0],
        }
    )
    # OKX 1h bar stamped 20:00Z closes AT 21:00Z (exact 16:00 EST close) with exact price 200.0 -> 0 bps!
    # Plus Saturday & Monday pre-open bars at 202.0 (+100 bps full weekend drift)!
    okx_1h = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-12-04T20:00:00Z",  # closes 21:00Z = exact Fri close
                    "2026-12-04T22:00:00Z",  # Fri post-close weekend
                    "2026-12-05T12:00:00Z",  # Sat weekend
                    "2026-12-07T08:00:00Z",  # Mon pre-open weekend
                    "2026-12-07T20:00:00Z",  # closes 21:00Z = exact Mon close
                ],
                utc=True,
            ),
            "close": [200.0, 202.0, 202.0, 202.0, 210.0],
        }
    )
    res = compute_okx_vs_equity_basis_stats(okx_1h, eq)
    t30 = res["trailing_30d_basis_stats"]
    assert t30["us_close_simultaneous_basis_bps"]["bars"] == 2
    assert t30["us_close_simultaneous_basis_bps"]["max_abs_bps"] == 0.0
    # ALL 3 closed-weekend bars (Fri post-close, Sat, Mon pre-open) must be captured!
    assert t30["full_weekend_holiday_closed_drift_bps"]["bars"] == 3
    assert t30["full_weekend_holiday_closed_drift_bps"]["median_abs_bps"] == 100.0
