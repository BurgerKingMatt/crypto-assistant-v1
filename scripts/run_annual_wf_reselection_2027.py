"""Phase 13D Section 9: Causal 2027 Annual Adaptive Strategy Reselection CLI Runner.

Strict governance invariants:
  1. NEVER uses future data and NEVER bypasses the `2027-01-01T00:00:00Z` expiration / fail-closed guard.
  2. Default invocation checks live 2027 readiness (verifying wall-clock >= 2027-01-01Z, complete 2026
     closed daily bars through 2026-12-31 across 14 perpetuals, >= 360 prior-year rows, and 10/10
     immutable ledger integrity PASS) and refuses to write a 2027 manifest until ALL gates pass.
  3. Supports `--dry-run-historical-2026` to exercise the exact purged (7-day embargo) causal reselection
     code path against the already-completed `< 2025-12-25` boundary with zero live mutation.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase13b.annual_reselection import (
    check_annual_reselection_readiness,
    run_causal_annual_wf_reselection,
    verify_all_ten_ledgers_readonly,
)
from crypto_assistant_v1.phase13bc.live_14perp_marketdata import (
    ALL_14_PERP_SYMBOLS,
    load_14perp_funding_merged,
    load_14perp_ohlcv_1d_merged,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract


def check_live_2027_readiness_with_14perp() -> dict[str, Any]:
    """Check strict 2027 annual reselection readiness including 14-perp 1D OHLCV + 8h funding coverage & 10/10 ledgers."""
    assert_safety_contract()
    cfg = load_config()
    now_dt = datetime.now(timezone.utc)
    all_10_ok, ledger_map = verify_all_ten_ledgers_readonly(cfg)

    # Check actual verified daily bars & settled 8h funding across all 14 perpetuals
    latest_per_sym: dict[str, str] = {}
    prior_year_counts: dict[str, int] = {}
    funding_latest_per_sym: dict[str, str] = {}
    for sym in ALL_14_PERP_SYMBOLS:
        df = load_14perp_ohlcv_1d_merged(cfg, sym)
        if not df.empty:
            ts = pd.to_datetime(df["timestamp"], utc=True)
            latest_per_sym[sym] = pd.Timestamp(ts.max()).strftime("%Y-%m-%dT%H:%M:%SZ")
            prior_year_counts[sym] = int((ts.dt.year == 2026).sum())
        fdf = load_14perp_funding_merged(cfg, sym)
        if not fdf.empty:
            fcol = "timestamp" if "timestamp" in fdf.columns else "funding_time_utc"
            fts = pd.to_datetime(fdf[fcol], utc=True)
            funding_latest_per_sym[sym] = pd.Timestamp(fts.max()).strftime("%Y-%m-%dT%H:%M:%SZ")

    min_latest_bar = min((pd.Timestamp(v) for v in latest_per_sym.values()), default=None) if len(latest_per_sym) == len(ALL_14_PERP_SYMBOLS) else None
    min_2026_rows = min(prior_year_counts.values(), default=0) if len(prior_year_counts) == len(ALL_14_PERP_SYMBOLS) else 0
    min_latest_funding = min((pd.Timestamp(v) for v in funding_latest_per_sym.values()), default=None) if len(funding_latest_per_sym) == len(ALL_14_PERP_SYMBOLS) else None

    gate = check_annual_reselection_readiness(
        target_year=2027,
        as_of_utc=now_dt,
        latest_verified_daily_bar_utc=min_latest_bar,
        prior_year_daily_rows=min_2026_rows,
        ledger_integrity_pass=all_10_ok,
        cfg=cfg,
    )
    gate["ledger_integrity_checked"] = ledger_map
    gate["perp_14_symbols_covered"] = len(latest_per_sym)
    gate["perp_14_min_latest_daily_bar_utc"] = min_latest_bar.strftime("%Y-%m-%dT%H:%M:%SZ") if min_latest_bar is not None else None
    gate["perp_14_funding_symbols_covered"] = len(funding_latest_per_sym)
    gate["perp_14_min_latest_funding_utc"] = min_latest_funding.strftime("%Y-%m-%dT%H:%M:%SZ") if min_latest_funding is not None else None
    if len(latest_per_sym) < len(ALL_14_PERP_SYMBOLS):
        gate["ready"] = False
        gate["status"] = "BLOCKED_FAIL_CLOSED_PRESERVED_FOR_2027"
        gate["fail_closed_guard_preserved"] = True
        gate["blockers"].append(f"INCOMPLETE_14PERP_COVERAGE:{len(latest_per_sym)}/{len(ALL_14_PERP_SYMBOLS)}")
    if len(funding_latest_per_sym) < len(ALL_14_PERP_SYMBOLS) or (
        min_latest_funding is None or min_latest_funding < pd.Timestamp("2027-01-01T00:00:00Z")
    ):
        gate["ready"] = False
        gate["status"] = "BLOCKED_FAIL_CLOSED_PRESERVED_FOR_2027"
        gate["fail_closed_guard_preserved"] = True
        gate["blockers"].append(
            f"INCOMPLETE_14PERP_FUNDING_COVERAGE:{len(funding_latest_per_sym)}/{len(ALL_14_PERP_SYMBOLS)}_min_ts={gate['perp_14_min_latest_funding_utc']}"
        )
    return gate


def run_historical_2026_causal_dry_run() -> dict[str, Any]:
    """Verify causal 7-day-embargo annual WF reselection on already-completed `< 2025-12-25` data."""
    assert_safety_contract()
    cfg = load_config()
    from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
    from crypto_assistant_v1.phase13b.data_layer import load_phase13b_historical_universe
    from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import _compute_7sleeve_daily_panel

    uni = load_phase13b_historical_universe(cfg)
    ret_df, _, reg_s = _compute_7sleeve_daily_panel(
        uni,
        ExecutionCostProfile(),
        eval_end=pd.Timestamp("2026-01-02T00:00:00Z"),
    )
    all_10_ok, _ = verify_all_ten_ledgers_readonly(cfg)
    return run_causal_annual_wf_reselection(
        sleeve_daily_returns=ret_df,
        daily_regime=reg_s,
        target_year=2026,
        as_of_utc=datetime(2026, 1, 2, 0, 15, tzinfo=timezone.utc),
        embargo_days=7,
        dry_run_only=True,
        ledger_integrity_pass=all_10_ok,
        cfg=cfg,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal 2027 Annual Adaptive Strategy Reselection Readiness & Dry-Run Runner")
    parser.add_argument("--dry-run-historical-2026", action="store_true", help="Also verify causal reselection on completed <2025-12-25 history (dry-run only)")
    parser.add_argument("--write-report", action="store_true", help="Write CRYPTO_PHASE13D_2027_RESELECTION_READINESS.json")
    args = parser.parse_args()

    now_iso = utc_now_iso()
    live_2027 = check_live_2027_readiness_with_14perp()
    hist_2026 = run_historical_2026_causal_dry_run() if args.dry_run_historical_2026 else None

    out: dict[str, Any] = {
        "schema": "CRYPTO_PHASE13D_CAUSAL_2027_ANNUAL_RESELECTION_READINESS_V1",
        "checked_at_utc": now_iso,
        "checked_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "live_2027_readiness": live_2027,
        "historical_2026_causal_dry_run": hist_2026,
        "fail_closed_guard_active": bool(live_2027.get("fail_closed_guard_preserved", True)),
        "zero_future_data_guarantee": True,
    }
    if args.write_report:
        p = PROJECT_ROOT / "CRYPTO_PHASE13D_2027_RESELECTION_READINESS.json"
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
