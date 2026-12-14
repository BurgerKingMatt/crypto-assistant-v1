"""Phase 10B Section 5: Strictly Isolated SOXL and Cybersecurity RWA Research Evaluation.

Maintains 100% isolation from core cryptocurrency profitability and models (`BTC`, `ETH`, `SOL`).
NEVER presents a prior-close (T-1) weekend or overnight premium as a contemporaneous executable basis.
NEVER claims validated SOXL profitability without independent prospective evidence.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def _atomic_write_json(path: Path, payload: Any) -> None:
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def evaluate_phase10b_isolated_soxl_and_rwa_research(
    cfg: AppConfig | None = None,
    as_of_utc: datetime | None = None,
    rwa_report_path: Path | None = None,
    write_output: bool = True,
) -> dict[str, Any]:
    """Evaluate strictly isolated SOXL and cybersecurity RWA market structure, basis regime, liquidity & intel."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = as_of_utc or utc_now()
    now_iso = format_utc(now_dt)

    src_path = assert_workspace_path(
        rwa_report_path or (cfg.artifacts_dir / "rwa" / "rwa_live_refresh_report.json")
    )
    if not src_path.is_file():
        return {
            "section": "PHASE_10B_SECTION_5_ISOLATED_SOXL_AND_RWA_RESEARCH",
            "evaluated_at_utc": now_iso,
            "evaluated_at_beijing": format_beijing(now_iso),
            "safety_contract": safety,
            "status": "MISSING_RWA_REFRESH_ARTIFACT",
            "strictly_isolated_from_crypto_profitability": True,
            "soxl_profitability_validated": False,
            "independent_prospective_soxl_evidence_exists": False,
        }

    rep = json.loads(src_path.read_text(encoding="utf-8"))
    ref_at = str(rep.get("refreshed_at_utc") or "")
    age_sec = round((now_dt - to_utc(ref_at)).total_seconds(), 1) if ref_at else None
    refresh_fresh = bool(age_sec is not None and age_sec <= 7200.0)

    session = rep.get("us_exchange_session") or {}
    session_status = str(session.get("session_status") or "UNKNOWN")
    is_regular = bool(session.get("is_regular_trading", False))

    soxl_mod = rep.get("separate_soxl_module") or {}
    soxl = soxl_mod.get("soxl_data") or {}
    soxl_okx = soxl.get("okx_perp_snapshot") or {}
    soxl_liq = soxl_okx.get("liquidity") or {}
    soxl_oi = soxl_okx.get("open_interest") or {}
    soxl_t30 = ((soxl.get("basis_and_weekend_stats") or {}).get("trailing_30d_basis_stats") or {})
    soxl_risk = soxl.get("underlying_risk_stats") or {}
    comp_risk = soxl_mod.get("leveraged_etf_compounding_risk") or {}

    # Hard truthfulness enforcement: NEVER label a prior-close reference as contemporaneous executable basis!
    live_ref_type = str(soxl.get("live_basis_reference_type") or "PRIOR_REGULAR_CLOSE_T_MINUS_1")
    is_contemp = bool(soxl.get("live_basis_is_contemporaneous", False)) and is_regular and (
        live_ref_type != "PRIOR_REGULAR_CLOSE_T_MINUS_1"
    )
    basis_verdict = (
        "CONTEMPORANEOUS_REGULAR_SESSION_BASIS"
        if is_contemp
        else "NON_CONTEMPORANEOUS_STALE_T_MINUS_1_CLOSE_DRIFT_NOT_EXECUTABLE_BASIS"
    )

    cyber_mod = rep.get("cybersecurity_rwa_module") or {}
    cyber_insts = cyber_mod.get("instruments") or {}
    cyber_summary: dict[str, Any] = {}
    for sym, cdata in cyber_insts.items():
        cokx = cdata.get("okx_perp_snapshot") or {}
        cliq = cokx.get("liquidity") or {}
        coi = cokx.get("open_interest") or {}
        ct30 = ((cdata.get("basis_and_weekend_stats") or {}).get("trailing_30d_basis_stats") or {})
        c_contemp = bool(cdata.get("live_basis_is_contemporaneous", False)) and is_regular
        cyber_summary[sym] = {
            "okx_last": cokx.get("last"),
            "okx_mark": cokx.get("mark_price"),
            "okx_index": cokx.get("okx_index_price"),
            "underlying_prior_regular_close_usd": cdata.get("underlying_regular_close_usd"),
            "underlying_close_date_utc": cdata.get("underlying_close_date_utc"),
            "live_basis_vs_prior_close_bps": cdata.get("okx_swap_last_vs_us_close_bps"),
            "live_basis_is_contemporaneous": c_contemp,
            "trailing_30d_simultaneous_close_median_abs_bps": (ct30.get("us_close_simultaneous_basis_bps") or {}).get("median_abs_bps"),
            "trailing_30d_overnight_closed_median_abs_bps": (ct30.get("weekday_overnight_closed_drift_bps") or {}).get("median_abs_bps"),
            "trailing_30d_weekend_closed_median_abs_bps": (ct30.get("full_weekend_holiday_closed_drift_bps") or {}).get("median_abs_bps"),
            "funding_rate_current": cokx.get("funding_rate_current"),
            "spread_bps": cliq.get("spread_bps"),
            "top10_total_depth_usdt": cliq.get("top10_total_depth_usdt"),
            "vol_24h_notional_usdt": cliq.get("vol_24h_notional_usdt"),
            "open_interest_usd": coi.get("oi_usd"),
            "liquidity_tier_assessment": (
                "THIN_LIQUIDITY_HIGH_SLIPPAGE_RISK"
                if float(cliq.get("top10_total_depth_usdt") or 0.0) < 50_000.0
                else "MODERATE_LIQUIDITY"
            ),
        }

    nasdaq_semis = rep.get("nasdaq_and_semiconductor_context") or {}
    ext_intel = rep.get("external_intelligence") or {}
    intel_status = str(ext_intel.get("status") or "UNKNOWN")
    if not refresh_fresh and intel_status == "FRESH":
        intel_status = "STALE_REFRESH_REPORT"

    # Refresh history count (live scheduled proof)
    hist_path = cfg.data_dir / "rwa" / "rwa_refresh_history.jsonl"
    refresh_history_runs = 0
    if hist_path.is_file():
        refresh_history_runs = sum(1 for ln in hist_path.read_text(encoding="utf-8").splitlines() if ln.strip())

    result = {
        "section": "PHASE_10B_SECTION_5_ISOLATED_SOXL_AND_RWA_RESEARCH",
        "evaluated_at_utc": now_iso,
        "evaluated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "isolation_and_epistemic_guards": {
            "strictly_isolated_from_crypto_profitability": True,
            "mixed_into_btc_eth_sol_models_or_portfolios": False,
            "soxl_profitability_validated": False,
            "independent_prospective_soxl_evidence_exists": False,
            "previous_close_premium_treated_as_executable_basis": False,
            "status_label": "UNVALIDATED_ISOLATED_RESEARCH_ONLY",
        },
        "refresh_freshness": {
            "source_report_refreshed_at_utc": ref_at,
            "age_seconds": age_sec,
            "is_fresh_within_2h": refresh_fresh,
            "scheduled_refresh_history_runs": refresh_history_runs,
        },
        "underlying_us_market_session": {
            "session_status": session_status,
            "observed_at_et": session.get("observed_at_et"),
            "is_regular_trading": is_regular,
            "is_extended_hours": bool(session.get("is_extended_hours", False)),
            "is_weekend": bool(session.get("is_weekend", False)),
            "is_us_holiday": bool(session.get("is_us_holiday", False)),
            "basis_regime_label": session.get("basis_regime_label"),
        },
        "soxl_perpetual_vs_underlying_etf": {
            "okx_inst_id": soxl_okx.get("instId", "SOXL-USDT-SWAP"),
            "okx_observed_at_utc": soxl_okx.get("observed_at_utc"),
            "okx_last": soxl_okx.get("last"),
            "okx_bid": soxl_okx.get("bid"),
            "okx_ask": soxl_okx.get("ask"),
            "okx_mark_price": soxl_okx.get("mark_price"),
            "okx_index_price": soxl_okx.get("okx_index_price"),
            "swap_vs_okx_index_bps": soxl_okx.get("swap_vs_okx_index_bps"),
            "underlying_etf_prior_regular_close_usd": soxl.get("underlying_regular_close_usd"),
            "underlying_etf_close_date_utc": soxl.get("underlying_close_date_utc"),
            "live_basis_reference_type": live_ref_type,
            "live_basis_is_contemporaneous": is_contemp,
            "basis_epistemic_verdict": basis_verdict,
            "live_okx_last_vs_prior_us_close_bps": soxl.get("okx_swap_last_vs_us_close_bps"),
            "live_okx_mark_vs_prior_us_close_bps": soxl.get("okx_swap_mark_vs_us_close_bps"),
            "contemporaneous_vs_closed_divergence_30d": {
                "simultaneous_us_close_basis_bps": soxl_t30.get("us_close_simultaneous_basis_bps"),
                "weekday_overnight_closed_drift_bps": soxl_t30.get("weekday_overnight_closed_drift_bps"),
                "full_weekend_holiday_closed_drift_bps": soxl_t30.get("full_weekend_holiday_closed_drift_bps"),
                "divergence_interpretation": (
                    f"Simultaneous US-close basis is tight (median {(soxl_t30.get('us_close_simultaneous_basis_bps') or {}).get('median_abs_bps')} bps), "
                    f"whereas weekday overnight ({(soxl_t30.get('weekday_overnight_closed_drift_bps') or {}).get('median_abs_bps')} bps) and "
                    f"weekend/holiday ({(soxl_t30.get('full_weekend_holiday_closed_drift_bps') or {}).get('median_abs_bps')} bps) deviations reflect price discovery while US equity markets are closed — NOT riskless executable arbitrage."
                ),
            },
            "funding_liquidity_and_oi": {
                "funding_rate_current": soxl_okx.get("funding_rate_current"),
                "funding_rate_settled_prev": soxl_okx.get("funding_rate_settled_prev"),
                "spread_bps": soxl_liq.get("spread_bps"),
                "top10_bid_depth_usdt": soxl_liq.get("top10_bid_depth_usdt"),
                "top10_ask_depth_usdt": soxl_liq.get("top10_ask_depth_usdt"),
                "top10_total_depth_usdt": soxl_liq.get("top10_total_depth_usdt"),
                "vol_24h_notional_usdt": soxl_liq.get("vol_24h_notional_usdt"),
                "open_interest_usd": soxl_oi.get("oi_usd"),
            },
            "underlying_structural_risks": {
                "annualized_vol_pct": soxl_risk.get("annualized_vol_pct"),
                "max_drawdown_pct": soxl_risk.get("max_drawdown_pct"),
                "large_overnight_gaps_ge_5pct_count": soxl_risk.get("large_overnight_gaps_ge_5pct_count"),
                "weekend_gap_p95_abs_pct": (soxl_risk.get("weekend_holiday_gap_stats_pct") or {}).get("p95_abs"),
                "weekend_gap_worst_negative_pct": (soxl_risk.get("weekend_holiday_gap_stats_pct") or {}).get("worst_negative_gap"),
                "compounding_drag_vs_naive_3x_soxx_pct": comp_risk.get("path_dependency_compounding_gap_pct"),
            },
        },
        "nasdaq_and_semiconductor_context": nasdaq_semis,
        "cybersecurity_rwa_instruments": cyber_summary,
        "external_intelligence_freshness": {
            "status": intel_status,
            "fresh_verified_events_count": ext_intel.get("fresh_verified_events_count", 0),
            "stale_or_unverified_events_excluded": ext_intel.get("stale_or_unverified_events_excluded", 0),
            "dedup_stats": ext_intel.get("dedup_stats"),
        },
    }

    if write_output:
        _atomic_write_json(cfg.artifacts_dir / "rwa" / "phase10b_soxl_rwa_research_audit.json", result)
    return result
