"""Phase 10A Section 6: Dynamic Prospective Performance Reporting (V1 & Phase 10 Strictly Separated).

Regularly refreshes:
- `artifacts/phase10/prospective_validation_report.json`
- `artifacts/phase10a/v1_capital_constrained_accounting.json`
- `artifacts/phase10a/historical_correction_annotations.jsonl` (append-only idempotent check)
- `artifacts/phase10a/dynamic_performance_report.json`

Explicitly reports V1 and Phase 10 separately (lifetime and last 24h), including accuracy by asset/horizon/direction,
settled trades, gross/cost/funding/net PnL, drawdown, effective sample size, strategy-level performance, and
capital-constrained portfolio accounting. NEVER promotes V1 short strategy or disables Cohort H on small samples.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now
from crypto_assistant_v1.intelligence.pipeline import check_local_intelligence_freshness
from crypto_assistant_v1.phase10.prospective_cohorts import PROSPECTIVE_COHORT_SPECS
from crypto_assistant_v1.phase10.prospective_validation import (
    compute_effective_sample_size,
    evaluate_prospective_validation_report,
    measure_empirical_cross_asset_correlation,
)
from crypto_assistant_v1.phase10a.portfolio_accounting import compute_v1_capital_constrained_accounting
from crypto_assistant_v1.phase10a.probability_contract import (
    HistoricalCorrectionAnnotationLedger,
    audit_v1_probability_contract,
)
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _summarize_v1_window(
    df_all: pd.DataFrame,
    df_settled: pd.DataFrame,
    rho_asset: float,
) -> dict[str, Any]:
    """Compute lifetime or 24h V1 prospective metrics from read-only ledger DataFrames."""
    total_frozen = int(len(df_all))
    actionable_frozen = int(df_all["direction"].isin(["LONG", "SHORT"]).sum()) if not df_all.empty else 0
    settled_cnt = int(len(df_settled))
    pending_cnt = max(0, total_frozen - settled_cnt)

    if df_settled.empty:
        return {
            "total_frozen_predictions": total_frozen,
            "actionable_frozen_predictions": actionable_frozen,
            "settled_forecasts": 0,
            "pending_forecasts": pending_cnt,
            "directional_accuracy_pct": None,
            "brier_score": None,
            "log_loss": None,
            "accuracy_by_asset": {},
            "accuracy_by_horizon": {},
            "accuracy_by_direction": {},
            "settled_actionable_trades": 0,
            "actionable_win_rate_pct": None,
            "raw_signal_level_gross_pnl_usdt": 0.0,
            "raw_signal_level_cost_and_funding_usdt": 0.0,
            "raw_signal_level_net_pnl_usdt": 0.0,
            "dependence_adjusted_sample": compute_effective_sample_size(0, 0, 0.0, rho_asset),
        }

    s = df_settled.copy()
    mat_px = np.array(
        [
            float(json.loads(opj).get("maturity_price_okx", ex))
            for opj, ex in zip(s["outcome_payload_json"], s["exit_price_okx"])
        ],
        dtype=float,
    )
    y_up = (mat_px > s["observed_price_okx"].astype(float).to_numpy()).astype(int)
    p_up = np.array(
        [
            float(json.loads(pj).get("rationale", {}).get("p_up_calibrated", 0.5))
            for pj in s["payload_json"]
        ],
        dtype=float,
    )
    p_up = np.clip(p_up, 1e-5, 1.0 - 1e-5)
    brier_vec = (y_up - p_up) ** 2
    ll_val = float(-np.mean(y_up * np.log(p_up) + (1 - y_up) * np.log(1.0 - p_up)))
    s["cluster_day"] = pd.to_datetime(s["frozen_at_utc"], utc=True).dt.strftime("%Y-%m-%d")
    s["brier_vec"] = brier_vec

    days_u = int(s["cluster_day"].nunique())
    apd = float(s.groupby("cluster_day")["symbol"].nunique().mean())
    day_brier = s.groupby("cluster_day")["brier_vec"].mean().sort_index().to_numpy(dtype=float)
    n_eff = compute_effective_sample_size(len(s), days_u, apd, rho_asset, cluster_series=day_brier)

    def _acc_group(col: str) -> dict[str, dict[str, Any]]:
        out_g: dict[str, dict[str, Any]] = {}
        for k, grp in s.groupby(col):
            out_g[str(k)] = {
                "settled": int(len(grp)),
                "correct": int(grp["directional_correct"].sum()),
                "accuracy_pct": round(float(grp["directional_correct"].mean() * 100.0), 2),
            }
        return out_g

    act = s[s["direction"].isin(["LONG", "SHORT"])]
    if not act.empty:
        gross_sum = float((act["simulated_gross_return"].astype(float) * 10_000.0).sum())
        net_sum = float(act["simulated_pnl_usdt_per_10k"].astype(float).sum())
        cost_and_funding = round(gross_sum - net_sum, 2)
        win_rate = round(float((act["simulated_pnl_usdt_per_10k"].astype(float) > 0.0).mean() * 100.0), 2)
    else:
        gross_sum, net_sum, cost_and_funding, win_rate = 0.0, 0.0, 0.0, None

    return {
        "total_frozen_predictions": total_frozen,
        "actionable_frozen_predictions": actionable_frozen,
        "settled_forecasts": settled_cnt,
        "pending_forecasts": pending_cnt,
        "directional_accuracy_pct": round(float(s["directional_correct"].mean() * 100.0), 2),
        "brier_score": round(float(np.mean(brier_vec)), 5),
        "log_loss": round(ll_val, 5),
        "accuracy_by_asset": _acc_group("symbol"),
        "accuracy_by_horizon": _acc_group("horizon"),
        "accuracy_by_direction": _acc_group("direction"),
        "settled_actionable_trades": int(len(act)),
        "actionable_win_rate_pct": win_rate,
        "raw_signal_level_gross_pnl_usdt": round(gross_sum, 2),
        "raw_signal_level_cost_and_funding_usdt": round(cost_and_funding, 2),
        "raw_signal_level_net_pnl_usdt": round(net_sum, 2),
        "raw_signal_level_warning": "Raw signal-level sum includes overlapping 15m-cadence signals; see capital_constrained_portfolio_accounting for 1x portfolio-executable returns.",
        "dependence_adjusted_sample": n_eff,
    }


def _summarize_phase10_window(
    fc_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    out_df: pd.DataFrame,
    rho_asset: float,
) -> dict[str, Any]:
    """Compute lifetime or 24h Phase 10 prospective metrics across cohorts A-H."""
    if fc_df.empty:
        return {
            "total_frozen_forecasts": 0,
            "total_frozen_trades_all_horizons": 0,
            "settled_forecasts_total": 0,
            "settled_ready_directional_forecasts": 0,
            "ready_directional_accuracy_pct": None,
            "accuracy_by_asset": {},
            "accuracy_by_horizon": {},
            "accuracy_by_direction": {},
            "cohort_g_stale_book_telemetry": {
                "total_forecasts": 0,
                "stale_book_skipped": 0,
                "ready_forecasts": 0,
                "stale_rate_pct": None,
            },
            "settled_trades_all_horizons_audit": 0,
            "primary_horizon_strategy_summary": {},
        }

    fc_meta = fc_df.set_index("forecast_id")[["data_status", "market_bias", "symbol", "horizon", "cohort_id"]]
    out_fc = out_df[out_df["record_kind"] == "FORECAST"].copy() if not out_df.empty else pd.DataFrame()
    out_tr = out_df[out_df["record_kind"] == "SIMULATED_TRADE"].copy() if not out_df.empty else pd.DataFrame()

    # Keep only outcomes matching forecasts/trades inside this window
    if not out_fc.empty:
        out_fc = out_fc[out_fc["ref_id"].isin(fc_df["forecast_id"])].copy()
    if not out_tr.empty and not tr_df.empty:
        out_tr = out_tr[out_tr["ref_id"].isin(tr_df["trade_id"])].copy()
    elif tr_df.empty:
        out_tr = pd.DataFrame()

    ready_dir = pd.DataFrame()
    if not out_fc.empty:
        out_fc["data_status"] = out_fc["ref_id"].map(fc_meta["data_status"]).fillna("UNKNOWN")
        out_fc["market_bias"] = out_fc["ref_id"].map(fc_meta["market_bias"]).fillna("NEUTRAL")
        ready_fc = out_fc[out_fc["data_status"].isin(["READY", "READY_NO_WALL_TRIGGER"])]
        ready_dir = ready_fc[(ready_fc["market_bias"].isin(["LONG", "SHORT"])) & (ready_fc["directional_correct"].notna())]

    def _acc(col: str) -> dict[str, dict[str, Any]]:
        if ready_dir.empty:
            return {}
        res: dict[str, dict[str, Any]] = {}
        for k, grp in ready_dir.groupby(col):
            res[str(k)] = {
                "settled": int(len(grp)),
                "correct": int(grp["directional_correct"].sum()),
                "accuracy_pct": round(float(grp["directional_correct"].mean() * 100.0), 2),
            }
        return res

    # Cohort G stale book telemetry in this window
    cg = fc_df[fc_df["cohort_id"] == "COHORT_G_PERSISTENT_OB_IMBALANCE"]
    cg_total = int(len(cg))
    cg_stale = int((cg["data_status"] == "STALE_BOOK_SKIPPED").sum()) if not cg.empty else 0
    cg_ready = int((cg["data_status"] == "READY").sum()) if not cg.empty else 0

    # Strategy-level primary-horizon summary
    strat_summary: dict[str, Any] = {}
    for spec in PROSPECTIVE_COHORT_SPECS:
        cid = spec["cohort_id"]
        prim_h = spec["primary_horizon"]
        c_tr_prim = tr_df[(tr_df["cohort_id"] == cid) & (tr_df["horizon"] == prim_h)] if not tr_df.empty else pd.DataFrame()
        c_out_prim = out_tr[(out_tr["cohort_id"] == cid) & (out_tr["horizon"] == prim_h)] if not out_tr.empty else pd.DataFrame()
        c_tr_all = tr_df[tr_df["cohort_id"] == cid] if not tr_df.empty else pd.DataFrame()
        c_out_all = out_tr[out_tr["cohort_id"] == cid] if not out_tr.empty else pd.DataFrame()

        tr_days = int(c_out_prim["cluster_day_utc"].nunique()) if not c_out_prim.empty else 0
        tr_apd = float(c_out_prim.groupby("cluster_day_utc")["symbol"].nunique().mean()) if not c_out_prim.empty else 0.0
        day_pnl = (
            c_out_prim.groupby("cluster_day_utc")["net_pnl_usdt"].sum().sort_index().to_numpy(dtype=float)
            if not c_out_prim.empty
            else np.array([], dtype=float)
        )
        n_eff = compute_effective_sample_size(len(c_out_prim), tr_days, tr_apd, rho_asset, cluster_series=day_pnl)
        cum_eq = 30_000.0 + np.cumsum(day_pnl) if len(day_pnl) > 0 else np.array([30_000.0])
        peak = np.maximum.accumulate(np.insert(cum_eq, 0, 30_000.0))[1:]
        mdd_pct = float(np.max((peak - cum_eq) / np.maximum(peak, 1.0)) * 100.0) if len(day_pnl) > 0 else 0.0

        strat_summary[cid] = {
            "primary_horizon": prim_h,
            "frozen_primary_trades": int(len(c_tr_prim)),
            "settled_primary_trades": int(len(c_out_prim)),
            "win_rate_pct": round(float((c_out_prim["net_pnl_usdt"] > 0).mean() * 100.0), 2) if not c_out_prim.empty else None,
            "gross_pnl_usdt": round(float(c_out_prim["gross_pnl_usdt"].sum()), 2) if not c_out_prim.empty else 0.0,
            "execution_cost_usdt": round(float(c_out_prim["execution_cost_usdt"].sum()), 2) if not c_out_prim.empty else 0.0,
            "funding_pnl_usdt": round(float(c_out_prim["funding_pnl_usdt"].sum()), 2) if (not c_out_prim.empty and "funding_pnl_usdt" in c_out_prim.columns) else 0.0,
            "net_pnl_usdt": round(float(c_out_prim["net_pnl_usdt"].sum()), 2) if not c_out_prim.empty else 0.0,
            "max_drawdown_pct": round(mdd_pct, 3),
            "n_eff_independent_clusters": n_eff["n_eff_independent_clusters"],
            "all_6_horizons_audit_frozen": int(len(c_tr_all)),
            "all_6_horizons_audit_settled": int(len(c_out_all)),
        }

    return {
        "total_frozen_forecasts": int(len(fc_df)),
        "total_frozen_trades_all_horizons": int(len(tr_df)),
        "settled_forecasts_total": int(len(out_fc)),
        "settled_ready_directional_forecasts": int(len(ready_dir)),
        "ready_directional_accuracy_pct": round(float(ready_dir["directional_correct"].mean() * 100.0), 2) if not ready_dir.empty else None,
        "accuracy_by_asset": _acc("symbol"),
        "accuracy_by_horizon": _acc("horizon"),
        "accuracy_by_direction": _acc("market_bias"),
        "cohort_g_stale_book_telemetry": {
            "total_forecasts": cg_total,
            "stale_book_skipped": cg_stale,
            "ready_forecasts": cg_ready,
            "stale_rate_pct": round((cg_stale / cg_total) * 100.0, 2) if cg_total > 0 else None,
        },
        "settled_trades_all_horizons_audit": int(len(out_tr)),
        "primary_horizon_strategy_summary": strat_summary,
    }


def _read_isolated_rwa_status(cfg: AppConfig, now_dt: datetime) -> dict[str, Any]:
    """Read isolated RWA/SOXL refresh telemetry strictly for operational reporting (never mixed into crypto models)."""
    p = cfg.artifacts_dir / "rwa" / "rwa_live_refresh_report.json"
    if not p.is_file():
        return {
            "available": False,
            "status": "NOT_YET_RUN",
            "isolated_from_crypto_models": True,
            "soxl_profitability_validated": False,
        }
    try:
        rep = json.loads(p.read_text(encoding="utf-8"))
        ref_at = rep.get("refreshed_at_utc")
        age_sec = round((now_dt - to_utc(str(ref_at))).total_seconds(), 1) if ref_at else None
        soxl_data = ((rep.get("separate_soxl_module") or {}).get("soxl_data") or {})
        cyber_syms = list((rep.get("cybersecurity_rwa_module") or {}).get("symbols") or [])
        return {
            "available": True,
            "status": "FRESH" if (age_sec is not None and age_sec <= 7200.0) else "STALE",
            "refreshed_at_utc": ref_at,
            "age_seconds": age_sec,
            "us_exchange_session": (rep.get("us_exchange_session") or {}).get("session_status"),
            "instruments_refreshed": rep.get("instruments_refreshed"),
            "tickers_refreshed": ["SOXL"] + cyber_syms,
            "soxl_okx_last": (soxl_data.get("okx_perp_snapshot") or {}).get("last"),
            "soxl_basis_bps": soxl_data.get("okx_swap_last_vs_us_close_bps"),
            "isolated_from_crypto_models": True,
            "soxl_profitability_validated": False,
        }
    except Exception as exc:
        return {
            "available": False,
            "status": f"ERROR:{type(exc).__name__}",
            "isolated_from_crypto_models": True,
            "soxl_profitability_validated": False,
        }


def run_dynamic_performance_refresh(
    cfg: AppConfig | None = None,
    reference_utc: datetime | None = None,
) -> dict[str, Any]:
    """Refresh all dynamic prospective validation, portfolio accounting, and contract audit summaries."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = reference_utc or utc_now()
    now_iso = format_utc(now_dt)
    cutoff_24h = now_dt - timedelta(hours=24)

    # 1. Refresh Phase 10 prospective_validation_report.json
    p10_val = evaluate_prospective_validation_report(cfg)
    # 2. Audit probability contract & ensure append-only historical annotations for seq 1..9
    prob_audit = audit_v1_probability_contract(cfg)
    # 3. Compute V1 capital-constrained portfolio accounting
    v1_acct = compute_v1_capital_constrained_accounting(cfg, as_of_utc=now_dt)

    corr_info = measure_empirical_cross_asset_correlation(cfg)
    rho_asset = float(corr_info["mean_pairwise_corr"])

    # 4. Read-only Lifetime & 24h V1 Breakdown (respecting append-only exclusion annotations + v1_test)
    ann_excl_ids = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a").load_excluded_prediction_ids()
    v1_db = cfg.artifacts_dir / "paper" / "paper_ledger.db"
    if v1_db.is_file():
        with sqlite3.connect(f"file:{v1_db}?mode=ro", uri=True, timeout=30.0) as conn:
            v1_all = pd.read_sql_query(
                "SELECT prediction_id, model_version, frozen_at_utc, symbol, horizon, direction FROM predictions WHERE model_version != 'v1_test' ORDER BY seq_id ASC",
                conn,
            )
            v1_set = pd.read_sql_query(
                """
                SELECT p.prediction_id, p.model_version, p.frozen_at_utc, p.symbol, p.horizon, p.direction,
                       p.observed_price_okx, p.payload_json,
                       o.reconciled_at_utc, o.exit_price_okx, o.exit_reason,
                       o.simulated_gross_return, o.simulated_net_return,
                       o.simulated_pnl_usdt_per_10k, o.directional_correct,
                       o.payload_json AS outcome_payload_json
                FROM predictions p
                INNER JOIN outcomes o ON o.prediction_id = p.prediction_id
                WHERE p.model_version != 'v1_test'
                ORDER BY p.seq_id ASC
                """,
                conn,
            )
        if ann_excl_ids:
            if not v1_all.empty:
                v1_all = v1_all[~v1_all["prediction_id"].isin(ann_excl_ids)].reset_index(drop=True)
            if not v1_set.empty:
                v1_set = v1_set[~v1_set["prediction_id"].isin(ann_excl_ids)].reset_index(drop=True)
    else:
        v1_all, v1_set = pd.DataFrame(), pd.DataFrame()

    if not v1_all.empty:
        v1_all_24 = v1_all[pd.to_datetime(v1_all["frozen_at_utc"], utc=True) >= cutoff_24h]
    else:
        v1_all_24 = pd.DataFrame()
    if not v1_set.empty:
        v1_set_24 = v1_set[pd.to_datetime(v1_set["frozen_at_utc"], utc=True) >= cutoff_24h]
    else:
        v1_set_24 = pd.DataFrame()

    v1_lifetime = _summarize_v1_window(v1_all, v1_set, rho_asset)
    v1_last24 = _summarize_v1_window(v1_all_24, v1_set_24, rho_asset)

    # 5. Read-only Lifetime & 24h Phase 10 Breakdown
    coh_db = cfg.artifacts_dir / "phase10" / "prospective_cohorts.db"
    if coh_db.is_file():
        with sqlite3.connect(f"file:{coh_db}?mode=ro", uri=True, timeout=30.0) as conn:
            fc_df = pd.read_sql_query("SELECT * FROM cohort_forecasts", conn)
            tr_df = pd.read_sql_query("SELECT * FROM cohort_simulated_trades", conn)
            out_df = pd.read_sql_query("SELECT * FROM cohort_outcomes", conn)
    else:
        fc_df, tr_df, out_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    fc_24 = fc_df[pd.to_datetime(fc_df["frozen_at_utc"], utc=True) >= cutoff_24h] if not fc_df.empty else pd.DataFrame()
    tr_24 = tr_df[pd.to_datetime(tr_df["frozen_at_utc"], utc=True) >= cutoff_24h] if not tr_df.empty else pd.DataFrame()
    p10_lifetime = _summarize_phase10_window(fc_df, tr_df, out_df, rho_asset)
    p10_last24 = _summarize_phase10_window(fc_24, tr_24, out_df, rho_asset)

    # Latest Cohort G bar status check
    latest_cg_status: dict[str, Any] = {"available": False}
    if not fc_df.empty:
        cg_all = fc_df[fc_df["cohort_id"] == "COHORT_G_PERSISTENT_OB_IMBALANCE"]
        if not cg_all.empty:
            latest_ts = cg_all["frozen_at_utc"].max()
            latest_cg = cg_all[cg_all["frozen_at_utc"] == latest_ts]
            latest_cg_status = {
                "available": True,
                "latest_cycle_utc": str(latest_ts),
                "total_rows": int(len(latest_cg)),
                "stale_book_skipped": int((latest_cg["data_status"] == "STALE_BOOK_SKIPPED").sum()),
                "ready_rows": int((latest_cg["data_status"] == "READY").sum()),
            }

    intel_fresh = check_local_intelligence_freshness(cfg, now_utc=now_dt)
    rwa_status = _read_isolated_rwa_status(cfg, now_dt)

    report = {
        "section": "PHASE_10A_SECTION_6_DYNAMIC_PERFORMANCE_REPORT",
        "refreshed_at_utc": now_iso,
        "refreshed_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "governance_guards": {
            "v1_short_strategy_promoted": False,
            "v1_short_promotion_block_reason": (
                "Small prospective sample and overlapping 15m-cadence 12h signals (low independent signal count and N_eff); "
                "promotion strictly prohibited."
            ),
            "cohort_h_disabled": False,
            "cohort_h_retention_reason": (
                "Cohort H retained unmodified per preregistered Phase 10 sequential protocol; "
                "current settled trade sample is far below statistical futility/decision threshold."
            ),
            "overall_profitability_verdict": p10_val.get("overall_prospective_profitability_verdict", "PROFITABILITY_NOT_PROVEN"),
        },
        "v1_prospective_performance": {
            "separated_from_phase10": True,
            "lifetime": v1_lifetime,
            "last_24h": v1_last24,
            "capital_constrained_portfolio_accounting": {
                "independent_signal_count_total": v1_acct.get("independent_signal_count_total"),
                "skipped_overlapping_signals_total": v1_acct.get("skipped_overlapping_signals_total"),
                "overlap_inflation_factor": v1_acct.get("overlap_inflation_factor"),
                "raw_overlapping_signal_ledger": v1_acct.get("raw_overlapping_signal_ledger"),
                "full_stack_funded_overlapping_portfolio": v1_acct.get("full_stack_funded_overlapping_portfolio"),
                "non_overlapping_portfolio_executable_30k": {
                    k: v
                    for k, v in (v1_acct.get("non_overlapping_portfolio_executable_30k") or {}).items()
                    if k != "accepted_independent_trades"
                },
            },
            "probability_contract_audit": {
                "contract_version": prob_audit.get("contract_version"),
                "calibrated_prob_labeled_as_p_up": prob_audit.get("calibrated_prob_labeled_as_p_up"),
                "historical_records_mutated": prob_audit.get("historical_records_mutated"),
                "annotation_ledger_status": (prob_audit.get("annotation_ledger") or {}).get("status"),
                "annotated_legacy_probability_records": (prob_audit.get("annotation_ledger") or {}).get("legacy_records_detected"),
                "annotated_synthetic_test_exclusions": (prob_audit.get("annotation_ledger") or {}).get("synthetic_test_exclusions_detected"),
                "annotations_total": (prob_audit.get("annotation_ledger") or {}).get("annotated_total"),
                "excluded_synthetic_test_predictions_count": prob_audit.get("excluded_synthetic_test_predictions_count", 0),
                "latest_9_forecasts_v2": prob_audit.get("latest_9_forecasts_v2", []),
            },
        },
        "phase10_prospective_performance": {
            "separated_from_v1": True,
            "prospective_validation_generated_at_utc": p10_val.get("generated_at_utc"),
            "overall_prospective_profitability_verdict": p10_val.get("overall_prospective_profitability_verdict"),
            "lifetime": p10_lifetime,
            "last_24h": p10_last24,
            "cohort_g_latest_cycle_status": latest_cg_status,
        },
        "operational_freshness_telemetry": {
            "external_intelligence": intel_fresh,
            "isolated_rwa_soxl": rwa_status,
        },
    }

    _atomic_write_json(cfg.artifacts_dir / "phase10a" / "dynamic_performance_report.json", report)
    return report
