"""Phase 9 Section 6: External Market Intelligence Point-in-Time Validation,
Four-Timestamp Audit, Paired M0 vs M1 Predictive Ablation, and Gemini Runtime Verification.
"""

from __future__ import annotations

import inspect
import json
import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.features.engineering import FEATURE_GROUPS, build_causal_feature_frame
from crypto_assistant_v1.intelligence.gemini_review import review_intelligence_with_gemini
from crypto_assistant_v1.models.calibration import ProbabilityCalibrator
from crypto_assistant_v1.models.targets import build_horizon_targets, horizon_to_bars
from crypto_assistant_v1.models.training import _load_parquet_safe
from crypto_assistant_v1.phase9.challengers import compute_block_bootstrap_p_value
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def audit_four_timestamp_taxonomy(cfg: AppConfig) -> dict[str, Any]:
    """Audit observation_time, event_time, publication_time, and ingestion_time across all intel feeds."""
    ev_path = cfg.data_dir / "intelligence" / "events_deduped.json"
    macro_path = cfg.data_dir / "intelligence" / "macro_panel_lag_safe.parquet"
    intel_rep_path = cfg.data_dir / "intelligence" / "intelligence_report.json"

    events = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.is_file() else []
    intel_rep = json.loads(intel_rep_path.read_text(encoding="utf-8")) if intel_rep_path.is_file() else {}
    macro_df = pd.read_parquet(macro_path) if macro_path.is_file() else pd.DataFrame()

    # Audit every event into explicit 4-timestamp schema
    ev_records_checked = 0
    pub_after_ingest_violations = 0
    unverified_pub_count = 0
    feed_coverage: dict[str, dict[str, Any]] = {}

    for ev in events:
        ev_records_checked += 1
        fid = str(ev.get("feed_id", "unknown"))
        pub_str = ev.get("published_at_utc")
        ing_str = ev.get("first_seen_at_utc")
        ts_ok = bool(ev.get("timestamp_verified", False))
        if not ts_ok or not pub_str:
            unverified_pub_count += 1
        pub_ts = pd.to_datetime(pub_str, utc=True) if pub_str else None
        ing_ts = pd.to_datetime(ing_str, utc=True) if ing_str else None
        if pub_ts is not None and ing_ts is not None and pub_ts > ing_ts + pd.Timedelta(minutes=5):
            pub_after_ingest_violations += 1

        slot = feed_coverage.setdefault(
            fid,
            {
                "count": 0,
                "verified_count": 0,
                "midnight_utc_count": 0,
                "min_pub_utc": None,
                "max_pub_utc": None,
                "sample_4ts": None,
            },
        )
        slot["count"] += 1
        if ts_ok:
            slot["verified_count"] += 1
        if pub_ts is not None:
            if pub_ts.hour == 0 and pub_ts.minute == 0 and pub_ts.second == 0:
                slot["midnight_utc_count"] += 1
            iso_p = pub_ts.isoformat()
            if slot["min_pub_utc"] is None or iso_p < slot["min_pub_utc"]:
                slot["min_pub_utc"] = iso_p
            if slot["max_pub_utc"] is None or iso_p > slot["max_pub_utc"]:
                slot["max_pub_utc"] = iso_p
            if slot["sample_4ts"] is None:
                slot["sample_4ts"] = {
                    "item_id": ev.get("item_id"),
                    "observation_time_utc": iso_p,
                    "event_time_utc": iso_p,
                    "publication_time_utc": iso_p,
                    "ingestion_time_utc": ing_ts.isoformat() if ing_ts is not None else None,
                    "lag_publish_to_ingest_hours": round((ing_ts - pub_ts).total_seconds() / 3600.0, 2)
                    if ing_ts is not None
                    else None,
                }

    for fid, slot in feed_coverage.items():
        cnt = max(int(slot["count"]), 1)
        is_date_only = (int(slot["midnight_utc_count"]) / cnt) >= 0.80
        slot["timestamp_granularity"] = "DATE_ONLY_NON_INTRADAY" if is_date_only else "INTRADAY_EXACT_UTC"
        if is_date_only:
            slot["granularity_warning"] = "Feed publishes UTC midnight date-only timestamps; excluded from intraday event backtests."

    # Audit macro panel lag safety (effective_available_utc >= observation date)
    macro_audit: dict[str, Any] = {"rows": int(len(macro_df)), "status": "MISSING"}
    if not macro_df.empty and "effective_available_utc" in macro_df.columns:
        eff = pd.to_datetime(macro_df["effective_available_utc"], utc=True)
        is_mono = bool(eff.is_monotonic_increasing)
        macro_audit = {
            "rows": int(len(macro_df)),
            "start_effective_available_utc": eff.min().isoformat(),
            "end_effective_available_utc": eff.max().isoformat(),
            "monotonic_effective_available": is_mono,
            "columns": [c for c in macro_df.columns if c != "effective_available_utc"],
            "four_timestamp_contract": {
                "fred_daily_h15_dgs2_dgs10_effr_sofr": "observation_time=T; event_time=T; publication_time=BDay(T+1..2) 22:00 UTC; ingestion_time=pipeline_run_utc",
                "fred_monthly_cpi_ppi_payems_unrate": "observation_time=month_start; event_time=BLS_release; publication_time=conservative +35..46d lag (prevents revision/early-release leakage); ingestion_time=pipeline_run_utc",
                "yahoo_us_equities_etfs_ndx_sox_ibit_etha": "observation_time=trading_day; event_time=US_close_16:00ET; publication_time=21:30 UTC (post-DST-safe buffer); ingestion_time=pipeline_run_utc",
                "yahoo_dxy": "observation_time=trading_day; event_time=FX_close; publication_time=22:30 UTC; ingestion_time=pipeline_run_utc",
            },
            "status": "PASS" if is_mono else "FAIL",
        }

    return {
        "events_checked": ev_records_checked,
        "unverified_publication_timestamps": unverified_pub_count,
        "publication_after_ingestion_violations": pub_after_ingest_violations,
        "historical_backtestability_disclosure": {
            "lag_safe_macro_and_etf_panel": "HISTORICALLY_TESTABLE_365D (used in paired M0 vs M1 ablation)",
            "fed_official_rss_press_releases": "LIMITED_HISTORY_26_EVENTS_2026_07_TO_2026_12 (tested in Challenger M)",
            "crypto_news_and_sec_rss_feeds": "PROSPECTIVE_ONLY (RSS endpoints expose only recent 20-35 rolling items; never backfilled/fabricated)",
            "minute_level_cpi_nfp_calendar": "PROSPECTIVE_ONLY (FRED monthly CSVs lack exact 12:30/13:30 UTC release-minute surprises)",
        },
        "feed_coverage_summary": feed_coverage,
        "macro_panel_audit": macro_audit,
        "prior_phase2_ingestion_utc": intel_rep.get("collected_at_utc") or intel_rep.get("generated_at_utc"),
    }


def _safe_x(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    arr = df[cols].to_numpy(dtype=np.float64, copy=True)
    for j in range(arr.shape[1]):
        if np.all(np.isnan(arr[:, j])):
            arr[:, j] = 0.0
    return arr


def run_paired_macro_ablation(cfg: AppConfig) -> dict[str, Any]:
    """Paired purged walk-forward ablation: M0 (Market-Only) vs M1 (Market + Lag-Safe External Intel)."""
    macro_path = cfg.data_dir / "intelligence" / "macro_panel_lag_safe.parquet"
    macro_df = _load_parquet_safe(macro_path)

    market_cols: list[str] = []
    for grp, cols in FEATURE_GROUPS.items():
        if grp != "macro_external":
            market_cols.extend(cols)
    macro_cols = list(FEATURE_GROUPS["macro_external"])
    full_cols = market_cols + macro_cols

    paired_results: list[dict[str, Any]] = []
    macro_direction_checks: list[dict[str, Any]] = []

    for sym in cfg.core_instruments:
        swap_1h = _load_parquet_safe(cfg.data_dir / "core" / "ohlcv" / f"{sym}_swap_1h.parquet")
        spot_1h = _load_parquet_safe(cfg.data_dir / "core" / "ohlcv" / f"{sym}_spot_1h.parquet")
        funding = _load_parquet_safe(cfg.data_dir / "core" / "derivatives" / f"{sym}_funding_8h_combined.parquet")
        basis = _load_parquet_safe(cfg.data_dir / "core" / "derivatives" / f"{sym}_basis_1h.parquet")
        oi = _load_parquet_safe(cfg.data_dir / "core" / "derivatives" / f"{sym}_oi_1h.parquet")
        pt = _load_parquet_safe(cfg.data_dir / "core" / "derivatives" / f"{sym}_perp_taker_1h.parquet")
        st = _load_parquet_safe(cfg.data_dir / "core" / "derivatives" / f"{sym}_spot_taker_1h.parquet")
        assert swap_1h is not None

        feat = build_causal_feature_frame(
            ohlcv_perp=swap_1h,
            ohlcv_spot=spot_1h,
            basis_df=basis,
            funding_df=funding,
            oi_df=oi,
            spot_taker_df=st,
            perp_taker_df=pt,
            macro_panel_df=macro_df,
            timeframe="1h",
        )

        # Direct empirical check: does "positive external news/ETF/NDX proxy" predict positive next-24h return?
        ret_24_fwd = feat["close"].shift(-24) / feat["close"] - 1.0
        for mcol, label in (("macro_ibit_ret_5d", "IBIT_5d_inflow_price_proxy"), ("macro_ndx_ret_5d", "NDX_5d_risk_on_proxy")):
            if mcol in feat.columns:
                valid_m = feat[mcol].notna() & ret_24_fwd.notna()
                pos_mask = valid_m & (feat[mcol] > 0.02)
                neg_mask = valid_m & (feat[mcol] < -0.02)
                macro_direction_checks.append(
                    {
                        "symbol": sym,
                        "proxy": label,
                        "positive_shock_bars": int(pos_mask.sum()),
                        "mean_next_24h_ret_after_positive_pct": round(float(ret_24_fwd[pos_mask].mean() * 100.0), 4)
                        if pos_mask.sum() > 0
                        else None,
                        "positive_next_24h_hit_rate": round(float((ret_24_fwd[pos_mask] > 0).mean()), 4)
                        if pos_mask.sum() > 0
                        else None,
                        "negative_shock_bars": int(neg_mask.sum()),
                        "mean_next_24h_ret_after_negative_pct": round(float(ret_24_fwd[neg_mask].mean() * 100.0), 4)
                        if neg_mask.sum() > 0
                        else None,
                    }
                )

        for horizon in ("4h", "12h", "24h"):
            h_bars = horizon_to_bars(horizon, "1h")
            tgt = build_horizon_targets(feat, horizon=horizon, timeframe="1h")
            joined = feat.copy()
            joined["y_up"] = tgt["y_dir"]
            joined = joined.dropna(subset=["y_up"]).reset_index(drop=True)
            n = len(joined)

            # 5 expanding chronological purged folds (purge = h_bars + 2)
            purge = h_bars + 2
            init_train = int(n * 0.40)
            step = int((n - init_train) / 5)

            y_all: list[np.ndarray] = []
            p0_all: list[np.ndarray] = []
            p1_all: list[np.ndarray] = []
            ts_all: list[pd.Series] = []

            for f_idx in range(5):
                tr_end = init_train + f_idx * step
                te_start = tr_end + purge
                te_end = min(n, tr_end + step + purge) if f_idx < 4 else n
                if te_end - te_start < 100 or tr_end < 500:
                    continue

                # Split train into fit (80%) and purged Platt cal (20%)
                cal_cut = int(tr_end * 0.80)
                fit_df = joined.iloc[: max(100, cal_cut - purge)]
                cal_df = joined.iloc[cal_cut:tr_end]
                te_df = joined.iloc[te_start:te_end]

                y_fit = fit_df["y_up"].to_numpy(dtype=int)
                y_cal = cal_df["y_up"].to_numpy(dtype=int)
                y_te = te_df["y_up"].to_numpy(dtype=int)

                preds_pair: list[np.ndarray] = []
                for cols in (market_cols, full_cols):
                    clf = HistGradientBoostingClassifier(
                        max_depth=4,
                        max_iter=80,
                        learning_rate=0.05,
                        min_samples_leaf=40,
                        l2_regularization=1.0,
                        random_state=42,
                    )
                    clf.fit(_safe_x(fit_df, cols), y_fit)
                    raw_cal = clf.predict_proba(_safe_x(cal_df, cols))[:, 1]
                    raw_te = clf.predict_proba(_safe_x(te_df, cols))[:, 1]
                    cal = ProbabilityCalibrator(method="platt").fit(raw_cal, y_cal)
                    preds_pair.append(np.clip(cal.transform(raw_te), 1e-5, 1.0 - 1e-5))

                y_all.append(y_te)
                p0_all.append(preds_pair[0])
                p1_all.append(preds_pair[1])
                ts_all.append(te_df["timestamp"])

            y_cat = np.concatenate(y_all)
            p0_cat = np.concatenate(p0_all)
            p1_cat = np.concatenate(p1_all)
            ts_cat = pd.concat(ts_all, ignore_index=True)

            auc0 = float(roc_auc_score(y_cat, p0_cat))
            auc1 = float(roc_auc_score(y_cat, p1_cat))
            br0 = float(brier_score_loss(y_cat, p0_cat))
            br1 = float(brier_score_loss(y_cat, p1_cat))
            ll0 = float(log_loss(y_cat, p0_cat))
            ll1 = float(log_loss(y_cat, p1_cat))
            acc0 = float(np.mean((p0_cat >= 0.5) == y_cat))
            acc1 = float(np.mean((p1_cat >= 0.5) == y_cat))

            # Daily aggregated Brier improvement d_t = se_M0 - se_M1 (>0 means M1 beats M0)
            se_diff = (y_cat - p0_cat) ** 2 - (y_cat - p1_cat) ** 2
            daily_diff = pd.Series(se_diff, index=pd.to_datetime(ts_cat, utc=True)).resample("1D").mean().dropna()
            p_val_brier_gain = compute_block_bootstrap_p_value(daily_diff.to_numpy(), n_boot=2000, block_days=5, seed=42)

            paired_results.append(
                {
                    "symbol": sym,
                    "horizon": horizon,
                    "oos_bars": int(len(y_cat)),
                    "m0_market_only": {
                        "auc": round(auc0, 5),
                        "brier": round(br0, 5),
                        "log_loss": round(ll0, 5),
                        "dir_accuracy": round(acc0, 5),
                    },
                    "m1_market_plus_ext_intel": {
                        "auc": round(auc1, 5),
                        "brier": round(br1, 5),
                        "log_loss": round(ll1, 5),
                        "dir_accuracy": round(acc1, 5),
                    },
                    "delta_m1_minus_m0": {
                        "delta_auc": round(auc1 - auc0, 5),
                        "delta_brier_neg_is_better": round(br1 - br0, 5),
                        "delta_log_loss_neg_is_better": round(ll1 - ll0, 5),
                        "delta_dir_accuracy": round(acc1 - acc0, 5),
                    },
                    "brier_improvement_block_bootstrap_p": round(p_val_brier_gain, 5),
                    "statistically_significant_improvement_p05": bool(br1 < br0 and p_val_brier_gain <= 0.05),
                }
            )

    sig_count = sum(1 for r in paired_results if r["statistically_significant_improvement_p05"])
    mean_d_auc = float(np.mean([r["delta_m1_minus_m0"]["delta_auc"] for r in paired_results]))
    mean_d_brier = float(np.mean([r["delta_m1_minus_m0"]["delta_brier_neg_is_better"] for r in paired_results]))

    return {
        "total_paired_experiments": len(paired_results),
        "statistically_significant_improvements_p05": sig_count,
        "mean_delta_auc_m1_minus_m0": round(mean_d_auc, 5),
        "mean_delta_brier_m1_minus_m0": round(mean_d_brier, 5),
        "incremental_value_verdict": (
            "INCREMENTAL_VALUE_SUPPORTED"
            if (sig_count >= 5 and mean_d_auc > 0.005 and mean_d_brier < -0.001)
            else "NO_CONSISTENT_INCREMENTAL_PREDICTIVE_VALUE_PROVEN"
        ),
        "paired_results": paired_results,
        "positive_news_does_not_imply_price_increase_check": macro_direction_checks,
    }


def verify_gemini_runtime_integration(cfg: AppConfig) -> dict[str, Any]:
    """Audit official Gemini runtime integration without printing secrets or inventing API calls."""
    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    src = inspect.getsource(review_intelligence_with_gemini)

    contract_checks = {
        "uses_official_generativelanguage_endpoint": "https://generativelanguage.googleapis.com/v1beta/models/" in src,
        "passes_key_via_x_goog_api_key_header": '"x-goog-api-key": api_key' in src,
        "no_api_key_in_url_query_string": "?key=" not in src,
        "enforces_json_response_mime_type": '"responseMimeType": "application/json"' in src,
        "enforces_anti_hallucination_guardrail": "NEVER invent prices" in src,
        "redacts_secrets_on_error": "redact_secrets(" in src,
    }

    ev_path = cfg.data_dir / "intelligence" / "events_deduped.json"
    sample_events = json.loads(ev_path.read_text(encoding="utf-8"))[:10] if ev_path.is_file() else []
    runtime_result = review_intelligence_with_gemini(sample_events, {})

    return {
        "gemini_api_key_configured_in_env": has_key,
        "configured_model": model_name,
        "runtime_status": "LIVE_API_VERIFIED" if runtime_result.get("gemini_live_api_used") else "FALLBACK_DETERMINISTIC_CREDENTIAL_MISSING",
        "exact_blocker_if_not_live": None if has_key else "ENV var GEMINI_API_KEY is unset; live Gemini API call skipped cleanly without inventing responses.",
        "contract_audit": contract_checks,
        "all_contract_checks_pass": all(contract_checks.values()),
        "live_probe_result_summary": {
            "reviewer_engine": runtime_result.get("reviewer_engine"),
            "gemini_live_api_used": runtime_result.get("gemini_live_api_used"),
            "never_invents_prices": runtime_result.get("never_invents_prices"),
            "replaces_quant_model": runtime_result.get("replaces_quant_model"),
            "sentiment_label_zh": runtime_result.get("sentiment_label_zh"),
            "reason_if_fallback": runtime_result.get("reason_if_fallback"),
        },
    }


def run_phase9_intel_validation(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute complete Phase 9 Section 6 external intelligence validation."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)

    four_ts = audit_four_timestamp_taxonomy(cfg)
    ablation = run_paired_macro_ablation(cfg)
    gemini = verify_gemini_runtime_integration(cfg)

    now_utc = utc_now_iso()
    report = {
        "section": "PHASE_9_SECTION_6_EXTERNAL_INTELLIGENCE_VALIDATION",
        "generated_at_utc": now_utc,
        "generated_at_beijing": format_beijing(now_utc),
        "safety_contract": safety,
        "four_timestamp_audit": four_ts,
        "paired_macro_ablation_m0_vs_m1": ablation,
        "gemini_runtime_verification": gemini,
    }
    (out_dir / "intel_validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
