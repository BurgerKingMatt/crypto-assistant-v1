"""Phase 3 & Phase 4 strictly non-overlapping walk-forward and untouched chronological OOS research pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.backtest.engine import BacktestConfig, run_portfolio_backtest
from crypto_assistant_v1.backtest.margin import load_okx_mmr_tiers
from crypto_assistant_v1.backtest.metrics import evaluate_backtest_metrics
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.features.engineering import build_causal_feature_frame
from crypto_assistant_v1.models.calibration import compute_calibration_metrics
from crypto_assistant_v1.models.families import (
    CalibratedEnsembleModel,
    GradientBoostedMLFamily,
    build_base_families,
)
from crypto_assistant_v1.models.targets import build_horizon_targets, horizon_to_bars
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def _load_parquet_safe(path: Path) -> pd.DataFrame | None:
    if path.exists():
        try:
            return pd.read_parquet(path)
        except Exception:
            return None
    return None


def _causal_round_trip_cost_array(
    df_slice: pd.DataFrame,
    cost_model: TransactionCostModel,
    typical_notional: float = 25_000.0,
) -> np.ndarray:
    """Compute strictly causal per-bar expected round-trip cost (fees + vol/liquidity-scaled slippage)."""
    qvol = df_slice["vol_quote"].to_numpy(dtype=np.float64) if "vol_quote" in df_slice.columns else np.full(len(df_slice), 20_000_000.0)
    rv = df_slice["rv_24"].to_numpy(dtype=np.float64) if "rv_24" in df_slice.columns else np.full(len(df_slice), 0.55)
    rv_base = pd.Series(rv).expanding(min_periods=1).median().clip(lower=0.15).fillna(0.55).to_numpy()
    out = np.empty(len(df_slice), dtype=np.float64)
    for i in range(len(df_slice)):
        vm = float(rv[i] / rv_base[i]) if np.isfinite(rv[i]) and rv_base[i] > 0 else 1.0
        slip = cost_model.one_way_slippage_rate(typical_notional, float(qvol[i]), vm)
        out[i] = cost_model.entry_fee_rate + cost_model.exit_fee_rate + 2.0 * slip
    return out


def _fit_and_predict_split(
    df_feat: pd.DataFrame,
    targets: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cost_model: TransactionCostModel,
    horizon_hours: float,
    min_net_ev: float,
    purge_bars: int,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Train 7 base families on train_idx, fit purged meta+calibrators on val_idx, evaluate on test_idx."""
    families = build_base_families(random_state=random_state)
    family_names = list(families.keys())

    X_train = df_feat.iloc[train_idx]
    T_train = targets.iloc[train_idx]
    X_val = df_feat.iloc[val_idx]
    T_val = targets.iloc[val_idx]
    X_test = df_feat.iloc[test_idx]
    T_test = targets.iloc[test_idx]

    y_dir_tr = T_train["y_dir"].to_numpy()
    y_ret_tr = T_train["fwd_ret_exec"].to_numpy()

    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    val_gb: dict[str, np.ndarray] = {}
    test_gb: dict[str, np.ndarray] = {}

    for name, model in families.items():
        if isinstance(model, GradientBoostedMLFamily):
            model.fit(X_train, T_train)
            val_gb = model.predict_all(X_val)
            test_gb = model.predict_all(X_test)
            val_probs[name] = val_gb["p_dir"]
            test_probs[name] = test_gb["p_dir"]
        else:
            model.fit(X_train, y_dir_tr, y_ret_tr)
            vp, _ = model.predict(X_val)
            tp, _ = model.predict(X_test)
            val_probs[name] = vp
            test_probs[name] = tp

    ensemble = CalibratedEnsembleModel(family_names=family_names)
    ensemble.fit_on_validation(val_probs, val_gb, T_val, purge_bars=purge_bars)

    if cost_model.params.market_type == "perp":
        key = f"forecast_funding_long_{int(horizon_hours * 60)}m"
        if key in X_test.columns or f"{key}_venue" in X_test.columns or f"{key}_available" in X_test.columns:
            if not (X_test[key + "_venue"] == "OKX").all() or not (
                pd.to_datetime(X_test[key + "_available"], utc=True) <= pd.to_datetime(X_test["timestamp"], utc=True)
            ).all():
                raise ValueError("FORECAST_LINEAGE")
            exp_funding_long = X_test[key].to_numpy(dtype=float)
            if not np.isfinite(exp_funding_long).all():
                raise ValueError("MISSING_FUNDING_FORECAST")
        else:
            raise ValueError("MISSING_CAUSAL_HORIZON_FORECAST")
    else:
        exp_funding_long = np.zeros(len(X_test))
    rt_cost_arr = _causal_round_trip_cost_array(X_test, cost_model)

    pred_df = ensemble.predict_and_decide(
        family_probs=test_probs,
        gb_preds=test_gb,
        tp_dist=T_test["tp_dist"].to_numpy(dtype=np.float64),
        sl_dist=T_test["sl_dist"].to_numpy(dtype=np.float64),
        round_trip_cost_rate=rt_cost_arr,
        expected_funding_rate_long=exp_funding_long,
        min_net_ev=min_net_ev,
        min_prob_edge=0.52,
    )
    pred_df.index = X_test.index
    pred_df["gated_round_trip_cost_rate"] = rt_cost_arr
    for fam_name, probs in test_probs.items():
        pred_df[f"fam_{fam_name}_p"] = probs

    fam_metrics: dict[str, Any] = {}
    y_dir_te = T_test["y_dir"].to_numpy()
    for fam_name, probs in test_probs.items():
        fam_metrics[fam_name] = compute_calibration_metrics(y_dir_te, probs)
    fam_metrics["calibrated_ensemble"] = compute_calibration_metrics(
        y_dir_te, pred_df["p_up_calibrated"].to_numpy()
    )

    artifacts = {"base_families": families, "ensemble": ensemble}
    return fam_metrics, pred_df, artifacts


def run_purged_walk_forward(
    df_feat: pd.DataFrame,
    targets: pd.DataFrame,
    valid_indices: np.ndarray,
    timeframe: str,
    horizon: str,
    cost_model: TransactionCostModel,
    min_net_ev: float,
    wf_cfg: dict[str, Any],
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Expanding-window purged & embargoed walk-forward evaluation strictly inside the dev partition (0%..75%)."""
    h_bars = horizon_to_bars(horizon, timeframe)
    cfg_purge = int(wf_cfg.get(f"purge_bars_{timeframe}", 24 if timeframe == "1h" else 96))
    cfg_embargo = int(wf_cfg.get(f"embargo_bars_{timeframe}", 12 if timeframe == "1h" else 16))
    n_folds = int(wf_cfg.get("n_folds", 5))
    purge = max(h_bars + 2, cfg_purge)
    embargo = max(1, cfg_embargo)

    n_valid = len(valid_indices)
    if n_valid < 500:
        return pd.DataFrame(), {"valid": False, "reason": f"insufficient_rows_{n_valid}"}

    # Reserve first 45% of dev partition as initial train+val; split remaining 55% into n_folds separated by embargo
    oos_start_pos = int(n_valid * 0.45)
    usable_oos = n_valid - oos_start_pos - embargo * (n_folds - 1)
    if usable_oos < n_folds * 50:
        return pd.DataFrame(), {"valid": False, "reason": "insufficient_oos_window_after_embargo"}
    fold_size = usable_oos // n_folds

    horizon_hours = {"15m": 0.25, "1h": 1.0, "4h": 4.0, "8h": 8.0, "12h": 12.0, "24h": 24.0}[horizon]

    oos_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold_i in range(n_folds):
        te_start_pos = oos_start_pos + fold_i * (fold_size + embargo)
        te_end_pos = min(n_valid, te_start_pos + fold_size) if fold_i < n_folds - 1 else n_valid
        if te_end_pos - te_start_pos < 40:
            break

        train_val_end_pos = te_start_pos - purge
        if train_val_end_pos < 250:
            continue

        val_len = max(100, int(train_val_end_pos * 0.25))
        tr_end_pos = train_val_end_pos - val_len - purge
        if tr_end_pos < 150:
            continue

        tr_idx = valid_indices[:tr_end_pos]
        val_idx = valid_indices[tr_end_pos + purge : train_val_end_pos]
        te_idx = valid_indices[te_start_pos:te_end_pos]

        assert int(tr_idx[-1]) + purge <= int(val_idx[0]), "Leakage detected between train and val!"
        assert int(val_idx[-1]) + purge <= int(te_idx[0]), "Leakage detected between val and test!"

        fam_m, pred_df, _ = _fit_and_predict_split(
            df_feat=df_feat,
            targets=targets,
            train_idx=tr_idx,
            val_idx=val_idx,
            test_idx=te_idx,
            cost_model=cost_model,
            horizon_hours=horizon_hours,
            min_net_ev=min_net_ev,
            purge_bars=purge,
            random_state=random_state + fold_i,
        )

        combined = pd.concat(
            [
                df_feat.loc[
                    pred_df.index,
                    [
                        *[col for col in ("bar_close_utc","accounting_asof_utc") if col in df_feat.columns], "timestamp",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "vol_quote",
                        "funding_rate",
                        "funding_rate_observed",
                        "rv_24",
                        "vol_regime",
                        "ret_168",
                    ],
                ],
                targets.loc[pred_df.index],
                pred_df,
            ],
            axis=1,
        )
        combined["wf_fold"] = fold_i + 1
        oos_frames.append(combined)

        fold_summaries.append(
            {
                "fold": fold_i + 1,
                "train_bars": int(len(tr_idx)),
                "val_bars": int(len(val_idx)),
                "test_bars": int(len(te_idx)),
                "purge_bars": int(purge),
                "embargo_bars": int(embargo),
                "test_start_utc": df_feat.loc[te_idx[0], "timestamp"].isoformat(),
                "test_end_utc": df_feat.loc[te_idx[-1], "timestamp"].isoformat(),
                "ensemble_dir_acc": fam_m["calibrated_ensemble"].get("directional_accuracy"),
                "ensemble_auc": fam_m["calibrated_ensemble"].get("roc_auc"),
                "ensemble_ece": fam_m["calibrated_ensemble"].get("ece"),
                "actionable_signals": int((pred_df["action"] != "NO_ACTION").sum()),
            }
        )

    if not oos_frames:
        return pd.DataFrame(), {"valid": False, "reason": "no_valid_folds"}

    wf_oos_df = pd.concat(oos_frames, axis=0).sort_values("timestamp").reset_index(drop=True)

    y_dir = wf_oos_df["y_dir"].to_numpy()
    fam_agg: dict[str, Any] = {}
    for col in wf_oos_df.columns:
        if col.startswith("fam_") and col.endswith("_p"):
            fname = col[len("fam_") : -len("_p")]
            fam_agg[fname] = compute_calibration_metrics(y_dir, wf_oos_df[col].to_numpy())
    fam_agg["calibrated_ensemble"] = compute_calibration_metrics(
        y_dir, wf_oos_df["p_up_calibrated"].to_numpy()
    )

    barrier_metrics = {
        "upper_touch_cal": compute_calibration_metrics(
            wf_oos_df["y_touch_upper"].to_numpy(), wf_oos_df["p_touch_upper"].to_numpy()
        ),
        "lower_touch_cal": compute_calibration_metrics(
            wf_oos_df["y_touch_lower"].to_numpy(), wf_oos_df["p_touch_lower"].to_numpy()
        ),
        "long_tp_before_sl_cal": compute_calibration_metrics(
            wf_oos_df["y_long_tp_before_sl"].to_numpy(), wf_oos_df["p_long_tp_before_sl_cal"].to_numpy()
        ),
        "short_tp_before_sl_cal": compute_calibration_metrics(
            wf_oos_df["y_short_tp_before_sl"].to_numpy(), wf_oos_df["p_short_tp_before_sl_cal"].to_numpy()
        ),
    }

    ret_actual = wf_oos_df["fwd_ret_exec"].to_numpy()
    valid_r = np.isfinite(ret_actual)
    q10_cov = float(np.mean(ret_actual[valid_r] <= wf_oos_df["ret_q10"].to_numpy()[valid_r]))
    q50_cov = float(np.mean(ret_actual[valid_r] <= wf_oos_df["ret_q50"].to_numpy()[valid_r]))
    q90_cov = float(np.mean(ret_actual[valid_r] <= wf_oos_df["ret_q90"].to_numpy()[valid_r]))
    mfe_mae_stats = {
        "empirical_mfe_long_median_pct": round(float(np.nanmedian(wf_oos_df["mfe_long"]) * 100.0), 3),
        "predicted_mfe_long_median_pct": round(float(np.nanmedian(wf_oos_df["exp_mfe_long"]) * 100.0), 3),
        "empirical_mae_long_median_pct": round(float(np.nanmedian(wf_oos_df["mae_long"]) * 100.0), 3),
        "predicted_mae_long_median_pct": round(float(np.nanmedian(wf_oos_df["exp_mae_long"]) * 100.0), 3),
        "return_q10_empirical_coverage": round(q10_cov, 4),
        "return_q50_empirical_coverage": round(q50_cov, 4),
        "return_q90_empirical_coverage": round(q90_cov, 4),
    }

    act = wf_oos_df["action"].to_numpy()
    long_m = act == "LONG"
    short_m = act == "SHORT"
    rt_costs = wf_oos_df["gated_round_trip_cost_rate"].to_numpy()
    exec_rets = np.concatenate(
        [
            wf_oos_df.loc[long_m, "long_barrier_ret"].to_numpy() - rt_costs[long_m],
            wf_oos_df.loc[short_m, "short_barrier_ret"].to_numpy() - rt_costs[short_m],
        ]
    )
    exec_rets = exec_rets[np.isfinite(exec_rets)]

    report = {
        "valid": True,
        "timeframe": timeframe,
        "horizon": horizon,
        "purge_bars": int(purge),
        "embargo_bars": int(embargo),
        "total_wf_oos_bars": int(len(wf_oos_df)),
        "oos_start_utc": wf_oos_df["timestamp"].iloc[0].isoformat(),
        "oos_end_utc": wf_oos_df["timestamp"].iloc[-1].isoformat(),
        "funding_observed_pct": round(float(wf_oos_df["funding_rate_observed"].mean() * 100.0), 2),
        "folds": fold_summaries,
        "family_directional_metrics": fam_agg,
        "barrier_and_tp_before_sl_metrics": barrier_metrics,
        "return_and_excursion_diagnostics": mfe_mae_stats,
        "action_distribution": {
            "LONG": int(np.sum(long_m)),
            "SHORT": int(np.sum(short_m)),
            "NO_ACTION": int(np.sum(act == "NO_ACTION")),
            "action_rate_pct": round(float(np.mean(act != "NO_ACTION") * 100.0), 2),
        },
        "barrier_diagnostic_excluding_realized_funding": {
            "classification":"NOT_SETTLED_PNL",
            "n_signals": int(len(exec_rets)),
            "mean_before_funding_bps": round(float(np.mean(exec_rets) * 10000.0), 3) if len(exec_rets) else None,
            "median_before_funding_bps": round(float(np.median(exec_rets) * 10000.0), 3) if len(exec_rets) else None,
            "win_rate_after_cost_pct": round(float(np.mean(exec_rets > 0) * 100.0), 2) if len(exec_rets) else None,
        },
    }
    return wf_oos_df, report


def _re_gate_for_spot(df_signals: pd.DataFrame, spot_cost_model: TransactionCostModel, min_net_ev: float) -> pd.DataFrame:
    """Re-gate LONG signals using true Spot 1x round-trip costs (~25 bps) and remove residual perpetual funding."""
    df = df_signals.copy()
    spot_rt = _causal_round_trip_cost_array(df, spot_cost_model)
    if "gross_ev_long" in df.columns:
        gross = df["gross_ev_long"].to_numpy(dtype=float)
    else:
        perp_rt = df["gated_round_trip_cost_rate"].to_numpy(dtype=np.float64)
        fund = df["expected_funding_long"].to_numpy(dtype=np.float64) if "expected_funding_long" in df.columns else 0.0
        gross = df["net_ev_long"].to_numpy(dtype=np.float64) + perp_rt + fund
    if not np.isfinite([gross, spot_rt]).all() or (spot_rt < 0).any():
        raise ValueError("SPOT_COST")
    adj_long_ev = gross - spot_rt
    df["expected_funding_long"] = 0.0
    df["net_ev_long"] = adj_long_ev
    df["net_ev_short"] = np.nan
    df["decision_best_side"] = "LONG"
    p_up = df["p_up_calibrated"].to_numpy(dtype=np.float64)
    if not np.isfinite(p_up).all() or ((p_up < 0) | (p_up > 1)).any():
        raise ValueError("BAD_PROBABILITY")
    new_act = np.where((df["action"].to_numpy() == "LONG") & (adj_long_ev >= min_net_ev) & (p_up >= 0.52), "LONG", "NO_ACTION")
    df["action"] = new_act
    df["decision_net_ev"] = adj_long_ev
    df["decision_calibrated_prob"] = p_up
    df["gated_round_trip_cost_rate"] = spot_rt
    return df


def run_phase3_and_phase4_research(
    cfg: AppConfig | None = None,
    *,
    allow_frozen_model_overwrite: bool = False,
    funding_provider=None,
) -> dict[str, Any]:
    """Run strictly non-overlapping Phase 3 modelling and Phase 4 walk-forward + untouched holdout backtests."""
    assert_safety_contract()
    cfg = cfg or load_config()
    if allow_frozen_model_overwrite or any((cfg.artifacts_dir / "models").glob("model_*.joblib")):
        raise RuntimeError("FROZEN_MODEL_OVERWRITE_BLOCKED")
    if not callable(funding_provider):
        raise RuntimeError("OFFLINE_TRAINING_UNBOUND")

    core_dir = assert_workspace_path(cfg.data_dir / "core")
    intel_dir = assert_workspace_path(cfg.data_dir / "intelligence")
    models_dir = assert_workspace_path(cfg.artifacts_dir / "models")
    bt_dir = assert_workspace_path(cfg.artifacts_dir / "backtest")
    models_dir.mkdir(parents=True, exist_ok=True)
    bt_dir.mkdir(parents=True, exist_ok=True)

    macro_panel = _load_parquet_safe(intel_dir / "macro_panel_lag_safe.parquet")
    mmr_tiers = load_okx_mmr_tiers(core_dir / "specs" / "okx_instrument_specs.json")

    perp_cost_params = CostParameters(
        market_type="perp",
        maker_fee_rate=cfg.fee_schedule.okx_perp_maker,
        taker_fee_rate=cfg.fee_schedule.okx_perp_taker,
        entry_is_maker=False,
        exit_is_maker=False,
        base_half_spread_bps=float(cfg.backtest.get("base_half_spread_bps_perp", 1.5)),
        impact_coefficient_bps=float(cfg.backtest.get("impact_coefficient_bps", 15.0)),
        max_bar_volume_participation=float(cfg.backtest.get("max_bar_volume_participation", 0.02)),
        liquidation_fee_rate=cfg.fee_schedule.liquidation_fee_rate,
    )
    spot_cost_params = CostParameters(
        market_type="spot",
        maker_fee_rate=cfg.fee_schedule.okx_spot_maker,
        taker_fee_rate=cfg.fee_schedule.okx_spot_taker,
        entry_is_maker=False,
        exit_is_maker=False,
        base_half_spread_bps=float(cfg.backtest.get("base_half_spread_bps_spot", 2.0)),
        impact_coefficient_bps=float(cfg.backtest.get("impact_coefficient_bps", 15.0)),
        max_bar_volume_participation=float(cfg.backtest.get("max_bar_volume_participation", 0.02)),
        liquidation_fee_rate=0.0,
    )
    perp_cost_model = TransactionCostModel(perp_cost_params)
    spot_cost_model = TransactionCostModel(spot_cost_params)
    perp_rt_est = perp_cost_model.estimate_round_trip_rate()
    spot_rt_est = spot_cost_model.estimate_round_trip_rate()

    min_net_ev = float(cfg.backtest.get("min_net_ev_threshold", 0.0010))
    tp_mult = float(cfg.modeling.get("barrier_atr_multiple_tp", 1.5))
    sl_mult = float(cfg.modeling.get("barrier_atr_multiple_sl", 1.0))
    seed = int(cfg.project.get("random_seed", 42))
    wf_cfg = cfg.modeling.get("walk_forward", {})
    split_cfg = cfg.modeling.get("chronological_split", {})
    oos_holdout_ratio = float(split_cfg.get("oos_test_ratio", 0.25))
    dev_ratio = 1.0 - oos_holdout_ratio  # Strictly 0%..75% for WF dev; 75%+purge..100% genuinely untouched!

    feat_frames_1h: dict[str, pd.DataFrame] = {}
    feat_frames_15m: dict[str, pd.DataFrame] = {}
    funding_coverage_audit: dict[str, Any] = {}

    for sym in cfg.core_instruments:
        ohlcv_perp_1h = _load_parquet_safe(core_dir / "ohlcv" / f"{sym}_swap_1h.parquet")
        ohlcv_spot_1h = _load_parquet_safe(core_dir / "ohlcv" / f"{sym}_spot_1h.parquet")
        ohlcv_perp_15m = _load_parquet_safe(core_dir / "ohlcv" / f"{sym}_swap_15m.parquet")
        ohlcv_spot_15m = _load_parquet_safe(core_dir / "ohlcv" / f"{sym}_spot_15m.parquet")
        basis_1h = _load_parquet_safe(core_dir / "derivatives" / f"{sym}_basis_1h.parquet")
        # Prefer combined OKX + Binance-verified funding history if available, else OKX-only
        funding_comb = _load_parquet_safe(core_dir / "derivatives" / f"{sym}_funding_8h_combined.parquet")
        funding_8h = funding_comb if funding_comb is not None and not funding_comb.empty else _load_parquet_safe(
            core_dir / "derivatives" / f"{sym}_funding_8h.parquet"
        )
        oi_1h = _load_parquet_safe(core_dir / "derivatives" / f"{sym}_oi_1h.parquet")
        spot_taker_1h = _load_parquet_safe(core_dir / "derivatives" / f"{sym}_spot_taker_1h.parquet")
        perp_taker_1h = _load_parquet_safe(core_dir / "derivatives" / f"{sym}_perp_taker_1h.parquet")
        spot_taker_5m = _load_parquet_safe(core_dir / "derivatives" / f"{sym}_spot_taker_5m.parquet")
        perp_taker_5m = _load_parquet_safe(core_dir / "derivatives" / f"{sym}_perp_taker_5m.parquet")

        if ohlcv_perp_1h is not None and not ohlcv_perp_1h.empty:
            f1h = build_causal_feature_frame(
                ohlcv_perp=ohlcv_perp_1h,
                ohlcv_spot=ohlcv_spot_1h,
                basis_df=basis_1h,
                funding_df=funding_8h,
                oi_df=oi_1h,
                spot_taker_df=spot_taker_1h,
                perp_taker_df=perp_taker_1h,
                macro_panel_df=macro_panel,
                timeframe="1h",
            )
            feat_frames_1h[sym] = f1h
            funding_coverage_audit[sym] = {
                "funding_source_file": f"{sym}_funding_8h_combined.parquet" if funding_comb is not None else f"{sym}_funding_8h.parquet",
                "total_1h_bars": int(len(f1h)),
                "funding_observed_pct": round(float(f1h["funding_rate_observed"].mean() * 100.0), 2),
                "funding_start_utc": funding_8h["timestamp"].iloc[0].isoformat() if funding_8h is not None and not funding_8h.empty else None,
                "funding_end_utc": funding_8h["timestamp"].iloc[-1].isoformat() if funding_8h is not None and not funding_8h.empty else None,
            }

        if ohlcv_perp_15m is not None and not ohlcv_perp_15m.empty:
            feat_frames_15m[sym] = build_causal_feature_frame(
                ohlcv_perp=ohlcv_perp_15m,
                ohlcv_spot=ohlcv_spot_15m,
                basis_df=basis_1h,
                funding_df=funding_8h,
                oi_df=oi_1h,
                spot_taker_df=spot_taker_5m,
                perp_taker_df=perp_taker_5m,
                macro_panel_df=macro_panel,
                timeframe="15m",
            )

    horizon_tf_map = {
        "15m": ("15m", feat_frames_15m),
        "1h": ("1h", feat_frames_1h),
        "4h": ("1h", feat_frames_1h),
        "8h": ("1h", feat_frames_1h),
        "12h": ("1h", feat_frames_1h),
        "24h": ("1h", feat_frames_1h),
    }

    phase3_results: dict[str, Any] = {
        "phase": "PHASE_3_QUANTITATIVE_MODELLING",
        "generated_at_utc": utc_now_iso(),
        "generated_at_beijing": format_beijing(utc_now_iso()),
        "strict_non_overlapping_partition": {
            "wf_development_partition": f"0%..{int(dev_ratio*100)}%",
            "untouched_oos_holdout_partition": f"{int(dev_ratio*100)}%+purge..100%",
            "zero_overlap_enforced": True,
        },
        "round_trip_cost_baseline_perp_bps": round(perp_rt_est * 10000.0, 2),
        "round_trip_cost_baseline_spot_bps": round(spot_rt_est * 10000.0, 2),
        "funding_coverage_audit": funding_coverage_audit,
        "horizons": {},
        "chronological_untouched_oos_holdout": {},
        "saved_model_artifacts": {},
    }

    wf_signals_by_horizon: dict[str, dict[str, pd.DataFrame]] = {}
    untouched_signals_by_horizon: dict[str, dict[str, pd.DataFrame]] = {"4h": {}, "12h": {}, "24h": {}}

    # PHASE 3A: Purged & Embargoed Walk-Forward STRICTLY inside 0%..75% dev partition
    for horizon, (tf, frames_dict) in horizon_tf_map.items():
        phase3_results["horizons"][horizon] = {}
        wf_signals_by_horizon[horizon] = {}
        h_bars = horizon_to_bars(horizon, tf)
        purge = max(h_bars + 2, int(wf_cfg.get(f"purge_bars_{tf}", 24 if tf == "1h" else 96)))

        for sym, df_f in frames_dict.items():
            targets = build_horizon_targets(df_f, horizon=horizon, timeframe=tf, tp_atr_mult=tp_mult, sl_atr_mult=sl_mult)
            all_valid = np.where((targets["y_dir"].notna() & df_f["atr_pct_14"].notna()).to_numpy())[0]
            all_valid = all_valid[all_valid >= 200]
            dev_end_pos = int(len(all_valid) * dev_ratio)
            dev_indices = all_valid[:dev_end_pos]

            wf_df, wf_rep = run_purged_walk_forward(
                df_feat=df_f,
                targets=targets,
                valid_indices=dev_indices,
                timeframe=tf,
                horizon=horizon,
                cost_model=perp_cost_model,
                min_net_ev=min_net_ev,
                wf_cfg=wf_cfg,
                random_state=seed,
            )
            phase3_results["horizons"][horizon][sym] = wf_rep
            if not wf_df.empty:
                wf_signals_by_horizon[horizon][sym] = wf_df
                wf_df.to_parquet(bt_dir / f"wf_oos_signals_{sym}_{horizon}.parquet", index=False)

    # PHASE 3B: GENUINELY UNTOUCHED 25% Chronological Holdout (75%+purge..100%, ZERO overlap with WF!)
    # AND save live prospective inference artifacts trained on 100% historical (80% train / 20% purged cal)
    for horizon in ("15m", "4h", "12h", "24h"):
        tf, frames_dict = horizon_tf_map[horizon]
        h_bars = horizon_to_bars(horizon, tf)
        purge = max(h_bars + 2, int(wf_cfg.get(f"purge_bars_{tf}", 24 if tf == "1h" else 96)))
        h_hours = {"15m": 0.25, "4h": 4.0, "12h": 12.0, "24h": 24.0}[horizon]
        phase3_results["chronological_untouched_oos_holdout"][horizon] = {}

        for sym, df_f in frames_dict.items():
            targets = build_horizon_targets(df_f, horizon=horizon, timeframe=tf, tp_atr_mult=tp_mult, sl_atr_mult=sl_mult)
            valid_idx = np.where((targets["y_dir"].notna() & df_f["atr_pct_14"].notna()).to_numpy())[0]
            valid_idx = valid_idx[valid_idx >= 200]
            n_v = len(valid_idx)
            if n_v < 500:
                continue

            dev_end_pos = int(n_v * dev_ratio)
            val_len = max(120, int(dev_end_pos * 0.25))
            tr_end_pos = dev_end_pos - val_len - purge
            te_start_pos = dev_end_pos + purge
            if tr_end_pos < 150 or te_start_pos >= n_v - 40:
                continue

            tr_idx = valid_idx[:tr_end_pos]
            val_idx = valid_idx[tr_end_pos + purge : dev_end_pos]
            te_idx = valid_idx[te_start_pos:]

            # Verify ZERO timestamp overlap between WF dev end and Untouched Holdout start!
            assert int(val_idx[-1]) + purge <= int(te_idx[0]), "Holdout overlap violation!"

            fam_m, pred_df, _ = _fit_and_predict_split(
                df_feat=df_f,
                targets=targets,
                train_idx=tr_idx,
                val_idx=val_idx,
                test_idx=te_idx,
                cost_model=perp_cost_model,
                horizon_hours=h_hours,
                min_net_ev=min_net_ev,
                purge_bars=purge,
                random_state=seed,
            )

            phase3_results["chronological_untouched_oos_holdout"][horizon][sym] = {
                "train_bars": int(len(tr_idx)),
                "val_bars": int(len(val_idx)),
                "untouched_oos_bars": int(len(te_idx)),
                "purge_bars": int(purge),
                "wf_dev_end_utc": df_f.loc[val_idx[-1], "timestamp"].isoformat(),
                "oos_start_utc": df_f.loc[te_idx[0], "timestamp"].isoformat(),
                "oos_end_utc": df_f.loc[te_idx[-1], "timestamp"].isoformat(),
                "zero_overlap_with_walk_forward": True,
                "family_metrics": fam_m,
            }

            if horizon in untouched_signals_by_horizon:
                comb = pd.concat(
                    [
                        df_f.loc[
                            pred_df.index,
                            [
                                *[col for col in ("bar_close_utc","accounting_asof_utc") if col in df_f.columns], "timestamp",
                                "open",
                                "high",
                                "low",
                                "close",
                                "volume",
                                "vol_quote",
                                "funding_rate",
                                "funding_rate_observed",
                                "rv_24",
                                "vol_regime",
                                "ret_168",
                            ],
                        ],
                        targets.loc[pred_df.index],
                        pred_df,
                    ],
                    axis=1,
                )
                untouched_signals_by_horizon[horizon][sym] = comb

            # Live prospective paper artifact: trained on 100% historical data (80% train / 20% purged calibration)
            # STRICTLY for future prospective Phase 5 paper inference — NEVER scored on historical OOS!
            if horizon in ("15m", "4h", "12h"):
                full_end = n_v
                cal_len = max(140, int(full_end * 0.22))
                f_tr_idx = valid_idx[: full_end - cal_len - purge]
                f_val_idx = valid_idx[full_end - cal_len : full_end]
                if len(f_tr_idx) >= 200 and len(f_val_idx) >= 80:
                    _, _, live_art = _fit_and_predict_split(
                        df_feat=df_f,
                        targets=targets,
                        train_idx=f_tr_idx,
                        val_idx=f_val_idx,
                        test_idx=f_val_idx[-5:],
                        cost_model=perp_cost_model,
                        horizon_hours=h_hours,
                        min_net_ev=min_net_ev,
                        purge_bars=purge,
                        random_state=seed,
                    )
                    artifact_path = models_dir / f"model_{sym}_{horizon}.joblib"
                    ens_m = phase3_results["horizons"][horizon][sym]["family_directional_metrics"]["calibrated_ensemble"]
                    payload = {
                        "model_version": f"crypto_v1_{sym}_{horizon}_20261213_r2",
                        "symbol": sym,
                        "horizon": horizon,
                        "timeframe": tf,
                        "trained_at_utc": utc_now_iso(),
                        "training_scope_note": "100%_historical_80_train_20_purged_cal_for_prospective_paper_only",
                        "round_trip_cost_est": perp_rt_est,
                        "min_net_ev": min_net_ev,
                        "tp_atr_mult": tp_mult,
                        "sl_atr_mult": sl_mult,
                        "wf_oos_calibration_summary": {
                            "n_samples": ens_m.get("n_samples"),
                            "ece": ens_m.get("ece"),
                            "brier_score": ens_m.get("brier_score"),
                            "roc_auc": ens_m.get("roc_auc"),
                            "directional_accuracy": ens_m.get("directional_accuracy"),
                        },
                        "artifacts": live_art,
                    }
                    joblib.dump(payload, artifact_path)
                    sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                    phase3_results["saved_model_artifacts"][f"{sym}_{horizon}"] = {
                        "path": str(artifact_path.relative_to(cfg.artifacts_dir.parent)),
                        "sha256": sha,
                        "wf_oos_ece": ens_m.get("ece"),
                        "wf_oos_auc": ens_m.get("roc_auc"),
                        "dir_platt_slope": live_art["ensemble"].dir_calibrator.platt_slope,
                    }

    (models_dir / "phase3_modeling_report.json").write_text(
        json.dumps(phase3_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # PHASE 4: Comprehensive Portfolio Backtesting & 200 USDT/Day Profitability Hypothesis Research
    bt_iter = int(cfg.backtest.get("bootstrap_iterations", 2000))
    bt_block = int(cfg.backtest.get("bootstrap_block_days", 5))
    ruin_dd = float(cfg.backtest.get("ruin_drawdown_threshold", 0.30))
    target_daily = float(cfg.backtest.get("daily_profit_target_usdt", 200.0))
    cap_scenarios = [float(x) for x in cfg.backtest.get("capital_scenarios_usdt", [10000, 25000, 50000, 100000, 250000, 500000])]
    eval_levs = [float(x) for x in cfg.backtest.get("evaluated_leverages", [1.0, 2.0, 3.0, 5.0])]
    stress_levs = [float(x) for x in cfg.backtest.get("stress_test_leverages_unauthorized", [10.0, 20.0])]

    phase4_results: dict[str, Any] = {
        "phase": "PHASE_4_BACKTEST_AND_PROFITABILITY_RESEARCH",
        "generated_at_utc": utc_now_iso(),
        "generated_at_beijing": format_beijing(utc_now_iso()),
        "daily_profit_target_usdt": target_daily,
        "cost_assumptions": {
            "spot": spot_cost_params.__dict__,
            "perp": perp_cost_params.__dict__,
            "execution_delay_bars": 1,
            "intrabar_tie_break": "CONSERVATIVE_SL_BEFORE_TP_AND_LIQ_FIRST",
            "okx_contract_tiered_mmr_and_imr_enforced": True,
            "funding_coverage_audit": funding_coverage_audit,
        },
        "walk_forward_oos_by_horizon_and_leverage": {},
        "untouched_holdout_oos_verification": {},
        "per_horizon_combined_oos_gate": {},
        "capital_scenario_200_usdt_matrix": {},
        "high_leverage_risk_stress_tests_unauthorized": {},
        "overall_profitability_verdict": {},
    }

    best_wf_candidate_key: str | None = None
    best_wf_candidate_sharpe = -999.0

    # 4a. Walk-Forward OOS (strictly inside 0%..75% dev partition!) across 4h, 12h, 24h
    for horizon in ("4h", "12h", "24h"):
        sig_map = wf_signals_by_horizon.get(horizon, {})
        if not sig_map:
            continue
        h_bars = horizon_to_bars(horizon, "1h")
        phase4_results["walk_forward_oos_by_horizon_and_leverage"][horizon] = {}

        spot_sig_map = {s: _re_gate_for_spot(df_s, spot_cost_model, min_net_ev) for s, df_s in sig_map.items()}
        res_spot = run_portfolio_backtest(
            spot_sig_map,
            BacktestConfig(
                initial_capital_usdt=50_000.0,
                market_type="spot",
                leverage=1.0,
                horizon_bars=h_bars,
                allow_short=False,
                cost_params=spot_cost_params,
            ),
            mmr_tiers=mmr_tiers, funding_provider=funding_provider,
        )
        m_spot = evaluate_backtest_metrics(res_spot, target_daily, bt_iter, bt_block, ruin_dd)
        phase4_results["walk_forward_oos_by_horizon_and_leverage"][horizon]["spot_1x"] = m_spot

        for lev in eval_levs:
            if lev>1: continue
            key = f"perp_{int(lev)}x"
            res_p = run_portfolio_backtest(
                sig_map,
                BacktestConfig(
                    initial_capital_usdt=50_000.0,
                    market_type="perp",
                    leverage=lev,
                    horizon_bars=h_bars,
                    allow_short=True,
                    cost_params=perp_cost_params,
                ),
                mmr_tiers=mmr_tiers, funding_provider=funding_provider,
            )
            m_p = evaluate_backtest_metrics(res_p, target_daily, bt_iter, bt_block, ruin_dd)
            phase4_results["walk_forward_oos_by_horizon_and_leverage"][horizon][key] = m_p
            sh = float(m_p.get("sharpe_ratio", -999.0))
            if sh > best_wf_candidate_sharpe and int(m_p.get("trade_count", 0)) >= 10:
                best_wf_candidate_sharpe = sh
                best_wf_candidate_key = f"{horizon}|{key}"

    # 4b. GENUINELY UNTOUCHED 25% Chronological Holdout OOS (ZERO overlap with WF!)
    for horizon in ("4h", "12h", "24h"):
        u_map = untouched_signals_by_horizon.get(horizon, {})
        if not u_map:
            continue
        h_bars = horizon_to_bars(horizon, "1h")
        phase4_results["untouched_holdout_oos_verification"][horizon] = {}
        u_spot_map = {s: _re_gate_for_spot(df_s, spot_cost_model, min_net_ev) for s, df_s in u_map.items()}
        for mtype, lev, allow_s, cparams, smap in (
            ("spot", 1.0, False, spot_cost_params, u_spot_map),
            ("perp", 1.0, True, perp_cost_params, u_map),
            ("perp", 2.0, True, perp_cost_params, u_map),
            ("perp", 3.0, True, perp_cost_params, u_map),
            ("perp", 5.0, True, perp_cost_params, u_map),
        ):
            if lev>1:continue
            lbl = f"{mtype}_{int(lev)}x"
            res_u = run_portfolio_backtest(
                smap,
                BacktestConfig(
                    initial_capital_usdt=50_000.0,
                    market_type=mtype,
                    leverage=lev,
                    horizon_bars=h_bars,
                    allow_short=allow_s,
                    cost_params=cparams,
                ),
                mmr_tiers=mmr_tiers, funding_provider=funding_provider,
            )
            phase4_results["untouched_holdout_oos_verification"][horizon][lbl] = evaluate_backtest_metrics(
                res_u, target_daily, bt_iter, bt_block, ruin_dd
            )

    # Combined per-horizon OOS gate: MUST pass BOTH WF OOS AND Untouched 25% Holdout on same (market, lev)!
    any_passed_combined_gate = False
    for horizon in ("4h", "12h", "24h"):
        wf_h = phase4_results["walk_forward_oos_by_horizon_and_leverage"].get(horizon, {})
        uh_h = phase4_results["untouched_holdout_oos_verification"].get(horizon, {})
        passed_configs = []
        for lbl in ("spot_1x", "perp_1x", "perp_2x", "perp_3x", "perp_5x"):
            wf_ok = wf_h.get(lbl, {}).get("oos_strategy_verdict") == "PASS_BACKTEST_GATE_PAPER_ONLY"
            uh_ok = uh_h.get(lbl, {}).get("oos_strategy_verdict") == "PASS_BACKTEST_GATE_PAPER_ONLY"
            if wf_ok and uh_ok:
                passed_configs.append(lbl)
        h_pass = len(passed_configs) > 0
        if h_pass:
            any_passed_combined_gate = True
        phase4_results["per_horizon_combined_oos_gate"][horizon] = {
            "passed_both_wf_and_untouched_holdout": h_pass,
            "passing_configs": passed_configs,
        }

    # 4c. 200 USDT/Day Capital Scenario Matrix on the Untouched 25% Holdout + WF primary horizon
    # Use the WF-dev-selected primary horizon (`best_wf_candidate_key`, chosen strictly on 0..75% dev WF,
    # NEVER peeking at the 75..100% untouched holdout!), and evaluate capital scenarios on BOTH WF and Untouched Holdout!
    primary_h = best_wf_candidate_key.split("|")[0] if best_wf_candidate_key else "12h"
    primary_wf_map = wf_signals_by_horizon.get(primary_h, wf_signals_by_horizon.get("12h", {}))
    primary_uh_map = untouched_signals_by_horizon.get(primary_h, untouched_signals_by_horizon.get("12h", {}))
    primary_h_bars = horizon_to_bars(primary_h, "1h")
    phase4_results["primary_evaluated_horizon"] = primary_h
    phase4_results["primary_horizon_selection_note"] = (
        "Selected strictly on 0%..75% walk-forward dev partition (zero peek at 75%..100% untouched holdout)."
    )

    primary_wf_spot = {s: _re_gate_for_spot(df_s, spot_cost_model, min_net_ev) for s, df_s in primary_wf_map.items()}
    primary_uh_spot = {s: _re_gate_for_spot(df_s, spot_cost_model, min_net_ev) for s, df_s in primary_uh_map.items()}

    phase4_results["capital_scenario_200_usdt_matrix_untouched_holdout"] = {}
    for cap in cap_scenarios:
        cap_key = f"{int(cap)}_USDT"
        phase4_results["capital_scenario_200_usdt_matrix"][cap_key] = {}
        phase4_results["capital_scenario_200_usdt_matrix_untouched_holdout"][cap_key] = {}
        for mtype, lev, allow_s, cparams, wf_smap, uh_smap in (
            ("spot", 1.0, False, spot_cost_params, primary_wf_spot, primary_uh_spot),
            ("perp", 1.0, True, perp_cost_params, primary_wf_map, primary_uh_map),
            ("perp", 2.0, True, perp_cost_params, primary_wf_map, primary_uh_map),
            ("perp", 3.0, True, perp_cost_params, primary_wf_map, primary_uh_map),
            ("perp", 5.0, True, perp_cost_params, primary_wf_map, primary_uh_map),
        ):
            if lev>1:continue
            lbl = f"{mtype}_{int(lev)}x"
            res_c = run_portfolio_backtest(
                wf_smap,
                BacktestConfig(
                    initial_capital_usdt=cap,
                    market_type=mtype,
                    leverage=lev,
                    horizon_bars=primary_h_bars,
                    allow_short=allow_s,
                    cost_params=cparams,
                ),
                mmr_tiers=mmr_tiers, funding_provider=funding_provider,
            )
            phase4_results["capital_scenario_200_usdt_matrix"][cap_key][lbl] = evaluate_backtest_metrics(
                res_c, target_daily, bt_iter, bt_block, ruin_dd
            )
            if uh_smap:
                res_uh = run_portfolio_backtest(
                    uh_smap,
                    BacktestConfig(
                        initial_capital_usdt=cap,
                        market_type=mtype,
                        leverage=lev,
                        horizon_bars=primary_h_bars,
                        allow_short=allow_s,
                        cost_params=cparams,
                    ),
                    mmr_tiers=mmr_tiers, funding_provider=funding_provider,
                )
                phase4_results["capital_scenario_200_usdt_matrix_untouched_holdout"][cap_key][lbl] = evaluate_backtest_metrics(
                    res_uh, target_daily, bt_iter, bt_block, ruin_dd
                )

    # 4d. High-Leverage Risk Stress Test ONLY (10x, 20x — EXPLICITLY UNAUTHORIZED)
    for lev in stress_levs:
        if lev>1: continue
        res_st = run_portfolio_backtest(
            primary_wf_map,
            BacktestConfig(
                initial_capital_usdt=50_000.0,
                market_type="perp",
                leverage=lev,
                horizon_bars=primary_h_bars,
                allow_short=True,
                is_stress_test_unauthorized=True,
                stress_full_leverage_utilization=True,
                cost_params=perp_cost_params,
            ),
            mmr_tiers=mmr_tiers, funding_provider=funding_provider,
        )
        m_st = evaluate_backtest_metrics(res_st, target_daily, bt_iter, bt_block, ruin_dd)
        m_st["execution_authorized"] = False
        m_st["stress_test_warning"] = "HIGH_LEVERAGE_RISK_STRESS_TEST_ONLY_NEVER_AUTHORIZED"
        if lev == 10.0:
            m_st["stress_note"] = (
                "Because per-trade stop-loss distance is capped at <=8.0% while 10x isolated liquidation "
                "occurs near ~9.55% adverse move, stop-losses typically precede liquidation unless gap-through occurs."
            )
        phase4_results["high_leverage_risk_stress_tests_unauthorized"][f"perp_{int(lev)}x_stress_only"] = m_st

    phase4_results["overall_profitability_verdict"] = {
        "PROFITABILITY_STATUS": "PROFITABILITY_NOT_PROVEN",
        "any_strategy_passed_backtest_oos_gate": any_passed_combined_gate,
        "prospective_paper_evidence_sufficient": False,
        "target_200_usdt_daily_proven": False,
        "best_observed_wf_dev_candidate": best_wf_candidate_key,
        "best_observed_wf_dev_sharpe": round(best_wf_candidate_sharpe, 3) if best_wf_candidate_sharpe > -900 else None,
        "conclusion_summary": (
            "Strictly non-overlapping 0%..75% purged/embargoed walk-forward and 75%..100% untouched holdout "
            "evaluation completed under realistic OKX VIP0 fees, 8h funding, volatility-scaled spreads, "
            "sqrt slippage, 1-bar execution delay, and exact contract-denominated OKX tiered liquidation mechanics. "
            "Profitability remains NOT PROVEN pending sufficient independent prospective paper evidence."
        ),
    }

    (bt_dir / "phase4_backtest_report.json").write_text(
        json.dumps(phase4_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"phase3": phase3_results, "phase4": phase4_results}
