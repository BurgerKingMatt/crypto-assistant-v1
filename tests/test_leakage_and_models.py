"""Tests for strict causal feature engineering (zero look-ahead), conservative barrier labeling, and 8 model families."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_assistant_v1.features.engineering import all_feature_columns, build_causal_feature_frame
from crypto_assistant_v1.models.calibration import ProbabilityCalibrator, compute_calibration_metrics
from crypto_assistant_v1.models.families import (
    CalibratedEnsembleModel,
    GradientBoostedMLFamily,
    build_base_families,
)
from crypto_assistant_v1.models.targets import build_horizon_targets


def _synthetic_ohlcv(n: int = 450, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    rets = rng.normal(0.0002, 0.008, size=n)
    close = 50_000.0 * np.exp(np.cumsum(rets))
    open_px = np.roll(close, 1)
    open_px[0] = 50_000.0
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.001, 0.01, size=n))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.001, 0.01, size=n))
    vol = rng.uniform(100.0, 1000.0, size=n)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "ts_ms": (ts.astype("int64") // 10**6).to_numpy(),
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "vol_quote": vol * close,
        }
    )


def test_zero_lookahead_leakage_mutation_invariance() -> None:
    """Mutating ALL future bars > cutoff MUST leave ALL features <= cutoff bit-for-bit identical."""
    df = _synthetic_ohlcv(400)
    f_orig = build_causal_feature_frame(df, timeframe="1h")

    cutoff = 250
    df_mut = df.copy()
    df_mut.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 5.0
    df_mut.loc[cutoff + 1 :, ["volume", "vol_quote"]] *= 20.0
    f_mut = build_causal_feature_frame(df_mut, timeframe="1h")

    feat_cols = all_feature_columns()
    for col in feat_cols:
        a = f_orig.loc[:cutoff, col].to_numpy(dtype=np.float64)
        b = f_mut.loc[:cutoff, col].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"Look-ahead leak in {col}!")


def test_zero_lookahead_15m_with_1h_oi_basis_and_5m_taker_feeds() -> None:
    """CRITICAL regression test (Auditor A Finding #1): 15m features MUST NOT leak future 1h OI/basis or 5m taker."""
    rng = np.random.default_rng(11)
    n_15m = 320  # 80 hours
    ts_15m = pd.date_range("2026-01-01", periods=n_15m, freq="15min", tz="UTC")
    close = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.003, size=n_15m)))
    df_p15 = pd.DataFrame(
        {
            "timestamp": ts_15m,
            "open": close,
            "high": close * 1.003,
            "low": close * 0.997,
            "close": close,
            "volume": rng.uniform(100, 500, size=n_15m),
            "vol_quote": rng.uniform(5e6, 2e7, size=n_15m),
        }
    )
    df_s15 = df_p15.copy()
    df_s15["close"] = close * 0.9995

    ts_1h = pd.date_range("2026-01-01", periods=80, freq="1h", tz="UTC")
    oi_1h = pd.DataFrame(
        {"timestamp": ts_1h, "oi_usd": rng.uniform(1e9, 1.2e9, size=80), "oi_ccy": rng.uniform(2e4, 2.4e4, size=80)}
    )
    basis_1h = pd.DataFrame(
        {"timestamp": ts_1h, "perp_spot_basis_bps": rng.normal(0, 5, size=80), "mark_index_div_bps": rng.normal(0, 2, size=80)}
    )
    ts_5m = pd.date_range("2026-01-01", periods=n_15m * 3, freq="5min", tz="UTC")
    taker_5m = pd.DataFrame(
        {
            "timestamp": ts_5m,
            "perp_taker_buy": rng.uniform(1e5, 5e5, size=len(ts_5m)),
            "perp_taker_sell": rng.uniform(1e5, 5e5, size=len(ts_5m)),
        }
    )

    f_orig = build_causal_feature_frame(
        ohlcv_perp=df_p15,
        ohlcv_spot=df_s15,
        basis_df=basis_1h,
        oi_df=oi_1h,
        perp_taker_df=taker_5m,
        timeframe="15m",
    )

    # Cutoff at bar 201 (which is :15 within hour 50, i.e. bar closes at H:30 BEFORE hour 50 closes at H+1:00!)
    cutoff = 201
    cutoff_close = ts_15m[cutoff] + pd.Timedelta(minutes=15)

    # Mutate ALL 1h bars whose close is strictly AFTER cutoff_close (including hour 50 which closes at H+1:00!)
    oi_mut = oi_1h.copy()
    oi_mut.loc[oi_mut["timestamp"] + pd.Timedelta(hours=1) > cutoff_close, ["oi_usd", "oi_ccy"]] *= 50.0
    basis_mut = basis_1h.copy()
    basis_mut.loc[basis_mut["timestamp"] + pd.Timedelta(hours=1) > cutoff_close, ["perp_spot_basis_bps", "mark_index_div_bps"]] += 999.0
    taker_mut = taker_5m.copy()
    taker_mut.loc[taker_mut["timestamp"] + pd.Timedelta(minutes=5) > cutoff_close, ["perp_taker_buy", "perp_taker_sell"]] *= 50.0
    df_p15_mut = df_p15.copy()
    df_p15_mut.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 4.0
    df_s15_mut = df_s15.copy()
    df_s15_mut.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 4.0

    f_mut = build_causal_feature_frame(
        ohlcv_perp=df_p15_mut,
        ohlcv_spot=df_s15_mut,
        basis_df=basis_mut,
        oi_df=oi_mut,
        perp_taker_df=taker_mut,
        timeframe="15m",
    )

    for col in all_feature_columns():
        a = f_orig.loc[:cutoff, col].to_numpy(dtype=np.float64)
        b = f_mut.loc[:cutoff, col].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True, err_msg=f"15m look-ahead leak in {col}!")


def test_monotonic_platt_calibrator_never_inverts_probabilities() -> None:
    """Regression test (Auditor A Finding #4): Platt slope MUST be >= 0 even on anti-correlated validation."""
    raw = np.linspace(0.1, 0.9, 200)
    y_anti = (raw < 0.5).astype(int)  # Deliberately inverted labels
    cal = ProbabilityCalibrator(method="platt").fit(raw, y_anti)
    assert cal.platt_slope is not None and cal.platt_slope >= 0.0
    out = cal.transform(raw)
    # Output must be non-decreasing in raw probability
    assert np.all(np.diff(out) >= -1e-12)


def test_conservative_intrabar_barrier_tie_break() -> None:
    """When BOTH TP and SL are touched inside the SAME bar, STOP MUST trigger first (y_tp_before_sl = 0)."""
    df = _synthetic_ohlcv(60)
    df["atr_pct_14"] = 0.01
    # Bar 21 is entry bar (signal at bar 20): open=100, high=130 (hits TP), low=70 (hits SL) in the same bar!
    df.loc[20, "close"] = 100.0
    df.loc[21, ["open", "high", "low", "close"]] = [100.0, 130.0, 70.0, 105.0]
    targets = build_horizon_targets(df, horizon="4h", timeframe="1h")
    assert targets.loc[20, "y_long_tp_before_sl"] == 0.0
    assert targets.loc[20, "y_short_tp_before_sl"] == 0.0
    assert targets.loc[20, "y_touch_upper"] == 1.0
    assert targets.loc[20, "y_touch_lower"] == 1.0


def test_eight_independent_model_families_and_calibration() -> None:
    df = _synthetic_ohlcv(520)
    feat = build_causal_feature_frame(df, timeframe="1h")
    targets = build_horizon_targets(feat, horizon="4h", timeframe="1h")

    tr = slice(120, 320)
    va = slice(345, 420)
    te = slice(445, 500)

    families = build_base_families(random_state=42)
    assert len(families) == 7  # 7 base families + 8th CalibratedEnsembleModel

    val_p, te_p = {}, {}
    val_gb, te_gb = {}, {}
    for name, m in families.items():
        if isinstance(m, GradientBoostedMLFamily):
            m.fit(feat.iloc[tr], targets.iloc[tr])
            val_gb = m.predict_all(feat.iloc[va])
            te_gb = m.predict_all(feat.iloc[te])
            val_p[name] = val_gb["p_dir"]
            te_p[name] = te_gb["p_dir"]
        else:
            m.fit(feat.iloc[tr], targets.iloc[tr]["y_dir"].to_numpy(), targets.iloc[tr]["fwd_ret_exec"].to_numpy())
            val_p[name], _ = m.predict(feat.iloc[va])
            te_p[name], _ = m.predict(feat.iloc[te])

    ens = CalibratedEnsembleModel(family_names=list(families.keys()))
    ens.fit_on_validation(val_p, val_gb, targets.iloc[va])
    out = ens.predict_and_decide(
        family_probs=te_p,
        gb_preds=te_gb,
        tp_dist=targets.iloc[te]["tp_dist"].to_numpy(),
        sl_dist=targets.iloc[te]["sl_dist"].to_numpy(),
        round_trip_cost_rate=0.0014,
        expected_funding_rate_long=np.zeros(len(feat.iloc[te])),
    )
    assert set(out["action"].unique()).issubset({"LONG", "SHORT", "NO_ACTION"})
    assert np.all((out["p_up_calibrated"] > 0.0) & (out["p_up_calibrated"] < 1.0))

    cal = ProbabilityCalibrator(method="platt").fit(out["p_up_calibrated"].to_numpy(), targets.iloc[te]["y_dir"].to_numpy())
    cal_p = cal.transform(out["p_up_calibrated"].to_numpy())
    cm = compute_calibration_metrics(targets.iloc[te]["y_dir"].to_numpy(), cal_p)
    assert cm["valid"] is True
    assert 0.0 <= cm["ece"] <= 1.0
