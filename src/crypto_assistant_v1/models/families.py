"""Eight independent quantitative model families and calibrated EV ensemble."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from crypto_assistant_v1.features.engineering import FEATURE_GROUPS, all_feature_columns
from crypto_assistant_v1.models.calibration import ProbabilityCalibrator


def _safe_subset(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    if len(set(cols)) != len(cols) or not df.columns.is_unique:
        raise ValueError("DUPLICATE_FEATURE")
    arr = df.loc[:, cols].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    if np.isinf(arr).any():
        raise ValueError("INFINITE_FEATURE")
    # Preserve NaNs for the trained median imputer or native HistGB missing-value split
    # so single-row live inference matches multi-row batch inference identically.
    return arr


def _make_linear_clf(c_val: float = 0.5) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_val, max_iter=500, random_state=42)),
        ]
    )


def _make_linear_reg(alpha: float = 10.0) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=alpha)),
        ]
    )


@dataclass
class DomainLinearFamily:
    """Independent domain-specific model family (direction prob + expected return)."""

    name: str
    feature_cols: list[str]
    c_val: float = 0.5
    alpha: float = 10.0
    clf: Pipeline = field(init=False)
    reg: Pipeline = field(init=False)
    fallback_p: float = 0.5
    fallback_ret: float = 0.0
    fitted: bool = False

    def __post_init__(self) -> None:
        self.clf = _make_linear_clf(self.c_val)
        self.reg = _make_linear_reg(self.alpha)

    def fit(self, df_X: pd.DataFrame, y_dir: np.ndarray, y_ret: np.ndarray) -> "DomainLinearFamily":
        mask = np.isfinite(y_dir) & np.isfinite(y_ret)
        if int(mask.sum()) < 40 or len(np.unique(y_dir[mask])) < 2:
            self.fallback_p = float(np.nanmean(y_dir)) if np.any(mask) else 0.5
            self.fallback_ret = float(np.nanmean(y_ret)) if np.any(mask) else 0.0
            self.fitted = False
            return self
        X = _safe_subset(df_X.iloc[mask], self.feature_cols)
        self.clf.fit(X, y_dir[mask].astype(int))
        self.reg.fit(X, y_ret[mask].astype(float))
        self.fitted = True
        return self

    def predict(self, df_X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = len(df_X)
        if not self.fitted:
            return np.full(n, self.fallback_p), np.full(n, self.fallback_ret)
        X = _safe_subset(df_X, self.feature_cols)
        p = np.clip(self.clf.predict_proba(X)[:, 1], 0.02, 0.98)
        r = np.clip(self.reg.predict(X), -0.20, 0.20)
        return p, r


@dataclass
class VolatilityRegimeFamily:
    """Family 5: Volatility regime classifier + regime-conditional drift/vol estimator."""

    name: str = "volatility_regime"
    feature_cols: list[str] = field(default_factory=lambda: list(FEATURE_GROUPS["volatility_regime"]))
    regime_stats: dict[str, tuple[float, float]] = field(default_factory=dict)
    clf: Pipeline = field(init=False)
    fitted: bool = False
    fallback_p: float = 0.5
    fallback_ret: float = 0.0

    def __post_init__(self) -> None:
        self.clf = _make_linear_clf(0.3)

    def fit(self, df_X: pd.DataFrame, y_dir: np.ndarray, y_ret: np.ndarray) -> "VolatilityRegimeFamily":
        mask = np.isfinite(y_dir) & np.isfinite(y_ret)
        if int(mask.sum()) < 40 or len(np.unique(y_dir[mask])) < 2:
            self.fallback_p = float(np.nanmean(y_dir)) if np.any(mask) else 0.5
            self.fallback_ret = float(np.nanmean(y_ret)) if np.any(mask) else 0.0
            self.fitted = False
            return self

        sub = df_X.iloc[mask]
        regimes = sub["vol_regime"].fillna("NORMAL_VOL").to_numpy()
        y_d = y_dir[mask]
        y_r = y_ret[mask]
        self.regime_stats = {}
        for rg in ("LOW_VOL", "NORMAL_VOL", "HIGH_VOL", "STRESS_VOL"):
            rm = regimes == rg
            if int(rm.sum()) >= 20:
                self.regime_stats[rg] = (float(np.mean(y_d[rm])), float(np.mean(y_r[rm])))
            else:
                self.regime_stats[rg] = (float(np.mean(y_d)), float(np.mean(y_r)))

        X = _safe_subset(sub, self.feature_cols)
        self.clf.fit(X, y_d.astype(int))
        self.fitted = True
        return self

    def predict(self, df_X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = len(df_X)
        if not self.fitted:
            return np.full(n, self.fallback_p), np.full(n, self.fallback_ret)
        X = _safe_subset(df_X, self.feature_cols)
        p_lin = self.clf.predict_proba(X)[:, 1]
        regimes = df_X["vol_regime"].fillna("NORMAL_VOL").to_numpy()
        p_rg = np.array([self.regime_stats.get(rg, (0.5, 0.0))[0] for rg in regimes])
        r_rg = np.array([self.regime_stats.get(rg, (0.5, 0.0))[1] for rg in regimes])
        p = np.clip(0.5 * p_lin + 0.5 * p_rg, 0.02, 0.98)
        return p, r_rg


@dataclass
class GradientBoostedMLFamily:
    """Family 7: Histogram Gradient-Boosted Trees predicting direction, return dist, barriers, MFE/MAE."""

    name: str = "gradient_boosted_ml"
    feature_cols: list[str] = field(default_factory=all_feature_columns)
    random_state: int = 42
    dir_clf: HistGradientBoostingClassifier = field(init=False)
    touch_up_clf: HistGradientBoostingClassifier = field(init=False)
    touch_dn_clf: HistGradientBoostingClassifier = field(init=False)
    long_tp_clf: HistGradientBoostingClassifier = field(init=False)
    short_tp_clf: HistGradientBoostingClassifier = field(init=False)
    ret_reg: HistGradientBoostingRegressor = field(init=False)
    ret_q10_reg: HistGradientBoostingRegressor = field(init=False)
    ret_q50_reg: HistGradientBoostingRegressor = field(init=False)
    ret_q90_reg: HistGradientBoostingRegressor = field(init=False)
    mfe_reg: HistGradientBoostingRegressor = field(init=False)
    mae_reg: HistGradientBoostingRegressor = field(init=False)
    long_bar_ret_reg: HistGradientBoostingRegressor = field(init=False)
    short_bar_ret_reg: HistGradientBoostingRegressor = field(init=False)
    fitted_flags: dict[str, bool] = field(default_factory=dict)
    fallbacks: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        common_clf = dict(
            max_depth=4,
            max_iter=120,
            learning_rate=0.04,
            min_samples_leaf=30,
            l2_regularization=5.0,
            random_state=self.random_state,
        )
        common_reg = dict(
            max_depth=4,
            max_iter=120,
            learning_rate=0.04,
            min_samples_leaf=30,
            l2_regularization=5.0,
            random_state=self.random_state,
        )
        self.dir_clf = HistGradientBoostingClassifier(**common_clf)
        self.touch_up_clf = HistGradientBoostingClassifier(**common_clf)
        self.touch_dn_clf = HistGradientBoostingClassifier(**common_clf)
        self.long_tp_clf = HistGradientBoostingClassifier(**common_clf)
        self.short_tp_clf = HistGradientBoostingClassifier(**common_clf)
        self.ret_reg = HistGradientBoostingRegressor(loss="squared_error", **common_reg)
        self.ret_q10_reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **common_reg)
        self.ret_q50_reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **common_reg)
        self.ret_q90_reg = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **common_reg)
        self.mfe_reg = HistGradientBoostingRegressor(loss="squared_error", **common_reg)
        self.mae_reg = HistGradientBoostingRegressor(loss="squared_error", **common_reg)
        self.long_bar_ret_reg = HistGradientBoostingRegressor(loss="squared_error", **common_reg)
        self.short_bar_ret_reg = HistGradientBoostingRegressor(loss="squared_error", **common_reg)

    def _fit_clf(self, key: str, model: HistGradientBoostingClassifier, X: np.ndarray, y: np.ndarray) -> None:
        mask = np.isfinite(y)
        if not hasattr(self, "_empty_train_cols_by_head"):
            self._empty_train_cols_by_head: dict[str, np.ndarray] = {}
        if int(mask.sum()) >= 60 and len(np.unique(y[mask])) == 2:
            Xm = X[mask]
            empty_c = np.all(~np.isfinite(Xm), axis=0)
            self._empty_train_cols_by_head[key] = empty_c
            if np.any(empty_c):
                Xm = Xm.copy()
                Xm[:, empty_c] = 0.0
            model.fit(Xm, y[mask].astype(int))
            self.fitted_flags[key] = True
            self.fallbacks[key] = float(np.mean(y[mask]))
        else:
            self.fitted_flags[key] = False
            self.fallbacks[key] = float(np.nanmean(y)) if np.any(mask) else 0.5

    def _fit_reg(self, key: str, model: HistGradientBoostingRegressor, X: np.ndarray, y: np.ndarray) -> None:
        mask = np.isfinite(y)
        if not hasattr(self, "_empty_train_cols_by_head"):
            self._empty_train_cols_by_head = {}
        if int(mask.sum()) >= 60:
            Xm = X[mask]
            empty_c = np.all(~np.isfinite(Xm), axis=0)
            self._empty_train_cols_by_head[key] = empty_c
            if np.any(empty_c):
                Xm = Xm.copy()
                Xm[:, empty_c] = 0.0
            model.fit(Xm, y[mask].astype(float))
            self.fitted_flags[key] = True
            self.fallbacks[key] = float(np.mean(y[mask]))
        else:
            self.fitted_flags[key] = False
            self.fallbacks[key] = float(np.nanmean(y)) if np.any(mask) else 0.0

    def fit(self, df_X: pd.DataFrame, targets: pd.DataFrame) -> "GradientBoostedMLFamily":
        X = _safe_subset(df_X, self.feature_cols)
        self._fit_clf("dir", self.dir_clf, X, targets["y_dir"].to_numpy())
        self._fit_clf("touch_up", self.touch_up_clf, X, targets["y_touch_upper"].to_numpy())
        self._fit_clf("touch_dn", self.touch_dn_clf, X, targets["y_touch_lower"].to_numpy())
        self._fit_clf("long_tp", self.long_tp_clf, X, targets["y_long_tp_before_sl"].to_numpy())
        self._fit_clf("short_tp", self.short_tp_clf, X, targets["y_short_tp_before_sl"].to_numpy())
        self._fit_reg("ret", self.ret_reg, X, targets["fwd_ret_exec"].to_numpy())
        self._fit_reg("q10", self.ret_q10_reg, X, targets["fwd_ret_exec"].to_numpy())
        self._fit_reg("q50", self.ret_q50_reg, X, targets["fwd_ret_exec"].to_numpy())
        self._fit_reg("q90", self.ret_q90_reg, X, targets["fwd_ret_exec"].to_numpy())
        self._fit_reg("mfe", self.mfe_reg, X, targets["mfe_long"].to_numpy())
        self._fit_reg("mae", self.mae_reg, X, targets["mae_long"].to_numpy())
        self._fit_reg("long_bar_ret", self.long_bar_ret_reg, X, targets["long_barrier_ret"].to_numpy())
        self._fit_reg("short_bar_ret", self.short_bar_ret_reg, X, targets["short_barrier_ret"].to_numpy())
        return self

    def _pred_clf(self, key: str, model: HistGradientBoostingClassifier, X: np.ndarray) -> np.ndarray:
        if not self.fitted_flags.get(key, False):
            return np.full(len(X), self.fallbacks.get(key, 0.5))
        empty_c = (getattr(self, "_empty_train_cols_by_head", None) or {}).get(key)
        Xp = X
        if empty_c is not None and np.any(empty_c):
            Xp = X.copy()
            Xp[:, empty_c] = 0.0
        return np.clip(model.predict_proba(Xp)[:, 1], 0.02, 0.98)

    def _pred_reg(self, key: str, model: HistGradientBoostingRegressor, X: np.ndarray) -> np.ndarray:
        if not self.fitted_flags.get(key, False):
            return np.full(len(X), self.fallbacks.get(key, 0.0))
        empty_c = (getattr(self, "_empty_train_cols_by_head", None) or {}).get(key)
        Xp = X
        if empty_c is not None and np.any(empty_c):
            Xp = X.copy()
            Xp[:, empty_c] = 0.0
        return model.predict(Xp)

    def predict_all(self, df_X: pd.DataFrame) -> dict[str, np.ndarray]:
        X = _safe_subset(df_X, self.feature_cols)
        q10 = self._pred_reg("q10", self.ret_q10_reg, X)
        q50 = self._pred_reg("q50", self.ret_q50_reg, X)
        q90 = self._pred_reg("q90", self.ret_q90_reg, X)
        # Enforce non-crossing quantiles cleanly
        q_lo = np.minimum(q10, q50)
        q_hi = np.maximum(q90, q50)
        return {
            "p_dir": self._pred_clf("dir", self.dir_clf, X),
            "p_touch_upper": self._pred_clf("touch_up", self.touch_up_clf, X),
            "p_touch_lower": self._pred_clf("touch_dn", self.touch_dn_clf, X),
            "p_long_tp_before_sl": self._pred_clf("long_tp", self.long_tp_clf, X),
            "p_short_tp_before_sl": self._pred_clf("short_tp", self.short_tp_clf, X),
            "exp_ret": np.clip(self._pred_reg("ret", self.ret_reg, X), -0.25, 0.25),
            "ret_q10": q_lo,
            "ret_q50": q50,
            "ret_q90": q_hi,
            "exp_mfe_long": np.clip(self._pred_reg("mfe", self.mfe_reg, X), 0.0, 0.50),
            "exp_mae_long": np.clip(self._pred_reg("mae", self.mae_reg, X), -0.50, 0.0),
            "exp_long_barrier_ret": np.clip(self._pred_reg("long_bar_ret", self.long_bar_ret_reg, X), -0.25, 0.25),
            "exp_short_barrier_ret": np.clip(self._pred_reg("short_bar_ret", self.short_bar_ret_reg, X), -0.25, 0.25),
        }


def build_base_families(random_state: int = 42) -> dict[str, Any]:
    """Instantiate the 7 independent base quantitative model families."""
    return {
        "momentum_trend": DomainLinearFamily("momentum_trend", list(FEATURE_GROUPS["momentum_trend"]), c_val=0.3),
        "mean_reversion": DomainLinearFamily("mean_reversion", list(FEATURE_GROUPS["mean_reversion"]), c_val=0.3),
        "breakout_retest": DomainLinearFamily("breakout_retest", list(FEATURE_GROUPS["breakout_retest"]), c_val=0.3),
        "orderflow_liquidity": DomainLinearFamily(
            "orderflow_liquidity", list(FEATURE_GROUPS["orderflow_liquidity"]), c_val=0.3
        ),
        "volatility_regime": VolatilityRegimeFamily(),
        "funding_basis_oi": DomainLinearFamily(
            "funding_basis_oi", list(FEATURE_GROUPS["funding_basis_oi"]), c_val=0.3
        ),
        "gradient_boosted_ml": GradientBoostedMLFamily(random_state=random_state),
    }


@dataclass
class CalibratedEnsembleModel:
    """Family 8: Out-of-fold meta-ensemble with purged monotonic Platt calibration & probability-consistent EV gating."""

    family_names: list[str]
    meta_clf: LogisticRegression = field(init=False)
    dir_calibrator: ProbabilityCalibrator = field(init=False)
    touch_upper_calibrator: ProbabilityCalibrator = field(init=False)
    touch_lower_calibrator: ProbabilityCalibrator = field(init=False)
    long_tp_calibrator: ProbabilityCalibrator = field(init=False)
    short_tp_calibrator: ProbabilityCalibrator = field(init=False)
    fitted: bool = False
    fallback_p: float = 0.5

    def __post_init__(self) -> None:
        self.meta_clf = LogisticRegression(C=0.25, max_iter=500, random_state=42)
        self.dir_calibrator = ProbabilityCalibrator(method="platt")
        self.touch_upper_calibrator = ProbabilityCalibrator(method="platt")
        self.touch_lower_calibrator = ProbabilityCalibrator(method="platt")
        self.long_tp_calibrator = ProbabilityCalibrator(method="platt")
        self.short_tp_calibrator = ProbabilityCalibrator(method="platt")

    def fit_on_validation(
        self,
        val_family_probs: dict[str, np.ndarray],
        val_gb_preds: dict[str, np.ndarray],
        val_targets: pd.DataFrame,
        purge_bars: int = 24,
    ) -> "CalibratedEnsembleModel":
        """Fit meta-combiner and monotonic probability calibrators strictly on purged chronological validation split."""
        y_dir = val_targets["y_dir"].to_numpy()
        y_tu = val_targets["y_touch_upper"].to_numpy()
        y_tl = val_targets["y_touch_lower"].to_numpy()
        y_ltp = val_targets["y_long_tp_before_sl"].to_numpy()
        y_stp = val_targets["y_short_tp_before_sl"].to_numpy()

        mat = np.column_stack([np.clip(val_family_probs[k], 0.02, 0.98) for k in self.family_names])
        logits = np.log(mat / (1.0 - mat))

        mask = np.isfinite(y_dir) & np.all(np.isfinite(logits), axis=1)
        valid_idx = np.where(mask)[0]
        self.fallback_p = float(np.mean(y_dir[valid_idx])) if len(valid_idx) > 0 else 0.5

        # Strictly purged split inside validation: meta_idx [0..split) -> purge gap -> cal_idx [split+purge..)
        # NEVER fall back to in-sample calibration!
        purge_eff = max(1, int(purge_bars))
        if len(valid_idx) >= 60 + purge_eff:
            usable = len(valid_idx) - purge_eff
            split = max(30, int(usable * 0.55))
            meta_idx = valid_idx[:split]
            cal_idx = valid_idx[split + purge_eff :]
            if (
                len(meta_idx) >= 30
                and len(cal_idx) >= 30
                and len(np.unique(y_dir[meta_idx])) == 2
                and len(np.unique(y_dir[cal_idx])) == 2
            ):
                self.meta_clf.fit(logits[meta_idx], y_dir[meta_idx].astype(int))
                raw_cal = self.meta_clf.predict_proba(logits[cal_idx])[:, 1]
                self.dir_calibrator.fit(raw_cal, y_dir[cal_idx])
                self.fitted = True
            else:
                self.fitted = False
        else:
            self.fitted = False

        # Calibrate ALL barrier probabilities strictly out-of-sample on validation split
        self.touch_upper_calibrator.fit(val_gb_preds["p_touch_upper"], y_tu)
        self.touch_lower_calibrator.fit(val_gb_preds["p_touch_lower"], y_tl)
        self.long_tp_calibrator.fit(val_gb_preds["p_long_tp_before_sl"], y_ltp)
        self.short_tp_calibrator.fit(val_gb_preds["p_short_tp_before_sl"], y_stp)
        return self

    def predict_and_decide(
        self,
        family_probs: dict[str, np.ndarray],
        gb_preds: dict[str, np.ndarray],
        tp_dist: np.ndarray,
        sl_dist: np.ndarray,
        round_trip_cost_rate: float | np.ndarray,
        expected_funding_rate_long: np.ndarray,
        min_net_ev: float = 0.0010,
        min_prob_edge: float = 0.53,
        *,
        enforce_phase18_guards: bool = True,
    ) -> pd.DataFrame:
        """Produce calibrated probabilities, probability-consistent post-cost EV, and LONG / SHORT / NO_ACTION."""
        for name, values in [*family_probs.items(), *gb_preds.items()]:
            v = np.asarray(values, dtype=float)
            if v.ndim != 1 or not np.isfinite(v).all():
                raise ValueError("NONFINITE_PREDICTION")
            if (name in family_probs or name.startswith("p_")) and ((v < 0) | (v > 1)).any():
                raise ValueError("INVALID_PROBABILITY")
        mat = np.column_stack([np.clip(family_probs[k], 0.02, 0.98) for k in self.family_names])
        logits = np.log(mat / (1.0 - mat))
        n = len(mat)
        for value in [*gb_preds.values(), tp_dist, sl_dist, round_trip_cost_rate, expected_funding_rate_long]:
            arr = np.asarray(value, dtype=float)
            if arr.shape not in ((), (n,)) or not np.isfinite(arr).all():
                raise ValueError("INVALID_SHAPE_OR_VALUE")
        if not (0 <= min_net_ev < 1 and 0.5 <= min_prob_edge <= 1) or np.any(np.asarray(round_trip_cost_rate) < 0):
            raise ValueError("INVALID_GATE")
        if np.any(np.asarray(tp_dist) <= 0) or np.any(np.asarray(sl_dist) <= 0):
            raise ValueError("BRACKET")

        raw_p = None
        if self.fitted:
            raw_p = self.meta_clf.predict_proba(logits)[:, 1]
            p_dir_cal = self.dir_calibrator.transform(raw_p)
        else:
            p_dir_cal = np.full(n, self.fallback_p)

        p_tu_cal = self.touch_upper_calibrator.transform(gb_preds["p_touch_upper"])
        p_tl_cal = self.touch_lower_calibrator.transform(gb_preds["p_touch_lower"])
        p_ltp_cal = self.long_tp_calibrator.transform(gb_preds["p_long_tp_before_sl"])
        p_stp_cal = self.short_tp_calibrator.transform(gb_preds["p_short_tp_before_sl"])

        # Frozen V1 heuristic EV combination (compatibility with pure barrier payoffs is audited separately).
        exp_ret = gb_preds["exp_ret"]
        gross_ev_long_bar = gb_preds.get("exp_long_barrier_ret", exp_ret)
        gross_ev_short_bar = gb_preds.get("exp_short_barrier_ret", -exp_ret)

        # Calibrated probability-implied barrier edge (using symmetric touch/TP tilt vs SL scale)
        cal_edge_long = (p_dir_cal - 0.5) * (tp_dist + sl_dist) + 0.5 * (p_ltp_cal - p_stp_cal) * sl_dist
        cal_edge_short = -cal_edge_long

        reg_ev_long = 0.5 * gross_ev_long_bar + 0.5 * exp_ret
        reg_ev_short = 0.5 * gross_ev_short_bar + 0.5 * (-exp_ret)

        gross_ev_long = 0.5 * reg_ev_long + 0.5 * cal_edge_long
        gross_ev_short = 0.5 * reg_ev_short + 0.5 * cal_edge_short

        rt_cost = np.asarray(round_trip_cost_rate, dtype=np.float64)
        net_ev_long = gross_ev_long - rt_cost - expected_funding_rate_long
        net_ev_short = gross_ev_short - rt_cost + expected_funding_rate_long

        for v in (p_dir_cal, p_tu_cal, p_tl_cal, p_ltp_cal, p_stp_cal):
            if not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
                raise ValueError("INVALID_CALIBRATED_PROBABILITY")
        if not np.isfinite([net_ev_long, net_ev_short]).all():
            raise ValueError("NONFINITE_EV")

        actions = np.full(n, "NO_ACTION", dtype=object)
        incumbent_actions = np.full(n, "NO_ACTION", dtype=object)
        best_side = np.where(net_ev_short > net_ev_long, "SHORT", "LONG")
        chosen_prob = np.where(best_side == "SHORT", 1.0 - p_dir_cal, p_dir_cal)
        chosen_ev = np.where(best_side == "SHORT", net_ev_short, net_ev_long)

        # Require agreement between calibrated direction, positive post-cost EV, and regressor direction
        long_mask_raw = (
            (net_ev_long >= min_net_ev)
            & (net_ev_long > net_ev_short)
            & (p_dir_cal >= min_prob_edge)
            & (reg_ev_long > 0.0)
        )
        short_mask_raw = (
            (net_ev_short >= min_net_ev)
            & (net_ev_short > net_ev_long)
            & ((1.0 - p_dir_cal) >= min_prob_edge)
            & (reg_ev_short > 0.0)
        )
        incumbent_actions[long_mask_raw] = "LONG"
        incumbent_actions[short_mask_raw] = "SHORT"

        long_mask = long_mask_raw.copy()
        short_mask = short_mask_raw.copy()
        calibration_review = bool(
            self.dir_calibrator.method == "platt" and self.dir_calibrator.platt_slope in (None, 0.0)
        )
        payoff_review = np.where(best_side == "LONG", gross_ev_long, gross_ev_short) > tp_dist
        if enforce_phase18_guards:
            if not self.fitted or calibration_review:
                long_mask[:] = False
                short_mask[:] = False
            long_mask &= ~payoff_review
            short_mask &= ~payoff_review

        actions[long_mask] = "LONG"
        chosen_prob[long_mask] = p_dir_cal[long_mask]
        chosen_ev[long_mask] = net_ev_long[long_mask]

        actions[short_mask] = "SHORT"
        chosen_prob[short_mask] = 1.0 - p_dir_cal[short_mask]
        chosen_ev[short_mask] = net_ev_short[short_mask]

        return pd.DataFrame(
            {
                "calibration_review": calibration_review,
                "raw_direction_probability": raw_p if raw_p is not None else np.full(n, np.nan),
                "expected_long_barrier_return": gross_ev_long_bar,
                "expected_short_barrier_return": gross_ev_short_bar,
                "probability_edge_component": cal_edge_long,
                "payoff_review": payoff_review,
                "gross_ev_long": gross_ev_long,
                "gross_ev_short": gross_ev_short,
                "expected_funding_long": expected_funding_rate_long,
                "p_up_calibrated": p_dir_cal,
                "p_touch_upper": p_tu_cal,
                "p_touch_lower": p_tl_cal,
                "p_long_tp_before_sl_cal": p_ltp_cal,
                "p_short_tp_before_sl_cal": p_stp_cal,
                "exp_ret_raw": exp_ret,
                "ret_q10": gb_preds["ret_q10"],
                "ret_q50": gb_preds["ret_q50"],
                "ret_q90": gb_preds["ret_q90"],
                "exp_mfe_long": gb_preds["exp_mfe_long"],
                "exp_mae_long": gb_preds["exp_mae_long"],
                "net_ev_long": net_ev_long,
                "net_ev_short": net_ev_short,
                "incumbent_unfiltered_action": incumbent_actions,
                "action": actions,
                "decision_best_side": best_side,
                "decision_calibrated_prob": chosen_prob,
                "decision_net_ev": chosen_ev,
            }
        )
