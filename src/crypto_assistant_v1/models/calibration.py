"""Out-of-fold probability calibration (monotonic non-negative slope Platt & Isotonic) and reliability diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate calibration quality: Brier, BSS, log-loss, ECE, ROC-AUC, and reliability bins."""
    if not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)) or not np.isin(y_true, [0, 1]).all():
        raise ValueError("INVALID_CALIBRATION_SAMPLE")
    mask = np.isfinite(y_true) & np.isfinite(probs)
    y = y_true[mask].astype(int)
    p = np.clip(probs[mask].astype(float), 1e-6, 1.0 - 1e-6)
    n = int(len(y))
    if n < 20 or len(np.unique(y)) < 2:
        return {
            "n_samples": n,
            "valid": False,
            "ece": None,
            "brier_score": None,
            "brier_skill_score": None,
            "log_loss": None,
            "roc_auc": None,
            "directional_accuracy": None,
            "reliability_bins": [],
        }

    base_rate = float(np.mean(y))
    brier = float(brier_score_loss(y, p))
    brier_clim = float(np.mean((y - base_rate) ** 2))
    bss = 1.0 - (brier / brier_clim) if brier_clim > 1e-12 else 0.0
    ll = float(log_loss(y, p))
    auc = float(roc_auc_score(y, p))
    acc = float(np.mean((p >= 0.5).astype(int) == y))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_report: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        cnt = int(np.sum(in_bin))
        if cnt == 0:
            continue
        mean_p = float(np.mean(p[in_bin]))
        emp_freq = float(np.mean(y[in_bin]))
        ece += (cnt / n) * abs(mean_p - emp_freq)
        bins_report.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": cnt,
                "mean_predicted_prob": round(mean_p, 4),
                "empirical_freq": round(emp_freq, 4),
                "abs_gap": round(abs(mean_p - emp_freq), 4),
            }
        )

    return {
        "n_samples": n,
        "valid": True,
        "base_rate": round(base_rate, 4),
        "directional_accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "brier_score": round(brier, 5),
        "brier_skill_score": round(bss, 5),
        "log_loss": round(ll, 5),
        "ece": round(float(ece), 5),
        "reliability_bins": bins_report,
    }


class ProbabilityCalibrator:
    """Monotonic out-of-sample probability calibrator (non-negative slope Platt scaling or Isotonic).

    Platt scaling enforces `slope >= 0.0` via bounded L-BFGS-B optimization of L2-regularized
    binary log-loss so calibration NEVER inverts the base model's probability ranking.
    When validation discrimination is non-positive, slope converges to 0.0 (graceful shrinkage
    to validation base rate).
    """

    def __init__(self, method: str = "platt", l2_reg: float = 1e-2) -> None:
        if method not in ("platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.l2_reg = float(l2_reg)
        self.platt_slope: float | None = None
        self.platt_intercept: float | None = None
        self._iso: IsotonicRegression | None = None
        self._fallback_rate: float = 0.5

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        mask = np.isfinite(raw_probs) & np.isfinite(y_true)
        p = np.clip(raw_probs[mask].astype(float), 1e-5, 1.0 - 1e-5)
        y = y_true[mask].astype(float)
        if len(y) < 30 or len(np.unique(y)) < 2:
            self._fallback_rate = float(np.mean(y)) if len(y) > 0 else 0.5
            self.platt_slope = None
            self.platt_intercept = None
            self._iso = None
            return self

        if self.method == "platt":
            logits = np.log(p / (1.0 - p))
            base_rate = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
            init_b = float(np.log(base_rate / (1.0 - base_rate)))
            l2 = self.l2_reg

            def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
                a, b = float(params[0]), float(params[1])
                z = a * logits + b
                pred = expit(z)
                eps = 1e-12
                nll = -np.mean(y * np.log(pred + eps) + (1.0 - y) * np.log(1.0 - pred + eps))
                reg = 0.5 * l2 * (a ** 2)
                diff = (pred - y) / len(y)
                ga = float(np.dot(diff, logits)) + l2 * a
                gb = float(np.sum(diff))
                return float(nll + reg), np.array([ga, gb], dtype=np.float64)

            res = minimize(
                _obj,
                x0=np.array([0.5, init_b], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, 10.0), (-10.0, 10.0)],
            )
            self.optimizer_evidence = dict(
                success=bool(res.success),
                status=int(res.status),
                iterations=int(res.nit),
                loss=float(res.fun),
            )
            if not res.success or not np.isfinite(res.x).all():
                raise ValueError("PLATT_FIT_UNVERIFIED")
            self.platt_slope = float(max(0.0, res.x[0]))
            self.platt_intercept = float(res.x[1])
        else:
            iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip", increasing=True)
            iso.fit(p, y)
            self._iso = iso
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(raw_probs, dtype=float), 1e-5, 1.0 - 1e-5)
        if self.method == "platt" and self.platt_slope is not None and self.platt_intercept is not None:
            logits = np.log(p / (1.0 - p))
            z = self.platt_slope * logits + self.platt_intercept
            return np.clip(expit(z), 0.01, 0.99)
        if self.method == "isotonic" and self._iso is not None:
            return np.clip(self._iso.predict(p), 0.01, 0.99)
        return np.full_like(p, self._fallback_rate, dtype=float)
