"""Strict evidence and risk gates preventing unverified, NaN-bypassed, or uncalibrated alerts."""

from __future__ import annotations

import math
from typing import Any


def evaluate_notification_gate(
    prediction: dict[str, Any],
    oos_backtest_passed: bool,
    min_calibrated_prob: float = 0.56,
    min_net_ev: float = 0.0015,
    max_allowed_ece: float = 0.06,
    min_calibration_samples: int = 50,
    require_oos_gate: bool = True,
    ledger_integrity_status: str = "PASS",
) -> dict[str, Any]:
    """Decide whether a prospective paper signal passes all evidence, finiteness, and risk gates."""
    reasons: list[str] = []

    if ledger_integrity_status != "PASS":
        reasons.append(f"ledger_integrity_not_PASS ({ledger_integrity_status})")

    direction = str(prediction.get("direction", "NO_ACTION"))
    if direction not in ("LONG", "SHORT"):
        reasons.append("direction_is_NO_ACTION")

    dq = str(prediction.get("data_quality_status", "FAIL"))
    if dq != "PASS":
        reasons.append(f"data_quality_not_PASS ({dq})")

    cal = prediction.get("calibration_evidence") or {}
    ece_raw = cal.get("ece")
    n_cal = cal.get("n_samples") or 0
    if (
        isinstance(n_cal, bool)
        or not isinstance(n_cal, (int, float))
        or not math.isfinite(float(n_cal))
        or int(n_cal) < min_calibration_samples
    ):
        reasons.append(f"insufficient_calibration_samples ({n_cal} < {min_calibration_samples})")

    if ece_raw is None or isinstance(ece_raw, bool) or not isinstance(ece_raw, (int, float)) or not math.isfinite(float(ece_raw)):
        reasons.append(f"calibration_ece_non_finite ({ece_raw})")
    else:
        ece_f = float(ece_raw)
        if ece_f < 0.0 or ece_f > max_allowed_ece:
            reasons.append(f"calibration_ece_failed ({ece_f:.4f} not in [0, {max_allowed_ece}])")

    if require_oos_gate and not oos_backtest_passed:
        reasons.append("oos_backtest_profitability_gate_not_passed")

    prob_raw = prediction.get("calibrated_prob")
    if prob_raw is None or isinstance(prob_raw, bool) or not isinstance(prob_raw, (int, float)) or not math.isfinite(float(prob_raw)):
        reasons.append(f"calibrated_prob_non_finite ({prob_raw})")
    else:
        prob_f = float(prob_raw)
        if prob_f < 0.0 or prob_f > 1.0:
            reasons.append(f"calibrated_prob_out_of_bounds ({prob_f})")
        elif prob_f < min_calibrated_prob:
            reasons.append(f"calibrated_prob_below_gate ({prob_f:.4f} < {min_calibrated_prob:.4f})")

    ev_raw = prediction.get("net_ev_after_costs")
    if ev_raw is None or isinstance(ev_raw, bool) or not isinstance(ev_raw, (int, float)) or not math.isfinite(float(ev_raw)):
        reasons.append(f"net_ev_non_finite ({ev_raw})")
    else:
        ev_f = float(ev_raw)
        if ev_f < min_net_ev:
            reasons.append(f"net_ev_below_gate ({ev_f:.5f} < {min_net_ev:.5f})")

    passed = len(reasons) == 0
    return {
        "gate_passed": passed,
        "actionable_alert_allowed": passed,
        "rejection_reasons": reasons,
    }
