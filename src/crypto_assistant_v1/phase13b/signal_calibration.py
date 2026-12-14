"""Phase 13B Section 7: Signal Calibration, Brier Score, Discrimination & TP-vs-SL Probability Audit.

Explicitly separates:
  1. Calibrated directional probability P(direction) (e.g. P(down_12h))
  2. Separately validated barrier-hit probability P(TP before SL)

NEVER manufactures probabilities for rule-based strategies (outputs None / N/A explicitly).
Produces: CRYPTO_PHASE13B_SIGNAL_CALIBRATION.json
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def _expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    reliability: list[dict[str, Any]] = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (p_pred >= lo) & (p_pred <= hi)
        else:
            mask = (p_pred >= lo) & (p_pred < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_p = float(np.mean(p_pred[mask]))
        emp_y = float(np.mean(y_true[mask]))
        ece += (cnt / max(n, 1)) * abs(avg_p - emp_y)
        reliability.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": cnt,
                "mean_predicted_prob": round(avg_p, 4),
                "empirical_rate": round(emp_y, 4),
                "abs_gap": round(abs(avg_p - emp_y), 4),
            }
        )
    return round(float(ece), 5), reliability


def evaluate_probability_calibration(
    records: list[dict[str, Any]],
    *,
    prob_key: str,
    target_key: str,
    label: str,
) -> dict[str, Any]:
    vals = [
        (float(r[prob_key]), int(r[target_key]))
        for r in records
        if r.get(prob_key) is not None and np.isfinite(float(r[prob_key])) and r.get(target_key) is not None
    ]
    if len(vals) < 10:
        return {
            "label": label,
            "available": False,
            "sample_count": len(vals),
            "note": "Insufficient out-of-sample probabilistic predictions (N < 10); NEVER fabricated.",
        }
    p = np.clip(np.array([v[0] for v in vals], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.array([v[1] for v in vals], dtype=int)
    base_rate = float(np.mean(y))
    brier = float(brier_score_loss(y, p))
    brier_ref = float(base_rate * (1.0 - base_rate))
    bss = float(1.0 - brier / max(brier_ref, 1e-12)) if brier_ref > 1e-12 else 0.0
    ll = float(log_loss(y, p, labels=[0, 1]))
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) >= 2 else None
    ece, rel = _expected_calibration_error(y, p, n_bins=10)
    return {
        "label": label,
        "available": True,
        "sample_count": int(len(vals)),
        "empirical_base_rate": round(base_rate, 4),
        "mean_predicted_prob": round(float(np.mean(p)), 4),
        "brier_score": round(brier, 5),
        "climatology_brier_reference": round(brier_ref, 5),
        "brier_skill_score": round(bss, 4),
        "log_loss": round(ll, 5),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "expected_calibration_error_ece": ece,
        "reliability_bins": rel,
        "well_calibrated_and_discriminative": bool(bss > 0.0 and (auc or 0.5) > 0.52 and ece < 0.08),
    }


def build_phase13b_signal_calibration_report(
    challenger_results: dict[str, dict[str, Any]],
    cfg: AppConfig | None = None,
) -> dict[str, Any]:
    """Build and write CRYPTO_PHASE13B_SIGNAL_CALIBRATION.json."""
    assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()

    l_res = challenger_results.get("P13B_L_V1_SHORT_IMPROVED_12H") or {}
    all_oos_recs = list(l_res.get("all_oos_calibration_records") or [])
    admitted_recs = list(l_res.get("calibration_records") or [])

    dir_cal_all = evaluate_probability_calibration(
        all_oos_recs,
        prob_key="p_down",
        target_key="realized_down",
        label="P13B_L_V1_SHORT_IMPROVED_12H :: All Purged OOS 12H Predictions — Directional P(down_12h)",
    )
    tp_cal_all = evaluate_probability_calibration(
        all_oos_recs,
        prob_key="p_tp_before_sl",
        target_key="realized_tp_hit",
        label="P13B_L_V1_SHORT_IMPROVED_12H :: All Purged OOS 12H Predictions — Barrier P(TP before SL)",
    )
    dir_cal_admitted = evaluate_probability_calibration(
        admitted_recs,
        prob_key="p_down",
        target_key="realized_down",
        label="P13B_L_V1_SHORT_IMPROVED_12H :: Admitted Short Trades Only — Directional P(down_12h)",
    )
    tp_cal_admitted = evaluate_probability_calibration(
        admitted_recs,
        prob_key="p_tp_before_sl",
        target_key="realized_tp_hit",
        label="P13B_L_V1_SHORT_IMPROVED_12H :: Admitted Short Trades Only — Barrier P(TP before SL)",
    )

    # Rule-based challengers explicitly disclose None/N/A (ZERO manufactured probabilities!)
    rule_based_disclosure = {
        sid: {
            "calibrated_directional_probability": None,
            "probability_tp_before_sl": None,
            "expected_net_return_after_costs": "EMPIRICAL_RETROSPECTIVE_MEAN_ONLY_NOT_FORWARD_GUARANTEE",
            "policy": "Deterministic rule-based strategy: NEVER invent or back-fit synthetic probability values.",
        }
        for sid in sorted(challenger_results.keys())
        if sid != "P13B_L_V1_SHORT_IMPROVED_12H"
    }

    out = {
        "phase": "PHASE_13B_SECTION_7_SIGNAL_CALIBRATION_AUDIT",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "probability_separation_contract": {
            "directional_probability_field": "calibrated_directional_probability",
            "barrier_hit_probability_field": "probability_tp_before_sl",
            "strictly_distinguished": True,
            "zero_manufactured_probabilities": True,
        },
        "probabilistic_ml_challenger_audit": {
            "strategy_id": "P13B_L_V1_SHORT_IMPROVED_12H",
            "walk_forward_scheme": "Chronological expanding purged walk-forward (7-day embargo, OOS 2023-2026)",
            "all_purged_oos_directional_probability_calibration": dir_cal_all,
            "all_purged_oos_tp_before_sl_probability_calibration": tp_cal_all,
            "admitted_trades_directional_probability_calibration": dir_cal_admitted,
            "admitted_trades_tp_before_sl_probability_calibration": tp_cal_admitted,
        },
        "rule_based_challengers_probability_disclosure": rule_based_disclosure,
    }
    out_path = assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13B_SIGNAL_CALIBRATION.json")
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
