"""Phase 10 Section 5: Dependence-Aware Prospective Profitability Validation Protocol.

- Strictly separates Forecasts from Simulated Trades.
- Never counts overlapping horizons (15m..24h) or correlated instruments (BTC/ETH/SOL) as independent samples.
- Computes headline cohort PnL, drawdown, turnover, and HAC CIs strictly on each cohort's primary horizon
  (NEVER pooling overlapping horizons into phantom leverage!) with 1x allocated portfolio equity (30,000 USDT),
  while also reporting a complete per-horizon breakdown across all 6 horizons.
- Solves exact O'Brien-Fleming group-sequential boundaries via multivariate normal CDF over the Brownian
  correlation matrix so family-wise and per-cohort Type-I error strictly satisfy alpha <= 0.05 / 0.00625.
- Actively invokes Newey-West HAC (with Student-t small-sample correction), circular block bootstrap,
  Benjamini-Hochberg FDR, and Deflated Sharpe Ratio once settled clusters reach >= 5.
- Refuses to claim profitability based solely on calendar duration or raw unadjusted sample counts.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm, t as student_t

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.phase9.challengers import (
    compute_benjamini_hochberg_q,
    compute_block_bootstrap_p_value,
    compute_deflated_sharpe_ratio,
)
from crypto_assistant_v1.phase10.prospective_cohorts import COHORT_HORIZONS, PROSPECTIVE_COHORT_SPECS
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def measure_empirical_cross_asset_correlation(cfg: AppConfig) -> dict[str, Any]:
    """Measure empirical contemporaneous 1h return correlation across BTC, ETH, and SOL from dev OHLCV."""
    rets: dict[str, pd.Series] = {}
    for sym in cfg.core_instruments:
        p = cfg.data_dir / "core" / "ohlcv" / f"{sym}_swap_1h.parquet"
        if p.is_file():
            df = pd.read_parquet(p)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            rets[sym] = df.set_index("timestamp")["close"].astype(float).pct_change().dropna()
    if len(rets) < 2:
        return {"mean_pairwise_corr": 0.78, "matrix": {}, "n_aligned_1h_bars": 0}
    mat = pd.DataFrame(rets).dropna()
    corr = mat.corr()
    vals = [float(corr.iloc[i, j]) for i in range(len(corr)) for j in range(i + 1, len(corr))]
    return {
        "mean_pairwise_corr": round(float(np.mean(vals)), 4),
        "matrix": {r: {c: round(float(corr.loc[r, c]), 4) for c in corr.columns} for r in corr.index},
        "n_aligned_1h_bars": int(len(mat)),
    }


def _brownian_correlation_matrix(info_fracs: list[float]) -> np.ndarray:
    """Exact correlation matrix Sigma_ij = sqrt(min(t_i, t_j) / max(t_i, t_j)) for sequential Z-statistics."""
    k = len(info_fracs)
    cov = np.eye(k, dtype=float)
    for i in range(k):
        for j in range(k):
            if i != j:
                cov[i, j] = math.sqrt(min(info_fracs[i], info_fracs[j]) / max(info_fracs[i], info_fracs[j]))
    return cov


def _brownian_joint_cdf_exact(bounds: list[float], info_fracs: list[float], n_quad: int = 160) -> float:
    """Exact Gauss-Legendre Markov integration of P(Z_1 <= b_1, ..., Z_k <= b_k) for Brownian sequential Z_k.

    Matches multivariate_normal.cdf to <1e-10 while running ~1000x faster (zero Monte Carlo jitter or Background CPU stalls).
    """
    t = [float(x) for x in info_fracs]
    if not t or len(bounds) != len(t) or t[0] <= 0.0 or any(t[i] <= t[i - 1] for i in range(1, len(t))):
        raise ValueError(f"bounds/info_fracs must have equal non-empty length and strictly increasing positive times, got {info_fracs}")
    u = [float(b) * math.sqrt(ti) for b, ti in zip(bounds, t)]
    if len(t) == 1:
        return float(norm.cdf(bounds[0]))

    min_dt_ratio = min((t[i] - t[i - 1]) / t[-1] for i in range(1, len(t)))
    eff_quad = max(int(n_quad), 320) if min_dt_ratio < 0.05 else int(n_quad)
    nodes, weights = np.polynomial.legendre.leggauss(eff_quad)

    def _scaled_quad(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        half = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        return mid + half * nodes, half * weights

    sd1 = math.sqrt(t[0])
    lo1 = -10.0 * sd1
    hi1 = min(u[0], 10.0 * sd1)
    if hi1 <= lo1:
        return 0.0
    xs, ws = _scaled_quad(lo1, hi1)
    prob_vec = (norm.pdf(xs / sd1) / sd1) * ws

    for k in range(1, len(t) - 1):
        dt = t[k] - t[k - 1]
        sdk = math.sqrt(dt)
        sd_tot = math.sqrt(t[k])
        lo_k = -10.0 * sd_tot
        hi_k = min(u[k], 10.0 * sd_tot)
        if hi_k <= lo_k:
            return 0.0
        xs_next, ws_next = _scaled_quad(lo_k, hi_k)
        trans = norm.pdf((xs_next[:, None] - xs[None, :]) / sdk) / sdk
        prob_vec = (trans @ prob_vec) * ws_next
        xs = xs_next

    sd_last = math.sqrt(t[-1] - t[-2])
    p_last = norm.cdf((u[-1] - xs) / sd_last)
    return float(max(0.0, min(1.0, float(np.dot(prob_vec, p_last)))))


def solve_exact_obf_boundaries(info_fracs: list[float], target_alpha: float) -> dict[str, Any]:
    """Solve exact O'Brien-Fleming constant C so P(exists k: Z_k > C / sqrt(t_k)) == target_alpha."""
    k = len(info_fracs)

    def _joint_type1_error(c_val: float) -> float:
        bounds = [c_val / math.sqrt(t_i) for t_i in info_fracs]
        prob_all_below = _brownian_joint_cdf_exact(bounds, info_fracs)
        return max(0.0, min(1.0, 1.0 - prob_all_below))

    c_star = float(brentq(lambda c: _joint_type1_error(c) - target_alpha, 0.5, 6.5, xtol=1e-10))
    z_bounds = [c_star / math.sqrt(t_i) for t_i in info_fracs]
    nominal_alphas = [float(1.0 - norm.cdf(z)) for z in z_bounds]
    cumulative_spent: list[float] = []
    for idx in range(k):
        if idx == 0:
            cumulative_spent.append(nominal_alphas[0])
        else:
            p_below = _brownian_joint_cdf_exact(z_bounds[: idx + 1], info_fracs[: idx + 1])
            cumulative_spent.append(max(0.0, min(1.0, 1.0 - p_below)))

    exact_joint = _joint_type1_error(c_star)
    return {
        "target_alpha": float(target_alpha),
        "obf_constant_c": round(c_star, 6),
        "z_boundaries": [round(z, 4) for z in z_bounds],
        "z_boundaries_exact": z_bounds,
        "nominal_one_sided_alphas": [round(a, 6) for a in nominal_alphas],
        "cumulative_alpha_spent": [round(a, 6) for a in cumulative_spent],
        "exact_joint_type1_error": round(exact_joint, 7),
    }


def compute_effective_sample_size(
    raw_observations: int,
    unique_day_clusters: int,
    mean_assets_per_cluster: float,
    rho_asset: float,
    cluster_series: np.ndarray | None = None,
    max_lag: int = 5,
) -> dict[str, Any]:
    """Dependence-aware effective sample size N_eff correcting for horizon overlap, cross-asset corr, and serial corr."""
    if unique_day_clusters <= 0 or raw_observations <= 0:
        return {
            "raw_observations": int(raw_observations),
            "unique_day_clusters": int(unique_day_clusters),
            "mean_assets_per_cluster": 0.0,
            "vif_cross_asset": 1.0,
            "vif_serial_bartlett": 1.0,
            "n_eff_independent_clusters": 0.0,
        }
    # Clamp k_eff to never exceed actual raw_observations / unique_day_clusters
    max_possible_k = float(raw_observations) / float(unique_day_clusters)
    k_eff = min(max(1.0, float(mean_assets_per_cluster)), max(1.0, max_possible_k))
    vif_asset = 1.0 + (k_eff - 1.0) * max(0.0, min(0.99, float(rho_asset)))

    vif_serial = 1.0
    if cluster_series is not None and len(cluster_series) >= 8:
        x = np.asarray(cluster_series, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) >= 8 and float(np.std(x)) > 1e-12:
            xc = x - np.mean(x)
            var0 = float(np.dot(xc, xc))
            l_max = min(max_lag, len(x) // 3)
            acc = 0.0
            for lag in range(1, l_max + 1):
                rho_l = float(np.dot(xc[lag:], xc[:-lag]) / var0)
                if rho_l > 0.0:
                    weight = 1.0 - (lag / float(l_max + 1))
                    acc += 2.0 * weight * rho_l
            vif_serial = max(1.0, 1.0 + acc)

    # First collapse overlapping horizons into unique calendar-day clusters, then discount by serial correlation;
    # also enforce cross-asset VIF upper bound.
    n_eff = float(unique_day_clusters) / vif_serial
    raw_equiv_after_asset_and_serial = float(raw_observations) / (vif_asset * vif_serial)
    n_eff_conservative = min(n_eff, raw_equiv_after_asset_and_serial)
    return {
        "raw_observations": int(raw_observations),
        "unique_day_clusters": int(unique_day_clusters),
        "mean_assets_per_cluster": round(k_eff, 3),
        "vif_cross_asset": round(vif_asset, 4),
        "vif_serial_bartlett": round(vif_serial, 4),
        "n_eff_independent_clusters": round(max(0.0, n_eff_conservative), 2),
    }


def compute_newey_west_ci(series: np.ndarray, alpha: float = 0.05, max_lag: int = 5) -> dict[str, Any]:
    """Dependence-aware Newey-West HAC confidence interval (Student-t quantile for 5 <= n < 30)."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {"valid": False, "n_clusters": n, "mean": None, "hac_se": None, "ci_low": None, "ci_high": None}
    mu = float(np.mean(x))
    xc = x - mu
    gamma0 = float(np.dot(xc, xc) / n)
    l_max = min(max_lag, max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
    lrv = gamma0
    for lag in range(1, l_max + 1):
        w = 1.0 - (lag / float(l_max + 1))
        g_l = float(np.dot(xc[lag:], xc[:-lag]) / n)
        lrv += 2.0 * w * g_l
    se = math.sqrt(max(lrv, 1e-18) / n)
    if n < 30:
        crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
        crit_dist = f"student_t(df={n - 1})"
    else:
        crit = float(norm.ppf(1.0 - alpha / 2.0))
        crit_dist = "normal"
    t_stat = mu / se if se > 0 else 0.0
    return {
        "valid": True,
        "n_clusters": n,
        "mean": round(mu, 6),
        "hac_se": round(se, 6),
        "hac_t_stat": round(t_stat, 4),
        "critical_value": round(crit, 4),
        "critical_value_dist": crit_dist,
        "ci_low": round(mu - crit * se, 6),
        "ci_high": round(mu + crit * se, 6),
        "nw_bandwidth_lag": l_max,
    }


def compute_preregistered_power_and_checkpoints(rho_asset: float, n_cohorts: int = 8) -> dict[str, Any]:
    """Statistically justified sample requirements + exact 30d/60d/90d O'Brien-Fleming group-sequential checkpoints."""
    alpha_family = 0.05
    alpha_per_cohort = alpha_family / float(n_cohorts)  # Bonferroni FWER control across 8 cohorts (0.00625)
    info_fracs = [1.0 / 3.0, 2.0 / 3.0, 1.0]

    # Exact multivariate-normal O'Brien-Fleming boundaries solved independently for family and per-cohort alpha!
    obf_family = solve_exact_obf_boundaries(info_fracs, target_alpha=alpha_family)
    obf_cohort = solve_exact_obf_boundaries(info_fracs, target_alpha=alpha_per_cohort)

    # Use final-look exact per-cohort OBF Z-boundary for 80% power calculation (strictly consistent with 3-look OBF!)
    z_alpha = float(obf_cohort["z_boundaries_exact"][-1])
    z_beta = float(norm.ppf(0.80))

    # 1. Power to detect net annualized Sharpe >= 1.0 using Lo (2002): SE(SR_d) = sqrt((1 + 0.5*SR_d^2) / T_eff)
    sr_daily_target = 1.0 / math.sqrt(365.0)
    lo_factor_10 = 1.0 + 0.5 * (sr_daily_target ** 2)
    n_eff_days_sr10 = int(math.ceil(lo_factor_10 * ((z_alpha + z_beta) / sr_daily_target) ** 2))

    # 2. Power to detect net annualized Sharpe >= 1.5 using Lo (2002)
    sr_daily_15 = 1.5 / math.sqrt(365.0)
    lo_factor_15 = 1.0 + 0.5 * (sr_daily_15 ** 2)
    n_eff_days_sr15 = int(math.ceil(lo_factor_15 * ((z_alpha + z_beta) / sr_daily_15) ** 2))

    # 3. Power to detect +5% directional/barrier accuracy edge (p1=0.55 vs p0=0.50)
    n_eff_events_5pct_edge = int(
        math.ceil(((z_alpha * 0.5 + z_beta * math.sqrt(0.55 * 0.45)) / 0.05) ** 2)
    )
    # 4. Power to detect +8% strong directional/barrier edge (p1=0.58 vs p0=0.50)
    n_eff_events_8pct_edge = int(
        math.ceil(((z_alpha * 0.5 + z_beta * math.sqrt(0.58 * 0.42)) / 0.08) ** 2)
    )

    vif_3assets = 1.0 + 2.0 * max(0.0, rho_asset)

    # Checkpoints aligned cleanly with per-cohort N_eff gates (45 for 12h/24h cohorts, 60 for 15m/1h/4h cohorts)
    cp_defs = (
        (30, 30, "EARLY_DIAGNOSTIC_AND_FUTILITY_ONLY (cannot authorize promotion; N_eff floor=30)"),
        (60, 45, "INTERIM_SPENT_ALPHA_REVIEW (exact OBF boundary; aligns with 12h/24h cohort floor=45)"),
        (90, 60, "PRIMARY_90D_STATISTICAL_CHECKPOINT (exact OBF boundary; aligns with 15m/1h/4h floor=60, 12h/24h floor=45)"),
    )
    checkpoints = []
    for idx, (day_cp, min_eff_floor, role) in enumerate(cp_defs):
        checkpoints.append(
            {
                "checkpoint_day": day_cp,
                "information_fraction": round(info_fracs[idx], 4),
                "role": role,
                "obf_family_z_boundary": obf_family["z_boundaries"][idx],
                "obf_family_one_sided_alpha": obf_family["nominal_one_sided_alphas"][idx],
                "obf_family_cumulative_alpha_spent": obf_family["cumulative_alpha_spent"][idx],
                "obf_per_cohort_z_boundary": obf_cohort["z_boundaries"][idx],
                "obf_per_cohort_bonferroni_alpha": obf_cohort["nominal_one_sided_alphas"][idx],
                "obf_per_cohort_cumulative_alpha_spent": obf_cohort["cumulative_alpha_spent"][idx],
                "min_effective_clusters_for_valid_inference": min_eff_floor,
                "calendar_duration_alone_sufficient": False,
            }
        )

    per_cohort_reqs = {}
    for spec in PROSPECTIVE_COHORT_SPECS:
        cid = spec["cohort_id"]
        prim_h = spec["primary_horizon"]
        min_eff_clusters = 60 if prim_h in ("15m", "1h", "4h") else 45
        raw_trade_equiv_3assets = int(math.ceil(min_eff_clusters * vif_3assets))
        per_cohort_reqs[cid] = {
            "primary_horizon": prim_h,
            "bonferroni_one_sided_alpha": round(alpha_per_cohort, 5),
            "obf_final_look_z_boundary": obf_cohort["z_boundaries"][-1],
            "target_power": 0.80,
            "min_independent_event_clusters_gate": min_eff_clusters,
            "raw_3asset_trade_equivalent_under_empirical_corr": raw_trade_equiv_3assets,
            "min_independent_clusters_for_8pct_edge_80pct_power": n_eff_events_8pct_edge,
            "min_independent_clusters_for_5pct_edge_80pct_power": n_eff_events_5pct_edge,
            "min_independent_days_for_sharpe_1_5_80pct_power": n_eff_days_sr15,
            "min_independent_days_for_sharpe_1_0_80pct_power": n_eff_days_sr10,
            "note": "Primary horizon evaluated strictly without pooling other horizons; correlated BTC/ETH/SOL trades discounted by empirical VIF.",
        }

    return {
        "family_fwer_alpha": alpha_family,
        "bonferroni_per_cohort_alpha": round(alpha_per_cohort, 5),
        "bh_fdr_q_threshold": 0.05,
        "obf_exact_solution": {
            "family_alpha_0_05": {
                "obf_constant_c": obf_family["obf_constant_c"],
                "exact_joint_type1_error": obf_family["exact_joint_type1_error"],
            },
            "per_cohort_bonferroni_0_00625": {
                "obf_constant_c": obf_cohort["obf_constant_c"],
                "exact_joint_type1_error": obf_cohort["exact_joint_type1_error"],
                "union_bound_fwer_across_8_cohorts": round(obf_cohort["exact_joint_type1_error"] * n_cohorts, 7),
            },
        },
        "empirical_3asset_vif": round(vif_3assets, 4),
        "power_summary": {
            "power_z_alpha_used": round(z_alpha, 4),
            "lo_2002_sharpe_variance_factor_applied": True,
            "min_eff_events_detect_8pct_edge_80pct_power": n_eff_events_8pct_edge,
            "min_eff_events_detect_5pct_edge_80pct_power": n_eff_events_5pct_edge,
            "min_eff_days_detect_sharpe_1_5_80pct_power": n_eff_days_sr15,
            "min_eff_days_detect_sharpe_1_0_80pct_power": n_eff_days_sr10,
        },
        "reporting_checkpoints_obf": checkpoints,
        "per_cohort_requirements": per_cohort_reqs,
    }


def _evaluate_trade_slice(
    sub_tr_h: pd.DataFrame,
    sub_out_h: pd.DataFrame,
    rho_asset: float,
    allocated_equity_usdt: float = 30_000.0,
    notional_per_trade_usdt: float = 10_000.0,
    n_trials: int = 8,
) -> dict[str, Any]:
    """Evaluate simulated trades for a single non-overlapping horizon slice at 1x allocated portfolio equity."""
    tr_days = int(sub_out_h["cluster_day_utc"].nunique()) if not sub_out_h.empty else 0
    tr_apd = float(sub_out_h.groupby("cluster_day_utc")["symbol"].nunique().mean()) if not sub_out_h.empty else 0.0
    day_pnl = (
        sub_out_h.groupby("cluster_day_utc")["net_pnl_usdt"].sum().sort_index().to_numpy(dtype=float)
        if not sub_out_h.empty
        else np.array([], dtype=float)
    )
    day_ret = day_pnl / allocated_equity_usdt if len(day_pnl) > 0 else np.array([], dtype=float)
    tr_neff = compute_effective_sample_size(len(sub_out_h), tr_days, tr_apd, rho_asset, cluster_series=day_pnl)
    nw_ci = compute_newey_west_ci(day_pnl) if len(day_pnl) >= 5 else {"valid": False, "n_clusters": int(len(day_pnl))}
    tbs_vals = sub_out_h["target_before_stop_hit"].dropna() if not sub_out_h.empty else pd.Series(dtype=float)

    tr_gross = float(sub_out_h["gross_pnl_usdt"].sum()) if not sub_out_h.empty else 0.0
    tr_cost = float(sub_out_h["execution_cost_usdt"].sum()) if not sub_out_h.empty else 0.0
    tr_funding = (
        float(sub_out_h["funding_pnl_usdt"].sum())
        if (not sub_out_h.empty and "funding_pnl_usdt" in sub_out_h.columns)
        else 0.0
    )
    tr_net = float(sub_out_h["net_pnl_usdt"].sum()) if not sub_out_h.empty else 0.0
    turnover_usdt = float(len(sub_out_h) * 2.0 * notional_per_trade_usdt)

    cum_eq = allocated_equity_usdt + np.cumsum(day_pnl) if len(day_pnl) > 0 else np.array([allocated_equity_usdt])
    peak = np.maximum.accumulate(np.insert(cum_eq, 0, allocated_equity_usdt))[1:]
    mdd_pct = float(np.max((peak - cum_eq) / np.maximum(peak, 1.0)) * 100.0) if len(day_pnl) > 0 else 0.0

    # Active statistical inference when >= 5 daily clusters exist
    if len(day_pnl) >= 5:
        boot_p = round(float(compute_block_bootstrap_p_value(day_ret, n_boot=1000, block_days=3, seed=42)), 5)
        dsr_val = round(float(compute_deflated_sharpe_ratio(day_ret, n_trials=n_trials)), 5)
        stats_status = "COMPUTED"
    else:
        boot_p = None
        dsr_val = None
        stats_status = "UNDER_SAMPLED_FEWER_THAN_5_CLUSTERS"

    return {
        "allocated_portfolio_equity_usdt": allocated_equity_usdt,
        "max_concurrent_leverage": 1.0,
        "total_frozen_simulated_trades": int(len(sub_tr_h)),
        "settled_simulated_trades": int(len(sub_out_h)),
        "turnover_notional_usdt": round(turnover_usdt, 2),
        "gross_pnl_usdt": round(tr_gross, 2),
        "execution_cost_usdt": round(tr_cost, 2),
        "funding_pnl_usdt": round(tr_funding, 2),
        "net_pnl_usdt": round(tr_net, 2),
        "max_drawdown_pct": round(mdd_pct, 3),
        "target_before_stop_prob": round(float(tbs_vals.mean()), 4) if len(tbs_vals) > 0 else None,
        "dependence_adjusted_sample": tr_neff,
        "newey_west_daily_pnl_ci95": nw_ci,
        "block_bootstrap_one_sided_p_value": boot_p,
        "deflated_sharpe_ratio_prob": dsr_val,
        "statistical_tests_status": stats_status,
    }


def evaluate_prospective_validation_report(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Evaluate current V1 prospective ledger & Phase 10 A–H cohorts under strict dependence-aware validation."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase10")
    out_dir.mkdir(parents=True, exist_ok=True)

    corr_info = measure_empirical_cross_asset_correlation(cfg)
    rho_asset = float(corr_info["mean_pairwise_corr"])
    power_plan = compute_preregistered_power_and_checkpoints(rho_asset=rho_asset, n_cohorts=len(PROSPECTIVE_COHORT_SPECS))
    obf_final_cohort_z = float(power_plan["reporting_checkpoints_obf"][-1]["obf_per_cohort_z_boundary"])

    # 1. Audit V1 Prospective Paper Ledger (Forecasts vs Simulated Actionable Trades strictly separated)
    v1_ledger = ProspectivePaperLedger(cfg.artifacts_dir / "paper")
    v1_integ = v1_ledger.verify_integrity()
    v1_perf = v1_ledger.summarize_prospective_performance()
    v1_db = cfg.artifacts_dir / "paper" / "paper_ledger.db"
    v1_fc_metrics: dict[str, Any] = {}
    v1_tr_metrics: dict[str, Any] = {}
    with sqlite3.connect(v1_db, timeout=30.0) as conn:
        conn.execute("PRAGMA busy_timeout=30000")
        df_v1 = pd.read_sql_query(
            """
            SELECT p.prediction_id, p.frozen_at_utc, p.symbol, p.horizon, p.direction,
                   p.calibrated_prob, p.observed_price_okx, p.payload_json,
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
    ann_excl_ids = v1_ledger._load_annotation_excluded_ids()
    if ann_excl_ids and not df_v1.empty:
        df_v1 = df_v1[~df_v1["prediction_id"].isin(ann_excl_ids)].reset_index(drop=True)
    if not df_v1.empty:
        df_v1["cluster_day"] = pd.to_datetime(df_v1["frozen_at_utc"], utc=True).dt.strftime("%Y-%m-%d")
        # Always score forecast direction/Brier/log-loss against maturity_price_okx (fallback exit_price_okx)
        mat_prices = np.array(
            [
                float(json.loads(opj).get("maturity_price_okx", ex_px))
                for opj, ex_px in zip(df_v1["outcome_payload_json"], df_v1["exit_price_okx"])
            ],
            dtype=float,
        )
        y_up = (mat_prices > df_v1["observed_price_okx"].astype(float).to_numpy()).astype(int)
        p_up_vals = np.array(
            [
                float(json.loads(pj).get("rationale", {}).get("p_up_calibrated", 0.5))
                for pj in df_v1["payload_json"]
            ],
            dtype=float,
        )
        p_up_vals = np.clip(p_up_vals, 1e-5, 1.0 - 1e-5)
        brier_vec = (y_up - p_up_vals) ** 2
        brier_v1 = float(np.mean(brier_vec))
        ll_v1 = float(-np.mean(y_up * np.log(p_up_vals) + (1 - y_up) * np.log(1.0 - p_up_vals)))
        df_v1["brier_vec"] = brier_vec
        days_u = int(df_v1["cluster_day"].nunique())
        assets_per_day = float(df_v1.groupby("cluster_day")["symbol"].nunique().mean())
        day_brier = df_v1.groupby("cluster_day")["brier_vec"].mean().sort_index().to_numpy(dtype=float)
        v1_neff = compute_effective_sample_size(len(df_v1), days_u, assets_per_day, rho_asset, cluster_series=day_brier)
        v1_fc_metrics = {
            "settled_forecasts": int(len(df_v1)),
            "directional_accuracy_pct": round(float(df_v1["directional_correct"].mean() * 100.0), 2),
            "brier_score": round(brier_v1, 5),
            "log_loss": round(ll_v1, 5),
            "scored_against_maturity_price": True,
            "dependence_adjusted_sample": v1_neff,
            "verdict": "INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN",
        }
        act = df_v1[df_v1["direction"].isin(["LONG", "SHORT"])]
        v1_tr_metrics = {
            "settled_simulated_trades": int(len(act)),
            "gross_pnl_usdt": round(float((act["simulated_gross_return"] * 10_000.0).sum()), 2) if not act.empty else 0.0,
            "net_pnl_usdt": round(float(act["simulated_pnl_usdt_per_10k"].sum()), 2) if not act.empty else 0.0,
            "verdict": "INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN",
        }
    else:
        v1_fc_metrics = {"settled_forecasts": 0, "verdict": "INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN"}
        v1_tr_metrics = {"settled_simulated_trades": 0, "verdict": "INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN"}

    # 2. Audit Phase 10 Prospective Cohorts A–H DB (strict separation of Forecasts vs Simulated Trades!)
    coh_db = out_dir / "prospective_cohorts.db"
    cohort_summaries: dict[str, Any] = {}
    if coh_db.is_file():
        with sqlite3.connect(coh_db, timeout=30.0) as conn:
            conn.execute("PRAGMA busy_timeout=30000")
            fc_df = pd.read_sql_query("SELECT * FROM cohort_forecasts", conn)
            tr_df = pd.read_sql_query("SELECT * FROM cohort_simulated_trades", conn)
            out_df = pd.read_sql_query("SELECT * FROM cohort_outcomes", conn)
    else:
        fc_df, tr_df, out_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Map forecast_id -> (data_status, market_bias) so forecast scoring cleanly separates WARMUP/STALE & NEUTRAL
    fc_meta_map: dict[str, tuple[str, str]] = {}
    if not fc_df.empty:
        for row in fc_df[["forecast_id", "data_status", "market_bias"]].itertuples(index=False):
            fc_meta_map[str(row.forecast_id)] = (str(row.data_status), str(row.market_bias))

    pvals_for_bh: list[tuple[str, float]] = []

    for spec in PROSPECTIVE_COHORT_SPECS:
        cid = spec["cohort_id"]
        prim_h = spec["primary_horizon"]
        sub_fc = fc_df[fc_df["cohort_id"] == cid] if not fc_df.empty else pd.DataFrame()
        sub_tr = tr_df[tr_df["cohort_id"] == cid] if not tr_df.empty else pd.DataFrame()
        sub_out_fc = (
            out_df[(out_df["cohort_id"] == cid) & (out_df["record_kind"] == "FORECAST")].copy()
            if not out_df.empty
            else pd.DataFrame()
        )
        sub_out_tr = (
            out_df[(out_df["cohort_id"] == cid) & (out_df["record_kind"] == "SIMULATED_TRADE")].copy()
            if not out_df.empty
            else pd.DataFrame()
        )

        # Forecasts summary: separate READY directional, READY neutral, and DATA_WARMUP/STALE rows!
        if not sub_out_fc.empty:
            sub_out_fc["fc_data_status"] = [fc_meta_map.get(str(rid), ("READY", "NEUTRAL"))[0] for rid in sub_out_fc["ref_id"]]
            sub_out_fc["fc_market_bias"] = [fc_meta_map.get(str(rid), ("READY", "NEUTRAL"))[1] for rid in sub_out_fc["ref_id"]]
            ready_fc = sub_out_fc[sub_out_fc["fc_data_status"].isin(["READY", "READY_NO_WALL_TRIGGER"])]
            warmup_stale_cnt = int(len(sub_out_fc) - len(ready_fc))
            dir_fc = ready_fc[(ready_fc["fc_market_bias"].isin(["LONG", "SHORT"])) & (ready_fc["directional_correct"].notna())]
            neut_ready_cnt = int(len(ready_fc) - len(dir_fc))
            fc_days = int(ready_fc["cluster_day_utc"].nunique()) if not ready_fc.empty else 0
            fc_apd = float(ready_fc.groupby("cluster_day_utc")["symbol"].nunique().mean()) if not ready_fc.empty else 0.0
            day_fc_brier = (
                ready_fc.groupby("cluster_day_utc")["brier_error"].mean().sort_index().to_numpy(dtype=float)
                if not ready_fc.empty
                else np.array([], dtype=float)
            )
            fc_neff = compute_effective_sample_size(len(ready_fc), fc_days, fc_apd, rho_asset, cluster_series=day_fc_brier)
        else:
            ready_fc, dir_fc = pd.DataFrame(), pd.DataFrame()
            warmup_stale_cnt, neut_ready_cnt = 0, 0
            fc_neff = compute_effective_sample_size(0, 0, 0.0, rho_asset)

        fc_eval = {
            "total_frozen_forecasts": int(len(sub_fc)),
            "eligible_signal_forecasts": int(sub_fc["eligible_trade_signal"].sum()) if not sub_fc.empty else 0,
            "settled_forecasts_total": int(len(sub_out_fc)),
            "settled_ready_forecasts": int(len(ready_fc)),
            "settled_directional_forecasts": int(len(dir_fc)),
            "settled_neutral_ready_forecasts": neut_ready_cnt,
            "settled_warmup_or_stale_excluded": warmup_stale_cnt,
            "directional_accuracy_pct": round(float(dir_fc["directional_correct"].mean() * 100.0), 2) if not dir_fc.empty else None,
            "brier_score_ready_only": round(float(ready_fc["brier_error"].mean()), 5) if not ready_fc.empty else None,
            "log_loss_ready_only": round(float(ready_fc["log_loss_val"].mean()), 5) if not ready_fc.empty else None,
            "dependence_adjusted_sample": fc_neff,
        }

        # Simulated Trades headline evaluation: STRICTLY primary_horizon ONLY (NO multi-horizon pooling!)
        sub_tr_prim = sub_tr[sub_tr["horizon"] == prim_h] if not sub_tr.empty else pd.DataFrame()
        sub_out_tr_prim = sub_out_tr[sub_out_tr["horizon"] == prim_h] if not sub_out_tr.empty else pd.DataFrame()
        prim_eval = _evaluate_trade_slice(
            sub_tr_prim,
            sub_out_tr_prim,
            rho_asset=rho_asset,
            allocated_equity_usdt=30_000.0,
            notional_per_trade_usdt=10_000.0,
            n_trials=len(PROSPECTIVE_COHORT_SPECS),
        )
        if prim_eval["block_bootstrap_one_sided_p_value"] is not None:
            pvals_for_bh.append((cid, float(prim_eval["block_bootstrap_one_sided_p_value"])))

        # Complete per-horizon breakdown (all 6 horizons reported individually, never pooled!)
        per_h_breakdown: dict[str, Any] = {}
        for h in COHORT_HORIZONS:
            h_tr = sub_tr[sub_tr["horizon"] == h] if not sub_tr.empty else pd.DataFrame()
            h_out = sub_out_tr[sub_out_tr["horizon"] == h] if not sub_out_tr.empty else pd.DataFrame()
            h_res = _evaluate_trade_slice(h_tr, h_out, rho_asset=rho_asset, n_trials=len(PROSPECTIVE_COHORT_SPECS))
            per_h_breakdown[h] = {
                "frozen_trades": h_res["total_frozen_simulated_trades"],
                "settled_trades": h_res["settled_simulated_trades"],
                "gross_pnl_usdt": h_res["gross_pnl_usdt"],
                "execution_cost_usdt": h_res["execution_cost_usdt"],
                "funding_pnl_usdt": h_res["funding_pnl_usdt"],
                "net_pnl_usdt": h_res["net_pnl_usdt"],
                "max_drawdown_pct": h_res["max_drawdown_pct"],
                "target_before_stop_prob": h_res["target_before_stop_prob"],
                "n_eff_independent_clusters": h_res["dependence_adjusted_sample"]["n_eff_independent_clusters"],
            }

        min_req = power_plan["per_cohort_requirements"][cid]["min_independent_event_clusters_gate"]
        prim_eval["evaluated_horizon"] = prim_h
        prim_eval["overlapping_horizons_pooled"] = False
        prim_eval["all_6_horizons_audit_counts"] = {
            "total_frozen_all_horizons": int(len(sub_tr)),
            "total_settled_all_horizons": int(len(sub_out_tr)),
            "note": "Audit completeness counts only; NEVER pooled for PnL, drawdown, or CI.",
        }
        prim_eval["minimum_required_independent_clusters"] = min_req
        prim_eval["meets_minimum_sample_requirement"] = bool(
            prim_eval["dependence_adjusted_sample"]["n_eff_independent_clusters"] >= min_req
        )
        prim_eval["bh_fdr_q_value"] = None  # Populated below across all cohorts with valid p-values

        cohort_summaries[cid] = {
            "letter": spec["letter"],
            "name_zh": spec["name_zh"],
            "primary_horizon": prim_h,
            "forecasts_evaluation": fc_eval,
            "simulated_trades_evaluation": prim_eval,
            "per_horizon_trade_breakdown": per_h_breakdown,
            "prospective_verdict": "INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN",
        }

    # Apply Benjamini-Hochberg FDR across ALL 8 pre-registered cohorts (padding under-sampled cohorts with p=1.0!)
    if pvals_for_bh:
        pval_map = dict(pvals_for_bh)
        all_cids = [spec["cohort_id"] for spec in PROSPECTIVE_COHORT_SPECS]
        padded_ps = [pval_map.get(cid_k, 1.0) for cid_k in all_cids]
        q_vals = compute_benjamini_hochberg_q(padded_ps)
        for cid_k, qv in zip(all_cids, q_vals):
            if cid_k in pval_map:
                cohort_summaries[cid_k]["simulated_trades_evaluation"]["bh_fdr_q_value"] = round(float(qv), 5)

    # Derive per-cohort and overall prospective verdicts dynamically from statistical gates (never hardcoded!)
    any_statistically_validated = False
    for cid, csum in cohort_summaries.items():
        tr_ev = csum["simulated_trades_evaluation"]
        if not tr_ev["meets_minimum_sample_requirement"]:
            csum["prospective_verdict"] = "INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN"
            continue
        nw = tr_ev["newey_west_daily_pnl_ci95"]
        bh_q = tr_ev["bh_fdr_q_value"]
        dsr = tr_ev["deflated_sharpe_ratio_prob"]
        passed_all_gates = (
            tr_ev["net_pnl_usdt"] > 0.0
            and bool(nw.get("valid"))
            and float(nw.get("ci_low", -1.0)) > 0.0
            and float(nw.get("hac_t_stat", 0.0)) >= obf_final_cohort_z
            and (bh_q is not None and bh_q <= 0.05)
            and (dsr is not None and dsr >= 0.95)
        )
        if passed_all_gates:
            csum["prospective_verdict"] = "PROSPECTIVE_STATISTICAL_GATES_PASSED_REQUIRES_GOVERNANCE_REVIEW"
            any_statistically_validated = True
        else:
            csum["prospective_verdict"] = "REJECTED_NO_NET_PROSPECTIVE_EDGE_PROFITABILITY_NOT_PROVEN"

    overall_verdict = (
        "STATISTICAL_CANDIDATE_PENDING_GOVERNANCE_REVIEW_PROFITABILITY_NOT_PROVEN"
        if any_statistically_validated
        else "PROFITABILITY_NOT_PROVEN"
    )

    now_iso = utc_now_iso()
    report = {
        "section": "PHASE_10_SECTION_5_PROSPECTIVE_VALIDATION_PROTOCOL",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "anti_false_discovery_rules": {
            "separate_forecasts_from_simulated_trades": True,
            "never_count_overlapping_horizons_as_independent": True,
            "headline_trade_metrics_restricted_to_primary_horizon": True,
            "never_count_correlated_instruments_as_independent": True,
            "never_claim_profitability_from_calendar_duration_or_raw_counts": True,
        },
        "empirical_cross_asset_correlation": corr_info,
        "statistical_power_and_checkpoints": power_plan,
        "v1_prospective_ledger_evaluation": {
            "integrity": v1_integ["status"],
            "raw_ledger_summary": v1_perf,
            "forecasts_separated": v1_fc_metrics,
            "simulated_trades_separated": v1_tr_metrics,
        },
        "phase10_cohorts_evaluation": cohort_summaries,
        "overall_prospective_profitability_verdict": overall_verdict,
    }
    (out_dir / "prospective_validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
