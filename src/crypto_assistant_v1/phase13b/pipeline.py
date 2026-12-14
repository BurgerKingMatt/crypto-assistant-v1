"""Phase 13B Orchestration Pipeline (Sections 1-7 & 11 Historical Deliverables).

Executes the entire preregistered Phase 13B experiment family (14 challengers A-L,
6 adaptive long-short portfolios, 2 Phase 13A comparators, BTC Buy-Hold & Cash),
independently across 10,000 USDT and 30,000 USDT starting capital (1x gross baseline),
runs 1x/1.5x/2x/3x execution cost stress + regime-misclassification/delay/missing-data/
adverse-gap/delisted-survivorship stress tests, evaluates signal probability calibration,
and writes all historical deliverables cleanly without hiding any failed candidate.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile
from crypto_assistant_v1.phase12.adaptive_benchmark import RETROSPECTIVE_LABEL
from crypto_assistant_v1.phase13b.challengers import (
    PREREGISTERED_PHASE13B_CHALLENGERS,
    StressConfig,
    preregistration_sha256,
    run_all_phase13b_challengers,
)
from crypto_assistant_v1.phase13b.data_layer import (
    build_phase13b_data_manifest,
    load_phase13b_historical_universe,
)
from crypto_assistant_v1.phase13b.portfolio_and_wf import (
    PORTFOLIO_TARGETS,
    apply_multiple_testing_and_classify,
    build_benchmark_and_phase13a_comparators,
    compute_comprehensive_strategy_report,
    run_adaptive_portfolios_and_nested_wf,
)
from crypto_assistant_v1.phase13b.root_cause_audit import (
    build_existing_strategy_root_cause_audit,
    build_external_research_report,
)
from crypto_assistant_v1.phase13b.annual_reselection import (
    run_causal_annual_wf_reselection,
    write_annual_reselection_runbook,
)
from crypto_assistant_v1.phase13b.signal_calibration import build_phase13b_signal_calibration_report
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def run_phase13b_historical_research(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute Sections 1-7 completely and write all Phase 13B historical deliverables."""
    assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()

    # Section 1: Root-Cause Audit & Inventory
    inventory = build_existing_strategy_root_cause_audit(cfg)

    # Section 4: Verified Point-in-Time Historical Data Layer & Manifest
    universe = load_phase13b_historical_universe(cfg)
    data_manifest = build_phase13b_data_manifest(cfg, universe)

    cp_base = ExecutionCostProfile()

    # Primary 1.0x Baseline Run — 10,000 USDT & 30,000 USDT (with survivorship check on 10k)
    ch_10k = run_all_phase13b_challengers(
        universe,
        cp=cp_base,
        stress=StressConfig(cost_mult=1.0),
        initial_capital=10_000.0,
        include_survivorship_delisted_check=True,
    )
    bm_10k = build_benchmark_and_phase13a_comparators(
        universe, cp=cp_base, stress=StressConfig(cost_mult=1.0), initial_capital=10_000.0
    )
    all_sleeves_10k = {**bm_10k, **ch_10k}
    ports_10k, wf_meta = run_adaptive_portfolios_and_nested_wf(
        all_sleeves_10k, universe, cp=cp_base, stress=StressConfig(cost_mult=1.0), initial_capital=10_000.0
    )
    all_sims_10k = {**all_sleeves_10k, **ports_10k}

    # Independent 30,000 USDT Run (verifies linear capital scaling under constant Tier-1 OKX execution bps;
    # note: without historical L2 book depth archives, nonlinear size impact above 30k is explicitly not fabricated)
    ch_30k = run_all_phase13b_challengers(
        universe, cp=cp_base, stress=StressConfig(cost_mult=1.0), initial_capital=30_000.0
    )
    bm_30k = build_benchmark_and_phase13a_comparators(
        universe, cp=cp_base, stress=StressConfig(cost_mult=1.0), initial_capital=30_000.0
    )
    all_sleeves_30k = {**bm_30k, **ch_30k}
    ports_30k, _ = run_adaptive_portfolios_and_nested_wf(
        all_sleeves_30k, universe, cp=cp_base, stress=StressConfig(cost_mult=1.0), initial_capital=30_000.0
    )
    all_sims_30k = {**all_sleeves_30k, **ports_30k}

    # Section 7: Signal Calibration Audit
    cal_report = build_phase13b_signal_calibration_report(ch_10k, cfg)

    # Cost Stress Tests (1.0x, 1.5x, 2.0x, 3.0x) across the ENTIRE experiment family
    cost_stress_map: dict[str, dict[str, float]] = {sid: {} for sid in all_sims_10k}
    for mult in (1.0, 1.5, 2.0, 3.0):
        if mult == 1.0:
            sims_m = all_sims_10k
        else:
            st_m = StressConfig(cost_mult=mult)
            c_m = run_all_phase13b_challengers(universe, cp=cp_base, stress=st_m, initial_capital=10_000.0)
            b_m = build_benchmark_and_phase13a_comparators(universe, cp=cp_base, stress=st_m, initial_capital=10_000.0)
            s_m = {**b_m, **c_m}
            p_m, _ = run_adaptive_portfolios_and_nested_wf(s_m, universe, cp=cp_base, stress=st_m, initial_capital=10_000.0)
            sims_m = {**s_m, **p_m}
        key_pnl = f"{mult:.1f}x_net_pnl_10k_usdt"
        key_sh = f"{mult:.1f}x_sharpe"
        for sid, sim in sims_m.items():
            if sim.get("available") and sim.get("equity_df") is not None and not sim["equity_df"].empty:
                import numpy as np

                eq_df_s = sim["equity_df"].copy()
                eq_df_s["timestamp"] = pd.to_datetime(eq_df_s["timestamp"], utc=True).dt.normalize()
                eq_df_s = eq_df_s.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
                eq_vals = eq_df_s["equity"].to_numpy(dtype=np.float64)
                pnl = float(eq_vals[-1] - 10_000.0)
                eq_anc = np.concatenate([[10_000.0], eq_vals])
                prev_e = eq_anc[:-1]
                rets_a = np.where(prev_e > 1e-9, np.diff(eq_anc) / prev_e, 0.0)
                sd_a = float(np.std(rets_a, ddof=1)) if len(rets_a) > 1 else 0.0
                sh = float((np.mean(rets_a) / sd_a) * (365.0**0.5)) if len(rets_a) > 5 and sd_a > 1e-12 else 0.0
                cost_stress_map.setdefault(sid, {})[key_pnl] = round(pnl, 2)
                cost_stress_map.setdefault(sid, {})[key_sh] = round(sh, 3)

    # Robustness Stress Tests: regime flip (15%), +1 bar delay, 5% missing data, +50 bps adverse stop gap
    robustness_scenarios = {
        "regime_flip_15pct": StressConfig(cost_mult=1.0, regime_flip_prob=0.15, seed=2026),
        "signal_delay_1bar": StressConfig(cost_mult=1.0, delay_bars=1, seed=2026),
        "missing_data_5pct": StressConfig(cost_mult=1.0, missing_data_prob=0.05, seed=2026),
        "adverse_stop_gap_50bps": StressConfig(cost_mult=1.0, adverse_stop_gap_bps=50.0, seed=2026),
    }
    robustness_map: dict[str, dict[str, Any]] = {sid: {} for sid in all_sims_10k}
    for sc_name, st_sc in robustness_scenarios.items():
        c_sc = run_all_phase13b_challengers(universe, cp=cp_base, stress=st_sc, initial_capital=10_000.0)
        b_sc = build_benchmark_and_phase13a_comparators(universe, cp=cp_base, stress=st_sc, initial_capital=10_000.0)
        s_sc = {**b_sc, **c_sc}
        p_sc, _ = run_adaptive_portfolios_and_nested_wf(s_sc, universe, cp=cp_base, stress=st_sc, initial_capital=10_000.0)
        sims_sc = {**s_sc, **p_sc}
        for sid, sim in sims_sc.items():
            if sim.get("stress_not_applicable"):
                robustness_map.setdefault(sid, {})[sc_name] = "N/A_UPSTREAM_FIXED"
            elif sim.get("available") and sim.get("equity_df") is not None and not sim["equity_df"].empty:
                robustness_map.setdefault(sid, {})[sc_name] = round(float(sim["equity_df"]["equity"].iloc[-1] - 10_000.0), 2)

    # Compute comprehensive metrics for EVERY strategy (10k and 30k)
    n_family = len([s for s in all_sims_10k if not s.startswith("P13B_BENCH_")])
    reports_10k: dict[str, dict[str, Any]] = {}
    for sid, sim in all_sims_10k.items():
        rep = compute_comprehensive_strategy_report(
            sim, universe["det_regime"], initial_capital=10_000.0, n_trials_family=n_family, bootstrap_iters=400
        )
        # Attach independent 30k result directly
        sim30 = all_sims_30k.get(sid) or {}
        if sim30.get("available") and sim30.get("equity_df") is not None and not sim30["equity_df"].empty:
            rep["net_pnl_30k_usdt"] = round(float(sim30["equity_df"]["equity"].iloc[-1] - 30_000.0), 2)
            rep["final_equity_30k_usdt"] = round(float(sim30["equity_df"]["equity"].iloc[-1]), 2)
        else:
            rep["net_pnl_30k_usdt"] = None
            rep["final_equity_30k_usdt"] = None
        rep["cost_stress"] = cost_stress_map.get(sid, {})
        rep["robustness_stress_net_pnl_10k"] = robustness_map.get(sid, {})
        if "survivorship_with_delisted_final_equity" in sim:
            rep["survivorship_with_delisted_final_equity_10k"] = sim["survivorship_with_delisted_final_equity"]
        if "survivorship_spot_caveat" in sim:
            rep["survivorship_spot_caveat"] = sim["survivorship_spot_caveat"]
        reports_10k[sid] = rep

    reports_10k = apply_multiple_testing_and_classify(reports_10k, cost_stress_map)

    # Sort ranking by Sharpe (desc), tie-break total_net_pnl_usdt (desc)
    ranked_sids = sorted(
        [s for s, r in reports_10k.items() if r.get("available")],
        key=lambda s: (float(reports_10k[s].get("sharpe_ratio", -99.0)), float(reports_10k[s].get("total_net_pnl_usdt", -1e9))),
        reverse=True,
    )

    # Build meta lookup for display names/horizons
    meta_by_sid = {m["strategy_id"]: m for m in PREREGISTERED_PHASE13B_CHALLENGERS}

    # 1. CRYPTO_PHASE13B_PROFITABILITY_RANKING.csv
    ranking_rows: list[dict[str, Any]] = []
    for rk, sid in enumerate(ranked_sids, 1):
        r = reports_10k[sid]
        m = meta_by_sid.get(sid) or {}
        ranking_rows.append(
            {
                "rank": rk,
                "strategy_id": sid,
                "letter_or_group": m.get("letter", "PORTFOLIO" if sid.startswith("P13B_PORT_") else ("PHASE13A" if sid.startswith("P12_") else "BENCH")),
                "native_timeframe": m.get("native_timeframe", "1d"),
                "exposure_direction": m.get("exposure_direction", "ADAPTIVE_LS" if sid.startswith("P13B_PORT_") else "BASELINE"),
                "eval_window": r.get("eval_window"),
                "research_verdict": r.get("research_verdict"),
                "net_pnl_10k_usdt": r.get("total_net_pnl_usdt"),
                "net_pnl_30k_usdt": r.get("net_pnl_30k_usdt"),
                "realized_net_pnl_10k_usdt": r.get("realized_net_pnl_usdt"),
                "unrealized_mtm_pnl_10k_usdt": r.get("unrealized_mtm_pnl_usdt"),
                "total_net_return_pct": r.get("total_net_return_pct"),
                "cagr_pct": r.get("cagr_pct"),
                "max_drawdown_pct": r.get("max_drawdown_pct"),
                "sharpe_ratio": r.get("sharpe_ratio"),
                "sortino_ratio": r.get("sortino_ratio"),
                "calmar_ratio": r.get("calmar_ratio"),
                "profit_factor": r.get("profit_factor"),
                "win_rate_pct": r.get("win_rate_pct"),
                "avg_win_usdt": r.get("avg_win_usdt"),
                "avg_loss_usdt": r.get("avg_loss_usdt"),
                "expected_net_per_trade_usdt": r.get("expected_net_return_per_trade_usdt"),
                "trade_count": r.get("trade_count"),
                "effective_sample_size": r.get("effective_sample_size"),
                "bootstrap_p_value": r.get("bootstrap_p_value"),
                "bh_fdr_q_value": r.get("bh_fdr_q_value"),
                "dsr_conservative_pooled": r.get("dsr_conservative_pooled"),
                "liquidations": r.get("liquidations"),
                "turnover_x_annual": r.get("turnover_x_annual"),
                "capital_utilization_pct": r.get("capital_utilization_pct"),
                "cost_2x_net_pnl_10k_usdt": r.get("cost_2x_net_pnl_10k_usdt"),
                "positive_regimes_count": len(r.get("positive_regimes") or []),
            }
        )
    _write_csv(
        PROJECT_ROOT / "CRYPTO_PHASE13B_PROFITABILITY_RANKING.csv",
        ranking_rows,
        list(ranking_rows[0].keys()) if ranking_rows else ["rank", "strategy_id"],
    )

    # 2. CRYPTO_PHASE13B_REGIME_PERFORMANCE.csv
    reg_rows: list[dict[str, Any]] = []
    for sid in ranked_sids:
        r = reports_10k[sid]
        rp = r.get("regime_performance") or {}
        cy = r.get("calendar_years") or {}
        reg_rows.append(
            {
                "strategy_id": sid,
                "research_verdict": r.get("research_verdict"),
                "bull_ret_pct": (rp.get("BULL_TREND") or {}).get("compound_return_pct"),
                "bull_sharpe": (rp.get("BULL_TREND") or {}).get("annualized_sharpe"),
                "bear_ret_pct": (rp.get("BEAR_TREND") or {}).get("compound_return_pct"),
                "bear_sharpe": (rp.get("BEAR_TREND") or {}).get("annualized_sharpe"),
                "sideways_ret_pct": (rp.get("SIDEWAYS") or {}).get("compound_return_pct"),
                "sideways_sharpe": (rp.get("SIDEWAYS") or {}).get("annualized_sharpe"),
                "high_vol_ret_pct": (rp.get("HIGH_VOLATILITY") or {}).get("compound_return_pct"),
                "high_vol_sharpe": (rp.get("HIGH_VOLATILITY") or {}).get("annualized_sharpe"),
                "y2022_ret_pct": (cy.get("2022") or {}).get("return_pct"),
                "y2023_ret_pct": (cy.get("2023") or {}).get("return_pct"),
                "y2024_ret_pct": (cy.get("2024") or {}).get("return_pct"),
                "y2025_ret_pct": (cy.get("2025") or {}).get("return_pct"),
                "y2026_ytd_ret_pct": (cy.get("2026") or {}).get("return_pct"),
            }
        )
    _write_csv(
        PROJECT_ROOT / "CRYPTO_PHASE13B_REGIME_PERFORMANCE.csv",
        reg_rows,
        list(reg_rows[0].keys()) if reg_rows else ["strategy_id"],
    )

    # 3. CRYPTO_PHASE13B_RECENT_WINDOW_RESULTS.csv
    win_rows: list[dict[str, Any]] = []
    for sid in ranked_sids:
        r = reports_10k[sid]
        rw = r.get("recent_windows") or {}
        row = {"strategy_id": sid, "research_verdict": r.get("research_verdict")}
        for w in ("last_7d", "last_30d", "last_90d", "last_180d", "last_365d"):
            d = rw.get(w) or {}
            row[f"{w}_ret_pct"] = d.get("return_pct")
            row[f"{w}_pnl_10k"] = d.get("net_pnl_10k_usdt")
            row[f"{w}_trades"] = d.get("trades")
        win_rows.append(row)
    _write_csv(
        PROJECT_ROOT / "CRYPTO_PHASE13B_RECENT_WINDOW_RESULTS.csv",
        win_rows,
        list(win_rows[0].keys()) if win_rows else ["strategy_id"],
    )

    # 4. CRYPTO_PHASE13B_COST_STRESS_TEST.csv
    cs_rows: list[dict[str, Any]] = []
    for sid in ranked_sids:
        cs = cost_stress_map.get(sid) or {}
        rb = robustness_map.get(sid) or {}
        cs_rows.append(
            {
                "strategy_id": sid,
                "cost_1_0x_pnl_10k": cs.get("1.0x_net_pnl_10k_usdt"),
                "cost_1_5x_pnl_10k": cs.get("1.5x_net_pnl_10k_usdt"),
                "cost_2_0x_pnl_10k": cs.get("2.0x_net_pnl_10k_usdt"),
                "cost_3_0x_pnl_10k": cs.get("3.0x_net_pnl_10k_usdt"),
                "cost_1_0x_sharpe": cs.get("1.0x_sharpe"),
                "cost_2_0x_sharpe": cs.get("2.0x_sharpe"),
                "regime_flip_15pct_pnl_10k": rb.get("regime_flip_15pct"),
                "signal_delay_1bar_pnl_10k": rb.get("signal_delay_1bar"),
                "missing_data_5pct_pnl_10k": rb.get("missing_data_5pct"),
                "adverse_stop_gap_50bps_pnl_10k": rb.get("adverse_stop_gap_50bps"),
                "survives_2x_cost": bool(float(cs.get("2.0x_net_pnl_10k_usdt") or 0.0) > 0.0),
            }
        )
    _write_csv(
        PROJECT_ROOT / "CRYPTO_PHASE13B_COST_STRESS_TEST.csv",
        cs_rows,
        list(cs_rows[0].keys()) if cs_rows else ["strategy_id"],
    )

    # 5. CRYPTO_PHASE13B_PORTFOLIO_COMPARISON.csv
    port_ids = [
        "P13B_PORT_EQUAL_WEIGHT_1X",
        "P13B_PORT_VOL_TARGET_1X",
        "P13B_PORT_RISK_PARITY_1X",
        "P13B_PORT_REGIME_DEPENDENT_1X",
        "P13B_PORT_DRAWDOWN_CONTROLLED_1X",
        "P13B_PORT_CONSERVATIVE_ENSEMBLE_1X",
        "P12_UNCOND_TRADELAB_TSMOM_1X",
        "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "P13B_BENCH_BTC_BUY_HOLD_1X",
        "P13B_BENCH_CASH_ZERO",
    ]
    port_rows: list[dict[str, Any]] = []
    for pid in port_ids:
        r = reports_10k.get(pid) or {}
        if not r.get("available"):
            continue
        tm = r.get("targets_met") or {}
        rp = r.get("regime_performance") or {}
        port_rows.append(
            {
                "portfolio_id": pid,
                "eval_window": r.get("eval_window"),
                "net_pnl_10k_usdt": r.get("total_net_pnl_usdt"),
                "net_pnl_30k_usdt": r.get("net_pnl_30k_usdt"),
                "cagr_pct": r.get("cagr_pct"),
                "max_drawdown_pct": r.get("max_drawdown_pct"),
                "sharpe_ratio": r.get("sharpe_ratio"),
                "sortino_ratio": r.get("sortino_ratio"),
                "calmar_ratio": r.get("calmar_ratio"),
                "cost_2x_net_pnl_10k_usdt": r.get("cost_2x_net_pnl_10k_usdt"),
                "bull_ret_pct": (rp.get("BULL_TREND") or {}).get("compound_return_pct"),
                "bear_ret_pct": (rp.get("BEAR_TREND") or {}).get("compound_return_pct"),
                "sideways_ret_pct": (rp.get("SIDEWAYS") or {}).get("compound_return_pct"),
                "high_vol_ret_pct": (rp.get("HIGH_VOLATILITY") or {}).get("compound_return_pct"),
                "target_cagr_ge_20": tm.get("cagr_ge_20pct"),
                "target_mdd_le_20": tm.get("mdd_le_20pct"),
                "target_sharpe_ge_1_0": tm.get("sharpe_ge_1_0"),
                "target_2x_cost_pos": tm.get("positive_under_2x_costs"),
                "target_ge_3_regimes_pos": tm.get("multi_regime_positive_ge_3"),
                "research_verdict": r.get("research_verdict"),
            }
        )
    _write_csv(
        PROJECT_ROOT / "CRYPTO_PHASE13B_PORTFOLIO_COMPARISON.csv",
        port_rows,
        list(port_rows[0].keys()) if port_rows else ["portfolio_id"],
    )

    # 6. CRYPTO_PHASE13B_BACKTEST_RESULTS.json
    qualifying = [
        sid
        for sid in ranked_sids
        if reports_10k[sid].get("research_verdict") == "QUALIFYING_RETROSPECTIVE_CANDIDATE_PAPER_ONLY"
    ]
    bt_out = {
        "phase": "PHASE_13B_ALL_REGIME_HISTORICAL_BACKTEST_RESULTS",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "retrospective_disclosure": RETROSPECTIVE_LABEL,
        "preregistration_sha256": preregistration_sha256(),
        "research_targets": PORTFOLIO_TARGETS,
        "total_strategies_evaluated": len(ranked_sids),
        "qualifying_retrospective_candidates": qualifying,
        "nested_walk_forward_audit": wf_meta,
        "strategies": reports_10k,
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13B_BACKTEST_RESULTS.json").write_text(
        json.dumps(bt_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Refresh External Research report with exact reproduction summary
    build_external_research_report(
        cfg,
        reproduction_summary={
            "total_strategies_evaluated": len(ranked_sids),
            "surviving_2x_cost_count": sum(1 for r in cs_rows if r.get("survives_2x_cost")),
            "qualifying_count": len(qualifying),
        },
    )

    # Section 10: Annual Reselection Readiness (verify 2027 fails closed today + dry-run verify historical 2026 boundary!)
    from datetime import datetime, timezone
    from crypto_assistant_v1.phase13b.portfolio_and_wf import _daily_returns_from_sim
    base_idx_ar = pd.DatetimeIndex(
        pd.to_datetime(all_sleeves_10k["P13B_BENCH_CASH_ZERO"]["equity_df"]["timestamp"], utc=True).dt.normalize()
    ).sort_values()
    sleeve_rets_ar = pd.DataFrame(
        {sid: _daily_returns_from_sim(all_sleeves_10k[sid], base_idx_ar) for sid in wf_meta["sleeve_pool"]},
        index=base_idx_ar,
    )
    check_2027_live = run_causal_annual_wf_reselection(
        sleeve_daily_returns=sleeve_rets_ar,
        daily_regime=universe["det_regime"],
        target_year=2027,
        as_of_utc=datetime.now(timezone.utc),
        dry_run_only=True,
        ledger_integrity_pass=None,
        cfg=cfg,
    )
    check_2026_hist = run_causal_annual_wf_reselection(
        sleeve_daily_returns=sleeve_rets_ar[sleeve_rets_ar.index <= pd.Timestamp("2025-12-31T00:00:00Z")],
        daily_regime=universe["det_regime"],
        target_year=2026,
        as_of_utc=datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc),
        dry_run_only=True,
        ledger_integrity_pass=True,
        cfg=cfg,
    )
    write_annual_reselection_runbook(
        cfg,
        live_2027_readiness_check=check_2027_live,
        historical_2026_dry_run_check=check_2026_hist,
    )
    bt_out["annual_reselection_readiness"] = {
        "live_2027_gate_check": check_2027_live,
        "historical_2026_dry_run_check": {
            "status": check_2026_hist.get("status"),
            "manifest_sha256": check_2026_hist.get("manifest_sha256"),
            "selected_regime_map": check_2026_hist.get("selected_regime_map"),
        },
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13B_BACKTEST_RESULTS.json").write_text(
        json.dumps(bt_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return bt_out
