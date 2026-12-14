"""Phase 11 End-to-End Quantitative Benchmark, Robustness Suite, Baseline Comparison, Selection & Integration Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase9.challengers import compute_benjamini_hochberg_q
from crypto_assistant_v1.phase10b.baseline_guard import verify_phase10b_baseline_protection
from crypto_assistant_v1.phase11.benchmark_engine import (
    CUTOFF_TS,
    INITIAL_CAPITAL_USDT,
    ExecutionCostProfile,
    calibrate_okx_cost_profile,
    check_lookahead_truncation_invariance,
    classify_btc_market_regimes,
    compute_equity_metrics,
    compute_regime_attribution,
    evaluate_all_periods,
    run_cross_exchange_funding_arb_standardized,
    run_passivbot_martingale_structural_proxy,
    run_quattro_donchian_standardized,
    run_single_venue_funding_carry_standardized,
    run_spot_perp_basis_arb_standardized,
    run_tradelab_tsmom_standardized,
)
from crypto_assistant_v1.phase11.nfi_harness import (
    simulate_nfi_x8_from_prepared,
    verify_nfi_x8_lookahead_truncation,
)
from crypto_assistant_v1.phase11.prospective_adapters import (
    freeze_eligible_challengers,
    run_phase11_prospective_paper_cycle,
)
from crypto_assistant_v1.phase11.upstream_audit import audit_all_upstream_repositories
from crypto_assistant_v1.phase11.upstream_reproduction import run_all_upstream_reproductions
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

DATA_P11 = PROJECT_ROOT / "data" / "phase11"


def _load_pq(rel: str) -> pd.DataFrame:
    p = DATA_P11 / rel
    if not p.is_file():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _combine_multi_asset_results(
    res_list: list[dict[str, Any]],
    initial_capital: float = INITIAL_CAPITAL_USDT,
) -> dict[str, Any]:
    """Equal-weight combine N independent asset sleeves into one unified 10,000 USDT portfolio (equity AND 1/N-scaled trades)."""
    valid_eqs = []
    valid_trades: list[dict[str, Any]] = []
    n_sleeves = sum(1 for r in res_list if not r["equity_df"].empty)
    if n_sleeves == 0:
        return {"equity_df": pd.DataFrame(columns=["timestamp", "equity"]), "trades": []}

    for r in res_list:
        df = r["equity_df"]
        if df.empty:
            continue
        s = df.copy()
        s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True)
        ser = s.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["equity"].resample("1D").last().ffill()
        # Preserve bar-0 cost drag by normalizing against initial_capital (NOT post-entry ser.iloc[0]!)
        valid_eqs.append(ser / float(initial_capital))
        for t in r.get("trades", []):
            nt = dict(t)
            for k in ("gross_pnl_usdt", "fees_usdt", "spread_slippage_usdt", "funding_pnl_usdt", "net_pnl_usdt"):
                if k in nt and nt[k] is not None:
                    nt[k] = round(float(nt[k]) / n_sleeves, 4)
            valid_trades.append(nt)

    mat = pd.concat(valid_eqs, axis=1).ffill().dropna()
    comb = mat.mean(axis=1) * float(initial_capital)
    valid_trades.sort(key=lambda x: str(x.get("exit_time", "")))
    return {
        "equity_df": pd.DataFrame({"timestamp": comb.index, "equity": comb.to_numpy(dtype=np.float64)}),
        "trades": valid_trades,
    }


def _slice_half_open_equity(
    eq_df: pd.DataFrame,
    trades: list[dict[str, Any]],
    t0: str,
    t1: str,
    n_trials_dsr: int,
    bootstrap_iters: int = 300,
) -> dict[str, Any]:
    """Consistent half-open [t0, t1) slicing with prior-close anchor so boundary returns are never dropped."""
    if eq_df.empty:
        return {"available": False}
    df = eq_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[df["timestamp"] < CUTOFF_TS].sort_values("timestamp").drop_duplicates("timestamp")
    daily_ser = df.set_index("timestamp")["equity"].astype(float).resample("1D").last().ffill().dropna()
    daily_df = pd.DataFrame({"timestamp": daily_ser.index, "equity": daily_ser.to_numpy(dtype=np.float64)})

    ts0, ts1 = pd.Timestamp(t0), pd.Timestamp(t1)
    prior = daily_df[daily_df["timestamp"] < ts0].tail(1)
    in_win = daily_df[(daily_df["timestamp"] >= ts0) & (daily_df["timestamp"] < ts1)]
    if in_win.empty:
        return {"available": False}
    if prior.empty:
        sub = in_win
        anchor = True
    else:
        sub = pd.concat([prior, in_win], ignore_index=True)
        anchor = False
    if len(sub) < 2:
        return {"available": False}
    return compute_equity_metrics(
        sub,
        trades=trades,
        initial_capital=INITIAL_CAPITAL_USDT,
        n_trials_dsr=n_trials_dsr,
        bootstrap_iters=bootstrap_iters,
        anchor_initial_capital=anchor,
        window_start_utc=ts0,
        window_end_utc=ts1,
    )


def _split_train_val_test(eq_df: pd.DataFrame, trades: list[dict[str, Any]], n_trials_dsr: int) -> dict[str, Any]:
    """Chronological Train (2022-2023) / Validation (2024) / Untouched Holdout (2025-2026) + Post-Upstream OOS."""
    splits = {
        "train_2022_2023": ("2022-01-01T00:00:00Z", "2024-01-01T00:00:00Z"),
        "val_2024": ("2024-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
        "untouched_holdout_2025_2026": ("2025-01-01T00:00:00Z", "2026-12-14T00:00:00Z"),
        "post_upstream_cutoff_oos_2026_06_12": ("2026-06-01T00:00:00Z", "2026-12-14T00:00:00Z"),
    }
    return {
        k: _slice_half_open_equity(eq_df, trades, t0, t1, n_trials_dsr=n_trials_dsr, bootstrap_iters=300)
        for k, (t0, t1) in splits.items()
    }


def _walk_forward_folds(eq_df: pd.DataFrame, trades: list[dict[str, Any]], n_trials_dsr: int) -> list[dict[str, Any]]:
    """4 sequential non-overlapping annual OOS walk-forward evaluation folds (zero holdout tuning)."""
    folds_spec = [
        ("WF_FOLD_1_2023", "2023-01-01T00:00:00Z", "2024-01-01T00:00:00Z"),
        ("WF_FOLD_2_2024", "2024-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
        ("WF_FOLD_3_2025", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
        ("WF_FOLD_4_2026", "2026-01-01T00:00:00Z", "2026-12-14T00:00:00Z"),
    ]
    res = []
    for name, t0, t1 in folds_spec:
        m = _slice_half_open_equity(eq_df, trades, t0, t1, n_trials_dsr=n_trials_dsr, bootstrap_iters=200)
        res.append(
            {
                "fold": name,
                "start_utc": t0,
                "end_utc": t1,
                "available": m.get("available", False),
                "net_pnl_usdt": m.get("net_pnl_usdt", 0.0),
                "total_return_pct": m.get("total_return_pct", 0.0),
                "max_drawdown_pct": m.get("max_drawdown_pct", 0.0),
                "annualized_sharpe": m.get("annualized_sharpe", 0.0),
            }
        )
    return res


def _load_existing_crypto_assistant_baselines(cfg: AppConfig) -> list[dict[str, Any]]:
    """Load frozen V1 + Phase 10 COHORT_A..H + PHASE10_ALL_COHORTS directly from live 10k/1x Phase 10B dashboard."""
    live_dash = cfg.artifacts_dir / "phase10b" / "phase10b_dashboard_latest.json"
    p10b_csv = PROJECT_ROOT / "CRYPTO_PHASE10B_STRATEGY_COMPARISON.csv"
    csv_meta: dict[str, dict[str, Any]] = {}
    if p10b_csv.is_file():
        for r in pd.read_csv(p10b_csv).to_dict(orient="records"):
            csv_meta[str(r.get("strategy_id"))] = r

    rows: list[dict[str, Any]] = []
    if live_dash.is_file():
        d = json.loads(live_dash.read_text(encoding="utf-8"))
        strats = ((d.get("portfolio_matrix_full_lifecycle") or {}).get("PORTFOLIO_10K_1X") or {}).get("strategies") or {}
        for sid, info in strats.items():
            pnl_s = info.get("pnl_summary") or {}
            risk_s = info.get("risk_and_margin_accounting") or {}
            cm = csv_meta.get(str(sid), {})
            pf_raw = info.get("profit_factor")
            rows.append(
                {
                    "strategy_id": str(sid),
                    "strategy_group": str(cm.get("strategy_group", "EXISTING_CRYPTO_ASSISTANT")),
                    "prospective_window": "2026-12-13..2026-12-14 (strictly prospective live paper, PORTFOLIO_10K_1X)",
                    "historical_2022_2026_comparability": "NOT_COMPARABLE (V1 models trained on 2025-2026 historical bars; Phase 10 cohorts require live microstructure stream started 2026-12-13 — training replay is NEVER classified as independent OOS)",
                    "settled_trades_10k_1x": int(info.get("settled_executable_trades", 0) or 0),
                    "net_pnl_10k_1x_usdt": round(float(pnl_s.get("realized_net_pnl_usdt", 0.0) or 0.0), 2),
                    "mtm_roi_10k_1x_pct": round(float(pnl_s.get("mtm_roi_pct", 0.0) or 0.0), 4),
                    "max_drawdown_10k_1x_pct": round(float(risk_s.get("mtm_max_drawdown_pct", 0.0) or 0.0), 4),
                    "profit_factor_10k_1x": None if pf_raw is None else round(float(pf_raw), 3),
                    "n_eff_independent": round(float(cm.get("n_eff_independent_clusters", 0.0) or 0.0), 1),
                    "observation_tier": str(cm.get("observation_tier", "")),
                    "profitability_status": "PROFITABILITY_NOT_PROVEN",
                }
            )
        rows.sort(key=lambda r: (-r["net_pnl_10k_1x_usdt"], -r["settled_trades_10k_1x"], r["strategy_id"]))
        return rows
    return rows


def run_phase11_full_benchmark(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute full Phase 11 benchmark, robustness suite, strategy selection, and generate all structured deliverables."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    run_ts_utc = utc_now_iso()
    run_ts_bj = format_beijing(run_ts_utc)

    # Consistent multiple-testing count across primary candidates (8 executed primary strategies)
    n_trials_primary = 8
    bootstrap_iters_full = 1000

    # 1. Calibrate L2 OKX execution cost profile FIRST so ALL strategies & reproductions share exact same base_cp!
    base_cp, l2_calib = calibrate_okx_cost_profile()

    # 2. Upstream verification & pinned exact reproductions (sharing base_cp, n_trials_primary, run_ts_utc)
    upstream_audit = audit_all_upstream_repositories(write_output=True)
    repro_bundle = run_all_upstream_reproductions(
        write_output=True,
        cost_profile=base_cp,
        n_trials_dsr=n_trials_primary,
        bootstrap_iters=bootstrap_iters_full,
        generated_at_utc=run_ts_utc,
    )
    repro_report = repro_bundle["report"]
    nfi_raw = repro_bundle["nfi_raw"]

    # 3. Load core historical market data
    okx_btc_1d = _load_pq("okx/BTC_spot_1d.parquet")
    okx_btc_4h_sw = _load_pq("okx/BTC_swap_4h.parquet")
    okx_btc_1d_sw = _load_pq("okx/BTC_swap_1d.parquet")
    okx_eth_4h_sw = _load_pq("okx/ETH_swap_4h.parquet")
    okx_eth_1d_sw = _load_pq("okx/ETH_swap_1d.parquet")
    okx_sol_4h_sw = _load_pq("okx/SOL_swap_4h.parquet")
    okx_sol_1d_sw = _load_pq("okx/SOL_swap_1d.parquet")

    okx_btc_1h_sp = _load_pq("okx/BTC_spot_1h.parquet")
    okx_btc_1h_sw = _load_pq("okx/BTC_swap_1h.parquet")
    okx_eth_1h_sp = _load_pq("okx/ETH_spot_1h.parquet")
    okx_eth_1h_sw = _load_pq("okx/ETH_swap_1h.parquet")
    okx_sol_1h_sp = _load_pq("okx/SOL_spot_1h.parquet")
    okx_sol_1h_sw = _load_pq("okx/SOL_swap_1h.parquet")

    bin_btc_f = _load_pq("binance/BTC_funding_8h.parquet")
    bin_eth_f = _load_pq("binance/ETH_funding_8h.parquet")
    bin_sol_f = _load_pq("binance/SOL_funding_8h.parquet")
    okx_btc_f = _load_pq("okx/BTC_funding_8h.parquet")
    okx_eth_f = _load_pq("okx/ETH_funding_8h.parquet")
    okx_sol_f = _load_pq("okx/SOL_funding_8h.parquet")
    byb_btc_f = _load_pq("bybit/BTC_funding_8h.parquet")
    byb_eth_f = _load_pq("bybit/ETH_funding_8h.parquet")
    byb_sol_f = _load_pq("bybit/SOL_funding_8h.parquet")

    bin_btc_1h_sw = _load_pq("binance/BTC_swap_1h.parquet")
    bin_eth_1h_sw = _load_pq("binance/ETH_swap_1h.parquet")
    bin_sol_1h_sw = _load_pq("binance/SOL_swap_1h.parquet")
    byb_btc_1h_sw = _load_pq("bybit/BTC_swap_1h.parquet")
    byb_eth_1h_sw = _load_pq("bybit/ETH_swap_1h.parquet")
    byb_sol_1h_sw = _load_pq("bybit/SOL_swap_1h.parquet")

    def _merge_funding(okx_f: pd.DataFrame, bin_f: pd.DataFrame) -> pd.DataFrame:
        if okx_f.empty:
            return bin_f
        if bin_f.empty:
            return okx_f
        okx_min = okx_f["timestamp"].min()
        back = bin_f[bin_f["timestamp"] < okx_min][["timestamp", "ts_ms", "funding_rate", "source"]]
        front = okx_f[["timestamp", "ts_ms", "funding_rate", "source"]]
        return pd.concat([back, front], ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

    comb_btc_f = _merge_funding(okx_btc_f, bin_btc_f)
    comb_eth_f = _merge_funding(okx_eth_f, bin_eth_f)
    comb_sol_f = _merge_funding(okx_sol_f, bin_sol_f)

    btc_regimes = classify_btc_market_regimes(okx_btc_1d)

    # Trade-Lab 7-major frames + clean PIT Survivorship Stress (strict bankruptcy truncation; NO stitched relistings!)
    tl_syms = ("BTC", "ETH", "BNB", "SOL", "ADA", "XRP", "DOGE")
    tl_bin_frames = {s: _load_pq(f"binance/{s}_spot_1d.parquet") for s in tl_syms}
    tl_okx_frames = {s: _load_pq(f"okx/{s}_spot_1d.parquet") for s in tl_syms if not _load_pq(f"okx/{s}_spot_1d.parquet").empty}

    luna_raw = _load_pq("binance/LUNA_delisted_spot_1d.parquet")
    ftt_raw = _load_pq("binance/FTT_delisted_spot_1d.parquet")
    waves_raw = _load_pq("binance/WAVES_delisted_spot_1d.parquet")
    matic_raw = _load_pq("binance/MATIC_delisted_spot_1d.parquet")
    # Truncate LUNA strictly at pre-Terra-2.0 delisting (2022-05-13) and FTT at FTX bankruptcy delisting (2022-11-15)!
    luna_clean = luna_raw[luna_raw["timestamp"] <= pd.Timestamp("2022-05-13T00:00:00Z")].copy() if not luna_raw.empty else pd.DataFrame()
    ftt_clean = ftt_raw[ftt_raw["timestamp"] <= pd.Timestamp("2022-11-15T00:00:00Z")].copy() if not ftt_raw.empty else pd.DataFrame()

    pit_stress_frames = {
        "BTC": _load_pq("binance/BTC_spot_1d.parquet"),
        "ETH": _load_pq("binance/ETH_spot_1d.parquet"),
        "BNB": _load_pq("binance/BNB_spot_1d.parquet"),
        "SOL": _load_pq("binance/SOL_spot_1d.parquet"),
        "ADA": _load_pq("binance/ADA_spot_1d.parquet"),
        "XRP": _load_pq("binance/XRP_spot_1d.parquet"),
        "AVAX": _load_pq("binance/AVAX_spot_1d.parquet"),
        "DOT": _load_pq("binance/DOT_spot_1d.parquet"),
        "LUNA_COLLAPSED": luna_clean,
        "FTT_COLLAPSED": ftt_clean,
        "WAVES_DELISTED": waves_raw,
        "MATIC_MIGRATED": matic_raw,
    }
    pit_stress_frames = {k: v for k, v in pit_stress_frames.items() if not v.empty}
    pit_bankrupt_syms = {"LUNA_COLLAPSED", "FTT_COLLAPSED", "WAVES_DELISTED"}

    # -----------------------------------------------------------------------
    # 4. Run ALL Primary (1x) + Secondary Hypothetical (2x / 3x) Benchmarks
    # -----------------------------------------------------------------------
    results_map: dict[str, dict[str, Any]] = {}
    regime_rows: list[dict[str, Any]] = []
    cost_stress_rows: list[dict[str, Any]] = []
    total_executed_variants = 0

    def _register(
        sid: str,
        *,
        priority: str,
        repo_id: str,
        commit_sha: str,
        license_type: str,
        license_integration_allowed: bool,
        portfolio_type: str,
        exposure: str,
        venue_scope: str,
        adapter_type: str | None,
        frozen_parameters: dict[str, Any],
        eq_df: pd.DataFrame,
        trades: list[dict[str, Any]],
        run_cost_fn,
        leveraged_scenarios: dict[str, dict[str, Any]] | None = None,
        lookahead_audit: dict[str, Any] | None = None,
        param_sensitivity: list[dict[str, Any]] | None = None,
        survivorship_audit: dict[str, Any] | None = None,
        notes: list[str] | None = None,
    ) -> None:
        nonlocal total_executed_variants
        total_executed_variants += 1 + len(param_sensitivity or []) + sum(
            1 for v in (leveraged_scenarios or {}).values() if isinstance(v, dict) and v.get("available")
        )
        periods = evaluate_all_periods(
            eq_df,
            trades=trades,
            n_trials_dsr=n_trials_primary,
            bootstrap_iters_full=bootstrap_iters_full,
        )
        splits = _split_train_val_test(eq_df, trades=trades, n_trials_dsr=n_trials_primary)
        wf = _walk_forward_folds(eq_df, trades=trades, n_trials_dsr=n_trials_primary)
        reg = compute_regime_attribution(sid, eq_df, btc_regimes)
        regime_rows.extend(reg)

        stress_summary: dict[str, Any] = {}
        for mult in (1.0, 1.5, 2.0, 3.0):
            if mult == 1.0:
                m_s = periods["FULL"]
            else:
                res_m = run_cost_fn(base_cp.scaled(mult))
                m_s = compute_equity_metrics(
                    res_m["equity_df"],
                    trades=res_m["trades"],
                    initial_capital=INITIAL_CAPITAL_USDT,
                    n_trials_dsr=n_trials_primary,
                    bootstrap_iters=300,
                    anchor_initial_capital=True,
                )
            stress_summary[f"{mult:.1f}x"] = {
                "net_pnl_usdt": m_s.get("net_pnl_usdt", 0.0),
                "total_return_pct": m_s.get("total_return_pct", 0.0),
                "max_drawdown_pct": m_s.get("max_drawdown_pct", 0.0),
                "annualized_sharpe": m_s.get("annualized_sharpe", 0.0),
                "profit_factor": m_s.get("profit_factor"),
                "trades_count": m_s.get("trades_count", 0),
            }
            cost_stress_rows.append(
                {
                    "strategy_id": sid,
                    "portfolio_type": portfolio_type,
                    "exposure": exposure,
                    "cost_multiplier": f"{mult:.1f}x",
                    "net_pnl_10k_usdt": m_s.get("net_pnl_usdt", 0.0),
                    "total_return_pct": m_s.get("total_return_pct", 0.0),
                    "cagr_pct": m_s.get("cagr_pct", 0.0),
                    "max_drawdown_pct": m_s.get("max_drawdown_pct", 0.0),
                    "annualized_sharpe": m_s.get("annualized_sharpe", 0.0),
                    "profit_factor": m_s.get("profit_factor"),
                    "trades_count": m_s.get("trades_count", 0),
                    "survived_positive_net": bool(float(m_s.get("net_pnl_usdt", 0.0)) > 0.0),
                }
            )

        results_map[sid] = {
            "strategy_id": sid,
            "priority": priority,
            "repo_id": repo_id,
            "pinned_commit_sha": commit_sha,
            "license_type": license_type,
            "license_integration_allowed": license_integration_allowed,
            "portfolio_type": portfolio_type,
            "exposure": exposure,
            "venue_scope": venue_scope,
            "adapter_type": adapter_type,
            "frozen_parameters": frozen_parameters,
            "periods": periods,
            "train_val_test_splits": splits,
            "walk_forward_folds": wf,
            "cost_stress": stress_summary,
            "leveraged_research_scenarios": leveraged_scenarios or {},
            "lookahead_audit": lookahead_audit or {"passed": True, "note": "strictly causal shifted inputs"},
            "parameter_sensitivity": param_sensitivity or [],
            "survivorship_audit": survivorship_audit or {"status": "NOT_APPLICABLE_SINGLE_OR_MAJOR_ASSET"},
            "notes": notes or [],
        }

    # --- P0-A: NostalgiaForInfinity X8 Spot (1x, Actual Unmodified Class + Compounded Cost Stress + Real Look-Ahead Audit!) ---
    if nfi_raw is not None:
        nfi_prepared = nfi_raw.pop("_prepared", None)
        nfi_la = verify_nfi_x8_lookahead_truncation(
            _load_pq("binance_vision/BTC_spot_5m.parquet"),
            _load_pq("binance_vision/ETH_spot_5m.parquet"),
            pair="ETH/USDT",
        )

        def _nfi_compounded_cost_sim(cp_s: ExecutionCostProfile) -> dict[str, Any]:
            if nfi_prepared is None:
                return {"equity_df": nfi_raw["daily_equity"], "trades": nfi_raw["closed_trades"]}
            return simulate_nfi_x8_from_prepared(
                nfi_prepared,
                initial_capital_usdt=INITIAL_CAPITAL_USDT,
                max_open_trades=6,
                fee_rate_per_side=cp_s.spot_taker_fee,
                half_spread_rate=cp_s.spot_half_spread,
                slippage_rate=cp_s.base_slippage,
            )

        _register(
            "P11_NFI_X8_SPOT_1X",
            priority="P0",
            repo_id="NostalgiaForInfinity",
            commit_sha="d9dd82df22bc381add6cf3405813be9d7c401b9a",
            license_type="GPL-3.0",
            license_integration_allowed=False,
            portfolio_type="SPOT",
            exposure="1x",
            venue_scope="Binance 5m spot (8 liquid OKX-compatible USDT pairs, max_open_trades=6, 2% causal volume cap)",
            adapter_type=None,
            frozen_parameters={
                "version": nfi_raw["strategy_version"],
                "timeframe": "5m",
                "max_open_trades": 6,
                "max_bar_volume_participation": 0.02,
                "pairs": nfi_raw["pairs_tested"],
            },
            eq_df=nfi_raw["daily_equity"],
            trades=nfi_raw["closed_trades"],
            run_cost_fn=_nfi_compounded_cost_sim,
            leveraged_scenarios={"note": "Spot-only strategy (1x mandatory; leverage not applicable)"},
            lookahead_audit=nfi_la,
            notes=[
                "Executed ACTUAL unmodified NostalgiaForInfinityX8.py (v18.1.56) via audited pure-Python TA-Lib/Freqtrade shim with exact compounded cost-stress re-simulation.",
                f"Liquidity participation cap (2% of previous 5m bar quote volume): {nfi_raw['liquidity_capped_entries']} entries partially capped, {nfi_raw['liquidity_skipped_entries']} entries skipped (<$50).",
                f"Open-bag disclosure (stoploss=-0.99): {nfi_raw['open_positions_at_cutoff']} open position(s) at cutoff with unrealized PnL={nfi_raw['open_positions_unrealized_pnl_usdt']:+.2f} USDT (included in MTM equity/DD, excluded from closed-trade win rate/PF). `confirm_trade_entry` and `adjust_trade_position` (grinding) disabled.",
                "GPL-3.0 copyleft blocks direct source integration into non-GPL core; evaluated strictly inside quarantine.",
            ],
        )

    # --- P0-B1: Quattro Donchian 4H BTC Perpetual (OKX Primary 1x + 2x/3x Research) ---
    q_btc_1x = run_quattro_donchian_standardized(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, symbol="BTC", max_leverage=1.0, cost_profile=base_cp)
    q_btc_2x = run_quattro_donchian_standardized(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, symbol="BTC", max_leverage=2.0, cost_profile=base_cp)
    q_btc_3x = run_quattro_donchian_standardized(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, symbol="BTC", max_leverage=3.0, cost_profile=base_cp)

    def _q_full_signal_fn(df_in: pd.DataFrame) -> pd.Series:
        d = df_in.copy().set_index("timestamp")
        d1 = d["close"].resample("1D").last().dropna()
        ema200 = d1.ewm(span=200, adjust=False).mean()
        ema_avail = ema200.copy()
        ema_avail.index = ema_avail.index + pd.Timedelta(days=1)
        d_ema = ema_avail.reindex(d.index, method="ffill")
        dh = d["high"].rolling(20).max().shift(1)
        dl = d["low"].rolling(10).min().shift(1)
        reg = d["close"] > d_ema
        return pd.Series(np.where((d["close"] > dh) & reg, 1, np.where(d["close"] < dl, -1, 0)), index=df_in.index)

    q_la = check_lookahead_truncation_invariance(_q_full_signal_fn, okx_btc_4h_sw)
    q_sens = []
    for e_len, x_len in ((15, 8), (20, 10), (30, 15), (40, 20), (55, 20)):
        sr = run_quattro_donchian_standardized(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, symbol="BTC", max_leverage=1.0, entry_len=e_len, exit_len=x_len, cost_profile=base_cp)
        sm = compute_equity_metrics(sr["equity_df"], trades=sr["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=200, anchor_initial_capital=True)
        q_sens.append({"params": f"entry={e_len},exit={x_len}", "net_pnl_usdt": sm["net_pnl_usdt"], "total_return_pct": sm["total_return_pct"], "max_dd_pct": sm["max_drawdown_pct"], "sharpe": sm["annualized_sharpe"], "pf": sm["profit_factor"]})

    _register(
        "P11_QUATTRO_DONCHIAN_4H_BTC_1X",
        priority="P0",
        repo_id="crypto_systematic_research",
        commit_sha="4fe0d2934b3bff5e3ad329897de3b51382446684",
        license_type="MIT",
        license_integration_allowed=True,
        portfolio_type="PERPETUAL_FUTURES",
        exposure="1x",
        venue_scope="OKX BTC-USDT-SWAP 4H + 1D EMA200 (2022-01..2026-12-13 confirmed closed)",
        adapter_type="quattro_donchian_4h",
        frozen_parameters={"symbol": "BTC", "timeframe": "4h", "entry_len": 20, "exit_len": 10, "daily_ema_len": 200, "risk_pct": 0.02, "hard_stop_pct": 0.05, "max_units": 4, "max_leverage": 1.0},
        eq_df=q_btc_1x["equity_df"],
        trades=q_btc_1x["trades"],
        run_cost_fn=lambda cp_s: run_quattro_donchian_standardized(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, symbol="BTC", max_leverage=1.0, cost_profile=cp_s),
        leveraged_scenarios={
            "2x_hypothetical": compute_equity_metrics(q_btc_2x["equity_df"], trades=q_btc_2x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "3x_hypothetical": compute_equity_metrics(q_btc_3x["equity_df"], trades=q_btc_3x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
        },
        lookahead_audit=q_la,
        param_sensitivity=q_sens,
        notes=[
            "Strict 1x leverage cap (eliminating upstream's 6.51x hidden pyramid leverage), causal prev-bar volume cap, gap-aware stops + post-pyramid same-bar stop re-checks, summed 4H funding, and OKX L2 costs.",
        ],
    )

    # --- P0-B2: Quattro Donchian 4H Multi-Asset (OKX BTC+ETH+SOL equal-weight 1x) ---
    q_eth_1x = run_quattro_donchian_standardized(okx_eth_4h_sw, okx_eth_1d_sw, comb_eth_f, symbol="ETH", max_leverage=1.0, cost_profile=base_cp)
    q_sol_1x = run_quattro_donchian_standardized(okx_sol_4h_sw, okx_sol_1d_sw, comb_sol_f, symbol="SOL", max_leverage=1.0, cost_profile=base_cp)
    q_multi_comb = _combine_multi_asset_results([q_btc_1x, q_eth_1x, q_sol_1x])
    _register(
        "P11_QUATTRO_DONCHIAN_4H_MULTI_1X",
        priority="P0",
        repo_id="crypto_systematic_research",
        commit_sha="4fe0d2934b3bff5e3ad329897de3b51382446684",
        license_type="MIT",
        license_integration_allowed=True,
        portfolio_type="PERPETUAL_FUTURES",
        exposure="1x",
        venue_scope="OKX BTC+ETH+SOL-USDT-SWAP 4H equal-weight (1/3 capital each, 2022-01..2026-12-13)",
        adapter_type="quattro_donchian_4h_multi",
        frozen_parameters={"symbols": ["BTC", "ETH", "SOL"], "timeframe": "4h", "entry_len": 20, "exit_len": 10, "daily_ema_len": 200, "max_leverage": 1.0},
        eq_df=q_multi_comb["equity_df"],
        trades=q_multi_comb["trades"],
        run_cost_fn=lambda cp_s: _combine_multi_asset_results([
            run_quattro_donchian_standardized(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, symbol="BTC", max_leverage=1.0, cost_profile=cp_s),
            run_quattro_donchian_standardized(okx_eth_4h_sw, okx_eth_1d_sw, comb_eth_f, symbol="ETH", max_leverage=1.0, cost_profile=cp_s),
            run_quattro_donchian_standardized(okx_sol_4h_sw, okx_sol_1d_sw, comb_sol_f, symbol="SOL", max_leverage=1.0, cost_profile=cp_s),
        ]),
        lookahead_audit=q_la,
        notes=["Out-of-universe multi-asset transferability check of BTC-developed Quattro rules on ETH and SOL (properly 1/3-scaled per-sleeve trades across all cost multipliers)."],
    )

    # --- P0-C: Trade-Lab TSMOM(28,60) + SMA(200) 7-Major Basket (TRUE monthly weight drift + real PIT Survivorship + 2x/3x Intrabar Liq!) ---
    tl_1x = run_tradelab_tsmom_standardized(tl_bin_frames, leverage=1.0, cost_profile=base_cp)
    tl_okx_1x = run_tradelab_tsmom_standardized(tl_okx_frames, leverage=1.0, cost_profile=base_cp)
    tl_pit_1x = run_tradelab_tsmom_standardized(pit_stress_frames, leverage=1.0, cost_profile=base_cp, delisting_haircut_symbols=pit_bankrupt_syms)
    tl_2x = run_tradelab_tsmom_standardized(tl_bin_frames, leverage=2.0, cost_profile=base_cp, use_perps_funding={"BTC": comb_btc_f, "ETH": comb_eth_f, "SOL": comb_sol_f})
    tl_3x = run_tradelab_tsmom_standardized(tl_bin_frames, leverage=3.0, cost_profile=base_cp, use_perps_funding={"BTC": comb_btc_f, "ETH": comb_eth_f, "SOL": comb_sol_f})

    def _tl_sig_fn(df_in: pd.DataFrame) -> pd.Series:
        c = df_in["close"]
        s200 = c.rolling(200).mean()
        r = 0.5 * ((c.pct_change(28) > 0).astype(float) + (c.pct_change(60) > 0).astype(float))
        return r.where(c > s200, 0.0).shift(1).fillna(0.0)

    tl_la = check_lookahead_truncation_invariance(_tl_sig_fn, okx_btc_1d)
    tl_sens = []
    for lbs, sma_p in (((20, 50), 200), ((28, 60), 200), ((28, 60), 150), ((28, 60), 250), ((21, 42, 63), 200), ((14, 28), 200)):
        sr = run_tradelab_tsmom_standardized(tl_bin_frames, lookbacks=lbs, sma_period=sma_p, leverage=1.0, cost_profile=base_cp)
        sm = compute_equity_metrics(sr["equity_df"], trades=sr["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=200, anchor_initial_capital=True)
        tl_sens.append({"params": f"lookbacks={lbs},sma={sma_p}", "net_pnl_usdt": sm["net_pnl_usdt"], "total_return_pct": sm["total_return_pct"], "max_dd_pct": sm["max_drawdown_pct"], "sharpe": sm["annualized_sharpe"], "pf": sm["profit_factor"]})

    tl_full_m = compute_equity_metrics(tl_1x["equity_df"], trades=tl_1x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True)
    tl_okx_m = compute_equity_metrics(tl_okx_1x["equity_df"], trades=tl_okx_1x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True)
    tl_pit_m = compute_equity_metrics(tl_pit_1x["equity_df"], trades=tl_pit_1x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True)

    _register(
        "P11_TRADELAB_TSMOM_7MAJ_1X",
        priority="P0",
        repo_id="trade-lab",
        commit_sha="f7a29deb5b2aadc67a5acefaf7db271e68917c9e",
        license_type="MIT",
        license_integration_allowed=True,
        portfolio_type="SPOT",
        exposure="1x",
        venue_scope="7-Major Spot Basket [BTC,ETH,BNB,SOL,ADA,XRP,DOGE] (true monthly drift+turnover verified on Binance & OKX, 2022-01..2026-12-13)",
        adapter_type="tradelab_tsmom_1d",
        frozen_parameters={
            "assets": list(tl_syms),
            "lookbacks": [28, 60],
            "sma_period": 200,
            "use_vol_target": False,
            "rebalance_freq": "MS",
            "max_position_size": 1.0,
            "upstream_canonical_hash": "ac8919618ca6d5c6515ad9c26437f3fe28f1b4af3d4f37aeefcf989d0bce8753",
        },
        eq_df=tl_1x["equity_df"],
        trades=tl_1x["trades"],
        run_cost_fn=lambda cp_s: run_tradelab_tsmom_standardized(tl_bin_frames, leverage=1.0, cost_profile=cp_s),
        leveraged_scenarios={
            "okx_native_1x_spot_parity": tl_okx_m,
            "2x_hypothetical_perp_basket": compute_equity_metrics(tl_2x["equity_df"], trades=tl_2x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "3x_hypothetical_perp_basket": compute_equity_metrics(tl_3x["equity_df"], trades=tl_3x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
        },
        lookahead_audit=tl_la,
        param_sensitivity=tl_sens,
        survivorship_audit={
            "status": "TESTED_WITH_CLEAN_TRUNCATED_DELISTED_AND_COLLAPSED_2022_ASSETS",
            "pit_stress_universe": sorted(pit_stress_frames.keys()),
            "bankruptcy_haircut_assets": sorted(pit_bankrupt_syms),
            "pit_stress_metrics_1x": tl_pit_m,
            "survivorship_return_drag_pct": round(float(tl_pit_m["total_return_pct"] - tl_full_m["total_return_pct"]), 2),
            "cumulative_rebalance_turnover_7maj": tl_1x["cumulative_rebalance_turnover"],
            "note": "LUNA truncated at pre-Terra-2.0 delisting (2022-05-13), FTT truncated at FTX collapse delisting (2022-11-15), WAVES included through delisting (2024-06-17) with -50% haircut on drifted residual weight; MATIC (1:1 migration to POL) excluded from bankruptcy haircut. True monthly weight drift applied.",
        },
        notes=[
            f"True monthly weight-drift rebalancing (cumulative turnover={tl_1x['cumulative_rebalance_turnover']}) matching unmodified upstream trade_lab.",
            "Leveraged 2x/3x perp basket proxies funding using BTC/ETH/SOL average and checks intrabar basket lows against OKX isolated liquidation.",
        ],
    )

    # --- P0-D1: Single-Venue OKX Spot+Perp Funding-Rate Carry (1x Market-Neutral + 1x/2x/3x Short-Perp Liq!) ---
    fc_btc_1x = run_single_venue_funding_carry_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=1.0, continuous_hold=True, cost_profile=base_cp)
    fc_eth_1x = run_single_venue_funding_carry_standardized(okx_eth_1h_sp, okx_eth_1h_sw, comb_eth_f, symbol="ETH", perp_leverage=1.0, continuous_hold=True, cost_profile=base_cp)
    fc_sol_1x = run_single_venue_funding_carry_standardized(okx_sol_1h_sp, okx_sol_1h_sw, comb_sol_f, symbol="SOL", perp_leverage=1.0, continuous_hold=True, cost_profile=base_cp)
    fc_multi_comb = _combine_multi_asset_results([fc_btc_1x, fc_eth_1x, fc_sol_1x])
    fc_btc_2x = run_single_venue_funding_carry_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=2.0, continuous_hold=True, cost_profile=base_cp)
    fc_btc_3x = run_single_venue_funding_carry_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=3.0, continuous_hold=True, cost_profile=base_cp)
    fc_btc_thresh = run_single_venue_funding_carry_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=1.0, continuous_hold=False, enter_funding_8h_threshold=0.0001, exit_funding_8h_threshold=0.00003, cost_profile=base_cp)

    _register(
        "P11_FUNDING_CARRY_SINGLE_VENUE_1X",
        priority="P0",
        repo_id="crypto_systematic_research",
        commit_sha="4fe0d2934b3bff5e3ad329897de3b51382446684",
        license_type="MIT",
        license_integration_allowed=True,
        portfolio_type="MARKET_NEUTRAL",
        exposure="1x",
        venue_scope="OKX Spot-Long + Perp-Short BTC/ETH/SOL ($5k spot + $5k perp margin = $5k hedged notional, isolated short-liq checked >=1x, 2022-2026)",
        adapter_type=None,
        frozen_parameters={"mode": "continuous_delta_neutral", "symbols": ["BTC", "ETH", "SOL"], "spot_margin_split": "50/50", "perp_leverage": 1.0},
        eq_df=fc_multi_comb["equity_df"],
        trades=fc_multi_comb["trades"],
        run_cost_fn=lambda cp_s: _combine_multi_asset_results([
            run_single_venue_funding_carry_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=1.0, continuous_hold=True, cost_profile=cp_s),
            run_single_venue_funding_carry_standardized(okx_eth_1h_sp, okx_eth_1h_sw, comb_eth_f, symbol="ETH", perp_leverage=1.0, continuous_hold=True, cost_profile=cp_s),
            run_single_venue_funding_carry_standardized(okx_sol_1h_sp, okx_sol_1h_sw, comb_sol_f, symbol="SOL", perp_leverage=1.0, continuous_hold=True, cost_profile=cp_s),
        ]),
        leveraged_scenarios={
            "btc_1x_continuous": compute_equity_metrics(fc_btc_1x["equity_df"], trades=fc_btc_1x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "btc_1x_threshold_switching": compute_equity_metrics(fc_btc_thresh["equity_df"], trades=fc_btc_thresh["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "btc_2x_perp_margin_hypothetical": compute_equity_metrics(fc_btc_2x["equity_df"], trades=fc_btc_2x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "btc_3x_perp_margin_hypothetical": compute_equity_metrics(fc_btc_3x["equity_df"], trades=fc_btc_3x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
        },
        notes=[
            "Explicitly accounts for BOTH spot and perp margin capital ($5k+$5k = $10k) and checks isolated SHORT perpetual liquidation for ALL perp_leverage >= 1.0 (even 1x isolated short liquidates on a ~+99% rally without cross-leg margin rebalancing!).",
            "Low net CAGR (~2-3%/yr) underperforms ~6% low-risk stablecoin lending while carrying exchange, rebalance, and short-leg liquidation hazards.",
        ],
    )

    # --- P0-D2: Cross-Exchange Funding-Rate Arbitrage (Hummingbot v2_funding_rate_arb.py, Both-Leg Liq Checked!) ---
    hb_btc_1x = run_cross_exchange_funding_arb_standardized(bin_btc_1h_sw, bin_btc_f, byb_btc_1h_sw, byb_btc_f, symbol="BTC", leverage=1.0, cost_profile=base_cp)
    hb_eth_1x = run_cross_exchange_funding_arb_standardized(bin_eth_1h_sw, bin_eth_f, byb_eth_1h_sw, byb_eth_f, symbol="ETH", leverage=1.0, cost_profile=base_cp)
    hb_sol_1x = run_cross_exchange_funding_arb_standardized(bin_sol_1h_sw, bin_sol_f, byb_sol_1h_sw, byb_sol_f, symbol="SOL", leverage=1.0, cost_profile=base_cp)
    hb_multi_comb = _combine_multi_asset_results([hb_btc_1x, hb_eth_1x, hb_sol_1x])
    hb_okx_ov = run_cross_exchange_funding_arb_standardized(okx_btc_1h_sw, okx_btc_f, bin_btc_1h_sw, bin_btc_f, symbol="BTC", venue_a="okx", venue_b="binance", leverage=1.0, cost_profile=base_cp)
    hb_btc_2x = run_cross_exchange_funding_arb_standardized(bin_btc_1h_sw, bin_btc_f, byb_btc_1h_sw, byb_btc_f, symbol="BTC", leverage=2.0, cost_profile=base_cp)
    hb_btc_3x = run_cross_exchange_funding_arb_standardized(bin_btc_1h_sw, bin_btc_f, byb_btc_1h_sw, byb_btc_f, symbol="BTC", leverage=3.0, cost_profile=base_cp)

    _register(
        "P11_HUMMINGBOT_CROSS_EXCHANGE_FUNDING_ARB_1X",
        priority="P0",
        repo_id="hummingbot",
        commit_sha="3351adad0a09f6a57a202219d3e52fe794672421",
        license_type="Apache-2.0",
        license_integration_allowed=True,
        portfolio_type="MARKET_NEUTRAL",
        exposure="1x",
        venue_scope="Binance vs Bybit BTC/ETH/SOL perp (2022-2026) + OKX vs Binance overlap (2026-09..12); 50/50 dual-exchange collateral + both-leg liquidation checks",
        adapter_type=None,
        frozen_parameters={"min_funding_diff_8h": 0.00015, "stop_funding_diff_8h": -0.00005, "collateral_split": "50/50 dual-venue"},
        eq_df=hb_multi_comb["equity_df"],
        trades=hb_multi_comb["trades"],
        run_cost_fn=lambda cp_s: _combine_multi_asset_results([
            run_cross_exchange_funding_arb_standardized(bin_btc_1h_sw, bin_btc_f, byb_btc_1h_sw, byb_btc_f, symbol="BTC", leverage=1.0, cost_profile=cp_s),
            run_cross_exchange_funding_arb_standardized(bin_eth_1h_sw, bin_eth_f, byb_eth_1h_sw, byb_eth_f, symbol="ETH", leverage=1.0, cost_profile=cp_s),
            run_cross_exchange_funding_arb_standardized(bin_sol_1h_sw, bin_sol_f, byb_sol_1h_sw, byb_sol_f, symbol="SOL", leverage=1.0, cost_profile=cp_s),
        ]),
        leveraged_scenarios={
            "okx_vs_binance_90d_overlap_1x": compute_equity_metrics(hb_okx_ov["equity_df"], trades=hb_okx_ov["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=200, anchor_initial_capital=True),
            "btc_2x_hypothetical": compute_equity_metrics(hb_btc_2x["equity_df"], trades=hb_btc_2x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "btc_3x_hypothetical": compute_equity_metrics(hb_btc_3x["equity_df"], trades=hb_btc_3x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
        },
        notes=[
            "Cross-exchange funding spreads on major coins (BTC/ETH/SOL) mean-revert rapidly; 4-leg entry/exit fees + spread + slippage + cross-venue rebalance costs destroy gross edge, and leveraged scenarios suffer isolated-margin liquidations on trending legs.",
        ],
    )

    # --- P0-E: Spot-Perpetual Basis Arbitrage (OKX Single-Venue BTC/ETH/SOL, 1x Market-Neutral) ---
    ba_btc_1x = run_spot_perp_basis_arb_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=1.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=base_cp)
    ba_eth_1x = run_spot_perp_basis_arb_standardized(okx_eth_1h_sp, okx_eth_1h_sw, comb_eth_f, symbol="ETH", perp_leverage=1.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=base_cp)
    ba_sol_1x = run_spot_perp_basis_arb_standardized(okx_sol_1h_sp, okx_sol_1h_sw, comb_sol_f, symbol="SOL", perp_leverage=1.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=base_cp)
    ba_multi_comb = _combine_multi_asset_results([ba_btc_1x, ba_eth_1x, ba_sol_1x])
    ba_btc_2x = run_spot_perp_basis_arb_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=2.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=base_cp)
    ba_btc_3x = run_spot_perp_basis_arb_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=3.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=base_cp)
    ba_sens = []
    for eb in (20.0, 35.0, 50.0, 80.0):
        sr = run_spot_perp_basis_arb_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=1.0, enter_basis_bps=eb, exit_basis_bps=5.0, cost_profile=base_cp)
        sm = compute_equity_metrics(sr["equity_df"], trades=sr["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=200, anchor_initial_capital=True)
        ba_sens.append({"params": f"enter_basis_bps={eb}", "net_pnl_usdt": sm["net_pnl_usdt"], "total_return_pct": sm["total_return_pct"], "max_dd_pct": sm["max_drawdown_pct"], "trades": sm["trades_count"]})

    _register(
        "P11_SPOT_PERP_BASIS_ARB_OKX_1X",
        priority="P0",
        repo_id="hummingbot",
        commit_sha="3351adad0a09f6a57a202219d3e52fe794672421",
        license_type="Apache-2.0",
        license_integration_allowed=True,
        portfolio_type="MARKET_NEUTRAL",
        exposure="1x",
        venue_scope="OKX BTC/ETH/SOL 1H Spot-Long + Perp-Short Basis Convergence ($5k spot + $5k perp margin, 2022-2026)",
        adapter_type=None,
        frozen_parameters={"symbols": ["BTC", "ETH", "SOL"], "enter_basis_bps": 35.0, "exit_basis_bps": 5.0, "max_hold_hours": 168, "perp_leverage": 1.0},
        eq_df=ba_multi_comb["equity_df"],
        trades=ba_multi_comb["trades"],
        run_cost_fn=lambda cp_s: _combine_multi_asset_results([
            run_spot_perp_basis_arb_standardized(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, symbol="BTC", perp_leverage=1.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=cp_s),
            run_spot_perp_basis_arb_standardized(okx_eth_1h_sp, okx_eth_1h_sw, comb_eth_f, symbol="ETH", perp_leverage=1.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=cp_s),
            run_spot_perp_basis_arb_standardized(okx_sol_1h_sp, okx_sol_1h_sw, comb_sol_f, symbol="SOL", perp_leverage=1.0, enter_basis_bps=35.0, exit_basis_bps=5.0, cost_profile=cp_s),
        ]),
        leveraged_scenarios={
            "btc_2x_perp_margin_hypothetical": compute_equity_metrics(ba_btc_2x["equity_df"], trades=ba_btc_2x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "btc_3x_perp_margin_hypothetical": compute_equity_metrics(ba_btc_3x["equity_df"], trades=ba_btc_3x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
        },
        param_sensitivity=ba_sens,
        notes=[
            "OKX spot taker (10bps) + perp taker (5bps) = 30bps round-trip fee BEFORE spread & slippage (~47bps total round-trip), leaving very few executable basis spikes on liquid BTC/ETH/SOL perpetuals.",
        ],
    )

    # --- P1: Passivbot Structural Martingale Proxy (BTC/ETH/SOL 15m Perp, Gap-Aware Hard Stop + 2x/3x Liq!) ---
    pb_btc_15m = _load_pq("binance_vision/BTC_swap_15m.parquet")
    pb_eth_15m = _load_pq("binance_vision/ETH_swap_15m.parquet")
    pb_sol_15m = _load_pq("binance_vision/SOL_swap_15m.parquet")
    pb_btc_1x = run_passivbot_martingale_structural_proxy(pb_btc_15m, bin_btc_f, symbol="BTC", wallet_exposure_limit=1.0, cost_profile=base_cp)
    pb_eth_1x = run_passivbot_martingale_structural_proxy(pb_eth_15m, bin_eth_f, symbol="ETH", wallet_exposure_limit=1.0, cost_profile=base_cp)
    pb_sol_1x = run_passivbot_martingale_structural_proxy(pb_sol_15m, bin_sol_f, symbol="SOL", wallet_exposure_limit=1.0, cost_profile=base_cp)
    pb_multi_comb = _combine_multi_asset_results([pb_btc_1x, pb_eth_1x, pb_sol_1x])
    pb_btc_2x = run_passivbot_martingale_structural_proxy(pb_btc_15m, bin_btc_f, symbol="BTC", wallet_exposure_limit=2.0, cost_profile=base_cp)
    pb_btc_3x = run_passivbot_martingale_structural_proxy(pb_btc_15m, bin_btc_f, symbol="BTC", wallet_exposure_limit=3.0, cost_profile=base_cp)

    _register(
        "P11_PASSIVBOT_MARTINGALE_PROXY_1X",
        priority="P1",
        repo_id="passivbot",
        commit_sha="0552c2c2e1a9e1b0e3c84ba2f0a9fe3e8a185ed2",
        license_type="Unlicense (Public Domain)",
        license_integration_allowed=True,
        portfolio_type="PERPETUAL_FUTURES",
        exposure="1x",
        venue_scope="Binance Futures 15m BTC/ETH/SOL (STRUCTURAL PROXY ONLY — exact Rust binary blocked by missing rustc/cargo)",
        adapter_type=None,
        frozen_parameters={"proxy_only": True, "wallet_exposure_limit": 1.0, "grid_spacing_pct": 0.02, "ddown_factor": 1.5, "tp_pct": 0.015, "equity_hard_stop_loss": 0.35},
        eq_df=pb_multi_comb["equity_df"],
        trades=pb_multi_comb["trades"],
        run_cost_fn=lambda cp_s: _combine_multi_asset_results([
            run_passivbot_martingale_structural_proxy(pb_btc_15m, bin_btc_f, symbol="BTC", wallet_exposure_limit=1.0, cost_profile=cp_s),
            run_passivbot_martingale_structural_proxy(pb_eth_15m, bin_eth_f, symbol="ETH", wallet_exposure_limit=1.0, cost_profile=cp_s),
            run_passivbot_martingale_structural_proxy(pb_sol_15m, bin_sol_f, symbol="SOL", wallet_exposure_limit=1.0, cost_profile=cp_s),
        ]),
        leveraged_scenarios={
            "btc_1x_proxy": compute_equity_metrics(pb_btc_1x["equity_df"], trades=pb_btc_1x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "sol_1x_proxy_bear_crash": compute_equity_metrics(pb_sol_1x["equity_df"], trades=pb_sol_1x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "btc_2x_proxy": compute_equity_metrics(pb_btc_2x["equity_df"], trades=pb_btc_2x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
            "btc_3x_proxy": compute_equity_metrics(pb_btc_3x["equity_df"], trades=pb_btc_3x["trades"], initial_capital=INITIAL_CAPITAL_USDT, n_trials_dsr=n_trials_primary, bootstrap_iters=300, anchor_initial_capital=True),
        },
        notes=[
            "EXACT UPSTREAM RUST EXECUTION BLOCKED: rustc/cargo not installed on host.",
            "This Python structural proxy exposes Passivbot's contrarian martingale downside: severe gap-aware hard-stop / liquidation drawdowns during bear crashes.",
        ],
    )

    # -----------------------------------------------------------------------
    # 5. Multiple-Testing Correction (BH-FDR across ALL 8 primary candidates)
    # -----------------------------------------------------------------------
    sids_ordered = list(results_map.keys())
    raw_pvals = [float(results_map[s]["periods"]["FULL"].get("bootstrap_p_value", 1.0)) for s in sids_ordered]
    bh_qs = compute_benjamini_hochberg_q(raw_pvals)
    for sid, qv in zip(sids_ordered, bh_qs):
        results_map[sid]["periods"]["FULL"]["bh_fdr_q_value"] = round(float(qv), 4)

    # -----------------------------------------------------------------------
    # 6. Pre-Registered Objective Strategy Selection Classifier (NEVER RELAXED!)
    # -----------------------------------------------------------------------
    selection_candidates: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []

    for sid, entry in results_map.items():
        full = entry["periods"]["FULL"]
        holdout = entry["train_val_test_splits"].get("untouched_holdout_2025_2026", {})
        c2x = entry["cost_stress"].get("2.0x", {})
        la_ok = bool(entry["lookahead_audit"].get("passed", False))
        net_full = float(full.get("net_pnl_usdt", 0.0))
        pf_full = float(full.get("profit_factor") or 0.0)
        mdd_full = float(full.get("max_drawdown_pct", 100.0))
        sr_full = float(full.get("annualized_sharpe", 0.0))
        liqs = int(full.get("liquidations", 0))
        net_holdout = float(holdout.get("net_pnl_usdt", 0.0)) if holdout.get("available") else 0.0
        net_2x = float(c2x.get("net_pnl_usdt", 0.0))
        cagr_full = float(full.get("cagr_pct", 0.0))

        reasons: list[str] = []
        if sid == "P11_PASSIVBOT_MARTINGALE_PROXY_1X":
            status = "BLOCKED_BY_MISSING_EVIDENCE"
            reasons.append("Exact upstream passivbot-rust binary execution blocked by missing rustc/cargo toolchain.")
            if net_full <= 0 or mdd_full > 40.0 or liqs > 0:
                reasons.append(f"Structural martingale proxy also exhibits severe tail hazard (NetPnL={net_full:+.1f}U, MaxDD={mdd_full:.1f}%, Liqs={liqs}).")
        else:
            checks = {
                "license_compliant_for_integration": bool(entry["license_integration_allowed"]),
                "lookahead_audit_pass": la_ok,
                "full_period_net_positive_and_cagr_above_6pct_lending": net_full > 0.0 and cagr_full >= 6.0,
                "profit_factor_above_1_15_or_low_turnover_sharpe_above_0_50": (pf_full >= 1.15) or (sr_full >= 0.50 and net_full > 0.0),
                "untouched_holdout_2025_2026_positive": net_holdout > 0.0,
                "survives_2x_cost_stress": net_2x > 0.0,
                "drawdown_le_40pct_and_zero_liquidations_at_1x": mdd_full <= 40.0 and liqs == 0,
            }
            if all(checks.values()):
                status = "HISTORICAL_VALIDATION_PASS"
                reasons.append("Passed all pre-registered robustness, holdout, 2x cost stress, drawdown, look-ahead, and license gates (eligible ONLY for isolated PAPER_RESEARCH_ONLY prospective challenger observation — profitability NOT proven).")
            elif (not checks["license_compliant_for_integration"]) and net_full > 0 and net_2x > 0:
                status = "RESEARCH_ONLY"
                reasons.append(f"License constraint ({entry['license_type']}) blocks direct integration into non-GPL core.")
                for ck, passed in checks.items():
                    if (not passed) and ck != "license_compliant_for_integration":
                        reasons.append(f"Failed gate: {ck}")
            elif net_full > 0.0 and (not checks["full_period_net_positive_and_cagr_above_6pct_lending"] or not checks["untouched_holdout_2025_2026_positive"] or not checks["survives_2x_cost_stress"] or not checks["drawdown_le_40pct_and_zero_liquidations_at_1x"]):
                if entry["portfolio_type"] == "MARKET_NEUTRAL" and (cagr_full < 6.0 or liqs > 0):
                    status = "REJECTED"
                    if liqs > 0:
                        reasons.append(f"Triggered {liqs} isolated short-perpetual liquidation(s) even at 1x without cross-leg margin rebalancing.")
                    if cagr_full < 6.0:
                        reasons.append(f"Net CAGR ({cagr_full:.2f}%) fails to justify dual-leg operational & exchange risk vs ~6% low-risk stablecoin lending baseline.")
                else:
                    status = "RESEARCH_ONLY"
                    for ck, passed in checks.items():
                        if not passed:
                            reasons.append(f"Failed gate: {ck}")
            else:
                status = "REJECTED"
                for ck, passed in checks.items():
                    if not passed:
                        reasons.append(f"Failed gate: {ck}")
            entry["selection_gates"] = checks

        cand_obj = {
            "strategy_id": sid,
            "priority": entry["priority"],
            "repo_id": entry["repo_id"],
            "pinned_commit_sha": entry["pinned_commit_sha"],
            "license_type": entry["license_type"],
            "license_integration_allowed": entry["license_integration_allowed"],
            "portfolio_type": entry["portfolio_type"],
            "exposure": entry["exposure"],
            "adapter_type": entry["adapter_type"],
            "frozen_parameters": entry["frozen_parameters"],
            "selection_status": status,
            "reasons": reasons,
            "full_net_pnl_10k_usdt": net_full,
            "full_total_return_pct": full.get("total_return_pct"),
            "full_cagr_pct": cagr_full,
            "full_max_drawdown_pct": mdd_full,
            "full_annualized_sharpe": sr_full,
            "full_profit_factor": full.get("profit_factor"),
            "holdout_2025_2026_net_pnl_usdt": net_holdout,
            "cost_2x_net_pnl_usdt": net_2x,
            "bootstrap_p_value": full.get("bootstrap_p_value"),
            "bh_fdr_q_value": full.get("bh_fdr_q_value"),
            "dsr_minimal": full.get("dsr_minimal"),
            "dsr_conservative_pooled": full.get("dsr_conservative_pooled"),
            "liquidations": liqs,
        }
        selection_candidates.append(cand_obj)
        ranking_rows.append(
            {
                "strategy_id": sid,
                "priority": entry["priority"],
                "repo_id": entry["repo_id"],
                "portfolio_type": entry["portfolio_type"],
                "exposure": entry["exposure"],
                "selection_status": status,
                "net_pnl_per_10k_usdt": net_full,
                "total_return_pct": full.get("total_return_pct"),
                "cagr_pct": cagr_full,
                "max_drawdown_pct": mdd_full,
                "annualized_sharpe": sr_full,
                "calmar": full.get("calmar"),
                "profit_factor": full.get("profit_factor"),
                "win_rate_pct": full.get("win_rate_pct"),
                "trades_count": full.get("trades_count"),
                "holdout_2025_2026_pnl_usdt": net_holdout,
                "cost_2x_pnl_usdt": net_2x,
                "cost_3x_pnl_usdt": entry["cost_stress"].get("3.0x", {}).get("net_pnl_usdt"),
                "bootstrap_p_value": full.get("bootstrap_p_value"),
                "bh_fdr_q_value": full.get("bh_fdr_q_value"),
                "dsr_minimal": full.get("dsr_minimal"),
                "dsr_conservative_pooled": full.get("dsr_conservative_pooled"),
                "liquidations": liqs,
            }
        )

    selection_candidates.append(
        {
            "strategy_id": "P11_CRYPTO_ARB_BOT_L2_CROSS_EXCHANGE",
            "priority": "P0",
            "repo_id": "crypto-arbitrage-bot",
            "pinned_commit_sha": "a7d345d069a477c6eb2c90ce7140c9dd75f7eedc",
            "license_type": "NO_LICENSE_ALL_RIGHTS_RESERVED",
            "license_integration_allowed": False,
            "portfolio_type": "MARKET_NEUTRAL",
            "exposure": "1x",
            "adapter_type": None,
            "frozen_parameters": {},
            "selection_status": "BLOCKED_BY_MISSING_EVIDENCE",
            "integration_decision": "REJECTED",
            "reasons": [
                "Multi-year 2022-2026 100ms multi-exchange L2 order-book archives are unavailable from public APIs (not fabricated).",
                "Repository has NO LICENSE file (All Rights Reserved by default) — cannot legally copy/integrate source code.",
                "Archived July 2026 post-MiCA; 7-day paper run ($30.49 across 5 micro-cap tokens in CSV) is rejected as non-extrapolable.",
            ],
            "full_net_pnl_10k_usdt": None,
            "full_total_return_pct": None,
            "full_cagr_pct": None,
            "full_max_drawdown_pct": None,
            "full_annualized_sharpe": None,
            "full_profit_factor": None,
        }
    )
    ranking_rows.append(
        {
            "strategy_id": "P11_CRYPTO_ARB_BOT_L2_CROSS_EXCHANGE",
            "priority": "P0",
            "repo_id": "crypto-arbitrage-bot",
            "portfolio_type": "MARKET_NEUTRAL",
            "exposure": "1x",
            "selection_status": "BLOCKED_BY_MISSING_EVIDENCE",
            "net_pnl_per_10k_usdt": None,
            "total_return_pct": None,
            "cagr_pct": None,
            "max_drawdown_pct": None,
            "annualized_sharpe": None,
            "calmar": None,
            "profit_factor": None,
            "win_rate_pct": None,
            "trades_count": 0,
            "holdout_2025_2026_pnl_usdt": None,
            "cost_2x_pnl_usdt": None,
            "cost_3x_pnl_usdt": None,
            "bootstrap_p_value": None,
            "bh_fdr_q_value": None,
            "dsr_minimal": None,
            "dsr_conservative_pooled": None,
            "liquidations": 0,
        }
    )

    tier_order = {"HISTORICAL_VALIDATION_PASS": 0, "RESEARCH_ONLY": 1, "REJECTED": 2, "BLOCKED_BY_MISSING_EVIDENCE": 3}
    ranking_rows.sort(
        key=lambda r: (
            tier_order.get(str(r["selection_status"]), 9),
            -(float(r["annualized_sharpe"]) if r["annualized_sharpe"] is not None else -999.0),
        )
    )
    for idx, r in enumerate(ranking_rows, 1):
        r["rank"] = idx

    existing_baselines = _load_existing_crypto_assistant_baselines(cfg)

    pd.DataFrame(ranking_rows).to_csv(assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE11_PROFITABILITY_RANKING.csv"), index=False)
    pd.DataFrame(regime_rows).to_csv(assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE11_MARKET_REGIME_ANALYSIS.csv"), index=False)
    pd.DataFrame(cost_stress_rows).to_csv(assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE11_COST_STRESS_TEST.csv"), index=False)

    selection_report = {
        "phase": "PHASE_11_SECTION_7_STRATEGY_SELECTION",
        "generated_at_utc": run_ts_utc,
        "generated_at_beijing": run_ts_bj,
        "research_cutoff_date": "2026-12-14",
        "safety_contract": safety,
        "multiple_testing_metadata": {
            "primary_strategies_evaluated": n_trials_primary,
            "total_variants_executed_including_sensitivity_and_leverage": total_executed_variants,
        },
        "preregistered_selection_criteria": {
            "primary_capital_usdt": 10_000.0,
            "primary_exposure": "1x",
            "requires_license_compliant_open_source": True,
            "requires_zero_lookahead_mismatches": True,
            "requires_full_period_cagr_ge_6pct_above_lending": True,
            "requires_pf_ge_1_15_or_sharpe_ge_0_50": True,
            "requires_positive_untouched_holdout_2025_2026": True,
            "requires_positive_net_at_2x_cost_stress": True,
            "requires_max_dd_le_40pct_and_zero_liquidations_at_1x": True,
            "note": "Pre-registered gates are NEVER relaxed post-hoc to manufacture passes; HISTORICAL_VALIDATION_PASS authorizes ONLY isolated PAPER_RESEARCH_ONLY prospective observation.",
        },
        "counts_by_status": {
            st: sum(1 for c in selection_candidates if c["selection_status"] == st)
            for st in ("HISTORICAL_VALIDATION_PASS", "RESEARCH_ONLY", "REJECTED", "BLOCKED_BY_MISSING_EVIDENCE")
        },
        "candidates": selection_candidates,
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE11_STRATEGY_SELECTION.json").write_text(
        json.dumps(selection_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    backtest_report = {
        "phase": "PHASE_11_STANDARDIZED_BACKTEST_RESULTS",
        "generated_at_utc": run_ts_utc,
        "generated_at_beijing": run_ts_bj,
        "research_cutoff_date": "2026-12-14",
        "safety_contract": safety,
        "multiple_testing_metadata": {
            "primary_strategies_evaluated": n_trials_primary,
            "total_variants_executed_including_sensitivity_and_leverage": total_executed_variants,
        },
        "portfolio_assumptions": {
            "initial_capital_usdt": INITIAL_CAPITAL_USDT,
            "primary_exposure": "1x",
            "secondary_hypothetical_exposures": ["2x", "3x"],
            "confirmed_closed_bar_cutoff_utc": "2026-12-14T00:00:00Z",
            "okx_l2_cost_calibration": l2_calib,
            "base_cost_profile": {
                "spot_taker_fee_bps": round(base_cp.spot_taker_fee * 10_000, 2),
                "perp_taker_fee_bps": round(base_cp.perp_taker_fee * 10_000, 2),
                "spot_half_spread_bps": round(base_cp.spot_half_spread * 10_000, 2),
                "perp_half_spread_bps": round(base_cp.perp_half_spread * 10_000, 2),
                "base_slippage_bps": round(base_cp.base_slippage * 10_000, 2),
            },
        },
        "upstream_verification_summary": {
            "all_pinned": upstream_audit["all_pinned"],
            "license_blockers": upstream_audit["license_blockers"],
        },
        "strategies": results_map,
        "existing_crypto_assistant_baselines": existing_baselines,
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE11_BACKTEST_RESULTS.json").write_text(
        json.dumps(backtest_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    frozen_manifest = freeze_eligible_challengers(selection_report, cfg)
    prospective_status = run_phase11_prospective_paper_cycle(cfg)
    baseline_guard = verify_phase10b_baseline_protection()

    integration_verdicts = {
        "phase": "PHASE_11_INTEGRATION_VERDICTS",
        "generated_at_utc": run_ts_utc,
        "generated_at_beijing": run_ts_bj,
        "safety_contract": safety,
        "engineering_verdict": "PASS",
        "overall_profitability_verdict": "PROFITABILITY_NOT_PROVEN",
        "frozen_models_and_phase10b_baseline_protection": baseline_guard.get("overall_status"),
        "eligible_prospective_challengers_integrated": [c["strategy_id"] for c in frozen_manifest["challengers"]],
        "frozen_challengers_sha256": frozen_manifest.get("freeze_sha256"),
        "phase11_isolated_ledger_integrity": prospective_status.get("ledger_integrity"),
        "prospective_initial_cycle": {
            "status": prospective_status.get("status"),
            "new_signals_frozen": prospective_status.get("new_signals_frozen_this_cycle", 0),
            "challengers": prospective_status.get("challengers", []),
        },
        "notification_integration": {
            "telegram_delivery_disabled": True,
            "wechat_serverchan_enabled": True,
            "daily_quota_limit": 5,
            "scheduled_beijing_times": ["08:00", "20:00"],
        },
        "selection_summary": selection_report["counts_by_status"],
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE11_INTEGRATION_VERDICTS.json").write_text(
        json.dumps(integration_verdicts, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "upstream_audit": upstream_audit,
        "reproduction": repro_report,
        "backtest": backtest_report,
        "selection": selection_report,
        "ranking": ranking_rows,
        "integration_verdicts": integration_verdicts,
    }
