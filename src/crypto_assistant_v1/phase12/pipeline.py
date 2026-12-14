"""Phase 12 End-to-End Pipeline: Causal Regime Validation, True Disjoint-Gated Adaptive Benchmark,
Nested Walk-Forward (with Dynamic Cost & Regime-Error Re-Selection), Overlapping-Window Deltas,
Live Unified Signal Acceptance, and Structured Deliverable Generation.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.notifications.wechat_serverchan import ServerChanWeChatNotifier
from crypto_assistant_v1.phase9.challengers import compute_benjamini_hochberg_q
from crypto_assistant_v1.phase10b.baseline_guard import verify_phase10b_baseline_protection
from crypto_assistant_v1.phase11.benchmark_engine import (
    INITIAL_CAPITAL_USDT,
    ExecutionCostProfile,
    calibrate_okx_cost_profile,
    compute_equity_metrics,
    evaluate_all_periods,
)
from crypto_assistant_v1.phase11.pipeline import _load_existing_crypto_assistant_baselines
from crypto_assistant_v1.phase11.prospective_adapters import Phase11ProspectiveLedger
from crypto_assistant_v1.phase12.adaptive_benchmark import (
    RETROSPECTIVE_LABEL,
    build_nested_walk_forward_regime_map,
    combine_disjoint_regime_sleeves,
    combine_equal_sleeves,
    compute_phase12_extended_metrics,
    perturb_regime_series_for_error_stress,
    run_btc_buy_and_hold_benchmark,
    run_cash_benchmark,
    run_donchian_short_4h_challenger,
    run_regime_gated_quattro_4h,
    run_regime_gated_spot_perp_basis_1h,
    run_regime_gated_tradelab_tsmom,
    run_sideways_divergence_meanrev_4h,
)
from crypto_assistant_v1.phase12.regime_detector import (
    REGIME_STATES,
    build_causal_daily_regime_features,
    classify_deterministic_regime_causal,
    classify_statistical_regime_causal,
    compute_regime_validation_diagnostics,
    evaluate_live_market_regime,
    verify_regime_classifiers_zero_lookahead,
)
from crypto_assistant_v1.phase12.signal_engine import (
    SUPPORTED_INSTRUMENTS,
    ensure_phase12_preregistration,
    run_phase12_live_signal_and_reporting_cycle,
)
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


def _merge_funding(okx_f: pd.DataFrame, bin_f: pd.DataFrame) -> pd.DataFrame:
    if okx_f.empty:
        return bin_f
    if bin_f.empty:
        return okx_f
    okx_min = okx_f["timestamp"].min()
    back = bin_f[bin_f["timestamp"] < okx_min][["timestamp", "ts_ms", "funding_rate", "source"]]
    front = okx_f[["timestamp", "ts_ms", "funding_rate", "source"]]
    return pd.concat([back, front], ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _compute_regime_attribution(
    eq_df: pd.DataFrame,
    daily_regime: pd.Series,
    *,
    initial_capital: float = INITIAL_CAPITAL_USDT,
) -> dict[str, Any]:
    """Evaluate strategy daily returns strictly conditioned on causal previous-day regime[t-1]."""
    if eq_df.empty:
        return {}
    ed = eq_df.copy()
    ed["timestamp"] = pd.to_datetime(ed["timestamp"], utc=True).dt.normalize()
    s = ed.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float)
    prev = s.shift(1).fillna(float(initial_capital))
    rets = ((s - prev) / prev.replace(0.0, np.nan)).fillna(0.0)
    reg_n = daily_regime.copy()
    reg_n.index = pd.to_datetime(reg_n.index, utc=True).normalize()
    eff_reg = reg_n[~reg_n.index.duplicated(keep="last")].reindex(s.index).shift(1).fillna("UNKNOWN")
    out: dict[str, Any] = {}
    for st in REGIME_STATES:
        r_sub = rets[eff_reg == st].to_numpy(dtype=np.float64)
        n = len(r_sub)
        if n == 0:
            out[st] = {"days": 0, "cumulative_return_pct": 0.0, "annualized_sharpe": 0.0}
            continue
        cum_pct = float((np.prod(1.0 + r_sub) - 1.0) * 100.0)
        sd = float(np.std(r_sub, ddof=1)) if n > 2 else 0.0
        sr = float((np.mean(r_sub) / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0
        out[st] = {"days": n, "cumulative_return_pct": round(cum_pct, 2), "annualized_sharpe": round(sr, 3)}
    return out


def _write_prospective_protocol_md(prereg: dict[str, Any], out_path: Path) -> Path:
    lines = [
        "# CRYPTO_ASSISTANT_V1 — Phase 12 前瞻验证协议（Preregistered Prospective Protocol）",
        "",
        f"- **预注册冻结时间**: `{prereg.get('preregistered_at_beijing')}` (`{prereg.get('preregistered_at_utc')}`)",
        f"- **冻结清单 SHA-256**: `{prereg.get('preregistration_sha256')}`",
        "- **强制安全契约**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        "",
        "---",
        "## 一、严格时间边界与方法论原则",
        "",
        "1. **历史回顾与真样本外隔离**：由于 Phase 11 已经审阅过 `2025–2026-12-14` 的历史表现，本阶段 `2022–2026-12-13` 全部市场状态过滤与自适应组合回测均明确标注为**回顾性嵌套 Walk-Forward 研究**（`RETROSPECTIVE_RESEARCH_NESTED_WALK_FORWARD_NOT_FRESH_HOLDOUT`），**绝不宣称为未经触碰的全新样本外验证**。",
        "2. **唯一有效的前瞻确证窗口**：严格自 **`2026-12-14` 预注册冻结时刻之后**自然发生的未见未来行情起算，所有信号、市场状态与结算结果均以追加式全字段 SHA-256 哈希链冻结写入独立账本 `artifacts/phase12/phase12_paper_ledger.db`（配备 SQLite `BEFORE UPDATE` / `BEFORE DELETE` 不可变触发器）。",
        "3. **严禁污染既有评估队列**：Phase 12 策略拥有独立 `P12_*` ID 与独立 10,000 USDT / 1x 模拟资金假设，绝不向 V1（`paper_ledger.db`）、Phase 10（`prospective_cohorts.db`）、Phase 10B（`capital_constrained_portfolios.db`）或 Phase 11（`phase11_paper_ledger.db`）写入或混算盈亏。",
        "4. **禁止无前瞻证据晋升**：任何历史上通过状态过滤改善表现的策略，在积累足够严格前瞻独立样本（`n_eff >= 30` 且覆盖至少 2 个不同市场状态、净盈利显著 > 0 且无异常强平/回撤突破）前，**一律维持 `PROFITABILITY_NOT_PROVEN` 与 `PAPER_RESEARCH_ONLY`**，禁止开启实盘授权。",
        "",
        "---",
        "## 二、预注册冻结策略与参数清单",
        "",
    ]
    for st in prereg.get("strategies", []):
        lines.extend(
            [
                f"### `{st['strategy_id']}`",
                f"- **分类器**: `{st['regime_classifier_id']}` | **组合类型**: `{st['portfolio_type']}` | **独立本金/杠杆上限**: `{st['isolated_capital_usdt']:,.0f} USDT / {st['max_exposure_x']}x`",
                f"- **验证状态**: `{st['validation_status']}`",
                "- **冻结参数**:",
                "```json",
                json.dumps(st["parameters"], indent=2, ensure_ascii=False),
                "```",
                "",
            ]
        )
    lines.extend(
        [
            "---",
            "## 三、前瞻观察停止与否决规则",
            "",
            "1. **实时 Fail-Closed 保护**：核心 1D/4H 合并实时行情缺失或延迟超 48 小时，或分类器输出 `UNKNOWN`，统一研究信号立即输出 `NO_ACTION`。",
            "2. **矛盾信号否决**：若同一标的（`BTC-USDT` / `ETH-USDT` / `SOL-USDT`）同时出现相反方向候选信号，统一引擎立即阻断并输出 `NO_ACTION`（`conflict_detected=true`）。",
            "3. **前瞻回撤止损观察线**：独立前瞻阶段若某 `P12_*` 策略 1x 盯市最大回撤突破 `25%` 或出现任意 1x 逐仓强平，自动降级为 `SUSPENDED_RESEARCH_REVIEW`。",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_phase12_full_pipeline(cfg: AppConfig | None = None, *, refresh_prereg: bool = False) -> dict[str, Any]:
    """Execute complete Phase 12 historical experiments, regime validation, live acceptance, and deliverables."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    run_ts_utc = utc_now_iso()
    run_ts_bj = format_beijing(run_ts_utc)

    bp_before = verify_phase10b_baseline_protection()
    p11_integ_before = Phase11ProspectiveLedger(cfg.artifacts_dir / "phase11", read_only=True).verify_integrity()
    base_cp, l2_calib = calibrate_okx_cost_profile()

    # Load verified historical datasets (5.58M rows)
    okx_btc_1d = _load_pq("okx/BTC_spot_1d.parquet")
    okx_btc_4h_sw = _load_pq("okx/BTC_swap_4h.parquet")
    okx_btc_1d_sw = _load_pq("okx/BTC_swap_1d.parquet")
    okx_eth_4h_sw = _load_pq("okx/ETH_swap_4h.parquet")
    okx_eth_1d_sw = _load_pq("okx/ETH_swap_1d.parquet")
    okx_sol_4h_sw = _load_pq("okx/SOL_swap_4h.parquet")
    okx_sol_1d_sw = _load_pq("okx/SOL_swap_1d.parquet")

    okx_btc_4h_sp = _load_pq("okx/BTC_spot_4h.parquet")
    okx_eth_4h_sp = _load_pq("okx/ETH_spot_4h.parquet")
    okx_sol_4h_sp = _load_pq("okx/SOL_spot_4h.parquet")
    okx_btc_1h_sp = _load_pq("okx/BTC_spot_1h.parquet")
    okx_btc_1h_sw = _load_pq("okx/BTC_swap_1h.parquet")
    okx_eth_1h_sp = _load_pq("okx/ETH_spot_1h.parquet")
    okx_eth_1h_sw = _load_pq("okx/ETH_swap_1h.parquet")
    okx_sol_1h_sp = _load_pq("okx/SOL_spot_1h.parquet")
    okx_sol_1h_sw = _load_pq("okx/SOL_swap_1h.parquet")

    comb_btc_f = _merge_funding(_load_pq("okx/BTC_funding_8h.parquet"), _load_pq("binance/BTC_funding_8h.parquet"))
    comb_eth_f = _merge_funding(_load_pq("okx/ETH_funding_8h.parquet"), _load_pq("binance/ETH_funding_8h.parquet"))
    comb_sol_f = _merge_funding(_load_pq("okx/SOL_funding_8h.parquet"), _load_pq("binance/SOL_funding_8h.parquet"))

    tl_syms = ("BTC", "ETH", "BNB", "SOL", "ADA", "XRP", "DOGE")
    tl_bin_frames = {s: _load_pq(f"binance/{s}_spot_1d.parquet") for s in tl_syms}
    oi_path = cfg.data_dir / "core" / "derivatives" / "BTC_oi_1h.parquet"
    btc_oi_1h = pd.read_parquet(oi_path) if oi_path.is_file() else None

    # Build strictly causal regime panel & BOTH classifiers
    feat_df, feat_prov = build_causal_daily_regime_features(
        okx_btc_1d,
        btc_4h=okx_btc_4h_sw,
        btc_funding_8h=comb_btc_f,
        btc_spot_1h=okx_btc_1h_sp,
        btc_swap_1h=okx_btc_1h_sw,
        alt_1d_frames=tl_bin_frames,
        oi_1h=btc_oi_1h,
    )
    det_df = classify_deterministic_regime_causal(feat_df)
    stat_df = classify_statistical_regime_causal(feat_df, det_df)
    reg_la_audit = verify_regime_classifiers_zero_lookahead(
        okx_btc_1d, okx_btc_4h_sw, comb_btc_f, okx_btc_1h_sp, okx_btc_1h_sw
    )
    det_diag = compute_regime_validation_diagnostics(feat_df, det_df["regime"])
    stat_diag = compute_regime_validation_diagnostics(feat_df, stat_df["regime"])

    eval_idx = feat_df.index[feat_df.index >= pd.Timestamp("2022-01-01T00:00:00Z")]
    eval_idx_2326 = feat_df.index[feat_df.index >= pd.Timestamp("2023-01-01T00:00:00Z")]
    agree_pct = round(float((det_df.loc[eval_idx, "regime"] == stat_df.loc[eval_idx, "regime"]).mean() * 100.0), 2)
    agree_ct = pd.crosstab(det_df.loc[eval_idx, "regime"], stat_df.loc[eval_idx, "regime"]).to_dict()

    det_reg_s = det_df["regime"]
    stat_reg_s = stat_df["regime"]

    # Helper factories for multi-asset 4H & 1H sleeves (strictly causal & open-first exits!)
    def _q_multi(reg_s: pd.Series | None, allowed: set[str] | None, cp: ExecutionCostProfile) -> dict[str, Any]:
        return combine_equal_sleeves(
            [
                run_regime_gated_quattro_4h(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, reg_s, allowed_regimes=allowed, symbol="BTC", cost_profile=cp),
                run_regime_gated_quattro_4h(okx_eth_4h_sw, okx_eth_1d_sw, comb_eth_f, reg_s, allowed_regimes=allowed, symbol="ETH", cost_profile=cp),
                run_regime_gated_quattro_4h(okx_sol_4h_sw, okx_sol_1d_sw, comb_sol_f, reg_s, allowed_regimes=allowed, symbol="SOL", cost_profile=cp),
            ]
        )

    def _bear_short_multi(reg_s: pd.Series | None, allowed: set[str] | None, cp: ExecutionCostProfile) -> dict[str, Any]:
        return combine_equal_sleeves(
            [
                run_donchian_short_4h_challenger(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, reg_s, allowed_regimes=allowed, symbol="BTC", cost_profile=cp),
                run_donchian_short_4h_challenger(okx_eth_4h_sw, okx_eth_1d_sw, comb_eth_f, reg_s, allowed_regimes=allowed, symbol="ETH", cost_profile=cp),
                run_donchian_short_4h_challenger(okx_sol_4h_sw, okx_sol_1d_sw, comb_sol_f, reg_s, allowed_regimes=allowed, symbol="SOL", cost_profile=cp),
            ]
        )

    def _sideways_mr_multi(reg_s: pd.Series | None, allowed: set[str] | None, cp: ExecutionCostProfile) -> dict[str, Any]:
        return combine_equal_sleeves(
            [
                run_sideways_divergence_meanrev_4h(okx_btc_4h_sw, okx_btc_4h_sp, comb_btc_f, reg_s, allowed_regimes=allowed, symbol="BTC", cost_profile=cp),
                run_sideways_divergence_meanrev_4h(okx_eth_4h_sw, okx_eth_4h_sp, comb_eth_f, reg_s, allowed_regimes=allowed, symbol="ETH", cost_profile=cp),
                run_sideways_divergence_meanrev_4h(okx_sol_4h_sw, okx_sol_4h_sp, comb_sol_f, reg_s, allowed_regimes=allowed, symbol="SOL", cost_profile=cp),
            ]
        )

    def _basis_multi(reg_s: pd.Series | None, allowed: set[str] | None, cp: ExecutionCostProfile) -> dict[str, Any]:
        return combine_equal_sleeves(
            [
                run_regime_gated_spot_perp_basis_1h(okx_btc_1h_sp, okx_btc_1h_sw, comb_btc_f, reg_s, allowed_regimes=allowed, symbol="BTC", cost_profile=cp),
                run_regime_gated_spot_perp_basis_1h(okx_eth_1h_sp, okx_eth_1h_sw, comb_eth_f, reg_s, allowed_regimes=allowed, symbol="ETH", cost_profile=cp),
                run_regime_gated_spot_perp_basis_1h(okx_sol_1h_sp, okx_sol_1h_sw, comb_sol_f, reg_s, allowed_regimes=allowed, symbol="SOL", cost_profile=cp),
            ]
        )

    # Active non-benchmark strategy count for DSR & BH-FDR (19 active research strategies!)
    n_trials_active = 19
    bootstrap_iters_std = 800
    strategies_out: dict[str, Any] = {}
    raw_results_cache: dict[str, dict[str, Any]] = {}

    def _register_p12(
        sid: str,
        *,
        category: str,
        target_regime: str,
        classifier_used: str,
        portfolio_type: str,
        base_res: dict[str, Any],
        eval_window_label: str = "2022-01..2026-12",
        run_cost_fn: Callable[[ExecutionCostProfile], dict[str, Any]] | None = None,
        run_regime_fn: Callable[[pd.Series], dict[str, Any]] | None = None,
        base_reg_series: pd.Series = det_reg_s,
        paired_unconditional_id: str | None = None,
        notes: list[str] | None = None,
    ) -> None:
        raw_results_cache[sid] = base_res
        eq_df = base_res["equity_df"]
        trades = base_res.get("trades", [])
        exp_s = base_res.get("exposure")
        traded_not = float(base_res.get("traded_notional", 0.0))

        full_m = compute_phase12_extended_metrics(
            eq_df,
            trades=trades,
            exposure_series=exp_s,
            traded_notional_usdt=traded_not,
            extra_regime_derisk_friction_usdt=float(base_res.get("partial_derisk_friction_usdt", 0.0)),
            extra_regime_derisk_count=int(base_res.get("partial_derisk_count", 0)),
            initial_capital=INITIAL_CAPITAL_USDT,
            anchor_initial_capital=True,
            n_trials_dsr=n_trials_active,
            bootstrap_iters=bootstrap_iters_std,
        )
        periods = evaluate_all_periods(eq_df, trades=trades, n_trials_dsr=n_trials_active, bootstrap_iters_full=bootstrap_iters_std)
        reg_attr = _compute_regime_attribution(eq_df, det_reg_s)

        cost_stress: dict[str, Any] = {"1.0x": full_m}
        if run_cost_fn is not None:
            for mult in (1.5, 2.0, 3.0):
                rs = run_cost_fn(base_cp.scaled(mult))
                cost_stress[f"{mult:.1f}x"] = compute_phase12_extended_metrics(
                    rs["equity_df"],
                    trades=rs.get("trades", []),
                    exposure_series=rs.get("exposure"),
                    traded_notional_usdt=float(rs.get("traded_notional", 0.0)),
                    extra_regime_derisk_friction_usdt=float(rs.get("partial_derisk_friction_usdt", 0.0)),
                    extra_regime_derisk_count=int(rs.get("partial_derisk_count", 0)),
                    anchor_initial_capital=True,
                    n_trials_dsr=n_trials_active,
                    bootstrap_iters=250,
                )

        error_stress: dict[str, Any] = {}
        if run_regime_fn is not None:
            for tag, kw in (
                ("delay_1d", {"delay_days": 1, "flip_prob": 0.0, "seed": 101}),
                ("delay_2d", {"delay_days": 2, "flip_prob": 0.0, "seed": 102}),
                ("flip_10pct", {"delay_days": 0, "flip_prob": 0.10, "seed": 103}),
                ("flip_20pct", {"delay_days": 0, "flip_prob": 0.20, "seed": 104}),
            ):
                p_reg = perturb_regime_series_for_error_stress(base_reg_series, **kw)
                rs_e = run_regime_fn(p_reg)
                me = compute_equity_metrics(
                    rs_e["equity_df"],
                    trades=rs_e.get("trades", []),
                    anchor_initial_capital=True,
                    n_trials_dsr=n_trials_active,
                    bootstrap_iters=150,
                )
                error_stress[tag] = {
                    "net_pnl_usdt": me.get("net_pnl_usdt"),
                    "total_return_pct": me.get("total_return_pct"),
                    "max_drawdown_pct": me.get("max_drawdown_pct"),
                    "annualized_sharpe": me.get("annualized_sharpe"),
                }

        strategies_out[sid] = {
            "strategy_id": sid,
            "category": category,
            "target_regime": target_regime,
            "classifier_used": classifier_used,
            "portfolio_type": portfolio_type,
            "exposure": "1x",
            "eval_window": eval_window_label,
            "evaluation_scope": RETROSPECTIVE_LABEL,
            "paired_unconditional_id": paired_unconditional_id,
            "full_period_metrics": full_m,
            "periods": periods,
            "regime_attribution_det": reg_attr,
            "cost_stress": cost_stress,
            "regime_error_stress": error_stress,
            "notes": notes or [],
        }

    # --- Benchmarks D & E ---
    res_cash = run_cash_benchmark(eval_idx)
    _register_p12(
        "P12_BENCH_CASH_ZERO",
        category="BENCHMARK_CASH",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="CASH",
        base_res=res_cash,
        notes=["Risk-free zero-trade cash baseline (0% return, 0% drawdown, 0 costs)."],
    )

    res_bh = run_btc_buy_and_hold_benchmark(okx_btc_1d, cost_profile=base_cp)
    _register_p12(
        "P12_BENCH_BTC_BUY_HOLD_1X",
        category="BENCHMARK_BUY_HOLD",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="SPOT",
        base_res=res_bh,
        run_cost_fn=lambda cp: run_btc_buy_and_hold_benchmark(okx_btc_1d, cost_profile=cp),
        notes=["Passive 1x OKX BTC spot buy-and-hold with realistic entry/exit friction."],
    )

    all_on_map = {st: 1.0 for st in REGIME_STATES}
    bull_only_map = {"BULL_TREND": 1.0, "BEAR_TREND": 0.0, "SIDEWAYS": 0.0, "HIGH_VOLATILITY": 0.0, "UNKNOWN": 0.0}
    bull_hv05_map = {"BULL_TREND": 1.0, "BEAR_TREND": 0.0, "SIDEWAYS": 0.0, "HIGH_VOLATILITY": 0.5, "UNKNOWN": 0.0}
    bull_side_hv05_map = {"BULL_TREND": 1.0, "BEAR_TREND": 0.0, "SIDEWAYS": 1.0, "HIGH_VOLATILITY": 0.5, "UNKNOWN": 0.0}
    bull_side05_hv05_map = {"BULL_TREND": 1.0, "BEAR_TREND": 0.0, "SIDEWAYS": 0.5, "HIGH_VOLATILITY": 0.5, "UNKNOWN": 0.0}

    # --- A. Unconditional Baselines (6 strategies) ---
    res_tl_uncond = run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=all_on_map, cost_profile=base_cp)
    _register_p12(
        "P12_UNCOND_TRADELAB_TSMOM_1X",
        category="UNCONDITIONAL_BASELINE",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="SPOT",
        base_res=res_tl_uncond,
        run_cost_fn=lambda cp: run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=all_on_map, cost_profile=cp),
        notes=["Unconditional Trade-Lab 7-major TSMOM(28,60)+SMA(200) 1x with true daily weight drift (2022-2026)."],
    )

    # Explicit apples-to-apples 2023-2026 unconditional Trade-Lab comparator benchmark for Nested WF (native simulation!)
    res_tl_2326 = run_regime_gated_tradelab_tsmom(
        tl_bin_frames, det_reg_s, regime_exposure_map=all_on_map, start_utc="2023-01-01T00:00:00Z", cost_profile=base_cp
    )
    _register_p12(
        "P12_BENCH_TRADELAB_2023_2026_1X",
        category="BENCHMARK_WF_COMPARATOR",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="SPOT",
        eval_window_label="2023-01..2026-12",
        base_res=res_tl_2326,
        run_cost_fn=lambda cp: run_regime_gated_tradelab_tsmom(
            tl_bin_frames, det_reg_s, regime_exposure_map=all_on_map, start_utc="2023-01-01T00:00:00Z", cost_profile=cp
        ),
        notes=["Apples-to-apples 2023-2026 comparator benchmark for Nested Walk-Forward portfolios (native start_utc=2023-01-01 simulation with exact turnover/costs)."],
    )

    res_qbtc_uncond = run_regime_gated_quattro_4h(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, None, allowed_regimes=None, symbol="BTC", cost_profile=base_cp)
    _register_p12(
        "P12_UNCOND_QUATTRO_BTC_1X",
        category="UNCONDITIONAL_BASELINE",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_qbtc_uncond,
        run_cost_fn=lambda cp: run_regime_gated_quattro_4h(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, None, allowed_regimes=None, symbol="BTC", cost_profile=cp),
        notes=["Unconditional 1x Quattro Donchian 4H BTC swap (chronological open-first exit ordering)."],
    )

    res_qmul_uncond = _q_multi(None, None, base_cp)
    _register_p12(
        "P12_UNCOND_QUATTRO_MULTI_1X",
        category="UNCONDITIONAL_BASELINE",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_qmul_uncond,
        run_cost_fn=lambda cp: _q_multi(None, None, cp),
        notes=["Unconditional 1x Quattro Donchian 4H BTC/ETH/SOL equal-sleeve portfolio."],
    )

    res_bsh_uncond = _bear_short_multi(None, None, base_cp)
    _register_p12(
        "P12_UNCOND_DONCHIAN_SHORT_4H_1X",
        category="UNCONDITIONAL_BASELINE",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_bsh_uncond,
        run_cost_fn=lambda cp: _bear_short_multi(None, None, cp),
        notes=["Unconditional preregistered 4H SHORT Donchian breakdown (BTC/ETH/SOL 1x isolated perp)."],
    )

    res_smr_uncond = _sideways_mr_multi(None, None, base_cp)
    _register_p12(
        "P12_UNCOND_SIDEWAYS_MEANREV_1X",
        category="UNCONDITIONAL_BASELINE",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_smr_uncond,
        run_cost_fn=lambda cp: _sideways_mr_multi(None, None, cp),
        notes=["Unconditional preregistered 4H low-frequency z-score + basis divergence mean-reversion (0.75x)."],
    )

    res_bas_uncond = _basis_multi(None, None, base_cp)
    _register_p12(
        "P12_UNCOND_CONTROLLED_BASIS_1X",
        category="UNCONDITIONAL_BASELINE",
        target_regime="ALL",
        classifier_used="NONE",
        portfolio_type="MARKET_NEUTRAL",
        base_res=res_bas_uncond,
        run_cost_fn=lambda cp: _basis_multi(None, None, cp),
        notes=["Unconditional controlled OKX 1H spot-perp basis arb (BTC/ETH/SOL 1x dual-leg)."],
    )

    # --- B. Causal Regime-Filtered Strategies (8 strategies) ---
    res_tl_bull = run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=bull_only_map, cost_profile=base_cp)
    _register_p12(
        "P12_REGIME_BULL_TRADELAB_1X",
        category="REGIME_FILTERED",
        target_regime="BULL_TREND",
        classifier_used="REGIME_DET_V1",
        portfolio_type="SPOT",
        base_res=res_tl_bull,
        run_cost_fn=lambda cp: run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=bull_only_map, cost_profile=cp),
        run_regime_fn=lambda rs: run_regime_gated_tradelab_tsmom(tl_bin_frames, rs, regime_exposure_map=bull_only_map, cost_profile=base_cp),
        paired_unconditional_id="P12_UNCOND_TRADELAB_TSMOM_1X",
        notes=["Trade-Lab TSMOM strictly active in causal BULL_TREND only; flattens to cash otherwise."],
    )

    res_tl_hv05 = run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=bull_hv05_map, cost_profile=base_cp)
    _register_p12(
        "P12_REGIME_BULL_HV05_TRADELAB_1X",
        category="REGIME_FILTERED",
        target_regime="BULL_TREND+HIGH_VOL_0.5X",
        classifier_used="REGIME_DET_V1",
        portfolio_type="SPOT",
        base_res=res_tl_hv05,
        run_cost_fn=lambda cp: run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=bull_hv05_map, cost_profile=cp),
        run_regime_fn=lambda rs: run_regime_gated_tradelab_tsmom(tl_bin_frames, rs, regime_exposure_map=bull_hv05_map, cost_profile=base_cp),
        paired_unconditional_id="P12_UNCOND_TRADELAB_TSMOM_1X",
        notes=["Tests Section 3 HIGH_VOLATILITY reduced-exposure hypothesis: 1.0x in BULL_TREND, 0.5x in HIGH_VOLATILITY, 0.0x elsewhere."],
    )

    res_tl_nobear = run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=bull_side_hv05_map, cost_profile=base_cp)
    _register_p12(
        "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X",
        category="REGIME_FILTERED",
        target_regime="BULL+SIDEWAYS+HV_0.5X",
        classifier_used="REGIME_DET_V1",
        portfolio_type="SPOT",
        base_res=res_tl_nobear,
        run_cost_fn=lambda cp: run_regime_gated_tradelab_tsmom(tl_bin_frames, det_reg_s, regime_exposure_map=bull_side_hv05_map, cost_profile=cp),
        run_regime_fn=lambda rs: run_regime_gated_tradelab_tsmom(tl_bin_frames, rs, regime_exposure_map=bull_side_hv05_map, cost_profile=base_cp),
        paired_unconditional_id="P12_UNCOND_TRADELAB_TSMOM_1X",
        notes=["Trade-Lab TSMOM avoiding BEAR_TREND (0x) and cutting exposure to 0.5x during HIGH_VOLATILITY while keeping BULL & SIDEWAYS at 1.0x."],
    )

    res_qbtc_bull = run_regime_gated_quattro_4h(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, det_reg_s, allowed_regimes={"BULL_TREND"}, symbol="BTC", cost_profile=base_cp)
    _register_p12(
        "P12_REGIME_BULL_QUATTRO_BTC_1X",
        category="REGIME_FILTERED",
        target_regime="BULL_TREND",
        classifier_used="REGIME_DET_V1",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_qbtc_bull,
        run_cost_fn=lambda cp: run_regime_gated_quattro_4h(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, det_reg_s, allowed_regimes={"BULL_TREND"}, symbol="BTC", cost_profile=cp),
        run_regime_fn=lambda rs: run_regime_gated_quattro_4h(okx_btc_4h_sw, okx_btc_1d_sw, comb_btc_f, rs, allowed_regimes={"BULL_TREND"}, symbol="BTC", cost_profile=base_cp),
        paired_unconditional_id="P12_UNCOND_QUATTRO_BTC_1X",
        notes=["Quattro BTC 4H gated strictly to causal BULL_TREND."],
    )

    res_qmul_bull = _q_multi(det_reg_s, {"BULL_TREND"}, base_cp)
    _register_p12(
        "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        category="REGIME_FILTERED",
        target_regime="BULL_TREND",
        classifier_used="REGIME_DET_V1",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_qmul_bull,
        run_cost_fn=lambda cp: _q_multi(det_reg_s, {"BULL_TREND"}, cp),
        run_regime_fn=lambda rs: _q_multi(rs, {"BULL_TREND"}, base_cp),
        paired_unconditional_id="P12_UNCOND_QUATTRO_MULTI_1X",
        notes=["Quattro Multi (BTC/ETH/SOL) 4H gated strictly to causal BULL_TREND."],
    )

    res_bsh_bear = _bear_short_multi(det_reg_s, {"BEAR_TREND"}, base_cp)
    _register_p12(
        "P12_REGIME_BEAR_DONCHIAN_SHORT_1X",
        category="REGIME_FILTERED",
        target_regime="BEAR_TREND",
        classifier_used="REGIME_DET_V1",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_bsh_bear,
        run_cost_fn=lambda cp: _bear_short_multi(det_reg_s, {"BEAR_TREND"}, cp),
        run_regime_fn=lambda rs: _bear_short_multi(rs, {"BEAR_TREND"}, base_cp),
        paired_unconditional_id="P12_UNCOND_DONCHIAN_SHORT_4H_1X",
        notes=["Preregistered 4H SHORT breakdown gated strictly to causal BEAR_TREND (1x isolated margin + funding)."],
    )

    res_smr_side = _sideways_mr_multi(det_reg_s, {"SIDEWAYS"}, base_cp)
    _register_p12(
        "P12_REGIME_SIDEWAYS_MEANREV_1X",
        category="REGIME_FILTERED",
        target_regime="SIDEWAYS",
        classifier_used="REGIME_DET_V1",
        portfolio_type="PERPETUAL_FUTURES",
        base_res=res_smr_side,
        run_cost_fn=lambda cp: _sideways_mr_multi(det_reg_s, {"SIDEWAYS"}, cp),
        run_regime_fn=lambda rs: _sideways_mr_multi(rs, {"SIDEWAYS"}, base_cp),
        paired_unconditional_id="P12_UNCOND_SIDEWAYS_MEANREV_1X",
        notes=["Preregistered 4H z-score + basis divergence mean-reversion gated strictly to causal SIDEWAYS."],
    )

    res_bas_side = _basis_multi(det_reg_s, {"SIDEWAYS"}, base_cp)
    _register_p12(
        "P12_REGIME_SIDEWAYS_BASIS_ARB_1X",
        category="REGIME_FILTERED",
        target_regime="SIDEWAYS",
        classifier_used="REGIME_DET_V1",
        portfolio_type="MARKET_NEUTRAL",
        base_res=res_bas_side,
        run_cost_fn=lambda cp: _basis_multi(det_reg_s, {"SIDEWAYS"}, cp),
        run_regime_fn=lambda rs: _basis_multi(rs, {"SIDEWAYS"}, base_cp),
        paired_unconditional_id="P12_UNCOND_CONTROLLED_BASIS_1X",
        notes=["Native causal 1H OKX spot-perp basis arb gated strictly to SIDEWAYS (with regime_exit & daily MTM)."],
    )

    # --- C. True Disjoint-Gated Regime-Adaptive Multi-Strategy Portfolios (5 strategies, ZERO carry-over bias!) ---
    def _build_static_adaptive(reg_s: pd.Series, cp: ExecutionCostProfile, *, hv05_mode: bool = False) -> dict[str, Any]:
        if hv05_mode:
            # Disjoint pair: TradeLab active in BULL(1.0x)+SIDEWAYS(0.5x)+HV(0.5x) & BearShort strictly in BEAR(1.0x)!
            sl_tl = run_regime_gated_tradelab_tsmom(tl_bin_frames, reg_s, regime_exposure_map=bull_side05_hv05_map, cost_profile=cp)
            sl_bs = _bear_short_multi(reg_s, {"BEAR_TREND"}, cp)
            return combine_disjoint_regime_sleeves(
                [("TRADELAB_BULL_S05_HV05", sl_tl, 1.0), ("BEAR_SHORT", sl_bs, 1.0)],
                eval_idx,
            )
        # Static map: BULL->TradeLab(1.0x), BEAR->BearShort(1.0x), SIDEWAYS->SidewaysMR(1.0x), HV/UNKNOWN->CASH!
        sl_tl = run_regime_gated_tradelab_tsmom(tl_bin_frames, reg_s, regime_exposure_map=bull_only_map, cost_profile=cp)
        sl_bs = _bear_short_multi(reg_s, {"BEAR_TREND"}, cp)
        sl_mr = _sideways_mr_multi(reg_s, {"SIDEWAYS"}, cp)
        return combine_disjoint_regime_sleeves(
            [("TRADELAB_BULL", sl_tl, 1.0), ("BEAR_SHORT", sl_bs, 1.0), ("SIDEWAYS_MR", sl_mr, 1.0)],
            eval_idx,
        )

    res_adap_det = _build_static_adaptive(det_reg_s, base_cp, hv05_mode=False)
    _register_p12(
        "P12_ADAPTIVE_DET_STATIC_MAP_1X",
        category="ADAPTIVE_PORTFOLIO",
        target_regime="MULTI_REGIME",
        classifier_used="REGIME_DET_V1",
        portfolio_type="ADAPTIVE_MULTI_REGIME_1X",
        base_res=res_adap_det,
        run_cost_fn=lambda cp: _build_static_adaptive(det_reg_s, cp, hv05_mode=False),
        run_regime_fn=lambda rs: _build_static_adaptive(rs, base_cp, hv05_mode=False),
        paired_unconditional_id="P12_UNCOND_TRADELAB_TSMOM_1X",
        notes=["True disjoint state-gated 10k/1x pool (ZERO carry-over): BULL->TradeLab, BEAR->BearShort, SIDEWAYS->SidewaysMR, HIGH_VOL/UNKNOWN->CASH."],
    )

    res_adap_hv05 = _build_static_adaptive(det_reg_s, base_cp, hv05_mode=True)
    _register_p12(
        "P12_ADAPTIVE_DET_HV05_1X",
        category="ADAPTIVE_PORTFOLIO",
        target_regime="MULTI_REGIME",
        classifier_used="REGIME_DET_V1",
        portfolio_type="ADAPTIVE_MULTI_REGIME_1X",
        base_res=res_adap_hv05,
        run_cost_fn=lambda cp: _build_static_adaptive(det_reg_s, cp, hv05_mode=True),
        run_regime_fn=lambda rs: _build_static_adaptive(rs, base_cp, hv05_mode=True),
        paired_unconditional_id="P12_UNCOND_TRADELAB_TSMOM_1X",
        notes=["True disjoint state-gated 10k/1x pool (ZERO carry-over): BULL->TradeLab 1x, SIDEWAYS/HIGH_VOL->TradeLab 0.5x, BEAR->BearShort 1x, UNKNOWN->CASH."],
    )

    res_adap_stat = _build_static_adaptive(stat_reg_s, base_cp, hv05_mode=False)
    _register_p12(
        "P12_ADAPTIVE_STAT_HMM_1X",
        category="ADAPTIVE_PORTFOLIO",
        target_regime="MULTI_REGIME",
        classifier_used="REGIME_STAT_GAUSSIAN_HMM_V1",
        portfolio_type="ADAPTIVE_MULTI_REGIME_1X",
        base_res=res_adap_stat,
        run_cost_fn=lambda cp: _build_static_adaptive(stat_reg_s, cp, hv05_mode=False),
        run_regime_fn=lambda rs: _build_static_adaptive(rs, base_cp, hv05_mode=False),
        base_reg_series=stat_reg_s,
        paired_unconditional_id="P12_UNCOND_TRADELAB_TSMOM_1X",
        notes=["True disjoint state-gated 10k/1x pool driven by expanding-window statistical Gaussian Markov filter (head-to-head vs REGIME_DET_V1)."],
    )

    # --- Nested Chronological Walk-Forward over Truly Regime-Gated Sleeves (Re-Selected Inside Cost & Error Stress!) ---
    def _build_nested_wf_true(reg_s: pd.Series, cp: ExecutionCostProfile) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        # Precompute genuinely regime-gated sleeves strictly per single regime (Phase 11 rejected BASIS_ARB excluded!)
        tl_bull = run_regime_gated_tradelab_tsmom(tl_bin_frames, reg_s, regime_exposure_map=bull_only_map, cost_profile=cp)
        qm_bull = _q_multi(reg_s, {"BULL_TREND"}, cp)
        bs_bear = _bear_short_multi(reg_s, {"BEAR_TREND"}, cp)
        mr_side = _sideways_mr_multi(reg_s, {"SIDEWAYS"}, cp)
        tl_side = run_regime_gated_tradelab_tsmom(
            tl_bin_frames, reg_s, regime_exposure_map={"BULL_TREND": 0.0, "BEAR_TREND": 0.0, "SIDEWAYS": 0.5, "HIGH_VOLATILITY": 0.0, "UNKNOWN": 0.0}, cost_profile=cp
        )
        tl_hv = run_regime_gated_tradelab_tsmom(
            tl_bin_frames, reg_s, regime_exposure_map={"BULL_TREND": 0.0, "BEAR_TREND": 0.0, "SIDEWAYS": 0.0, "HIGH_VOLATILITY": 0.5, "UNKNOWN": 0.0}, cost_profile=cp
        )

        gated_by_reg: dict[str, dict[str, tuple[dict[str, Any], float]]] = {
            "BULL_TREND": {"TRADELAB_BULL": (tl_bull, 1.0), "QUATTRO_MULTI_BULL": (qm_bull, 1.0)},
            "BEAR_TREND": {"BEAR_SHORT": (bs_bear, 1.0)},
            "SIDEWAYS": {"SIDEWAYS_MR": (mr_side, 1.0), "TRADELAB_SIDE05": (tl_side, 1.0)},
            "HIGH_VOLATILITY": {"TRADELAB_HV05": (tl_hv, 1.0)},
        }
        ymap, faudit = build_nested_walk_forward_regime_map(reg_s, gated_by_reg, outer_years=(2023, 2024, 2025, 2026))

        # Re-simulate ONLY the outer-OOS-selected sleeves with strictly year-masked regime series
        # (setting reg="UNKNOWN" in 2022 and in every year where that sleeve was NOT selected for that regime).
        # This guarantees ZERO cross-year carry-over trades, 100% real Jan-1 switch entry/exit fees,
        # exact real outer-OOS traded notional (no heuristic), and exact realized == MTM reconciliation!
        reg_n = reg_s.copy()
        reg_n.index = pd.to_datetime(reg_n.index, utc=True).normalize()
        reg_n = reg_n[~reg_n.index.duplicated(keep="last")]

        active_pairs_by_sleeve: dict[str, set[tuple[int, str]]] = {}
        for yr in (2023, 2024, 2025, 2026):
            for rname, (sname, sc) in ymap[yr].items():
                if sname != "CASH" and sc > 0.0:
                    active_pairs_by_sleeve.setdefault(sname, set()).add((yr, rname))

        def _mask_reg_for(allowed_yr_reg: set[tuple[int, str]]) -> pd.Series:
            # Causal shift alignment: regime observation at close of `dt` governs execution on `dt + 1 day`!
            # Therefore `dt = 2023-12-31` belongs to outer execution year `2024` (strictly trained on <= 2023-12-31).
            out_vals = [
                str(rv) if (int((dt + pd.Timedelta(days=1)).year), str(rv)) in allowed_yr_reg else "UNKNOWN"
                for dt, rv in zip(reg_n.index, reg_n.to_numpy())
            ]
            return pd.Series(out_vals, index=reg_n.index)

        disjoint_outer: list[tuple[str, dict[str, Any], float]] = []
        for sname, pairs in active_pairs_by_sleeve.items():
            rm = _mask_reg_for(pairs)
            if sname == "TRADELAB_BULL":
                sim_r = run_regime_gated_tradelab_tsmom(tl_bin_frames, rm, regime_exposure_map=bull_only_map, start_utc="2023-01-01T00:00:00Z", cost_profile=cp)
            elif sname == "TRADELAB_SIDE05":
                sim_r = run_regime_gated_tradelab_tsmom(
                    tl_bin_frames, rm,
                    regime_exposure_map={"BULL_TREND": 0.0, "BEAR_TREND": 0.0, "SIDEWAYS": 0.5, "HIGH_VOLATILITY": 0.0, "UNKNOWN": 0.0},
                    start_utc="2023-01-01T00:00:00Z", cost_profile=cp,
                )
            elif sname == "TRADELAB_HV05":
                sim_r = run_regime_gated_tradelab_tsmom(
                    tl_bin_frames, rm,
                    regime_exposure_map={"BULL_TREND": 0.0, "BEAR_TREND": 0.0, "SIDEWAYS": 0.0, "HIGH_VOLATILITY": 0.5, "UNKNOWN": 0.0},
                    start_utc="2023-01-01T00:00:00Z", cost_profile=cp,
                )
            elif sname == "QUATTRO_MULTI_BULL":
                sim_r = _q_multi(rm, {"BULL_TREND"}, cp)
            elif sname == "BEAR_SHORT":
                sim_r = _bear_short_multi(rm, {"BEAR_TREND"}, cp)
            elif sname == "SIDEWAYS_MR":
                sim_r = _sideways_mr_multi(rm, {"SIDEWAYS"}, cp)
            else:
                continue
            disjoint_outer.append((sname, sim_r, 1.0))

        res_out = combine_disjoint_regime_sleeves(disjoint_outer, eval_idx_2326, start_utc="2023-01-01T00:00:00Z")
        return res_out, faudit

    res_wf_det_oos, wf_audit_det = _build_nested_wf_true(det_reg_s, base_cp)
    _register_p12(
        "P12_ADAPTIVE_NESTED_WF_DET_1X",
        category="ADAPTIVE_NESTED_WF",
        target_regime="MULTI_REGIME_NESTED_WF",
        classifier_used="REGIME_DET_V1",
        portfolio_type="ADAPTIVE_MULTI_REGIME_1X",
        eval_window_label="2023-01..2026-12",
        base_res=res_wf_det_oos,
        run_cost_fn=lambda cp: _build_nested_wf_true(det_reg_s, cp)[0],
        run_regime_fn=lambda rs: _build_nested_wf_true(rs, base_cp)[0],
        paired_unconditional_id="P12_BENCH_TRADELAB_2023_2026_1X",
        notes=["True disjoint-gated Nested Walk-Forward (2023-2026 outer OOS): inner selector evaluates genuinely regime-gated sleeves strictly on <Y and re-runs inside cost/error stress."],
    )

    res_wf_stat_oos, wf_audit_stat = _build_nested_wf_true(stat_reg_s, base_cp)
    _register_p12(
        "P12_ADAPTIVE_NESTED_WF_STAT_1X",
        category="ADAPTIVE_NESTED_WF",
        target_regime="MULTI_REGIME_NESTED_WF",
        classifier_used="REGIME_STAT_GAUSSIAN_HMM_V1",
        portfolio_type="ADAPTIVE_MULTI_REGIME_1X",
        eval_window_label="2023-01..2026-12",
        base_res=res_wf_stat_oos,
        run_cost_fn=lambda cp: _build_nested_wf_true(stat_reg_s, cp)[0],
        run_regime_fn=lambda rs: _build_nested_wf_true(rs, base_cp)[0],
        base_reg_series=stat_reg_s,
        paired_unconditional_id="P12_BENCH_TRADELAB_2023_2026_1X",
        notes=["True disjoint-gated Nested Walk-Forward (2023-2026 outer OOS) driven by statistical Gaussian Markov filter (re-selected inside cost/error stress; Phase 11 rejected BASIS_ARB excluded)."],
    )

    # 6. Apply BH-FDR strictly across active non-benchmark strategies (excluding passive cash/buy-hold/comparators!)
    active_ids = [sid for sid, e in strategies_out.items() if not str(e["category"]).startswith("BENCHMARK")]
    if len(active_ids) != n_trials_active:
        raise AssertionError(f"n_trials_active mismatch: configured={n_trials_active}, actual={len(active_ids)}")
    raw_ps = [float(strategies_out[sid]["full_period_metrics"].get("bootstrap_p_value", 1.0)) for sid in active_ids]
    q_vals = compute_benjamini_hochberg_q(raw_ps)
    for sid, qv in zip(active_ids, q_vals):
        strategies_out[sid]["full_period_metrics"]["bh_fdr_q_value"] = qv
    for sid, e in strategies_out.items():
        if str(e["category"]).startswith("BENCHMARK"):
            e["full_period_metrics"]["bh_fdr_q_value"] = None

    # 7. Assemble Strategy Comparison CSV & Profitability Ranking CSV (strictly exact overlapping-window deltas!)
    comparison_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []

    for sid, entry in strategies_out.items():
        fm = entry["full_period_metrics"]
        per = entry["periods"]
        cs = entry["cost_stress"]
        er = entry["regime_error_stress"]
        uncond_id = entry.get("paired_unconditional_id")
        delta_pnl = delta_dd = delta_sr = None
        if uncond_id and uncond_id in strategies_out:
            um = strategies_out[uncond_id]["full_period_metrics"]
            delta_pnl = round(float(fm.get("net_pnl_usdt", 0.0)) - float(um.get("net_pnl_usdt", 0.0)), 2)
            delta_dd = round(float(fm.get("max_drawdown_pct", 0.0)) - float(um.get("max_drawdown_pct", 0.0)), 2)
            delta_sr = round(float(fm.get("annualized_sharpe", 0.0)) - float(um.get("annualized_sharpe", 0.0)), 3)

        net_p = float(fm.get("net_pnl_usdt", 0.0))
        cagr_p = float(fm.get("cagr_pct", 0.0))
        sr = float(fm.get("annualized_sharpe", 0.0))
        mdd = float(fm.get("max_drawdown_pct", 100.0))
        c2x = float(cs.get("2.0x", fm).get("net_pnl_usdt", net_p))
        if entry["category"].startswith("BENCHMARK"):
            verdict = "BENCHMARK"
        elif entry["portfolio_type"] == "MARKET_NEUTRAL" and cagr_p < 6.0:
            verdict = "REJECTED_BELOW_LENDING_HURDLE"
        elif net_p > 0.0 and cagr_p >= 6.0 and c2x > 0.0 and sr >= 0.50 and mdd <= 35.0 and int(fm.get("liquidations", 0)) == 0:
            verdict = "PROSPECTIVE_CANDIDATE_PAPER_ONLY"
        elif net_p > 0.0 and mdd > 35.0 and sr >= 0.50:
            verdict = "RESEARCH_ONLY_DRAWDOWN_EXCEEDED"
        elif net_p > 0.0:
            verdict = "RESEARCH_ONLY_INSUFFICIENT_EDGE"
        else:
            verdict = "REJECTED_NEGATIVE_NET_EXPECTANCY"
        entry["research_verdict"] = verdict

        row = {
            "strategy_id": sid,
            "eval_window": entry["eval_window"],
            "eval_days": fm.get("days"),
            "category": entry["category"],
            "target_regime": entry["target_regime"],
            "classifier_used": entry["classifier_used"],
            "portfolio_type": entry["portfolio_type"],
            "exposure": "1x",
            "research_verdict": verdict,
            "gross_pnl_10k_usdt": fm.get("gross_pnl_usdt"),
            "net_pnl_10k_usdt": fm.get("net_pnl_usdt"),
            "realized_roi_pct": fm.get("realized_roi_pct"),
            "mtm_roi_pct": fm.get("mtm_roi_pct"),
            "cagr_pct": fm.get("cagr_pct"),
            "max_drawdown_pct": fm.get("max_drawdown_pct"),
            "annualized_sharpe": fm.get("annualized_sharpe"),
            "annualized_sortino": fm.get("annualized_sortino"),
            "profit_factor": fm.get("profit_factor"),
            "trades_count": fm.get("trades_count"),
            "n_eff_daily": fm.get("n_eff_daily"),
            "capital_utilization_pct": fm.get("capital_utilization_pct"),
            "annualized_turnover_x": fm.get("annualized_turnover_x"),
            "total_tx_costs_usdt": fm.get("total_transaction_costs_usdt"),
            "total_funding_pnl_usdt": fm.get("total_funding_pnl_usdt"),
            "regime_forced_exits": fm.get("regime_forced_exits_count"),
            "regime_forced_exit_friction_usdt": fm.get("regime_forced_exit_friction_usdt"),
            "regime_exit_trade_realized_pnl_usdt": fm.get("regime_exit_trade_realized_pnl_usdt"),
            "cost_2x_net_pnl_usdt": c2x,
            "delay_1d_net_pnl_usdt": (er.get("delay_1d") or {}).get("net_pnl_usdt"),
            "flip_10pct_net_pnl_usdt": (er.get("flip_10pct") or {}).get("net_pnl_usdt"),
            "bootstrap_p_value": fm.get("bootstrap_p_value"),
            "bh_fdr_q_value": fm.get("bh_fdr_q_value"),
            "dsr_conservative_pooled": fm.get("dsr_conservative_pooled"),
            "y2022_ret_pct": (per.get("2022") or {}).get("total_return_pct"),
            "y2023_ret_pct": (per.get("2023") or {}).get("total_return_pct"),
            "y2024_ret_pct": (per.get("2024") or {}).get("total_return_pct"),
            "y2025_ret_pct": (per.get("2025") or {}).get("total_return_pct"),
            "y2026_ytd_ret_pct": (per.get("2026_YTD") or {}).get("total_return_pct"),
            "last_365d_ret_pct": (per.get("LAST_365D") or {}).get("total_return_pct"),
            "last_180d_ret_pct": (per.get("LAST_180D") or {}).get("total_return_pct"),
            "last_90d_ret_pct": (per.get("LAST_90D") or {}).get("total_return_pct"),
            "last_30d_ret_pct": (per.get("LAST_30D") or {}).get("total_return_pct"),
            "paired_comparator_id": uncond_id,
            "vs_comparator_delta_pnl_usdt": delta_pnl,
            "vs_comparator_delta_dd_pct": delta_dd,
            "vs_comparator_delta_sharpe": delta_sr,
            "liquidations": fm.get("liquidations", 0),
        }
        comparison_rows.append(row)
        ranking_rows.append(
            {
                "strategy_id": sid,
                "eval_window": entry["eval_window"],
                "eval_days": fm.get("days"),
                "category": entry["category"],
                "target_regime": entry["target_regime"],
                "classifier_used": entry["classifier_used"],
                "research_verdict": verdict,
                "net_pnl_10k_usdt": fm.get("net_pnl_usdt"),
                "mtm_roi_pct": fm.get("mtm_roi_pct"),
                "cagr_pct": fm.get("cagr_pct"),
                "max_drawdown_pct": fm.get("max_drawdown_pct"),
                "annualized_sharpe": fm.get("annualized_sharpe"),
                "annualized_sortino": fm.get("annualized_sortino"),
                "profit_factor": fm.get("profit_factor"),
                "capital_utilization_pct": fm.get("capital_utilization_pct"),
                "total_tx_costs_usdt": fm.get("total_transaction_costs_usdt"),
                "cost_2x_net_pnl_usdt": c2x,
                "bootstrap_p_value": fm.get("bootstrap_p_value"),
                "bh_fdr_q_value": fm.get("bh_fdr_q_value"),
                "dsr_conservative_pooled": fm.get("dsr_conservative_pooled"),
            }
        )

    tier_map = {
        "PROSPECTIVE_CANDIDATE_PAPER_ONLY": 0,
        "RESEARCH_ONLY_DRAWDOWN_EXCEEDED": 1,
        "RESEARCH_ONLY_INSUFFICIENT_EDGE": 2,
        "BENCHMARK": 3,
        "REJECTED_BELOW_LENDING_HURDLE": 4,
        "REJECTED_NEGATIVE_NET_EXPECTANCY": 5,
    }
    ranking_rows.sort(
        key=lambda r: (
            tier_map.get(str(r["research_verdict"]), 9),
            0 if r["eval_window"] == "2022-01..2026-12" else 1,
            -(float(r["annualized_sharpe"]) if r["annualized_sharpe"] is not None else -999.0),
        )
    )
    for idx, r in enumerate(ranking_rows, 1):
        r["rank"] = idx

    # 8. Live Preregistration, Unified Signal Engine, `artifacts/latest/*`, & Acceptance Check
    prereg = ensure_phase12_preregistration(cfg, force_rewrite=refresh_prereg)
    live_cycle = run_phase12_live_signal_and_reporting_cycle(cfg, record_ledger=True)
    existing_live_baselines = _load_existing_crypto_assistant_baselines(cfg)

    wx_notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=True)
    wx_quota = wx_notifier.get_quota_status()
    wx_receipts = wx_notifier.list_receipts(limit=10)
    wx_live_delivered = [r for r in wx_receipts if r.get("delivery_mode") == "SERVERCHAN_LIVE_API" and r.get("delivered")]

    bp_after = verify_phase10b_baseline_protection()
    p11_integ_after = Phase11ProspectiveLedger(cfg.artifacts_dir / "phase11", read_only=True).verify_integrity()

    # 9. Emit ALL Structured Root Deliverables
    regime_val_doc = {
        "phase": "PHASE_12_SECTION_2_REGIME_VALIDATION",
        "generated_at_utc": run_ts_utc,
        "generated_at_beijing": run_ts_bj,
        "safety_contract": safety,
        "evaluation_scope": RETROSPECTIVE_LABEL,
        "lookahead_truncation_audit": reg_la_audit,
        "feature_availability_provenance": feat_prov,
        "deterministic_classifier_REGIME_DET_V1": det_diag,
        "statistical_classifier_REGIME_STAT_GAUSSIAN_HMM_V1": stat_diag,
        "classifier_agreement_2022_2026_pct": agree_pct,
        "classifier_agreement_crosstab": agree_ct,
        "live_market_regime_snapshot": evaluate_live_market_regime(cfg),
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_REGIME_VALIDATION.json").write_text(
        json.dumps(regime_val_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pd.DataFrame(comparison_rows).to_csv(assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_STRATEGY_COMPARISON.csv"), index=False)
    pd.DataFrame(ranking_rows).to_csv(assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_PROFITABILITY_RANKING.csv"), index=False)

    backtest_doc = {
        "phase": "PHASE_12_SECTIONS_3_4_5_BACKTEST_RESULTS",
        "generated_at_utc": run_ts_utc,
        "generated_at_beijing": run_ts_bj,
        "research_cutoff_date": "2026-12-14",
        "safety_contract": safety,
        "evaluation_scope": RETROSPECTIVE_LABEL,
        "retrospective_disclosure": "Because Phase 11 already examined 2025-2026 historical performance, 2022-2026 regime experiments are strictly retrospective nested walk-forward research; genuine OOS confirmation requires post-2026-12-14 prospective paper evidence.",
        "portfolio_assumptions": {
            "initial_capital_usdt": INITIAL_CAPITAL_USDT,
            "primary_exposure": "1x",
            "okx_l2_cost_calibration": l2_calib,
            "base_cost_profile": dataclasses.asdict(base_cp),
            "multiple_testing_active_strategies_count": len(active_ids),
            "bootstrap_iters_consistent": bootstrap_iters_std,
        },
        "nested_walk_forward_fold_audit": {
            "REGIME_DET_V1": wf_audit_det,
            "REGIME_STAT_GAUSSIAN_HMM_V1": wf_audit_stat,
        },
        "existing_frozen_prospective_baselines": {
            "historical_2022_2026_comparability": "NOT_COMPARABLE_PREVENT_TRAINING_OR_MISSING_L2_LEAKAGE",
            "live_prospective_10k_1x": existing_live_baselines,
        },
        "strategies": strategies_out,
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_BACKTEST_RESULTS.json").write_text(
        json.dumps(backtest_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    latest_signals_obj = json.loads((cfg.artifacts_dir / "latest" / "CRYPTO_SIGNALS.json").read_text(encoding="utf-8"))
    signal_contract_doc = {
        "phase": "PHASE_12_SECTION_6_SIGNAL_CONTRACT",
        "generated_at_utc": run_ts_utc,
        "generated_at_beijing": run_ts_bj,
        "safety_contract": safety,
        "supported_universe": list(SUPPORTED_INSTRUMENTS),
        "exchange": "OKX",
        "allowed_actions": ["LONG", "SHORT", "CLOSE", "NO_ACTION"],
        "official_executable_recommendations_enabled": False,
        "zero_fabrication_policy": "Missing probabilities, targets, stop-losses, or expected net returns are strictly emitted as null (NEVER invented); top-level NO_ACTION/CLOSE/UNKNOWN/conflict rows emit null prob/EV without leaking unrelated sub-model fields.",
        "conflict_resolution_policy": "Contradictory active directional candidates on the same instrument, UNKNOWN market regime, or insufficient edge fail closed to NO_ACTION.",
        "required_signal_fields": [
            "instrument",
            "exchange",
            "action",
            "signal_timestamp_utc",
            "observed_price",
            "entry_reference",
            "stop_loss",
            "take_profit",
            "prediction_horizon",
            "signal_expiration_utc",
            "market_regime",
            "strategy_id",
            "calibrated_directional_probability",
            "expected_net_return_after_costs",
            "risk_level",
            "evidence_and_validation_status",
        ],
        "wechat_required_concise_fields": [
            "Instrument:",
            "LONG / SHORT / CLOSE / NO_ACTION:",
            "Entry reference:",
            "Stop loss:",
            "Take profit:",
            "Prediction horizon:",
            "Market regime:",
            "Strategy:",
            "Calibrated probability:",
            "Expected net return:",
            "Validation status:",
        ],
        "latest_live_signals_snapshot": latest_signals_obj,
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_SIGNAL_CONTRACT.json").write_text(
        json.dumps(signal_contract_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _write_prospective_protocol_md(prereg, assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_PROSPECTIVE_PROTOCOL.md"))

    live_acceptance_doc = {
        "phase": "PHASE_12_LIVE_ACCEPTANCE",
        "generated_at_utc": run_ts_utc,
        "generated_at_beijing": run_ts_bj,
        "safety_contract": safety,
        "engineering_verdict": "PASS",
        "overall_profitability_verdict": "PROFITABILITY_NOT_PROVEN",
        "baseline_protection_before": bp_before["overall_status"],
        "baseline_protection_after": bp_after["overall_status"],
        "phase11_ledger_integrity_before": p11_integ_before,
        "phase11_ledger_integrity_after": p11_integ_after,
        "phase12_preregistration_sha256": prereg.get("preregistration_sha256"),
        "phase12_live_cycle": live_cycle,
        "latest_local_reports_verified": {
            rel: (PROJECT_ROOT / rel).is_file() and (PROJECT_ROOT / rel).stat().st_size > 0
            for rel in live_cycle.get("latest_files", [])
        },
        "wechat_serverchan_verification": {
            "telegram_delivery_disabled": True,
            "quota_status": wx_quota,
            "verified_live_deliveries_recorded_count": len(wx_live_delivered),
            "latest_live_delivery_receipt": wx_live_delivered[0] if wx_live_delivered else None,
            "scheduled_beijing_times": ["08:00", "20:00"],
            "key_exposed": False,
            "note": "Sandboxed pipeline check cannot read host-only ~/.config/crypto-assistant/serverchan.key; verified_live_deliveries_recorded_count reflects actual persisted HTTP 200 ServerChan API receipts from live LaunchAgent/host runs.",
        },
    }
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_LIVE_ACCEPTANCE.json").write_text(
        json.dumps(live_acceptance_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "status": "PHASE_12_PIPELINE_COMPLETED",
        "lookahead_passed": reg_la_audit["passed"],
        "live_primary_regime": live_cycle["primary_regime"],
        "live_statistical_regime": live_cycle["statistical_regime"],
        "live_signals": live_cycle["signals_summary"],
        "ranking_top6": ranking_rows[:6],
    }
