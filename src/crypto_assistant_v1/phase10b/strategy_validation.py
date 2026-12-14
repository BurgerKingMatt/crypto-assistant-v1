"""Phase 10B Sections 2, 3, 4 & 6: Strategy-Level Prospective Validation & Rolling Profitability Dashboard.

Strictly read-only against existing V1 (`paper_ledger.db`) and Phase 10 (`prospective_cohorts.db`) ledgers.
Strictly excludes synthetic test rows (`model_version == 'v1_test'` and append-only `TEST_CONTAMINATION_EXCLUSION`
annotations) across EVERY reporting path.

Evaluates separately:
- V1_LONG
- V1_SHORT
- V1_12H_SHORT
- PHASE10_ALL_COHORTS (primary horizons combined, deterministic non-overlapping admission)
- All 8 individual Phase 10 cohorts (COHORT_A .. COHORT_H, highlighting Cohort G and Cohort H)

Across:
- Primary validation baseline (1x): 10,000 / 30,000 / 100,000 USDT portfolios.
- Separately preregistered hypothetical leveraged research scenarios (2x, 3x): 10k / 30k / 100k USDT.
- Rolling windows: 24h, 7d, 14d, 30d, and full prospective lifecycle.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now
from crypto_assistant_v1.phase9.challengers import (
    compute_benjamini_hochberg_q,
    compute_block_bootstrap_p_value,
    compute_deflated_sharpe_ratio,
)
from crypto_assistant_v1.phase10.prospective_cohorts import PROSPECTIVE_COHORT_SPECS
from crypto_assistant_v1.phase10.prospective_validation import (
    compute_effective_sample_size,
    compute_newey_west_ci,
    measure_empirical_cross_asset_correlation,
    solve_exact_obf_boundaries,
)
from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
from crypto_assistant_v1.phase10b.execution_realism import (
    ObservableMarketEvidence,
    summarize_observable_exchange_evidence,
)
from crypto_assistant_v1.phase10b.portfolios import (
    PREREGISTERED_PORTFOLIO_CONFIGS,
    PRIMARY_1X_PORTFOLIO_CONFIGS,
    NormalizedSignal,
    Phase10BPortfolioLedger,
    PortfolioConfig,
    create_phase10b_preregistration,
    simulate_capital_constrained_portfolio,
)
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

ROLLING_WINDOWS: tuple[tuple[str, float | None], ...] = (
    ("rolling_24h", 24.0),
    ("rolling_7d", 24.0 * 7.0),
    ("rolling_14d", 24.0 * 14.0),
    ("rolling_30d", 24.0 * 30.0),
    ("full_prospective_lifecycle", None),
)

PRIMARY_BASELINE_PORTFOLIO_ID = "PORTFOLIO_30K_1X"


def _atomic_write_text(path: Path, text: str) -> None:
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def _connect_sqlite_ro(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1").fetchone()
        return conn
    except Exception:
        try:
            conn = sqlite3.connect(str(db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            return conn
        except Exception:
            return None


def compute_wilson_ci(successes: int, total: int, alpha: float = 0.05) -> dict[str, Any]:
    """Exact Wilson score confidence interval for binomial proportions (directional accuracy / win rate)."""
    if total <= 0:
        return {"valid": False, "n": 0, "rate_pct": None, "ci_low_pct": None, "ci_high_pct": None, "width_pct": None}
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = float(successes) / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    return {
        "valid": True,
        "n": int(total),
        "successes": int(successes),
        "rate_pct": round(p * 100.0, 2),
        "ci_low_pct": round(lo, 2),
        "ci_high_pct": round(hi, 2),
        "width_pct": round(hi - lo, 2),
    }


def compute_trade_return_ci(trade_returns: list[float], alpha: float = 0.05) -> dict[str, Any]:
    """Per-trade Student-t 95% CI on independent executable trade returns (caveated if <5 day clusters)."""
    arr = np.asarray([x for x in trade_returns if np.isfinite(x)], dtype=float)
    n = len(arr)
    if n < 2:
        return {
            "valid": False,
            "n_trades": int(n),
            "mean_return_pct": round(float(arr[0] * 100.0), 4) if n == 1 else None,
            "se_pct": None,
            "ci_low_pct": None,
            "ci_high_pct": None,
            "reason": "FEWER_THAN_2_SETTLED_INDEPENDENT_TRADES",
        }
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
    return {
        "valid": True,
        "n_trades": int(n),
        "mean_return_pct": round(mu * 100.0, 4),
        "se_pct": round(se * 100.0, 4),
        "ci_low_pct": round((mu - crit * se) * 100.0, 4),
        "ci_high_pct": round((mu + crit * se) * 100.0, 4),
        "width_pct": round((2.0 * crit * se) * 100.0, 4),
        "caveat": "Small-sample unclustered trade CI; valid profitability claims require N_eff >= 30 and HAC daily cluster CI > 0.",
    }


def _execution_mode_for_ts(frozen_at_utc: str, sealed_at_utc: str) -> str:
    return (
        "STRICTLY_PROSPECTIVE_LIVE_PAPER"
        if pd.Timestamp(to_utc(frozen_at_utc)) >= pd.Timestamp(to_utc(sealed_at_utc))
        else "HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS"
    )


def load_all_normalized_strategy_datasets(
    cfg: AppConfig,
    sealed_at_utc: str,
    paper_db_path: Path | None = None,
    cohorts_db_path: Path | None = None,
) -> dict[str, Any]:
    """Load clean, contamination-free V1 and Phase 10 forecasts and normalized executable signals."""
    ann_excl_ids = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a").load_excluded_prediction_ids()
    v1_db = paper_db_path or (cfg.artifacts_dir / "paper" / "paper_ledger.db")
    coh_db = cohorts_db_path or (cfg.artifacts_dir / "phase10" / "prospective_cohorts.db")

    v1_preds: list[dict[str, Any]] = []
    v1_excluded_count = 0
    c1 = _connect_sqlite_ro(v1_db)
    if c1 is not None:
        try:
            raw_v1 = c1.execute(
                """
                SELECT p.seq_id, p.prediction_id, p.model_version, p.frozen_at_utc, p.resolve_after_utc,
                       p.symbol, p.horizon, p.direction, p.observed_price_okx, p.calibrated_prob,
                       p.net_ev_after_costs, p.invalidation_price, p.take_profit_price,
                       o.outcome_id, o.exit_price_okx, o.exit_reason,
                       o.simulated_gross_return, o.simulated_net_return, o.simulated_pnl_usdt_per_10k,
                       o.directional_correct
                FROM predictions p
                LEFT JOIN outcomes o ON o.prediction_id = p.prediction_id
                ORDER BY p.seq_id ASC
                """
            ).fetchall()
            for r in raw_v1:
                if str(r["model_version"]) == "v1_test" or str(r["prediction_id"]) in ann_excl_ids:
                    v1_excluded_count += 1
                    continue
                v1_preds.append(dict(r))
        finally:
            c1.close()

    coh_fcs: list[dict[str, Any]] = []
    coh_trs: list[dict[str, Any]] = []
    c2 = _connect_sqlite_ro(coh_db)
    if c2 is not None:
        try:
            coh_fcs = [
                dict(r)
                for r in c2.execute(
                    """
                    SELECT f.seq, f.forecast_id, f.frozen_at_utc, f.resolve_after_utc, f.cluster_day_utc,
                           f.cohort_id, f.symbol, f.horizon, f.observed_price, f.market_bias,
                           f.p_up_forecast, f.eligible_trade_signal, f.data_status,
                           o.outcome_id, o.directional_correct
                    FROM cohort_forecasts f
                    LEFT JOIN cohort_outcomes o ON o.ref_id = f.forecast_id AND o.record_kind = 'FORECAST'
                    ORDER BY f.seq ASC
                    """
                ).fetchall()
            ]
            coh_trs = [
                dict(r)
                for r in c2.execute(
                    """
                    SELECT t.seq, t.trade_id, t.forecast_id, t.frozen_at_utc, t.resolve_after_utc,
                           t.cluster_day_utc, t.cohort_id, t.symbol, t.horizon, t.side,
                           t.entry_price, t.invalidation_price, t.target_price,
                           t.expected_net_return, t.notional_usdt,
                           o.outcome_id, o.exit_reason, o.gross_pnl_usdt, o.execution_cost_usdt,
                           o.funding_pnl_usdt, o.net_pnl_usdt, o.directional_correct
                    FROM cohort_simulated_trades t
                    LEFT JOIN cohort_outcomes o ON o.ref_id = t.trade_id AND o.record_kind = 'SIMULATED_TRADE'
                    ORDER BY t.seq ASC
                    """
                ).fetchall()
            ]
        finally:
            c2.close()

    # Build normalized signals per strategy
    def _v1_to_sig(r: dict[str, Any], strat_id: str) -> NormalizedSignal:
        return NormalizedSignal(
            signal_id=str(r["prediction_id"]),
            source_ledger="V1_PAPER",
            strategy_id=strat_id,
            symbol=str(r["symbol"]),
            horizon=str(r["horizon"]),
            side=str(r["direction"]),
            frozen_at_utc=str(r["frozen_at_utc"]),
            resolve_after_utc=str(r["resolve_after_utc"]),
            reference_price=float(r["observed_price_okx"]),
            invalidation_price=float(r["invalidation_price"]),
            take_profit_price=float(r["take_profit_price"]),
            expected_net_return=float(r["net_ev_after_costs"]),
            calibrated_prob=float(r["calibrated_prob"]),
            execution_mode_tag=_execution_mode_for_ts(str(r["frozen_at_utc"]), sealed_at_utc),
            raw_ledger_settled=r["outcome_id"] is not None,
            raw_ledger_net_pnl_per_10k=float(r["simulated_pnl_usdt_per_10k"]) if r["outcome_id"] is not None else None,
        )

    def _coh_to_sig(r: dict[str, Any], strat_id: str) -> NormalizedSignal:
        return NormalizedSignal(
            signal_id=str(r["trade_id"]),
            source_ledger="PHASE10_COHORTS",
            strategy_id=strat_id,
            symbol=str(r["symbol"]),
            horizon=str(r["horizon"]),
            side=str(r["side"]),
            frozen_at_utc=str(r["frozen_at_utc"]),
            resolve_after_utc=str(r["resolve_after_utc"]),
            reference_price=float(r["entry_price"]),
            invalidation_price=float(r["invalidation_price"]),
            take_profit_price=float(r["target_price"]),
            expected_net_return=float(r["expected_net_return"]),
            calibrated_prob=None,
            execution_mode_tag=_execution_mode_for_ts(str(r["frozen_at_utc"]), sealed_at_utc),
            raw_ledger_settled=r["outcome_id"] is not None,
            raw_ledger_net_pnl_per_10k=float(r["net_pnl_usdt"]) if r["outcome_id"] is not None else None,
        )

    primary_horizon_map = {s["cohort_id"]: s["primary_horizon"] for s in PROSPECTIVE_COHORT_SPECS}

    strategy_defs: list[dict[str, Any]] = [
        {
            "strategy_id": "V1_LONG",
            "strategy_group": "V1_FROZEN_MODELS",
            "display_name_zh": "V1 做多策略（全周期）",
            "primary_horizon": "15m/4h/12h",
            "min_n_eff_floor": 30,
            "forecasts": [r for r in v1_preds if r["direction"] == "LONG"],
            "raw_trades": [r for r in v1_preds if r["direction"] == "LONG"],
            "signals": [_v1_to_sig(r, "V1_LONG") for r in v1_preds if r["direction"] == "LONG"],
            "is_v1": True,
        },
        {
            "strategy_id": "V1_SHORT",
            "strategy_group": "V1_FROZEN_MODELS",
            "display_name_zh": "V1 做空策略（全周期）",
            "primary_horizon": "15m/4h/12h",
            "min_n_eff_floor": 30,
            "forecasts": [r for r in v1_preds if r["direction"] == "SHORT"],
            "raw_trades": [r for r in v1_preds if r["direction"] == "SHORT"],
            "signals": [_v1_to_sig(r, "V1_SHORT") for r in v1_preds if r["direction"] == "SHORT"],
            "is_v1": True,
        },
        {
            "strategy_id": "V1_12H_SHORT",
            "strategy_group": "V1_FROZEN_MODELS",
            "display_name_zh": "V1 12小时做空策略",
            "primary_horizon": "12h",
            "min_n_eff_floor": 45,
            "forecasts": [r for r in v1_preds if r["horizon"] == "12h" and r["direction"] == "SHORT"],
            "raw_trades": [r for r in v1_preds if r["horizon"] == "12h" and r["direction"] == "SHORT"],
            "signals": [_v1_to_sig(r, "V1_12H_SHORT") for r in v1_preds if r["horizon"] == "12h" and r["direction"] == "SHORT"],
            "is_v1": True,
        },
    ]

    # Combined Phase 10 All Cohorts (primary horizons only — never pooling overlapping 6 horizons!)
    all_coh_prim_fcs = [r for r in coh_fcs if r["horizon"] == primary_horizon_map.get(r["cohort_id"])]
    all_coh_prim_trs = [r for r in coh_trs if r["horizon"] == primary_horizon_map.get(r["cohort_id"])]
    strategy_defs.append(
        {
            "strategy_id": "PHASE10_ALL_COHORTS",
            "strategy_group": "PHASE10_COMBINED",
            "display_name_zh": "Phase 10 全部队列汇总（各队列主周期，去重不重叠）",
            "primary_horizon": "COHORT_PRIMARY",
            "min_n_eff_floor": 60,
            "forecasts": all_coh_prim_fcs,
            "raw_trades": all_coh_prim_trs,
            "signals": [_coh_to_sig(r, str(r["cohort_id"])) for r in all_coh_prim_trs],
            "is_v1": False,
        }
    )

    # All 8 individual Phase 10 cohorts (A–H), primary horizon baseline + all-6-horizon audit count
    for spec in PROSPECTIVE_COHORT_SPECS:
        cid = spec["cohort_id"]
        ph = spec["primary_horizon"]
        c_fcs = [r for r in coh_fcs if r["cohort_id"] == cid and r["horizon"] == ph]
        c_trs = [r for r in coh_trs if r["cohort_id"] == cid and r["horizon"] == ph]
        c_trs_all6 = [r for r in coh_trs if r["cohort_id"] == cid]
        floor = 45 if ph in ("12h", "24h") else 60
        strategy_defs.append(
            {
                "strategy_id": cid,
                "strategy_group": "PHASE10_COHORT_INDIVIDUAL",
                "display_name_zh": f"队列 {spec['letter']}：{spec['name_zh']}（主周期 {ph}）",
                "primary_horizon": ph,
                "min_n_eff_floor": floor,
                "forecasts": c_fcs,
                "raw_trades": c_trs,
                "all_6_horizons_raw_trades_count": len(c_trs_all6),
                "signals": [_coh_to_sig(r, cid) for r in c_trs],
                "is_v1": False,
            }
        )

    # First observed timestamp across all live prospective records
    all_ts = [r["frozen_at_utc"] for r in v1_preds] + [r["frozen_at_utc"] for r in coh_fcs]
    earliest_utc = min(all_ts) if all_ts else None
    latest_utc = max(all_ts) if all_ts else None

    return {
        "v1_predictions_clean": v1_preds,
        "v1_excluded_synthetic_test_count": v1_excluded_count,
        "cohort_forecasts_all": coh_fcs,
        "cohort_trades_all": coh_trs,
        "strategy_defs": strategy_defs,
        "earliest_prospective_utc": earliest_utc,
        "latest_prospective_utc": latest_utc,
    }


def _evaluate_strategy_in_window(
    sdef: dict[str, Any],
    evidence: ObservableMarketEvidence,
    rho_asset: float,
    as_of_ts: pd.Timestamp,
    window_start_ts: pd.Timestamp | None,
    portfolio_configs: tuple[PortfolioConfig, ...],
    eval_start_ts: pd.Timestamp | None = None,
    n_trials_total: int = 12,
    obf_final_z_boundary: float = 2.75,
    locked_admissions_by_pid: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate one strategy across forecast accuracy, raw signal ledger, and capital-constrained portfolios."""
    is_v1 = bool(sdef["is_v1"])

    def _in_win(ts_str: str) -> bool:
        ts = pd.Timestamp(to_utc(ts_str))
        if ts > as_of_ts:
            return False
        if window_start_ts is not None and ts < window_start_ts:
            return False
        return True

    fcs = [r for r in sdef["forecasts"] if _in_win(r["frozen_at_utc"])]
    raw_trs = [r for r in sdef["raw_trades"] if _in_win(r["frozen_at_utc"])]
    sigs = [s for s in sdef["signals"] if _in_win(s.frozen_at_utc)]

    # 1. Forecast & directional accuracy metrics (strictly separating READY directional from NEUTRAL/SKIPPED)
    if is_v1:
        settled_fcs = [r for r in fcs if r["outcome_id"] is not None]
        dir_eval_fcs = settled_fcs
        dir_ok_cnt = sum(int(r["directional_correct"]) for r in dir_eval_fcs if r["directional_correct"] is not None)
    else:
        settled_fcs = [r for r in fcs if r["outcome_id"] is not None]
        dir_eval_fcs = [
            r
            for r in settled_fcs
            if r.get("data_status") in ("READY", "READY_NO_WALL_TRIGGER")
            and r.get("market_bias") in ("LONG", "SHORT")
            and r.get("directional_correct") is not None
        ]
        dir_ok_cnt = sum(int(r["directional_correct"]) for r in dir_eval_fcs)

    dir_acc_ci = compute_wilson_ci(dir_ok_cnt, len(dir_eval_fcs))

    # 2. Raw signal-level theoretical PnL (strictly labeled non-portfolio-executable!)
    raw_settled = [r for r in raw_trs if r["outcome_id"] is not None]
    if is_v1:
        raw_gross = sum(float(r["simulated_gross_return"]) * 10_000.0 for r in raw_settled)
        raw_net = sum(float(r["simulated_pnl_usdt_per_10k"]) for r in raw_settled)
        raw_cost_and_fund = raw_gross - raw_net
    else:
        raw_gross = sum(float(r["gross_pnl_usdt"]) for r in raw_settled)
        raw_net = sum(float(r["net_pnl_usdt"]) for r in raw_settled)
        raw_cost_and_fund = raw_gross - raw_net

    # 3. Capital-constrained isolated portfolio simulations (1x baseline + optional 2x/3x scenarios)
    portfolios_out: dict[str, Any] = {}
    locked_by_pid = locked_admissions_by_pid or {}
    for pcfg in portfolio_configs:
        sim = simulate_capital_constrained_portfolio(
            signals=sigs,
            portfolio_cfg=pcfg,
            evidence=evidence,
            as_of_utc=as_of_ts,
            window_start_utc=window_start_ts,
            eval_start_utc=eval_start_ts,
            locked_admissions=locked_by_pid.get(pcfg.portfolio_id),
        )
        # Drop verbose per-trade lists from nested multi-window dict to keep dashboard crisp; keep summary
        portfolios_out[pcfg.portfolio_id] = {k: v for k, v in sim.items() if k not in ("trades", "rejections")}
        portfolios_out[pcfg.portfolio_id]["sample_trades_count"] = len(sim["trades"])
        # Preserve trades for primary 30K_1X baseline statistical inference
        if pcfg.portfolio_id == PRIMARY_BASELINE_PORTFOLIO_ID:
            base_sim = sim

    # If PRIMARY_BASELINE_PORTFOLIO_ID was not in portfolio_configs, take first
    if PRIMARY_BASELINE_PORTFOLIO_ID not in portfolios_out:
        base_sim = simulate_capital_constrained_portfolio(
            signals=sigs,
            portfolio_cfg=PRIMARY_1X_PORTFOLIO_CONFIGS[1],
            evidence=evidence,
            as_of_utc=as_of_ts,
            window_start_utc=window_start_ts,
            eval_start_utc=eval_start_ts,
            locked_admissions=locked_by_pid.get(PRIMARY_BASELINE_PORTFOLIO_ID),
        )

    base_settled = [t for t in base_sim["trades"] if t["is_settled"]]
    base_wins = sum(1 for t in base_settled if t["net_pnl_usdt"] > 0.0)
    win_rate_ci = compute_wilson_ci(base_wins, len(base_settled))

    # Collect exact timestamps of trades missing entry OB evidence for transparent reporting
    missing_entry_ob_trades = [
        {"signal_id": t["signal_id"], "symbol": t["symbol"], "frozen_at_utc": t["frozen_at_utc"]}
        for t in base_sim["trades"]
        if "MISSING_ENTRY_ORDERBOOK_EVIDENCE" in (t.get("missing_evidence_flags") or [])
    ]

    # 4. Dependence-adjusted Effective Sample Size (N_eff) strictly on INDEPENDENT executable trades!
    if base_settled:
        t_df = pd.DataFrame(
            [
                {
                    "day": pd.Timestamp(to_utc(t["frozen_at_utc"])).strftime("%Y-%m-%d"),
                    "symbol": t["symbol"],
                    "net_pnl": float(t["net_pnl_usdt"]),
                    "ret": float(t["net_pnl_usdt"]) / max(float(t["filled_notional_usdt"]), 1.0),
                }
                for t in base_settled
            ]
        )
        u_days = int(t_df["day"].nunique())
        apd = float(t_df.groupby("day")["symbol"].nunique().mean())
        day_pnl = t_df.groupby("day")["net_pnl"].sum().sort_index().to_numpy(dtype=float)
        day_ret = day_pnl / float(base_sim["initial_capital_usdt"])
        n_eff_obj = compute_effective_sample_size(len(base_settled), u_days, apd, rho_asset, cluster_series=day_ret)
        hac_ci = compute_newey_west_ci(day_ret)
        trade_ret_ci = compute_trade_return_ci(t_df["ret"].tolist())
        boot_p = compute_block_bootstrap_p_value(day_ret, n_boot=500) if len(day_ret) >= 5 else None
        dsr_val = compute_deflated_sharpe_ratio(day_ret, n_trials=n_trials_total) if len(day_ret) >= 5 else None
    else:
        u_days = 0
        n_eff_obj = compute_effective_sample_size(0, 0, 0.0, rho_asset)
        hac_ci = {"valid": False, "n_clusters": 0, "mean": None, "hac_se": None, "ci_low": None, "ci_high": None}
        trade_ret_ci = compute_trade_return_ci([])
        boot_p = None
        dsr_val = None

    n_eff_val = float(n_eff_obj["n_eff_independent_clusters"])
    min_floor = int(sdef["min_n_eff_floor"])
    hac_t_val = float(hac_ci["hac_t_stat"]) if hac_ci.get("valid") and hac_ci.get("hac_t_stat") is not None else None
    obf_passed = bool(hac_t_val is not None and hac_t_val >= obf_final_z_boundary)
    dsr_passed = bool(dsr_val is not None and float(dsr_val) >= 0.95)
    # Full protocol gate (BH-FDR q-value also applied across strategies after loop in run_phase10b_full_evaluation!)
    statistically_credible = bool(
        n_eff_val >= min_floor
        and hac_ci.get("valid") is True
        and hac_ci.get("ci_low") is not None
        and float(hac_ci["ci_low"]) > 0.0
        and obf_passed
        and (boot_p is not None and float(boot_p) < 0.05)
        and dsr_passed
    )
    if len(base_settled) == 0:
        cred_status = "NO_SETTLED_EXECUTABLE_TRADES"
    elif n_eff_val < min_floor or not hac_ci.get("valid"):
        cred_status = "INSUFFICIENT_SAMPLE_NOT_STATISTICALLY_CREDIBLE"
    elif statistically_credible:
        cred_status = "PROVISIONAL_STATISTICAL_EDGE_CANDIDATE"
    else:
        cred_status = "NO_STATISTICALLY_SIGNIFICANT_PROFITABILITY"

    return {
        "strategy_id": sdef["strategy_id"],
        "strategy_group": sdef["strategy_group"],
        "display_name_zh": sdef["display_name_zh"],
        "primary_horizon": sdef["primary_horizon"],
        "min_n_eff_decision_floor": min_floor,
        "frozen_predictions": len(fcs),
        "settled_predictions": len(settled_fcs),
        "directional_evaluable_predictions": len(dir_eval_fcs),
        "directional_accuracy_pct": dir_acc_ci["rate_pct"],
        "directional_accuracy_wilson_95ci": dir_acc_ci,
        "raw_signal_level_theoretical": {
            "raw_signals_total": len(raw_trs),
            "raw_settled_trades": len(raw_settled),
            "raw_gross_pnl_per_10k_usdt": round(raw_gross, 4),
            "raw_cost_and_funding_per_10k_usdt": round(raw_cost_and_fund, 4),
            "raw_net_pnl_per_10k_usdt": round(raw_net, 4),
            "warning": "THEORETICAL_SIGNAL_LEVEL_ONLY: May include overlapping signals; NEVER treat as 1x portfolio-executable return.",
        },
        "primary_baseline_30k_1x": {
            "executable_trade_count": base_sim["executable_trades_admitted"],
            "settled_executable_trades": base_sim["settled_executable_trades"],
            "pending_executable_trades": base_sim["pending_executable_trades"],
            "rejected_overlapping_signals": base_sim["rejections_by_reason"].get("REJECTED_OVERLAPPING_SAME_INSTRUMENT", 0),
            "rejected_other_signals": base_sim["rejected_signals_total"]
            - base_sim["rejections_by_reason"].get("REJECTED_OVERLAPPING_SAME_INSTRUMENT", 0),
            "win_rate_pct": base_sim["win_rate_pct"],
            "win_rate_wilson_95ci": win_rate_ci,
            "profit_factor": base_sim["profit_factor"],
            "profit_factor_status": base_sim["profit_factor_status"],
            "gross_pnl_usdt": base_sim["pnl_summary"]["realized_gross_ref_pnl_usdt"],
            "realized_net_pnl_usdt": base_sim["pnl_summary"]["realized_net_pnl_usdt"],
            "unrealized_pnl_usdt": base_sim["pnl_summary"]["unrealized_open_mtm_pnl_usdt"],
            "total_mtm_pnl_usdt": base_sim["pnl_summary"]["total_mtm_pnl_usdt"],
            "realized_roi_pct": base_sim["pnl_summary"]["realized_roi_pct"],
            "mtm_roi_pct": base_sim["pnl_summary"]["mtm_roi_pct"],
            "max_drawdown_usdt": base_sim["risk_and_margin_accounting"]["mtm_max_drawdown_usdt"],
            "max_drawdown_pct": base_sim["risk_and_margin_accounting"]["mtm_max_drawdown_pct"],
            "capital_utilization_pct": base_sim["risk_and_margin_accounting"]["capital_utilization_pct"],
            "active_span_utilization_pct": base_sim["risk_and_margin_accounting"]["active_span_utilization_pct"],
            "trading_cost_breakdown": base_sim["cost_and_funding_breakdown_settled"],
            "execution_evidence_audit": {
                **base_sim["execution_evidence_audit"],
                "missing_entry_orderbook_trades": missing_entry_ob_trades,
            },
        },
        "portfolios": portfolios_out,
        "statistical_inference": {
            "effective_independent_sample_size": n_eff_obj,
            "n_eff_independent_clusters": n_eff_val,
            "unique_day_clusters": u_days,
            "sample_adequacy_pct_of_floor": round(min(100.0, n_eff_val / max(min_floor, 1) * 100.0), 2),
            "newey_west_hac_daily_return_95ci": hac_ci,
            "per_independent_trade_return_95ci": trade_ret_ci,
            "obf_final_z_boundary": round(obf_final_z_boundary, 4),
            "obf_sequential_gate_passed": obf_passed,
            "block_bootstrap_p_value": round(float(boot_p), 4) if boot_p is not None else None,
            "bh_fdr_q_value": None,
            "deflated_sharpe_ratio": round(float(dsr_val), 4) if dsr_val is not None else None,
            "statistically_credible_profitability": statistically_credible,
            "credibility_status": cred_status,
            "profitability_label": "PROFITABILITY_NOT_PROVEN" if not statistically_credible else "PROVISIONAL_CANDIDATE_REQUIRES_90D_GATE",
        },
    }


def _rank_strategies(strategies_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Transparent research ranking based on sample adequacy, net MTM ROI, drawdown, and uncertainty.

    NEVER labels insufficient samples as profitable or authorizes promotion.
    """
    rows: list[dict[str, Any]] = []
    for sid, obj in strategies_map.items():
        b = obj["primary_baseline_30k_1x"]
        st = obj["statistical_inference"]
        n_eff = float(st["n_eff_independent_clusters"])
        n_set = int(b["settled_executable_trades"])
        mtm_roi = float(b["mtm_roi_pct"])
        real_roi = float(b["realized_roi_pct"])
        mdd_pct = float(b["max_drawdown_pct"])
        wr_ci = b["win_rate_wilson_95ci"]
        ci_width = float(wr_ci["width_pct"]) if wr_ci.get("width_pct") is not None else 100.0
        credible = bool(st["statistically_credible_profitability"])

        # Penalize drawdown and wide statistical uncertainty; keep insufficient samples strictly gated!
        # Composite research observation score (purely diagnostic ordering, NOT a promotion trigger!)
        risk_adj_score = (mtm_roi - 0.5 * mdd_pct) * (min(n_eff, 30.0) / 30.0) - (ci_width / 1000.0)
        if n_set == 0 and b["pending_executable_trades"] == 0:
            obs_tier = "INACTIVE_NO_EXECUTABLE_SIGNALS"
        elif credible:
            obs_tier = "PROVISIONAL_STATISTICAL_CANDIDATE"
        elif b["realized_net_pnl_usdt"] > 0.0:
            obs_tier = "POSITIVE_NET_PNL_BUT_INSUFFICIENT_SAMPLE"
        else:
            obs_tier = "NEGATIVE_OR_FLAT_INSUFFICIENT_SAMPLE"

        rows.append(
            {
                "strategy_id": sid,
                "display_name_zh": obj["display_name_zh"],
                "primary_horizon": obj["primary_horizon"],
                "observation_tier": obs_tier,
                "profitability_status": st["profitability_label"],
                "statistically_credible": credible,
                "settled_executable_trades": n_set,
                "pending_executable_trades": int(b["pending_executable_trades"]),
                "n_eff_independent_clusters": n_eff,
                "min_n_eff_floor": int(obj["min_n_eff_decision_floor"]),
                "realized_net_pnl_usdt_30k_1x": b["realized_net_pnl_usdt"],
                "unrealized_pnl_usdt_30k_1x": b["unrealized_pnl_usdt"],
                "total_mtm_pnl_usdt_30k_1x": b["total_mtm_pnl_usdt"],
                "realized_roi_pct_30k_1x": real_roi,
                "mtm_roi_pct_30k_1x": mtm_roi,
                "max_drawdown_pct_30k_1x": mdd_pct,
                "win_rate_ci_width_pct": ci_width,
                "diagnostic_observation_score": round(risk_adj_score, 4),
            }
        )

    tier_order = {
        "PROVISIONAL_STATISTICAL_CANDIDATE": 0,
        "POSITIVE_NET_PNL_BUT_INSUFFICIENT_SAMPLE": 1,
        "NEGATIVE_OR_FLAT_INSUFFICIENT_SAMPLE": 2,
        "INACTIVE_NO_EXECUTABLE_SIGNALS": 3,
    }
    rows.sort(
        key=lambda r: (
            tier_order.get(r["observation_tier"], 9),
            -r["diagnostic_observation_score"],
            -r["mtm_roi_pct_30k_1x"],
            r["max_drawdown_pct_30k_1x"],
            r["strategy_id"],
        )
    )
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx
    return rows


def run_phase10b_full_evaluation(
    cfg: AppConfig | None = None,
    as_of_utc: datetime | None = None,
    paper_db_path: Path | None = None,
    cohorts_db_path: Path | None = None,
    ms_db_path: Path | None = None,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run complete Phase 10B capital-constrained strategy validation, portfolio matrix, execution audit & dashboard."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = as_of_utc or utc_now()
    as_of_ts = pd.Timestamp(to_utc(now_dt))
    now_iso = format_utc(now_dt)

    prereg = create_phase10b_preregistration(cfg, overwrite=False)
    sealed_at_utc = str(prereg["sealed_at_utc"])

    evidence = ObservableMarketEvidence(cfg, symbols=("BTC", "ETH", "SOL"), ms_db_path=ms_db_path)
    obs_ev_summary = summarize_observable_exchange_evidence(evidence)
    corr_info = measure_empirical_cross_asset_correlation(cfg)
    rho_asset = float(corr_info["mean_pairwise_corr"])

    ds = load_all_normalized_strategy_datasets(
        cfg,
        sealed_at_utc=sealed_at_utc,
        paper_db_path=paper_db_path,
        cohorts_db_path=cohorts_db_path,
    )

    earliest_utc = ds["earliest_prospective_utc"]
    earliest_ts = pd.Timestamp(to_utc(earliest_utc)) if earliest_utc else None
    elapsed_hours = (
        round((as_of_ts - earliest_ts).total_seconds() / 3600.0, 2)
        if earliest_ts is not None
        else 0.0
    )

    n_trials_total = len(ds["strategy_defs"])
    obf_cohort = solve_exact_obf_boundaries([1.0 / 3.0, 2.0 / 3.0, 1.0], target_alpha=0.05 / max(n_trials_total, 1))
    obf_final_z = float(obf_cohort["z_boundaries_exact"][-1])

    # Evaluate all 5 rolling windows!
    # Full lifecycle runs ALL 9 preregistered portfolios (1x primary + 2x/3x hypothetical);
    # shorter rolling windows run primary 1x (10k/30k/100k) cleanly for fast periodic dashboard refresh.
    rolling_windows_out: dict[str, Any] = {}
    full_lifecycle_strategies: dict[str, Any] = {}

    for win_name, hours in ROLLING_WINDOWS:
        w_start = (as_of_ts - pd.Timedelta(hours=hours)) if hours is not None else None
        eval_start = max(w_start, earliest_ts) if (w_start is not None and earliest_ts is not None) else (w_start or earliest_ts)
        p_cfgs = PREREGISTERED_PORTFOLIO_CONFIGS if win_name == "full_prospective_lifecycle" else PRIMARY_1X_PORTFOLIO_CONFIGS
        strat_results: dict[str, Any] = {}
        for sdef in ds["strategy_defs"]:
            strat_results[sdef["strategy_id"]] = _evaluate_strategy_in_window(
                sdef=sdef,
                evidence=evidence,
                rho_asset=rho_asset,
                as_of_ts=as_of_ts,
                window_start_ts=w_start,
                portfolio_configs=p_cfgs,
                eval_start_ts=eval_start,
                n_trials_total=n_trials_total,
                obf_final_z_boundary=obf_final_z,
            )

        # Apply Benjamini-Hochberg FDR across all strategies with valid block-bootstrap p-values
        valid_p_ids = [
            sid
            for sid, so in strat_results.items()
            if so["statistical_inference"]["block_bootstrap_p_value"] is not None
        ]
        if valid_p_ids:
            p_list = [float(strat_results[sid]["statistical_inference"]["block_bootstrap_p_value"]) for sid in valid_p_ids]
            q_list = compute_benjamini_hochberg_q(p_list)
            for sid, qv in zip(valid_p_ids, q_list):
                st_inf = strat_results[sid]["statistical_inference"]
                st_inf["bh_fdr_q_value"] = round(float(qv), 4)
                if st_inf["statistically_credible_profitability"] and float(qv) > 0.05:
                    st_inf["statistically_credible_profitability"] = False
                    st_inf["credibility_status"] = "NO_STATISTICALLY_SIGNIFICANT_PROFITABILITY"
                    st_inf["profitability_label"] = "PROFITABILITY_NOT_PROVEN"

        ranking = _rank_strategies(strat_results)
        # Aggregate portfolio-level summary across key reference strategies
        win_fully_populated = True if hours is None else bool(elapsed_hours >= hours)
        window_summary_5pnl = {}
        for key_strat in ("V1_12H_SHORT", "V1_SHORT", "V1_LONG", "PHASE10_ALL_COHORTS", "COHORT_G_PERSISTENT_OB_IMBALANCE", "COHORT_H_LIQ_WALL_ABSORB_CANCEL"):
            so = strat_results[key_strat]
            b = so["primary_baseline_30k_1x"]
            window_summary_5pnl[key_strat] = {
                "realized_pnl_usdt": b["realized_net_pnl_usdt"],
                "unrealized_pnl_usdt": b["unrealized_pnl_usdt"],
                "total_mtm_pnl_usdt": b["total_mtm_pnl_usdt"],
                "raw_signal_level_theoretical_pnl_usdt": so["raw_signal_level_theoretical"]["raw_net_pnl_per_10k_usdt"],
                "capital_constrained_executable_paper_pnl_usdt": b["realized_net_pnl_usdt"],
                "capital_constrained_executable_mtm_pnl_usdt": b["total_mtm_pnl_usdt"],
            }

        rolling_windows_out[win_name] = {
            "window_name": win_name,
            "requested_window_hours": hours,
            "window_start_utc": w_start.strftime("%Y-%m-%dT%H:%M:%SZ") if w_start is not None else earliest_utc,
            "window_end_utc": now_iso,
            "actual_observed_prospective_span_hours": elapsed_hours,
            "window_fully_populated": win_fully_populated,
            "coverage_disclosure": (
                "COMPLETE_LIFECYCLE"
                if hours is None
                else (
                    "FULLY_POPULATED"
                    if win_fully_populated
                    else f"PARTIAL_HISTORY_ONLY ({elapsed_hours:.1f}h elapsed of {hours:.0f}h requested; zero fabricated history)"
                )
            ),
            "five_pnl_layer_distinction_30k_1x": window_summary_5pnl,
            "strategy_ranking": ranking,
            "strategies": strat_results,
        }
        if win_name == "full_prospective_lifecycle":
            full_lifecycle_strategies = strat_results

    # Build strictly-prospective post-seal isolated slice (100% unencumbered capital at sealed_at_utc,
    # anchored to immutable committed rows in capital_constrained_portfolios.db -> exact parity with live ledger!)
    sealed_ts = pd.Timestamp(to_utc(sealed_at_utc))
    p10b_ledger_ro = Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b", read_only=True)
    post_seal_strategies: dict[str, Any] = {}
    for sdef in ds["strategy_defs"]:
        sid = sdef["strategy_id"]
        locked_by_pid = {
            pcfg.portfolio_id: p10b_ledger_ro.load_admissions_for(pcfg.portfolio_id, sid)
            for pcfg in PRIMARY_1X_PORTFOLIO_CONFIGS
        }
        post_seal_strategies[sid] = _evaluate_strategy_in_window(
            sdef=sdef,
            evidence=evidence,
            rho_asset=rho_asset,
            as_of_ts=as_of_ts,
            window_start_ts=sealed_ts,
            portfolio_configs=PRIMARY_1X_PORTFOLIO_CONFIGS,
            eval_start_ts=sealed_ts,
            n_trials_total=n_trials_total,
            obf_final_z_boundary=obf_final_z,
            locked_admissions_by_pid=locked_by_pid,
        )

    # Mirror BH-FDR adjustment onto strictly-prospective post-seal slice (consistent with rolling windows)
    ps_valid_p_ids = [
        sid
        for sid, so in post_seal_strategies.items()
        if so["statistical_inference"]["block_bootstrap_p_value"] is not None
    ]
    if ps_valid_p_ids:
        ps_p_list = [float(post_seal_strategies[sid]["statistical_inference"]["block_bootstrap_p_value"]) for sid in ps_valid_p_ids]
        for sid, qv in zip(ps_valid_p_ids, compute_benjamini_hochberg_q(ps_p_list)):
            st_inf = post_seal_strategies[sid]["statistical_inference"]
            st_inf["bh_fdr_q_value"] = round(float(qv), 4)
            if st_inf["statistically_credible_profitability"] and float(qv) > 0.05:
                st_inf["statistically_credible_profitability"] = False
                st_inf["credibility_status"] = "NO_STATISTICALLY_SIGNIFICANT_PROFITABILITY"
                st_inf["profitability_label"] = "PROFITABILITY_NOT_PROVEN"

    # Build Portfolio Performance Matrix across all 9 preregistered portfolio tiers (10k/30k/100k x 1x/2x/3x)
    # for every strategy separately — NEVER cherry-picking!
    portfolio_matrix: dict[str, Any] = {}
    for pcfg in PREREGISTERED_PORTFOLIO_CONFIGS:
        pid = pcfg.portfolio_id
        by_strat: dict[str, Any] = {}
        for sid, s_obj in full_lifecycle_strategies.items():
            p_data = s_obj["portfolios"][pid]
            by_strat[sid] = {
                "executable_trades_admitted": p_data["executable_trades_admitted"],
                "settled_executable_trades": p_data["settled_executable_trades"],
                "pending_executable_trades": p_data["pending_executable_trades"],
                "partial_fill_trades": p_data["partial_fill_trades"],
                "rejected_signals_total": p_data["rejected_signals_total"],
                "rejections_by_reason": p_data["rejections_by_reason"],
                "win_rate_pct": p_data["win_rate_pct"],
                "profit_factor": p_data["profit_factor"],
                "pnl_summary": p_data["pnl_summary"],
                "cost_and_funding_breakdown_settled": p_data["cost_and_funding_breakdown_settled"],
                "risk_and_margin_accounting": p_data["risk_and_margin_accounting"],
                "execution_evidence_audit": p_data["execution_evidence_audit"],
            }
        portfolio_matrix[pid] = {
            "portfolio_id": pid,
            "role": pcfg.role,
            "initial_capital_usdt": pcfg.initial_capital_usdt,
            "leverage": pcfg.leverage,
            "max_gross_exposure_cap_usdt": pcfg.initial_capital_usdt * pcfg.leverage,
            "strategies": by_strat,
        }

    # Build Execution & Cost Audit across ALL 12 strategies separating Historical Replay vs Strictly Prospective Live Paper
    exec_audit_by_strat: dict[str, Any] = {}
    replay_total_trades = 0
    prosp_total_trades = 0
    total_missing_ev_trades = 0
    agg_missing_flags: dict[str, int] = {}
    missing_entry_ob_records: list[dict[str, Any]] = []
    seen_missing_ids: set[str] = set()
    for sdef in ds["strategy_defs"]:
        sid = sdef["strategy_id"]
        s_obj = full_lifecycle_strategies[sid]
        b30 = s_obj["primary_baseline_30k_1x"]
        b100 = s_obj["portfolios"]["PORTFOLIO_100K_1X"]
        ev_a = b30["execution_evidence_audit"]
        post_ev = post_seal_strategies[sid]["primary_baseline_30k_1x"]["execution_evidence_audit"]
        if sid in ("V1_LONG", "V1_SHORT", "PHASE10_ALL_COHORTS"):
            replay_total_trades += int(ev_a["historical_replay_admitted_trades"])
            prosp_total_trades += int(post_ev["strictly_prospective_live_admitted_trades"])
            total_missing_ev_trades += int(ev_a["trades_with_missing_evidence_count"])
            for fl, cnt in (ev_a.get("missing_evidence_flag_counts") or {}).items():
                agg_missing_flags[fl] = agg_missing_flags.get(fl, 0) + int(cnt)
            for rec in ev_a.get("missing_entry_orderbook_trades") or []:
                if rec["signal_id"] not in seen_missing_ids:
                    seen_missing_ids.add(rec["signal_id"])
                    missing_entry_ob_records.append(rec)
        exec_audit_by_strat[sid] = {
            "baseline_30k_1x_costs": b30["trading_cost_breakdown"],
            "baseline_30k_1x_evidence": ev_a,
            "strictly_prospective_post_seal_30k_1x_admitted": post_seal_strategies[sid]["primary_baseline_30k_1x"]["executable_trade_count"],
            "scale_100k_1x_costs": b100["cost_and_funding_breakdown_settled"],
            "scale_100k_1x_partial_fills": b100["partial_fill_trades"],
            "scale_100k_1x_unfilled_rejections": b100["rejections_by_reason"].get("REJECTED_UNFILLED_LIQUIDITY_OR_SPREAD", 0),
        }

    execution_cost_audit = {
        "section": "PHASE_10B_SECTION_4_EXECUTION_AND_COST_AUDIT",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "protocol_sealed_at_utc": sealed_at_utc,
        "protocol_sha256": prereg.get("protocol_sha256"),
        "replay_vs_prospective_boundary": {
            "historical_replay_definition": f"Prospective frozen signals with frozen_at_utc < {sealed_at_utc} replayed deterministically through Phase 10B L2 execution & portfolio rules",
            "strictly_prospective_live_definition": f"Live signals frozen and admitted at or after {sealed_at_utc} into clean unencumbered post-seal portfolios (capital_constrained_portfolios.db)",
            "combined_primary_strategies_replay_admitted_trades": replay_total_trades,
            "combined_primary_strategies_strictly_prospective_admitted_trades": prosp_total_trades,
            "combined_primary_strategies_missing_evidence_trades": total_missing_ev_trades,
            "combined_missing_evidence_flag_counts": agg_missing_flags,
            "missing_entry_orderbook_trade_timestamps": missing_entry_ob_records,
        },
        "observable_exchange_evidence": obs_ev_summary,
        "strategy_execution_cost_audit": exec_audit_by_strat,
    }

    portfolio_performance_report = {
        "section": "PHASE_10B_SECTION_3_AND_6_PORTFOLIO_PERFORMANCE_AND_DASHBOARD",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "protocol_sealed_at_utc": sealed_at_utc,
        "protocol_sha256": prereg.get("protocol_sha256"),
        "excluded_v1_synthetic_test_predictions": ds["v1_excluded_synthetic_test_count"],
        "cross_asset_correlation": corr_info,
        "prospective_observation_span": {
            "earliest_prospective_utc": earliest_utc,
            "latest_prospective_utc": ds["latest_prospective_utc"],
            "elapsed_hours": elapsed_hours,
            "elapsed_days": round(elapsed_hours / 24.0, 3),
        },
        "ranking_disclaimer": (
            "RESEARCH_OBSERVATION_RANKING_ONLY: No strategy currently meets minimum statistical sample adequacy "
            "(N_eff >= 30 / 45 / 60, HAC 95% CI > 0, OBF Z-boundary, BH-FDR q <= 0.05, DSR >= 0.95). "
            "Never select the best-performing configuration retrospectively or label insufficient samples as profitable."
        ),
        "overall_profitability_verdict": "PROFITABILITY_NOT_PROVEN",
        "portfolio_matrix_full_lifecycle": portfolio_matrix,
        "strictly_prospective_post_seal_isolated": {
            "sealed_at_utc": sealed_at_utc,
            "unencumbered_at_seal": True,
            "anchored_to_immutable_live_ledger": True,
            "strategies": post_seal_strategies,
        },
        "rolling_windows": rolling_windows_out,
    }

    if write_outputs:
        out_dir = assert_workspace_path(cfg.artifacts_dir / "phase10b")
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out_dir / "phase10b_dashboard_latest.json", portfolio_performance_report)
        _atomic_write_json(out_dir / "phase10b_execution_cost_audit_latest.json", execution_cost_audit)

    return {
        "portfolio_performance": portfolio_performance_report,
        "execution_cost_audit": execution_cost_audit,
        "datasets": ds,
        "preregistration": prereg,
    }


def build_strategy_comparison_csv(portfolio_performance: dict[str, Any]) -> str:
    """Build deterministic CSV comparing all strategies across metrics, portfolios (10k/30k/100k 1x + 2x/3x), and CIs."""
    full_win = portfolio_performance["rolling_windows"]["full_prospective_lifecycle"]
    strats = full_win["strategies"]
    rank_map = {r["strategy_id"]: r["rank"] for r in full_win["strategy_ranking"]}
    tier_map = {r["strategy_id"]: r["observation_tier"] for r in full_win["strategy_ranking"]}

    fieldnames = [
        "rank",
        "strategy_id",
        "strategy_group",
        "primary_horizon",
        "observation_tier",
        "profitability_status",
        "credibility_status",
        "frozen_predictions",
        "settled_predictions",
        "directional_accuracy_pct",
        "dir_acc_ci_low_pct",
        "dir_acc_ci_high_pct",
        "raw_signals_total",
        "raw_signal_level_net_pnl_per_10k_usdt",
        "exec_30k_1x_admitted_trades",
        "exec_30k_1x_settled_trades",
        "exec_30k_1x_pending_trades",
        "exec_30k_1x_rejected_overlap",
        "exec_30k_1x_win_rate_pct",
        "exec_30k_1x_win_rate_ci_low_pct",
        "exec_30k_1x_win_rate_ci_high_pct",
        "exec_30k_1x_profit_factor",
        "exec_30k_1x_gross_pnl_usdt",
        "exec_30k_1x_fees_usdt",
        "exec_30k_1x_spread_usdt",
        "exec_30k_1x_slippage_usdt",
        "exec_30k_1x_latency_usdt",
        "exec_30k_1x_funding_pnl_usdt",
        "exec_30k_1x_realized_net_pnl_usdt",
        "exec_30k_1x_unrealized_pnl_usdt",
        "exec_30k_1x_total_mtm_pnl_usdt",
        "exec_30k_1x_realized_roi_pct",
        "exec_30k_1x_mtm_roi_pct",
        "exec_30k_1x_max_drawdown_usdt",
        "exec_30k_1x_max_drawdown_pct",
        "exec_30k_1x_capital_utilization_pct",
        "exec_10k_1x_realized_net_pnl_usdt",
        "exec_10k_1x_mtm_roi_pct",
        "exec_10k_1x_max_drawdown_pct",
        "exec_100k_1x_realized_net_pnl_usdt",
        "exec_100k_1x_mtm_roi_pct",
        "exec_100k_1x_max_drawdown_pct",
        "hyp_30k_2x_mtm_roi_pct",
        "hyp_30k_2x_max_drawdown_pct",
        "hyp_30k_2x_liquidations",
        "hyp_30k_3x_mtm_roi_pct",
        "hyp_30k_3x_max_drawdown_pct",
        "hyp_30k_3x_liquidations",
        "n_eff_independent_clusters",
        "min_n_eff_floor",
        "hac_daily_ci_valid",
        "hac_daily_ci_low",
        "hac_daily_ci_high",
        "missing_evidence_trades_30k_1x",
    ]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    ordered_ids = [r["strategy_id"] for r in full_win["strategy_ranking"]]
    for sid in ordered_ids:
        s = strats[sid]
        b = s["primary_baseline_30k_1x"]
        c = b["trading_cost_breakdown"]
        st = s["statistical_inference"]
        p10 = s["portfolios"]["PORTFOLIO_10K_1X"]
        p100 = s["portfolios"]["PORTFOLIO_100K_1X"]
        p30_2x = s["portfolios"]["PORTFOLIO_30K_2X"]
        p30_3x = s["portfolios"]["PORTFOLIO_30K_3X"]
        hac = st["newey_west_hac_daily_return_95ci"]

        writer.writerow(
            {
                "rank": rank_map[sid],
                "strategy_id": sid,
                "strategy_group": s["strategy_group"],
                "primary_horizon": s["primary_horizon"],
                "observation_tier": tier_map[sid],
                "profitability_status": st["profitability_label"],
                "credibility_status": st["credibility_status"],
                "frozen_predictions": s["frozen_predictions"],
                "settled_predictions": s["settled_predictions"],
                "directional_accuracy_pct": s["directional_accuracy_pct"],
                "dir_acc_ci_low_pct": s["directional_accuracy_wilson_95ci"]["ci_low_pct"],
                "dir_acc_ci_high_pct": s["directional_accuracy_wilson_95ci"]["ci_high_pct"],
                "raw_signals_total": s["raw_signal_level_theoretical"]["raw_signals_total"],
                "raw_signal_level_net_pnl_per_10k_usdt": s["raw_signal_level_theoretical"]["raw_net_pnl_per_10k_usdt"],
                "exec_30k_1x_admitted_trades": b["executable_trade_count"],
                "exec_30k_1x_settled_trades": b["settled_executable_trades"],
                "exec_30k_1x_pending_trades": b["pending_executable_trades"],
                "exec_30k_1x_rejected_overlap": b["rejected_overlapping_signals"],
                "exec_30k_1x_win_rate_pct": b["win_rate_pct"],
                "exec_30k_1x_win_rate_ci_low_pct": b["win_rate_wilson_95ci"]["ci_low_pct"],
                "exec_30k_1x_win_rate_ci_high_pct": b["win_rate_wilson_95ci"]["ci_high_pct"],
                "exec_30k_1x_profit_factor": b["profit_factor"],
                "exec_30k_1x_gross_pnl_usdt": b["gross_pnl_usdt"],
                "exec_30k_1x_fees_usdt": c["exchange_fees_usdt"],
                "exec_30k_1x_spread_usdt": c["bid_ask_spread_cost_usdt"],
                "exec_30k_1x_slippage_usdt": c["orderbook_slippage_usdt"],
                "exec_30k_1x_latency_usdt": c["latency_cost_usdt"],
                "exec_30k_1x_funding_pnl_usdt": c["funding_pnl_usdt"],
                "exec_30k_1x_realized_net_pnl_usdt": b["realized_net_pnl_usdt"],
                "exec_30k_1x_unrealized_pnl_usdt": b["unrealized_pnl_usdt"],
                "exec_30k_1x_total_mtm_pnl_usdt": b["total_mtm_pnl_usdt"],
                "exec_30k_1x_realized_roi_pct": b["realized_roi_pct"],
                "exec_30k_1x_mtm_roi_pct": b["mtm_roi_pct"],
                "exec_30k_1x_max_drawdown_usdt": b["max_drawdown_usdt"],
                "exec_30k_1x_max_drawdown_pct": b["max_drawdown_pct"],
                "exec_30k_1x_capital_utilization_pct": b["capital_utilization_pct"],
                "exec_10k_1x_realized_net_pnl_usdt": p10["pnl_summary"]["realized_net_pnl_usdt"],
                "exec_10k_1x_mtm_roi_pct": p10["pnl_summary"]["mtm_roi_pct"],
                "exec_10k_1x_max_drawdown_pct": p10["risk_and_margin_accounting"]["mtm_max_drawdown_pct"],
                "exec_100k_1x_realized_net_pnl_usdt": p100["pnl_summary"]["realized_net_pnl_usdt"],
                "exec_100k_1x_mtm_roi_pct": p100["pnl_summary"]["mtm_roi_pct"],
                "exec_100k_1x_max_drawdown_pct": p100["risk_and_margin_accounting"]["mtm_max_drawdown_pct"],
                "hyp_30k_2x_mtm_roi_pct": p30_2x["pnl_summary"]["mtm_roi_pct"],
                "hyp_30k_2x_max_drawdown_pct": p30_2x["risk_and_margin_accounting"]["mtm_max_drawdown_pct"],
                "hyp_30k_2x_liquidations": p30_2x["risk_and_margin_accounting"]["liquidation_events_count"],
                "hyp_30k_3x_mtm_roi_pct": p30_3x["pnl_summary"]["mtm_roi_pct"],
                "hyp_30k_3x_max_drawdown_pct": p30_3x["risk_and_margin_accounting"]["mtm_max_drawdown_pct"],
                "hyp_30k_3x_liquidations": p30_3x["risk_and_margin_accounting"]["liquidation_events_count"],
                "n_eff_independent_clusters": st["n_eff_independent_clusters"],
                "min_n_eff_floor": s["min_n_eff_decision_floor"],
                "hac_daily_ci_valid": hac.get("valid"),
                "hac_daily_ci_low": hac.get("ci_low"),
                "hac_daily_ci_high": hac.get("ci_high"),
                "missing_evidence_trades_30k_1x": b["execution_evidence_audit"]["trades_with_missing_evidence_count"],
            }
        )
    return buf.getvalue()
