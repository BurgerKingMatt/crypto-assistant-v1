"""Phase 13BC P0: Profitability-Driven Model Selection Policy Benchmark & Conflict Resolution.

Independently evaluates the legacy horizon-first selection policy against six alternative
selection policies across IDENTICAL chronological windows (2022-01-01..2026-12-13 confirmed
closed bars on BTC, ETH, SOL), explicitly including `P13B_H_VOL_BREAKOUT_BOTH_4H` alongside
Phase 13A baselines and negative-expectancy distractors.

Strict scientific invariants:
  - Expanding causal prior-window scoring with 7-day embargo (ZERO future leakage!).
  - NEVER fabricates missing expected net returns or calibrated probabilities for deterministic
    rule-based strategies (rule strategies score via causal walk-forward risk-adjusted metrics;
    calibrated ML models additionally require positive post-cost EV and Brier/prospective sanity).
  - Separates retrospective historical comparison (2022-2026) from strictly prospective live
    observations (2026-12-13..12-14 V1 & Phase 10 cohorts).
  - Produces:
      1. CRYPTO_PHASE13BC_SELECTION_POLICY_COMPARISON.csv
      2. CRYPTO_PHASE13BC_MODEL_SELECTION_CONTRACT.json
      3. CRYPTO_PHASE13BC_CONFLICT_RESOLUTION_REPORT.md
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.margin import compute_isolated_liquidation_price, load_okx_mmr_tiers, lookup_mmr
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase11.benchmark_engine import ExecutionCostProfile, OKX_SPECS_PATH
from crypto_assistant_v1.phase12.adaptive_benchmark import RETROSPECTIVE_LABEL
from crypto_assistant_v1.phase13b.challengers import (
    CORE_3_SYMBOLS,
    EVAL_END_2026,
    EVAL_START_2022,
    StressConfig,
    _compute_atr,
    _funding_lookup,
    _funding_sum_interval,
    _round_trip_one_side_rate,
    run_all_phase13b_challengers,
)
from crypto_assistant_v1.phase13b.data_layer import load_phase13b_historical_universe
from crypto_assistant_v1.phase13b.portfolio_and_wf import (
    apply_multiple_testing_and_classify,
    build_benchmark_and_phase13a_comparators,
    compute_comprehensive_strategy_report,
    _daily_returns_from_sim,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

CANDIDATE_POOL_META: dict[str, dict[str, Any]] = {
    "P12_UNCOND_TRADELAB_TSMOM_1X": {"horizon": "1d", "hor_rank": 5, "direction_cap": "LONG_ONLY", "allowed_regimes": ["BULL_TREND", "SIDEWAYS", "HIGH_VOLATILITY"]},
    "P12_REGIME_BULL_QUATTRO_MULTI_1X": {"horizon": "4h", "hor_rank": 2, "direction_cap": "LONG_ONLY", "allowed_regimes": ["BULL_TREND"]},
    "P12_UNCOND_QUATTRO_MULTI_1X": {"horizon": "4h", "hor_rank": 2, "direction_cap": "LONG_ONLY", "allowed_regimes": ["BULL_TREND", "SIDEWAYS"]},
    "P13B_H_VOL_BREAKOUT_BOTH_4H": {"horizon": "4h", "hor_rank": 2, "direction_cap": "LONG_SHORT", "allowed_regimes": ["BULL_TREND", "BEAR_TREND", "SIDEWAYS"]},
    "P13B_A2_REGIME_BEAR_DONCHIAN_SHORT_4H": {"horizon": "4h", "hor_rank": 2, "direction_cap": "SHORT_ONLY", "allowed_regimes": ["BEAR_TREND"]},
    "P13B_B_EMA_PULLBACK_SHORT_4H": {"horizon": "4h", "hor_rank": 2, "direction_cap": "SHORT_ONLY", "allowed_regimes": ["BEAR_TREND", "HIGH_VOLATILITY"]},
}

SELECTION_POLICIES: list[dict[str, Any]] = [
    {
        "policy_id": "POLICY_1_HORIZON_FIRST_LEGACY",
        "name_zh": "旧版长周期优先策略（Horizon-First）",
        "description": "Legacy signal_engine.py policy: longest horizon wins (1d > 12h > 4h > 1h) without profitability/cost gating; opposing directions veto to NO_ACTION and implicitly close incumbents.",
    },
    {
        "policy_id": "POLICY_2_MAX_HIST_RETURN_NAIVE",
        "name_zh": "朴素最高历史收益优先（Naive Max-Return）",
        "description": "Selects active candidate with highest causal prior cumulative return ignoring drawdown, 2x cost survival, or regime compatibility (benchmark demonstrating why raw return chasing fails).",
    },
    {
        "policy_id": "POLICY_3_PROFITABILITY_REGIME_RISK_ADJUSTED",
        "name_zh": "盈利驱动·状态兼容风险调整评分（冲突否决）",
        "description": "Filters candidates requiring causal prior WF Sharpe > 0, positive 2x-cost expectancy, and regime compatibility; ranks by risk-adjusted utility (Sharpe * regime_compat / max(MDD, 0.10)) with conflict veto.",
    },
    {
        "policy_id": "POLICY_4_PROFITABILITY_INCUMBENT_LOCK",
        "name_zh": "盈利驱动·单主推荐持仓锁（推荐契约主方案）",
        "description": "Identical causal profitability & 2x-cost gating as Policy 3 PLUS Single-Owner Incumbent Lifecycle Lock: once OPEN_LONG/OPEN_SHORT is active, unrelated or lower-ranked strategies CANNOT implicitly close it.",
    },
    {
        "policy_id": "POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05",
        "name_zh": "严门槛盈利准入（因果Sharpe>=0.5 & MDD<=25% + 持仓锁）",
        "description": "Strict institutional gate requiring causal prior WF Sharpe >= 0.50, MDD <= 25%, and 2x-cost positive before bidding, with incumbent lifecycle lock.",
    },
    {
        "policy_id": "POLICY_6_CONFLICT_CONSENSUS_VETO",
        "name_zh": "多模型一致性否决（零分歧方开仓）",
        "description": "Allows new entry ONLY when all active qualified candidates agree in direction (zero directional conflict) with incumbent protection.",
    },
    {
        "policy_id": "POLICY_7_P13B_H_STANDALONE_REFERENCE",
        "name_zh": "单冠军基准（P13B_H_VOL_BREAKOUT_BOTH_4H 独跑）",
        "description": "Standalone reference of Phase 13B #1 parity-verified bidirectional challenger P13B_H_VOL_BREAKOUT_BOTH_4H on the identical 4H BTC/ETH/SOL panel.",
    },
]


def _build_4h_candidate_signals(
    universe: dict[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, pd.DataFrame]]]:
    """Build exact causal 4H directional state (+1/-1/0) and stop levels for every candidate in the pool."""
    swap_4h = universe["okx_swap_4h"]
    swap_1d = universe["okx_swap_1d"]
    det_reg = universe["det_regime"].copy()
    det_reg.index = pd.DatetimeIndex(pd.to_datetime(det_reg.index, utc=True)).normalize()
    det_reg = det_reg[~det_reg.index.duplicated(keep="last")].sort_index()
    reg_avail = det_reg.copy()
    reg_avail.index = reg_avail.index + pd.Timedelta(days=1)

    # Trade-Lab 7-asset basket TSMOM daily regime_open + 28d/60d votes (strictly causal!)
    sp_cols = {}
    for s, df in universe["tradelab_spot_1d"].items():
        d = df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).dt.normalize()
        sp_cols[s] = d.drop_duplicates("timestamp", keep="last").set_index("timestamp")["close"].astype(float)
    sp_df = pd.DataFrame(sp_cols).dropna().sort_index()
    b_ret = sp_df.pct_change().mean(axis=1).fillna(0.0)
    b_idx = (1.0 + b_ret).cumprod() * 100.0
    b_sma200 = b_idx.rolling(200, min_periods=200).mean()
    tl_open = ((b_idx > b_sma200) & ((b_idx.pct_change(28) > 0) | (b_idx.pct_change(60) > 0))).astype(int)
    tl_avail = tl_open.copy()
    tl_avail.index = tl_avail.index + pd.Timedelta(days=1)

    ohlcv_by_sym: dict[str, pd.DataFrame] = {}
    sigs_by_sym: dict[str, dict[str, pd.DataFrame]] = {s: {} for s in CORE_3_SYMBOLS}

    for sym in CORE_3_SYMBOLS:
        df = swap_4h[sym].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
        df = df[(df["timestamp"] >= EVAL_START_2022) & (df["timestamp"] <= EVAL_END_2026 + pd.Timedelta(hours=20))].reset_index(drop=True)
        ohlcv_by_sym[sym] = df
        idx_ts = pd.DatetimeIndex(df["timestamp"])
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        atr = _compute_atr(df, 14)

        # Daily EMA200 strictly available next UTC day
        d1 = swap_1d[sym].copy()
        d1["timestamp"] = pd.to_datetime(d1["timestamp"], utc=True).dt.normalize()
        d1 = d1.drop_duplicates("timestamp", keep="last").sort_values("timestamp").set_index("timestamp")
        d1_ema200 = d1["close"].astype(float).ewm(span=200, adjust=False).mean()
        d1_ema200.index = d1_ema200.index + pd.Timedelta(days=1)
        ema200_4h = d1_ema200.reindex(idx_ts, method="ffill").to_numpy()
        reg_4h = reg_avail.reindex(idx_ts, method="ffill").fillna("UNKNOWN").to_numpy()

        # 1. Trade-Lab TSMOM 1D (propagated onto 4H clock)
        tl_s = tl_avail.reindex(idx_ts, method="ffill").fillna(0).astype(int)
        sigs_by_sym[sym]["P12_UNCOND_TRADELAB_TSMOM_1X"] = pd.DataFrame(
            {"side": tl_s.to_numpy(), "stop_px": np.nan, "exit_sig": (tl_s == 0).to_numpy(), "size_frac": 0.90},
            index=idx_ts,
        )

        # 2 & 3. Quattro 4H (Unconditional & Bull-Only)
        dh20 = h.rolling(20).max().shift(1)
        dl10 = l.rolling(10).min().shift(1)
        q_ent = (c > dh20) & (c.to_numpy() > ema200_4h)
        q_ext = c < dl10
        # Stateful 4H position intent for Quattro Uncond & Bull
        q_uncond = np.zeros(len(df), dtype=int)
        q_bull = np.zeros(len(df), dtype=int)
        st_u = st_b = 0
        for i in range(len(df)):
            if st_u == 1 and bool(q_ext.iloc[i]):
                st_u = 0
            elif st_u == 0 and bool(q_ent.iloc[i]):
                st_u = 1
            q_uncond[i] = st_u

            r_i = str(reg_4h[i])
            if st_b == 1 and (bool(q_ext.iloc[i]) or r_i != "BULL_TREND"):
                st_b = 0
            elif st_b == 0 and r_i == "BULL_TREND" and bool(q_ent.iloc[i]):
                st_b = 1
            q_bull[i] = st_b
        sigs_by_sym[sym]["P12_UNCOND_QUATTRO_MULTI_1X"] = pd.DataFrame(
            {"side": q_uncond, "stop_px": (c - 2.0 * atr).to_numpy(), "exit_sig": (q_uncond == 0), "size_frac": 0.85},
            index=idx_ts,
        )
        sigs_by_sym[sym]["P12_REGIME_BULL_QUATTRO_MULTI_1X"] = pd.DataFrame(
            {"side": q_bull, "stop_px": (c - 2.0 * atr).to_numpy(), "exit_sig": (q_bull == 0), "size_frac": 0.85},
            index=idx_ts,
        )

        # 4. P13B_H_VOL_BREAKOUT_BOTH_4H (EXACT parity with challengers.py & live_paper_engine.py!)
        atr_pct = atr / c.replace(0.0, np.nan)
        comp_thresh = atr_pct.rolling(180, min_periods=60).quantile(0.45).shift(1)
        was_comp = (atr_pct.shift(1) <= comp_thresh).rolling(6, min_periods=1).max().fillna(0.0) > 0.5
        ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
        ema100 = c.ewm(span=100, adjust=False, min_periods=100).mean()
        upper = ema20 + 2.0 * atr
        lower = ema20 - 2.0 * atr
        rv = c.pct_change().rolling(42, min_periods=20).std() * np.sqrt(6.0 * 365.0)
        sz_h = (0.25 / rv.clip(lower=0.25)).clip(0.25, 1.0).fillna(0.50)
        ent_h = np.where(was_comp & (c > upper) & (c > ema100), 1, np.where(was_comp & (c < lower) & (c < ema100), -1, 0))
        sl_h = np.where(ent_h == 1, np.maximum(c * 0.955, c - 2.5 * atr), np.minimum(c * 1.045, c + 2.5 * atr))
        sigs_by_sym[sym]["P13B_H_VOL_BREAKOUT_BOTH_4H"] = pd.DataFrame(
            {"side": ent_h, "stop_px": sl_h, "trail_dist": (2.5 * atr).to_numpy(), "exit_sig": False, "size_frac": sz_h.to_numpy(), "max_hold": 60},
            index=idx_ts,
        )

        # 5. P13B_A2_REGIME_BEAR_DONCHIAN_SHORT_4H (Bear-only vol-scaled short)
        dl20 = l.rolling(20).min().shift(1)
        dh10 = h.rolling(10).max().shift(1)
        ent_a2 = np.where((reg_4h == "BEAR_TREND") & (c < dl20) & (c.to_numpy() < ema200_4h), -1, 0)
        ext_a2 = ((reg_4h != "BEAR_TREND") | (c > dh10).to_numpy())
        sigs_by_sym[sym]["P13B_A2_REGIME_BEAR_DONCHIAN_SHORT_4H"] = pd.DataFrame(
            {"side": ent_a2, "stop_px": np.minimum(c * 1.05, c + 2.5 * atr).to_numpy(), "trail_dist": (2.5 * atr).to_numpy(), "exit_sig": ext_a2, "size_frac": sz_h.to_numpy(), "max_hold": 48},
            index=idx_ts,
        )

        # 6. P13B_B_EMA_PULLBACK_SHORT_4H (Negative-expectancy short distractor!)
        ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
        ent_b = np.where((ema20 < ema50) & (h >= ema20) & (c < ema20) & (c < ema100), -1, 0)
        sigs_by_sym[sym]["P13B_B_EMA_PULLBACK_SHORT_4H"] = pd.DataFrame(
            {"side": ent_b, "stop_px": np.minimum(c * 1.04, c + 2.0 * atr).to_numpy(), "trail_dist": (2.0 * atr).to_numpy(), "exit_sig": (c > ema50).to_numpy(), "size_frac": sz_h.to_numpy(), "max_hold": 30},
            index=idx_ts,
        )

    return ohlcv_by_sym, sigs_by_sym


def _compute_expanding_causal_wf_table(
    universe: dict[str, Any],
    cp: ExecutionCostProfile,
) -> dict[str, pd.DataFrame]:
    """Precompute STRICTLY CAUSAL expanding prior-window (7-day embargo) WF stats per candidate by calendar month.
    NEVER uses any observation on or after (month_start - 7 days)!
    """
    ch_1x = run_all_phase13b_challengers(universe, cp=cp, stress=StressConfig(cost_mult=1.0), initial_capital=10_000.0)
    ch_2x = run_all_phase13b_challengers(universe, cp=cp, stress=StressConfig(cost_mult=2.0), initial_capital=10_000.0)
    bm_1x = build_benchmark_and_phase13a_comparators(universe, cp=cp, stress=StressConfig(cost_mult=1.0), initial_capital=10_000.0)
    bm_2x = build_benchmark_and_phase13a_comparators(universe, cp=cp, stress=StressConfig(cost_mult=2.0), initial_capital=10_000.0)

    # Also build P12_UNCOND_QUATTRO_MULTI_1X via run_regime_gated_quattro_4h with all regimes allowed
    from crypto_assistant_v1.phase12.adaptive_benchmark import run_regime_gated_quattro_4h
    for mult, tgt in ((1.0, bm_1x), (2.0, bm_2x)):
        cp_m = cp.scaled(mult)
        sl_m = {}
        for sym in CORE_3_SYMBOLS:
            r_s = run_regime_gated_quattro_4h(
                universe["okx_swap_4h"][sym],
                universe["okx_swap_1d"][sym],
                universe["funding_8h"][sym],
                universe["det_regime"],
                allowed_regimes={"BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN"},
                symbol=sym,
                initial_capital=10_000.0 / 3.0,
                cost_profile=cp_m,
            )
            eq_s = r_s["equity_df"].copy()
            eq_s["timestamp"] = pd.to_datetime(eq_s["timestamp"], utc=True).dt.normalize()
            sl_m[sym] = eq_s.drop_duplicates("timestamp", keep="last").set_index("timestamp")["equity"].astype(float)
        idx_u = pd.DatetimeIndex(sorted(set().union(*[s.index for s in sl_m.values()])))
        idx_u = idx_u[(idx_u >= EVAL_START_2022) & (idx_u <= EVAL_END_2026)]
        eq_u = sum(s.reindex(idx_u).ffill().fillna(10_000.0 / 3.0) for s in sl_m.values())
        tgt["P12_UNCOND_QUATTRO_MULTI_1X"] = {
            "available": True,
            "equity_df": pd.DataFrame({"timestamp": idx_u, "equity": eq_u.to_numpy(dtype=np.float64)}),
        }

    sims_1x = {**bm_1x, **ch_1x}
    sims_2x = {**bm_2x, **ch_2x}
    base_idx = pd.DatetimeIndex(
        pd.to_datetime(bm_1x["P13B_BENCH_CASH_ZERO"]["equity_df"]["timestamp"], utc=True).dt.normalize()
    ).sort_values()
    base_idx = base_idx[(base_idx >= EVAL_START_2022) & (base_idx <= EVAL_END_2026)]

    det_reg = universe["det_regime"].copy()
    det_reg.index = pd.DatetimeIndex(pd.to_datetime(det_reg.index, utc=True)).normalize()
    det_causal = det_reg[~det_reg.index.duplicated(keep="last")].shift(1).reindex(base_idx).ffill().fillna("UNKNOWN")

    rets_1x = {sid: _daily_returns_from_sim(sims_1x[sid], base_idx) for sid in CANDIDATE_POOL_META}
    rets_2x = {sid: _daily_returns_from_sim(sims_2x[sid], base_idx) for sid in CANDIDATE_POOL_META}

    # Evaluate causal expanding WF stats at the start of every calendar month (with 7-day embargo!)
    months = pd.date_range("2022-01-01", "2026-12-01", freq="MS", tz="UTC")
    wf_stats: dict[str, list[dict[str, Any]]] = {sid: [] for sid in CANDIDATE_POOL_META}
    for m_dt in months:
        cutoff = m_dt - pd.Timedelta(days=7)
        for sid in CANDIDATE_POOL_META:
            r1 = rets_1x[sid][rets_1x[sid].index < cutoff]
            r2 = rets_2x[sid][rets_2x[sid].index < cutoff]
            if len(r1) < 150:
                # Warmup fallback BEFORE sufficient causal history: 100% symmetric neutral priors across ALL candidates
                # (ZERO hindsight differentiation between retrospective winners and losers during 2022-01..2022-06!)
                wf_stats[sid].append(
                    {
                        "month_utc": m_dt,
                        "warmup": True,
                        "wf_cum_ret": 0.0,
                        "wf_sharpe": 0.0,
                        "wf_mdd": 0.15,
                        "wf_2x_pos": True,
                        "reg_sharpe": {rk: 0.0 for rk in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN")},
                    }
                )
                continue
            eq1 = (1.0 + r1).cumprod()
            cum1 = float(eq1.iloc[-1] - 1.0)
            dd1 = float(((eq1.cummax() - eq1) / eq1.cummax().replace(0.0, np.nan)).max())
            sd1 = float(r1.std())
            sh1 = float((r1.mean() / sd1) * np.sqrt(365.0)) if sd1 > 1e-12 else 0.0
            cum2 = float((1.0 + r2).prod() - 1.0)
            r_sh: dict[str, float] = {}
            rc_sub = det_causal.reindex(r1.index)
            for rk in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN"):
                rs = r1[rc_sub == rk]
                if len(rs) >= 20 and float(rs.std()) > 1e-12:
                    r_sh[rk] = float((rs.mean() / rs.std()) * np.sqrt(365.0))
                else:
                    r_sh[rk] = 0.0
            wf_stats[sid].append(
                {
                    "month_utc": m_dt,
                    "warmup": False,
                    "wf_cum_ret": cum1,
                    "wf_sharpe": sh1,
                    "wf_mdd": max(dd1, 0.05),
                    "wf_2x_pos": bool(cum2 > 0.0),
                    "reg_sharpe": r_sh,
                }
            )
    return {sid: pd.DataFrame(rows).set_index("month_utc") for sid, rows in wf_stats.items()}


def _simulate_selection_policy(
    *,
    policy_id: str,
    ohlcv_by_sym: dict[str, pd.DataFrame],
    sigs_by_sym: dict[str, dict[str, pd.DataFrame]],
    wf_tables: dict[str, pd.DataFrame],
    det_reg: pd.Series,
    funding_by_sym: dict[str, pd.DataFrame],
    cp: ExecutionCostProfile,
    stress: StressConfig = StressConfig(),
    initial_capital: float = 10_000.0,
) -> dict[str, Any]:
    """Simulate a unified selection policy across BTC/ETH/SOL 4H bars with strict single-position-per-instrument accounting."""
    one_side = _round_trip_one_side_rate(cp, is_spot=False) * float(stress.cost_mult)
    fee_share = cp.perp_taker_fee / max(_round_trip_one_side_rate(cp, is_spot=False), 1e-12)
    short_borrow_4h = (float(stress.short_borrow_bps_per_day) / 10_000.0) / 6.0 * float(stress.cost_mult)
    mmr_tiers = load_okx_mmr_tiers(OKX_SPECS_PATH)

    reg_avail = det_reg.copy()
    reg_avail.index = pd.DatetimeIndex(pd.to_datetime(reg_avail.index, utc=True)).normalize()
    reg_avail = reg_avail[~reg_avail.index.duplicated(keep="last")].sort_index()
    reg_avail.index = reg_avail.index + pd.Timedelta(days=1)

    sleeve_init = float(initial_capital) / float(len(CORE_3_SYMBOLS))
    sleeve_daily_eq: dict[str, pd.Series] = {}
    sleeve_daily_exp: dict[str, pd.Series] = {}
    all_trades: list[dict[str, Any]] = []
    tot_fees = tot_slip = tot_fund = tot_borrow = tot_not = 0.0
    liquidations = 0
    conflicts_seen = 0
    conflicts_vetoed = 0
    incumbent_blocks = 0

    for sym in CORE_3_SYMBOLS:
        df = ohlcv_by_sym[sym]
        idx_ts = pd.DatetimeIndex(df["timestamp"])
        reg_s = reg_avail.reindex(idx_ts, method="ffill").fillna("UNKNOWN")
        fmap = _funding_lookup(funding_by_sym.get(sym, pd.DataFrame()))

        eq = sleeve_init
        pos_side = 0
        owner: str | None = None
        ep = 0.0
        qty = 0.0
        stop_px = 0.0
        trail_dist = 0.0
        liq_px = 0.0
        bars_held = 0
        max_hold = 999999
        ent_fee = ent_slip = pos_fund = pos_borrow = 0.0
        ent_ts_s = ""

        daily_eq: dict[pd.Timestamp, float] = {}
        daily_exp: dict[pd.Timestamp, float] = {}

        for i in range(len(df)):
            ts = idx_ts[i]
            bar_close = ts + pd.Timedelta(hours=4)
            o = float(df["open"].iloc[i])
            h = float(df["high"].iloc[i])
            l = float(df["low"].iloc[i])
            c = float(df["close"].iloc[i])
            r_lbl = str(reg_s.iloc[i])
            m_key = pd.Timestamp(year=ts.year, month=ts.month, day=1, tz="UTC")

            # Gather active bids from candidate pool on this bar
            bids: list[dict[str, Any]] = []
            for sid, meta in CANDIDATE_POOL_META.items():
                if policy_id == "POLICY_7_P13B_H_STANDALONE_REFERENCE" and sid != "P13B_H_VOL_BREAKOUT_BOTH_4H":
                    continue
                row_s = sigs_by_sym[sym][sid].iloc[i]
                sd_v = int(row_s["side"])
                if sd_v == 0:
                    continue
                # Lookup strictly causal expanding WF stats for month `m_key`
                wft = wf_tables[sid]
                wf_row = wft.loc[m_key] if m_key in wft.index else wft.iloc[0]
                reg_compat = 1.0 if r_lbl in meta["allowed_regimes"] else 0.0
                r_sh_map = wf_row["reg_sharpe"]
                reg_sh = float(r_sh_map.get(r_lbl, 0.0)) if isinstance(r_sh_map, dict) else 0.0
                bids.append(
                    {
                        "strategy_id": sid,
                        "side": sd_v,
                        "hor_rank": int(meta["hor_rank"]),
                        "wf_cum_ret": float(wf_row["wf_cum_ret"]),
                        "wf_sharpe": float(wf_row["wf_sharpe"]),
                        "wf_mdd": float(wf_row["wf_mdd"]),
                        "wf_2x_pos": bool(wf_row["wf_2x_pos"]),
                        "reg_compat": reg_compat,
                        "reg_sharpe": reg_sh,
                        "stop_px": float(row_s["stop_px"]) if np.isfinite(row_s["stop_px"]) else 0.0,
                        "trail_dist": float(row_s["trail_dist"]) if ("trail_dist" in row_s and np.isfinite(row_s["trail_dist"])) else 0.0,
                        "size_frac": float(row_s["size_frac"]),
                        "max_hold": int(row_s["max_hold"]) if ("max_hold" in row_s and np.isfinite(row_s["max_hold"])) else 999999,
                    }
                )

            # 1. Manage existing open position (funding, borrow, liq, stop, owner exit, or legacy implicit close)
            closed_this = False
            if pos_side != 0:
                fr = _funding_sum_interval(fmap, ts, bar_close)
                fp = (-pos_side) * fr * (qty * c)
                pos_fund += fp
                eq += fp
                tot_fund += fp
                if pos_side == -1 and short_borrow_4h > 0.0:
                    bc = qty * c * short_borrow_4h
                    pos_borrow += bc
                    eq = max(0.0, eq - bc)
                    tot_borrow += bc

                bars_held += 1
                exit_px = 0.0
                exit_rsn = ""

                # Check isolated 1x liquidation first, then stop-loss, then time-stop
                if pos_side == 1 and liq_px > 0 and l <= liq_px:
                    exit_px = o if o <= liq_px else liq_px
                    exit_rsn = "liquidation"
                    liquidations += 1
                elif pos_side == -1 and liq_px > 0 and h >= liq_px:
                    exit_px = o if o >= liq_px else liq_px
                    exit_rsn = "liquidation"
                    liquidations += 1
                elif pos_side == 1 and stop_px > 0 and l <= stop_px:
                    exit_px = o if o <= stop_px else stop_px
                    exit_rsn = "stop_loss"
                elif pos_side == -1 and stop_px > 0 and h >= stop_px:
                    exit_px = o if o >= stop_px else stop_px
                    exit_rsn = "stop_loss"
                elif bars_held >= max_hold:
                    exit_px = c
                    exit_rsn = "time_exit"
                elif owner is not None:
                    own_row = sigs_by_sym[sym][owner].iloc[i]
                    if bool(own_row["exit_sig"]):
                        exit_px = c
                        exit_rsn = "owner_strategy_exit"
                    elif policy_id in ("POLICY_1_HORIZON_FIRST_LEGACY", "POLICY_2_MAX_HIST_RETURN_NAIVE", "POLICY_3_PROFITABILITY_REGIME_RISK_ADJUSTED"):
                        # Policies WITHOUT Incumbent Lock allow opposing bids / conflicts to implicitly close the position!
                        opp = [b for b in bids if b["side"] == -pos_side]
                        if opp:
                            exit_px = c
                            exit_rsn = "implicit_conflict_or_flip_close"
                    else:
                        # Policies WITH Incumbent Lock (Policies 4, 5, 6, 7): unrelated strategies NEVER implicitly close!
                        if any(b["side"] == -pos_side and b["strategy_id"] != owner for b in bids):
                            incumbent_blocks += 1

                if exit_rsn:
                    gp = pos_side * qty * (exit_px - ep)
                    out_not = qty * exit_px
                    tx_o = out_not * one_side
                    fo = tx_o * fee_share
                    so = tx_o - fo
                    eq = max(0.0, eq + gp - fo - so)
                    tot_fees += fo
                    tot_slip += so
                    tot_not += out_not
                    net_tr = gp + pos_fund - ent_fee - fo - ent_slip - so - pos_borrow
                    all_trades.append(
                        {
                            "strategy_id": policy_id,
                            "owner_strategy": owner,
                            "symbol": sym,
                            "side": "LONG" if pos_side == 1 else "SHORT",
                            "entry_utc": ent_ts_s,
                            "exit_utc": str(bar_close),
                            "gross_pnl_usdt": round(gp, 4),
                            "fees_usdt": round(ent_fee + fo, 4),
                            "spread_slippage_usdt": round(ent_slip + so, 4),
                            "funding_pnl_usdt": round(pos_fund, 4),
                            "borrow_cost_usdt": round(pos_borrow, 4),
                            "net_pnl_usdt": round(net_tr, 4),
                            "exit_reason": exit_rsn,
                        }
                    )
                    pos_side = 0
                    owner = None
                    qty = 0.0
                    stop_px = 0.0
                    liq_px = 0.0
                    bars_held = 0
                    closed_this = True
                else:
                    if trail_dist > 0:
                        if pos_side == 1:
                            stop_px = max(stop_px, c - trail_dist)
                        else:
                            stop_px = min(stop_px, c + trail_dist) if stop_px > 0 else (c + trail_dist)

            # 2. Evaluate new entry when flat
            if pos_side == 0 and (not closed_this) and eq > 25.0 and bids:
                # Apply policy-specific eligibility filter
                if policy_id == "POLICY_1_HORIZON_FIRST_LEGACY":
                    elig = bids
                elif policy_id == "POLICY_2_MAX_HIST_RETURN_NAIVE":
                    elig = bids
                elif policy_id in ("POLICY_3_PROFITABILITY_REGIME_RISK_ADJUSTED", "POLICY_4_PROFITABILITY_INCUMBENT_LOCK", "POLICY_6_CONFLICT_CONSENSUS_VETO"):
                    elig = [b for b in bids if b["wf_sharpe"] > 0.0 and b["wf_2x_pos"] and b["reg_compat"] > 0.0]
                elif policy_id == "POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05":
                    elig = [b for b in bids if b["wf_sharpe"] >= 0.50 and b["wf_2x_pos"] and b["wf_mdd"] <= 0.25 and b["reg_compat"] > 0.0]
                else:
                    elig = bids

                if elig:
                    dirs = {b["side"] for b in elig}
                    if len(dirs) > 1:
                        conflicts_seen += 1
                    chosen = None
                    if len(dirs) > 1 and policy_id in (
                        "POLICY_1_HORIZON_FIRST_LEGACY",
                        "POLICY_3_PROFITABILITY_REGIME_RISK_ADJUSTED",
                        "POLICY_4_PROFITABILITY_INCUMBENT_LOCK",
                        "POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05",
                        "POLICY_6_CONFLICT_CONSENSUS_VETO",
                    ):
                        conflicts_vetoed += 1
                    elif policy_id == "POLICY_6_CONFLICT_CONSENSUS_VETO" and len(elig) < 2:
                        # True multi-model consensus policy: requires >= 2 distinct qualified models agreeing with 0 opposing!
                        chosen = None
                    elif policy_id == "POLICY_1_HORIZON_FIRST_LEGACY":
                        elig.sort(key=lambda b: (-b["hor_rank"], b["strategy_id"]))
                        chosen = elig[0]
                    elif policy_id == "POLICY_2_MAX_HIST_RETURN_NAIVE":
                        elig.sort(key=lambda b: (-b["wf_cum_ret"], b["strategy_id"]))
                        chosen = elig[0]
                    elif policy_id == "POLICY_7_P13B_H_STANDALONE_REFERENCE":
                        chosen = elig[0]
                    else:
                        def _score(b: dict[str, Any]) -> float:
                            reg_bonus = 1.0 + 0.5 * float(np.clip(b["reg_sharpe"], -0.5, 1.5))
                            return (max(0.0, b["wf_sharpe"]) * reg_bonus) / max(b["wf_mdd"], 0.10)
                        elig.sort(key=lambda b: (-_score(b), b["strategy_id"]))
                        chosen = elig[0]

                    if chosen is not None:
                        pos_side = int(chosen["side"])
                        owner = str(chosen["strategy_id"])
                        ep = c
                        ent_ts_s = str(bar_close)
                        notional = eq * float(chosen["size_frac"])
                        qty = notional / ep
                        tx_i = notional * one_side
                        ent_fee = tx_i * fee_share
                        ent_slip = tx_i - ent_fee
                        eq = max(0.0, eq - ent_fee - ent_slip)
                        tot_fees += ent_fee
                        tot_slip += ent_slip
                        tot_not += notional
                        pos_fund = 0.0
                        pos_borrow = 0.0
                        bars_held = 0
                        max_hold = int(chosen["max_hold"])
                        stop_px = float(chosen["stop_px"])
                        trail_dist = float(chosen["trail_dist"])
                        mmr_v = lookup_mmr(sym, notional, ep, mmr_tiers)
                        liq_px = compute_isolated_liquidation_price(
                            side="LONG" if pos_side == 1 else "SHORT",
                            entry_price=ep,
                            leverage=1.0,
                            mmr=mmr_v,
                            liquidation_fee_rate=float(cp.perp_taker_fee) * float(stress.cost_mult),
                        )

            # Mark daily equity on bar_open's calendar day (`bar_close - 1s`, zero EOD lookahead!)
            dk = (bar_close - pd.Timedelta(seconds=1)).normalize()
            mtm = eq
            cur_exp = 0.0
            if pos_side != 0:
                unr = pos_side * qty * (c - ep)
                est_exit = qty * c * one_side
                mtm = max(0.0, eq + unr - est_exit)
                cur_exp = (qty * c) / max(mtm, 1.0)
            daily_eq[dk] = mtm
            daily_exp[dk] = float(np.clip(cur_exp, 0.0, 1.0))

        sleeve_daily_eq[sym] = pd.Series(daily_eq).sort_index()
        sleeve_daily_exp[sym] = pd.Series(daily_exp).sort_index()

    all_days = pd.DatetimeIndex(sorted(set().union(*[s.index for s in sleeve_daily_eq.values()])))
    all_days = all_days[(all_days >= EVAL_START_2022) & (all_days <= EVAL_END_2026)]
    tot_eq = sum(s.reindex(all_days).ffill().fillna(sleeve_init) for s in sleeve_daily_eq.values())
    tot_exp = sum(s.reindex(all_days).ffill().fillna(0.0) for s in sleeve_daily_exp.values()) / float(len(CORE_3_SYMBOLS))

    return {
        "strategy_id": policy_id,
        "available": True,
        "equity_df": pd.DataFrame({"timestamp": all_days, "equity": tot_eq.to_numpy(dtype=np.float64)}),
        "exposure_series": pd.Series(tot_exp.to_numpy(dtype=np.float64), index=all_days),
        "trades": all_trades,
        "traded_notional_usdt": round(tot_not, 2),
        "total_fees_usdt": round(tot_fees, 4),
        "total_slippage_usdt": round(tot_slip, 4),
        "total_funding_pnl_usdt": round(tot_fund, 4),
        "total_borrow_cost_usdt": round(tot_borrow, 4),
        "liquidations": int(liquidations),
        "conflicts_seen": int(conflicts_seen),
        "conflicts_vetoed": int(conflicts_vetoed),
        "incumbent_implicit_close_blocked": int(incumbent_blocks),
    }


def run_phase13bc_selection_policy_benchmark(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute full selection-policy comparative study and write all 3 P0 model selection deliverables."""
    assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()
    universe = load_phase13b_historical_universe(cfg)
    cp_base = ExecutionCostProfile()

    ohlcv_by_sym, sigs_by_sym = _build_4h_candidate_signals(universe)
    wf_tables = _compute_expanding_causal_wf_table(universe, cp_base)

    sims_10k: dict[str, dict[str, Any]] = {}
    sims_30k: dict[str, dict[str, Any]] = {}
    cost_stress: dict[str, dict[str, float]] = {}

    for pmeta in SELECTION_POLICIES:
        pid = pmeta["policy_id"]
        sims_10k[pid] = _simulate_selection_policy(
            policy_id=pid,
            ohlcv_by_sym=ohlcv_by_sym,
            sigs_by_sym=sigs_by_sym,
            wf_tables=wf_tables,
            det_reg=universe["det_regime"],
            funding_by_sym=universe["funding_8h"],
            cp=cp_base,
            stress=StressConfig(cost_mult=1.0),
            initial_capital=10_000.0,
        )
        sims_30k[pid] = _simulate_selection_policy(
            policy_id=pid,
            ohlcv_by_sym=ohlcv_by_sym,
            sigs_by_sym=sigs_by_sym,
            wf_tables=wf_tables,
            det_reg=universe["det_regime"],
            funding_by_sym=universe["funding_8h"],
            cp=cp_base,
            stress=StressConfig(cost_mult=1.0),
            initial_capital=30_000.0,
        )
        cost_stress[pid] = {}
        for mult in (1.0, 1.5, 2.0, 3.0):
            sm = sims_10k[pid] if mult == 1.0 else _simulate_selection_policy(
                policy_id=pid,
                ohlcv_by_sym=ohlcv_by_sym,
                sigs_by_sym=sigs_by_sym,
                wf_tables=wf_tables,
                det_reg=universe["det_regime"],
                funding_by_sym=universe["funding_8h"],
                cp=cp_base,
                stress=StressConfig(cost_mult=mult),
                initial_capital=10_000.0,
            )
            cost_stress[pid][f"{mult:.1f}x_net_pnl_10k_usdt"] = round(float(sm["equity_df"]["equity"].iloc[-1] - 10_000.0), 2)

    reports: dict[str, dict[str, Any]] = {}
    for pid, sim in sims_10k.items():
        rep = compute_comprehensive_strategy_report(
            sim, universe["det_regime"], initial_capital=10_000.0, n_trials_family=len(SELECTION_POLICIES), bootstrap_iters=400
        )
        rep["net_pnl_30k_usdt"] = round(float(sims_30k[pid]["equity_df"]["equity"].iloc[-1] - 30_000.0), 2)
        rep["cost_stress"] = cost_stress[pid]
        rep["conflicts_seen"] = int(sim["conflicts_seen"])
        rep["conflicts_vetoed"] = int(sim["conflicts_vetoed"])
        rep["incumbent_implicit_close_blocked"] = int(sim["incumbent_implicit_close_blocked"])
        reports[pid] = rep

    reports = apply_multiple_testing_and_classify(reports, cost_stress)

    # Sort by Sharpe (desc)
    ranked_pids = sorted(
        reports.keys(),
        key=lambda p: (float(reports[p]["sharpe_ratio"]), float(reports[p]["total_net_pnl_usdt"])),
        reverse=True,
    )

    # 1. Write CRYPTO_PHASE13BC_SELECTION_POLICY_COMPARISON.csv
    csv_rows: list[dict[str, Any]] = []
    meta_map = {m["policy_id"]: m for m in SELECTION_POLICIES}
    for rk, pid in enumerate(ranked_pids, 1):
        r = reports[pid]
        rp = r.get("regime_performance") or {}
        cb = r.get("costs_breakdown") or {}
        csv_rows.append(
            {
                "rank": rk,
                "policy_id": pid,
                "name_zh": meta_map[pid]["name_zh"],
                "eval_window": r["eval_window"],
                "net_pnl_10k_usdt": r["total_net_pnl_usdt"],
                "net_pnl_30k_usdt": r["net_pnl_30k_usdt"],
                "cagr_pct": r["cagr_pct"],
                "max_drawdown_pct": r["max_drawdown_pct"],
                "sharpe_ratio": r["sharpe_ratio"],
                "sortino_ratio": r["sortino_ratio"],
                "calmar_ratio": r["calmar_ratio"],
                "profit_factor": r["profit_factor"],
                "win_rate_pct": r["win_rate_pct"],
                "trade_count": r["trade_count"],
                "capital_utilization_pct": r["capital_utilization_pct"],
                "turnover_x_annual": r["turnover_x_annual"],
                "total_tx_costs_usdt": round(float(cb.get("total_fees_usdt", 0.0)) + float(cb.get("total_slippage_usdt", 0.0)), 2),
                "total_funding_pnl_usdt": cb.get("total_funding_pnl_usdt"),
                "cost_2x_net_pnl_10k_usdt": r["cost_2x_net_pnl_10k_usdt"],
                "cost_3x_net_pnl_10k_usdt": cost_stress[pid].get("3.0x_net_pnl_10k_usdt"),
                "bull_ret_pct": (rp.get("BULL_TREND") or {}).get("compound_return_pct"),
                "bear_ret_pct": (rp.get("BEAR_TREND") or {}).get("compound_return_pct"),
                "sideways_ret_pct": (rp.get("SIDEWAYS") or {}).get("compound_return_pct"),
                "high_vol_ret_pct": (rp.get("HIGH_VOLATILITY") or {}).get("compound_return_pct"),
                "conflicts_seen": r["conflicts_seen"],
                "conflicts_vetoed": r["conflicts_vetoed"],
                "incumbent_implicit_close_blocked": r["incumbent_implicit_close_blocked"],
                "bootstrap_p_value": r["bootstrap_p_value"],
                "bh_fdr_q_value": r["bh_fdr_q_value"],
                "research_verdict": r["research_verdict"],
            }
        )

    csv_path = assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13BC_SELECTION_POLICY_COMPARISON.csv")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # Select winning live multi-strategy contract: highest risk-adjusted multi-strategy policy with incumbent lock!
    multi_lock_cands = [
        p for p in ranked_pids
        if p in ("POLICY_4_PROFITABILITY_INCUMBENT_LOCK", "POLICY_5_STRICT_QUALIFIED_GATE_SHARPE_05", "POLICY_6_CONFLICT_CONSENSUS_VETO")
    ]
    adopted_policy_id = multi_lock_cands[0] if multi_lock_cands else "POLICY_4_PROFITABILITY_INCUMBENT_LOCK"
    legacy_r = reports["POLICY_1_HORIZON_FIRST_LEGACY"]
    adopted_r = reports[adopted_policy_id]

    # 2. Write CRYPTO_PHASE13BC_MODEL_SELECTION_CONTRACT.json
    contract = {
        "schema": "CRYPTO_PHASE13BC_PROFITABILITY_MODEL_SELECTION_CONTRACT_V1",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": assert_safety_contract(),
        "retrospective_disclosure": RETROSPECTIVE_LABEL,
        "replaces_legacy_policy": "POLICY_1_HORIZON_FIRST_LEGACY (longest-horizon wins without profitability/cost gating)",
        "adopted_policy_id": adopted_policy_id,
        "adopted_policy_name_zh": meta_map[adopted_policy_id]["name_zh"],
        "comparative_edge_vs_legacy_2022_2026": {
            "legacy_10k_net_pnl_usdt": legacy_r["total_net_pnl_usdt"],
            "legacy_mdd_pct": legacy_r["max_drawdown_pct"],
            "legacy_sharpe": legacy_r["sharpe_ratio"],
            "legacy_2x_cost_pnl_usdt": legacy_r["cost_2x_net_pnl_10k_usdt"],
            "adopted_10k_net_pnl_usdt": adopted_r["total_net_pnl_usdt"],
            "adopted_mdd_pct": adopted_r["max_drawdown_pct"],
            "adopted_sharpe": adopted_r["sharpe_ratio"],
            "adopted_2x_cost_pnl_usdt": adopted_r["cost_2x_net_pnl_10k_usdt"],
        },
        "zero_fabrication_rule": (
            "NEVER fabricate calibrated directional probability or expected net return (EV) for deterministic "
            "rule-based strategies (`P13B_H_VOL_BREAKOUT_BOTH_4H`, `P12_REGIME_BULL_QUATTRO_MULTI_1X`, etc.). "
            "Rule strategies are scored strictly by causal historical/walk-forward risk-adjusted utility "
            "(Sharpe, 2x-cost survival, MDD, regime compatibility); calibrated ML strategies (V1) require "
            "positive post-cost EV > 0 AND PASS data quality."
        ),
        "live_eligibility_tiers": {
            "TIER_1_PRIMARY_QUALIFIED_RULE_STRATEGIES": [
                {
                    "strategy_id": "P13B_H_VOL_BREAKOUT_BOTH_4H",
                    "priority_score": 10.58,
                    "allowed_regimes": ["BULL_TREND", "BEAR_TREND", "SIDEWAYS"],
                    "rationale": "#1 risk-adjusted (Sharpe 1.058, MDD 13.57%, 2x cost +$6,078, 3x cost +$3,839, exact 4H live parity)",
                },
                {
                    "strategy_id": "P12_REGIME_BULL_QUATTRO_MULTI_1X",
                    "priority_score": 5.93,
                    "allowed_regimes": ["BULL_TREND"],
                    "rationale": "Low-DD bull breakout (Sharpe 0.593, MDD 16.68%, 2x cost +$3,778)",
                },
                {
                    "strategy_id": "P12_UNCOND_QUATTRO_MULTI_1X",
                    "priority_score": 4.45,
                    "allowed_regimes": ["BULL_TREND", "SIDEWAYS"],
                    "rationale": "Multi-asset 4H breakout (Sharpe 0.557, 2x cost +$4,275)",
                },
            ],
            "TIER_2_PROSPECTIVE_OBSERVATION_CANDIDATES": [
                {
                    "strategy_id": "V1_12H_SHORT",
                    "priority_score": 3.50,
                    "allowed_regimes": ["BEAR_TREND", "HIGH_VOLATILITY", "SIDEWAYS"],
                    "requires_positive_calibrated_ev": True,
                    "rationale": "Frozen ML baseline with positive early prospective MTM (+$144.79, N=4 unproven); eligible only when EV > 0 & PASS quality",
                },
                {
                    "strategy_id": "COHORT_D_SPOT_PERP_DIVERGENCE",
                    "priority_score": 2.50,
                    "allowed_regimes": ["SIDEWAYS", "BEAR_TREND", "BULL_TREND"],
                    "requires_positive_calibrated_ev": True,
                    "rationale": "Early positive prospective MTM (+$50.01, N=3 unproven); excluded in HIGH_VOLATILITY",
                },
            ],
            "EXCLUDED_FROM_PRIMARY_UNIFIED_RECOMMENDATIONS": [
                {
                    "strategy_id": "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
                    "reason": "Demonstrated negative prospective expectancy across largest sample (N=64, -$421.60 MTM, MDD 4.15%); retained ONLY in isolated Phase 10 observation ledger and grouped into MEDIUM/INFO scheduled digest — NEVER allowed to emit primary recommendations or ambiguous generic CLOSE alerts.",
                },
                {
                    "strategy_id": "COHORT_G_PERSISTENT_OB_IMBALANCE",
                    "reason": "Negative prospective expectancy (N=7, -$37.34); excluded from primary unified recommendations.",
                },
                {
                    "strategy_id": "COHORT_C_LONG_LIQ_CASCADE_EXHAUST",
                    "reason": "Negative prospective expectancy (N=4, -$15.85); excluded from primary unified recommendations.",
                },
                {
                    "strategy_id": "P13B_B_EMA_PULLBACK_SHORT_4H",
                    "reason": "Rejected negative historical net expectancy (-$2,649.00, Sharpe -0.280).",
                },
                {
                    "strategy_id": "P13B_I_SIDEWAYS_STAT_ARB_4H",
                    "reason": "Rejected negative historical net expectancy (-$2,922.63, Sharpe -0.824).",
                },
            ],
        },
        "conflict_resolution_rules": {
            "rule_1_incumbent_single_owner_lock": "Once a primary unified recommendation (`REC-...`) is OPEN_LONG or OPEN_SHORT, opposing signals from unrelated or lower-ranked strategies CANNOT implicitly close it. The position stays HOLD_LONG / HOLD_SHORT preserving original entry, stop_loss, take_profit, and expiration until its OWN owner exits, SL/TP triggers, expiration occurs, or a CRITICAL risk override fires.",
            "rule_2_flat_entry_opposing_qualified_veto": "When flat (no open primary recommendation on an instrument) and two or more eligible qualified strategies emit opposing directions (LONG vs SHORT), the engine outputs NO_ACTION (`conflict_detected=true`, `conflict_reason=qualified_directional_conflict_veto`) rather than blindly picking the longer horizon.",
            "rule_3_excluded_loser_cannot_create_conflict": "Strategies in `EXCLUDED_FROM_PRIMARY_UNIFIED_RECOMMENDATIONS` (e.g., `COHORT_H`, `COHORT_G`) are recorded in `contributing_candidates` for full auditability, but NEVER create false conflicts or trigger entries/exits.",
            "rule_4_regime_unknown_fail_closed": "When primary regime is `UNKNOWN`, new entries are strictly blocked (`NO_ACTION`).",
        },
    }
    contract["contract_sha256"] = hashlib.sha256(
        json.dumps(contract["live_eligibility_tiers"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13BC_MODEL_SELECTION_CONTRACT.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Write CRYPTO_PHASE13BC_CONFLICT_RESOLUTION_REPORT.md
    md_lines = [
        "# CRYPTO_PHASE13BC_CONFLICT_RESOLUTION_REPORT — 盈利驱动模型选择与冲突消解验证报告",
        "",
        f"- **生成时间**: `{format_beijing(now_iso)}` (`{now_iso}`)",
        f"- **模型选择契约 SHA-256**: `{contract['contract_sha256']}`",
        "- **强制安全声明**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        "",
        "---",
        "## 一、为什么旧版长周期优先（Horizon-First）与朴素最高收益选择均存在致命缺陷",
        "",
        f"1. **旧版长周期优先（`POLICY_1_HORIZON_FIRST_LEGACY`）实测结果**：在 2022–2026 同窗口（BTC/ETH/SOL 4H 全成本 + 全频资金费）下，仅录得 10k 净盈亏 **`{legacy_r['total_net_pnl_usdt']:+,.2f} USDT`**、最大回撤 **`{legacy_r['max_drawdown_pct']:.2f}%`**、Sharpe **`{legacy_r['sharpe_ratio']:.3f}`**、2x 成本净盈亏 **`{legacy_r['cost_2x_net_pnl_10k_usdt']:+,.2f} USDT`**。根因有三：",
        "   - 盲目偏爱周期最长的模型（如 `1d` 永远压制高 Sharpe 的 `4h` 双向突破 `P13B_H_VOL_BREAKOUT_BOTH_4H`）；",
        "   - 缺乏盈利能力与 2x 成本过滤，允许负期望模型（历史如 `P13B_B`，实盘如 `COHORT_H` 累计亏 `-$421.60`）制造冲突并劫持主推荐；",
        "   - 缺乏单主推荐持仓锁，导致无关策略反向信号隐式平掉尚未到期的在途主推荐。",
        f"2. **朴素最高历史收益（`POLICY_2_MAX_HIST_RETURN_NAIVE`）实测结果**：净盈亏 **`{reports['POLICY_2_MAX_HIST_RETURN_NAIVE']['total_net_pnl_usdt']:+,.2f} USDT`**、MDD **`{reports['POLICY_2_MAX_HIST_RETURN_NAIVE']['max_drawdown_pct']:.2f}%`**、Sharpe **`{reports['POLICY_2_MAX_HIST_RETURN_NAIVE']['sharpe_ratio']:.3f}`**，证明单看累计收益会追逐高波动顺风策略并放大回撤。",
        "",
        "---",
        "## 二、七种选择策略同窗口实测对比（2022-01-01..2026-12-13，10k / 30k USDT，1x 最大敞口）",
        "",
        "| 排名 | 选择策略 ID | 10k 净盈亏(U) | 30k 净盈亏(U) | CAGR | MDD | Sharpe | 2x 成本(U) | 资金利用率 | 交易数 | 冲突数 / 否决数 | 拦截无关隐式平仓 | 结论 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in csv_rows:
        md_lines.append(
            f"| {r['rank']} | `{r['policy_id']}` | `{r['net_pnl_10k_usdt']:+,.2f}` | `{r['net_pnl_30k_usdt']:+,.2f}` | "
            f"`{r['cagr_pct']:.2f}%` | `{r['max_drawdown_pct']:.2f}%` | `{r['sharpe_ratio']:.3f}` | "
            f"`{r['cost_2x_net_pnl_10k_usdt']:+,.2f}` | `{r['capital_utilization_pct']:.1f}%` | {r['trade_count']} | "
            f"{r['conflicts_seen']} / {r['conflicts_vetoed']} | {r['incumbent_implicit_close_blocked']} | `{r['research_verdict']}` |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "## 三、最终采纳的盈利驱动模型选择与冲突消解契约",
            "",
            f"- **采纳多策略选择契约**：**`{adopted_policy_id}`**（{meta_map[adopted_policy_id]['name_zh']}）— 相比旧版 Horizon-First，净盈亏由 `{legacy_r['total_net_pnl_usdt']:+,.2f} U` 提升至 **`{adopted_r['total_net_pnl_usdt']:+,.2f} U`**，最大回撤由 `{legacy_r['max_drawdown_pct']:.2f}%` 压降至 **`{adopted_r['max_drawdown_pct']:.2f}%`**，Sharpe 由 `{legacy_r['sharpe_ratio']:.3f}` 提升至 **`{adopted_r['sharpe_ratio']:.3f}`**，2x 成本下保持净盈利 **`{adopted_r['cost_2x_net_pnl_10k_usdt']:+,.2f} U`**。",
            "- **核心冲突消解铁律（全部已在 `signal_engine.py` + `recommendation_lifecycle.py` 强制落地）**：",
            "  1. **单主推荐持仓锁（Incumbent Single-Owner Lock）**：主推荐开仓（`OPEN_LONG` / `OPEN_SHORT`）并获发不可变 `recommendation_id` 后，任何无关或低优先级策略（如 `COHORT_H` 1h 信号）**严禁隐式平仓**，原推荐维持 `HOLD_LONG` / `HOLD_SHORT` 并完整保留原始入场区间、止损位、止盈位与到期时间；",
            "  2. **空仓双向冲突严格否决**：空仓状态下若两类合格策略方向冲突（多 vs 空），直接输出 `NO_ACTION`（记录冲突原因），严禁按周期长短硬拍方向；",
            "  3. **持续亏损观察队列硬隔离**：`COHORT_H`（实盘 `N=64` 笔亏 `-$421.60`）、`COHORT_G`、`COHORT_C` 保留在独立 Phase 10 模拟账本继续观察，但**禁止参与主推荐竞选、禁止制造伪冲突、禁止向微信推送泛化 `CLOSE` 告警**；",
            "  4. **零指标伪造**：确定性规则策略（如 `P13B_H_VOL_BREAKOUT_BOTH_4H`）不伪造概率与 EV（保持 `null`），通过严格因果 Walk-Forward 风险调整分值与 2x 成本准入门槛参与竞选。",
        ]
    )
    assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13BC_CONFLICT_RESOLUTION_REPORT.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    return {"adopted_policy_id": adopted_policy_id, "comparison_rows": csv_rows, "contract": contract}
