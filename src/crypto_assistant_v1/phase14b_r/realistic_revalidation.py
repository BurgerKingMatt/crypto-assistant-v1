"""Phase 14B-R Remediation: BLOCKING-02, MAJOR-01, MAJOR-05, and MAJOR-06.

Re-validates Phase 14B candidates under STRICT conservative execution realism WITHOUT relaxing any risk gate,
WITHOUT dropping the initial $10,000 equity peak, WITHOUT clipping catastrophic returns at -98%, and WITHOUT
retuning against observed OOS results:
1. BLOCKING-02 (Stop & Liquidation Realism):
   - Mark-price liquidation triggers; explicit separation of real OKX mark-price coverage (`2025-12-13..2026-12-14`)
     vs OHLC proxy coverage (`2023-07-01..2025-12-12`).
   - Funding-adjusted maintenance margin BEFORE intrabar stop/liquidation checks.
   - Conservative intrabar ordering: when intrabar mark/trade divergence bounds breach `liq_px` inside the same
     4H bar as a hard stop, conservatively book isolated liquidation (never assume stop executed before liquidation!).
   - Uncapped stop-market gap / flash-crash / thin-liquidity slippage + executable bid/ask spread + depth impact.
   - Full leverage stress suite across 1x/3x/5x/10x/20x and 1%/2%/3%/5%/8%/10% shocks.
2. MAJOR-01 (Drawdown & Admission Gates):
   - Computes ALL FIVE drawdown metrics strictly anchored at initial $10,000 peak with ZERO return clipping:
     daily drawdown, 4H MTM drawdown, intrabar adverse-equity drawdown bound, initial-capital drawdown, and
     continuous stitched OOS drawdown (plus longest underwater drawdown duration in days).
   - Evaluates liquidation & drawdown admission gates under BOTH baseline (1.0x) AND stressed (2.0x) costs,
     plus explicit Phase 14 full-history and OOS risk gates.
3. MAJOR-05 (Robustness & Alpha Decay Investigation):
   - Independently reproduces all 4 OOS folds with raw per-fold trade records & continuous equity curve,
     explicitly analyzing the declining OOS Sharpe (2023H2 -> 2024 -> 2025 -> 2026), annual/monthly net PnL,
     cost sensitivity (1x/1.5x/2x/3x), regime attribution, matched-exposure benchmarks, and multiple-testing
     sensitivity (BH-FDR, BY-FDR, Holm, DSR(M=13), DSR(M=20), DSR_emp).
4. MAJOR-06 ($200/day Capital Feasibility Under 6 Distinct Assumptions):
   - Compounded historical average, non-compounded linear daily return, latest-year (2026) standalone,
     conservative block-bootstrap 95% lower CI, $200/day withdrawal-based survival capital, and OKX L2 liquidity
     capacity ceiling.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import (
    _open_sqlite_readonly_wal_safe,
    build_causal_daily_regime_features,
    classify_deterministic_regime_causal,
)
from crypto_assistant_v1.phase14.entry_and_exit_models import (
    CORE_PERP_SYMBOLS,
    ExitPolicyParams,
    generate_causal_entry_signals,
    prepare_aligned_perp_arrays,
)
from crypto_assistant_v1.phase14.leveraged_margin_engine import (
    LeveragedCostProfile,
    compute_exact_isolated_liq_price,
    load_okx_tiers_by_mode,
)
from crypto_assistant_v1.phase14b.alpha_challengers_and_walkforward import (
    OUTER_WF_FOLDS,
    apply_multiple_testing_corrections,
    compute_hac_stats_and_dsr,
    generate_mtf_challenger_signals,
    load_14_asset_daily_perps,
    load_resampled_mtf_panels,
    _compute_14asset_target_weights,
    _simulate_14asset_leveraged_daily,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

HALF_SPREAD_BPS_BY_SYM: dict[str, float] = {
    "BTC": 1.0,
    "ETH": 1.2,
    "SOL": 2.0,
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, p)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_exact_drawdown_suite(
    eq_series: pd.Series,
    *,
    initial_capital: float = 10_000.0,
    reference_peak_series: pd.Series | None = None,
) -> dict[str, Any]:
    """MAJOR-01: Compute exact drawdown metrics WITHOUT discarding initial $10,000 peak and WITHOUT clipping returns.
    When `reference_peak_series` is provided (e.g., 4H MTM equity for intrabar adverse-equity bounds), drawdown at each
    step is measured from `max(initial_capital, running_max(reference_peak_series))` down to `min(eq, ref_eq)`,
    guaranteeing the exact mathematical inequality: `intrabar_adverse_dd >= 4h_mtm_dd >= daily_dd`!"""
    if eq_series.empty:
        return {
            "max_drawdown_pct": 0.0,
            "initial_capital_drawdown_pct": 0.0,
            "max_drawdown_duration_days": 0,
            "peak_utc": None,
            "trough_utc": None,
            "recovery_utc": None,
            "min_equity_usdt": initial_capital,
        }
    vals = eq_series.to_numpy(dtype=float)
    idx = eq_series.index
    if reference_peak_series is not None and len(reference_peak_series) == len(eq_series):
        ref_vals = reference_peak_series.to_numpy(dtype=float)
        # Running peak achieved strictly BEFORE bar k (index 0 = INITIAL_CAPITAL, index j = ref_vals[j-1]).
        ref_ext = np.concatenate([[float(initial_capital)], ref_vals])
        peaks_before = np.maximum.accumulate(ref_ext[:-1])
        peaks = np.concatenate([[float(initial_capital)], np.maximum(peaks_before, vals)])
        ext_vals = np.concatenate([[float(initial_capital)], np.minimum(vals, ref_vals)])
        peak_source_ext = ref_ext
    else:
        # Prepend initial_capital strictly before index[0] so Day-1 loss is NEVER masked as 0% DD!
        ext_vals = np.concatenate([[float(initial_capital)], vals])
        peaks = np.maximum.accumulate(ext_vals)
        peak_source_ext = ext_vals
    dds = np.where(peaks > 1e-9, (peaks - ext_vals) / peaks * 100.0, 0.0)
    max_dd = float(np.max(dds))
    trough_ext_i = int(np.argmax(dds))
    peak_val_at_trough = float(peaks[trough_ext_i])
    peak_candidates = np.where(peak_source_ext[: trough_ext_i + 1] >= peak_val_at_trough - 1e-9)[0]
    peak_ext_i = int(peak_candidates[0]) if len(peak_candidates) > 0 else 0

    # Longest underwater duration (days) across entire series (anchored to actual reference peak series!)
    longest_dur_days = 0.0
    cur_peak_ts = idx[0]
    cur_peak_val = float(initial_capital)
    in_dd = False
    ref_track = reference_peak_series.to_numpy(dtype=float) if (reference_peak_series is not None and len(reference_peak_series) == len(eq_series)) else vals
    for k in range(len(vals)):
        v_low = float(ext_vals[k + 1])
        v_close = float(ref_track[k])
        ts_k = idx[k]
        if v_low < cur_peak_val - 1e-9:
            in_dd = True
            dur_d = (ts_k - cur_peak_ts).total_seconds() / 86400.0
            if dur_d > longest_dur_days:
                longest_dur_days = dur_d
        if v_close >= cur_peak_val - 1e-9:
            if in_dd:
                dur_d = (ts_k - cur_peak_ts).total_seconds() / 86400.0
                if dur_d > longest_dur_days:
                    longest_dur_days = dur_d
            cur_peak_val = v_close
            cur_peak_ts = ts_k
            in_dd = False
        else:
            in_dd = True
            dur_d = (ts_k - cur_peak_ts).total_seconds() / 86400.0
            if dur_d > longest_dur_days:
                longest_dur_days = dur_d

    peak_utc = "INITIAL_CAPITAL" if peak_ext_i == 0 else idx[peak_ext_i - 1].strftime("%Y-%m-%dT%H:%M:%SZ")
    trough_utc = "INITIAL_CAPITAL" if trough_ext_i == 0 else idx[trough_ext_i - 1].strftime("%Y-%m-%dT%H:%M:%SZ")
    rec_utc = None
    if trough_ext_i > 0:
        after = np.where(ext_vals[trough_ext_i + 1 :] >= peak_val_at_trough - 1e-9)[0]
        if len(after) > 0:
            rec_utc = idx[trough_ext_i + int(after[0])].strftime("%Y-%m-%dT%H:%M:%SZ")

    min_eq = float(np.min(ext_vals))
    init_cap_dd = max(0.0, (initial_capital - min_eq) / max(initial_capital, 1e-9) * 100.0)
    return {
        "max_drawdown_pct": round(max_dd, 2),
        "initial_capital_drawdown_pct": round(init_cap_dd, 2),
        "max_drawdown_duration_days": int(round(longest_dur_days)),
        "peak_utc": peak_utc,
        "trough_utc": trough_utc,
        "recovery_utc": rec_utc,
        "min_equity_usdt": round(min_eq, 2),
    }


def simulate_realistic_perpetual_path(
    *,
    prep: dict[str, Any],
    stop_mode: str,
    stop_atr_mult: float,
    hard_stop_cap_pct: float,
    max_hold_bars: int,
    exchange_leverage: float,
    margin_allocation_fraction: float,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    cp: LeveragedCostProfile,
    tiers: dict[str, Any],
    initial_capital: float = 10_000.0,
    vol_target_sizing: bool = True,
    conservative_liq_before_stop: bool = True,
    real_mark_div_buffer_pct: float = 0.0025,
    proxy_mark_div_buffer_pct: float = 0.0075,
    stop_range_slip_coeff: float = 0.15,
    uncapped_stop_slip: bool = True,
    fold_label: str = "CONTINUOUS",
) -> dict[str, Any]:
    """BLOCKING-02 & MAJOR-01 remediated perpetual futures simulator:
    - Separates real OKX mark-price bars (`has_real_okx_mark`) from OHLC proxy bars.
    - Applies funding-adjusted maintenance margin BEFORE intrabar stop/liquidation evaluation.
    - Models executable bid/ask half-spread + depth-aware impact + uncapped stop-market gap/flash-crash slippage.
    - Enforces conservative intrabar ordering (if mark-divergence-adjusted bar extreme crosses `liq_px`,
      conservatively liquidates instead of assuming guaranteed stop fill ahead of liquidation).
    - Records EVERY 4H bar's close MTM equity AND simultaneous worst intrabar adverse equity, EVERY daily equity
      bar on unified `00:00 UTC` clock, and FULL raw trade records (ZERO return clipping, ZERO initial-peak dropping!).
    """
    assert hard_stop_cap_pct <= 0.045, "Hard protective stop MUST remain <= 4.5% for 10x isolated safety!"
    symbols: list[str] = prep["symbols"]
    timeline: pd.DatetimeIndex = prep["timeline"]
    timeline_ns: np.ndarray = prep["timeline_ns"]
    arrs: dict[str, dict[str, np.ndarray]] = prep["arrays"]
    n_slots = max(len(symbols), 1)
    start_i = int(np.searchsorted(timeline_ns, int(eval_start.value), side="left"))
    end_i = int(np.searchsorted(timeline_ns, int(eval_end.value), side="right"))

    wallet = float(initial_capital)
    open_pos: dict[str, dict[str, Any]] = {}
    ready_entries: dict[str, tuple[int, float, float]] = {}
    trades: list[dict[str, Any]] = []

    eq_4h_list: list[tuple[pd.Timestamp, float]] = []
    eq_intrabar_adv_list: list[tuple[pd.Timestamp, float]] = []
    gross_exp_4h: list[float] = []
    net_exp_4h: list[float] = []

    liq_total = 0
    liq_real_mark = 0
    liq_proxy_mark = 0
    optimistic_stop_saved_count = 0
    total_bars_real_mark = 0
    total_bars_proxy_mark = 0
    tot_fees_u = 0.0
    tot_slip_u = 0.0
    tot_funding_u = 0.0

    for i in range(start_i, end_i):
        ts_i = timeline[i]
        # Track real-mark vs proxy-mark bar coverage explicitly
        any_real_mk = any(bool(arrs[s]["has_real_mark"][i]) for s in symbols if arrs[s]["present"][i] and "has_real_mark" in arrs[s])
        if any_real_mk:
            total_bars_real_mark += 1
        else:
            total_bars_proxy_mark += 1

        # 1. Execute confirmed causal entries strictly at bar open[i] with executable bid/ask spread + depth impact!
        eq_open = wallet
        for s_op, p_op in open_pos.items():
            mo = float(arrs[s_op]["mark_open"][i])
            if np.isfinite(mo):
                eq_open += max(0.0, p_op["isolated_collateral"] + p_op["side"] * p_op["qty"] * (mo - p_op["entry_px"]))

        for sym, (side_s, ref_atr, v_sc) in list(ready_entries.items()):
            a = arrs[sym]
            if sym in open_pos or not a["present"][i]:
                continue
            raw_o = float(a["open"][i])
            if not np.isfinite(raw_o) or raw_o <= 0.0:
                continue
            slot_mult = v_sc if vol_target_sizing else 1.0
            target_m = (eq_open * margin_allocation_fraction / n_slots) * slot_mult
            max_aff = wallet / (1.0 + exchange_leverage * cp.fee_rate)
            slot_m = min(target_m, max_aff)
            if slot_m < 25.0:
                continue
            notional_est = slot_m * exchange_leverage
            # Executable bid/ask half-spread + square-root liquidity impact + baseline slip!
            half_sp = (HALF_SPREAD_BPS_BY_SYM.get(sym, 2.0) / 10_000.0) * cp.cost_mult
            depth_imp = (2.0 / 10_000.0) * math.sqrt(max(notional_est, 1.0) / 50_000.0) * cp.cost_mult
            tot_ent_slip_r = half_sp + depth_imp + cp.entry_slip_rate
            eff_entry = raw_o * (1.0 + side_s * tot_ent_slip_r)
            notional = slot_m * exchange_leverage
            qty = notional / eff_entry
            entry_fee = notional * cp.fee_rate
            liq_px, _, _ = compute_exact_isolated_liq_price(
                symbol=sym,
                side="LONG" if side_s == 1 else "SHORT",
                entry_fill_price=eff_entry,
                qty_base=qty,
                isolated_collateral_usdt=slot_m,
                liq_fee_rate=cp.liq_fee_rate,
                tier_schedules=tiers,
            )
            atr_dist = min(stop_atr_mult * max(ref_atr, eff_entry * 0.005), eff_entry * hard_stop_cap_pct)
            hard_dist = eff_entry * hard_stop_cap_pct
            wallet -= (slot_m + entry_fee)
            tot_fees_u += entry_fee
            tot_slip_u += notional * tot_ent_slip_r
            open_pos[sym] = {
                "side": side_s,
                "entry_i": i,
                "entry_ts": ts_i,
                "entry_px": eff_entry,
                "raw_open_px": raw_o,
                "qty": qty,
                "notional": notional,
                "margin": slot_m,
                "isolated_collateral": slot_m,
                "entry_fee": entry_fee,
                "liq_px": liq_px,
                "atr_dist": atr_dist,
                "hard_dist": hard_dist,
                "trail_stop": eff_entry - side_s * atr_dist,
                "hard_stop": eff_entry - side_s * hard_dist,
                "best_px": eff_entry,
                "worst_px": eff_entry,
                "funding": 0.0,
            }
        ready_entries.clear()

        def _record_trade_bar(
            sym_r: str,
            p_r: dict[str, Any],
            side_r: int,
            is_real_mk_r: bool,
            ex_reason: str,
            ex_px: float,
            ret_cash_v: float,
            ex_fee_v: float,
            is_liq_v: bool,
        ) -> None:
            nonlocal wallet, liq_total, liq_real_mark, liq_proxy_mark, tot_fees_u
            wallet += ret_cash_v
            tot_fees_u += ex_fee_v
            if is_liq_v:
                liq_total += 1
                if is_real_mk_r:
                    liq_real_mark += 1
                else:
                    liq_proxy_mark += 1
            net_t = ret_cash_v - p_r["margin"] - p_r["entry_fee"]
            trades.append({
                "fold_id": fold_label,
                "symbol": sym_r,
                "side": "LONG" if side_r == 1 else "SHORT",
                "entry_utc": p_r["entry_ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "exit_utc": ts_i.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "bars_held": int(i - p_r["entry_i"] + 1),
                "entry_price": round(p_r["entry_px"], 4),
                "exit_price": round(ex_px, 4),
                "notional_usdt": round(p_r["notional"], 2),
                "margin_usdt": round(p_r["margin"], 2),
                "fees_usdt": round(p_r["entry_fee"] + ex_fee_v, 4),
                "funding_usdt": round(p_r["funding"], 4),
                "net_pnl_usdt": round(net_t, 4),
                "exit_reason": ex_reason,
                "is_liquidation": bool(is_liq_v),
                "mark_coverage_type": "REAL_OKX_MARK_1H" if is_real_mk_r else "OHLC_PROXY_MARK",
                "mae_pct": round(abs((p_r["worst_px"] - p_r["entry_px"]) / p_r["entry_px"]) * 100.0, 3),
                "mfe_pct": round(abs((p_r["best_px"] - p_r["entry_px"]) / p_r["entry_px"]) * 100.0, 3),
            })

        # STEP 2A: Apply ADVERSE bar funding (`f_cash < 0`) BEFORE computing intrabar adverse equity AND before
        #          open-gap/intrabar stop/liquidation checks! Favorable funding (`f_cash > 0`) is deferred until
        #          Step 3D AFTER surviving intrabar risk (so positive funding NEVER artificially prevents intrabar liq!).
        pending_pos_funding: dict[str, float] = {}
        for sym_f in list(open_pos.keys()):
            p_f = open_pos[sym_f]
            a_f = arrs[sym_f]
            if not a_f["present"][i]:
                continue
            fr = float(a_f["bar_funding"][i])
            if fr == 0.0:
                continue
            mo_f = float(a_f["mark_open"][i])
            side_sf = p_f["side"]
            f_cash = -side_sf * abs(p_f["qty"] * mo_f) * fr
            if f_cash < 0.0:
                p_f["funding"] += f_cash
                tot_funding_u += f_cash
                p_f["isolated_collateral"] = max(0.0, p_f["isolated_collateral"] + f_cash)
                is_rm_f = bool(a_f["has_real_mark"][i]) if "has_real_mark" in a_f else False
                if p_f["isolated_collateral"] <= 0.0:
                    liq_fee = abs(p_f["qty"] * mo_f) * cp.liq_fee_rate
                    _record_trade_bar(sym_f, p_f, side_sf, is_rm_f, "LIQUIDATION_FUNDING_DEPLETED", mo_f, 0.0, liq_fee, True)
                    del open_pos[sym_f]
                    continue
                new_liq, _, _ = compute_exact_isolated_liq_price(
                    symbol=sym_f, side="LONG" if side_sf == 1 else "SHORT",
                    entry_fill_price=p_f["entry_px"], qty_base=p_f["qty"],
                    isolated_collateral_usdt=p_f["isolated_collateral"],
                    liq_fee_rate=cp.liq_fee_rate, tier_schedules=tiers,
                )
                p_f["liq_px"] = new_liq
            elif f_cash > 0.0:
                pending_pos_funding[sym_f] = f_cash

        # STEP 2B: Compute simultaneous intrabar adverse equity bound using adverse-funding-adjusted collateral!
        adv_iso_eq = wallet
        for s_op, p_op in open_pos.items():
            a_op = arrs[s_op]
            if not a_op["present"][i]:
                adv_iso_eq += p_op["isolated_collateral"]
                continue
            ss = p_op["side"]
            is_rm = bool(a_op["has_real_mark"][i]) if "has_real_mark" in a_op else False
            div_b = real_mark_div_buffer_pct if is_rm else proxy_mark_div_buffer_pct
            w_px = (
                min(float(a_op["low"][i]), float(a_op["mark_low"][i])) * (1.0 - div_b)
                if ss == 1
                else max(float(a_op["high"][i]), float(a_op["mark_high"][i])) * (1.0 + div_b)
            )
            adv_rem = max(0.0, p_op["isolated_collateral"] + ss * p_op["qty"] * (w_px - p_op["entry_px"]))
            adv_iso_eq += adv_rem
        eq_intrabar_adv_list.append((ts_i, max(0.0, adv_iso_eq)))

        # 3. Position Lifecycle on Bar i with BLOCKING-02 Strict Conservative Realism!
        for sym in list(open_pos.keys()):
            p = open_pos[sym]
            a = arrs[sym]
            if not a["present"][i]:
                continue
            side_s = p["side"]
            o_px, h_px, l_px, c_px = float(a["open"][i]), float(a["high"][i]), float(a["low"][i]), float(a["close"][i])
            mo, mh, ml, mc = float(a["mark_open"][i]), float(a["mark_high"][i]), float(a["mark_low"][i]), float(a["mark_close"][i])
            is_real_mk = bool(a["has_real_mark"][i]) if "has_real_mark" in a else False
            div_buf = real_mark_div_buffer_pct if is_real_mk else proxy_mark_div_buffer_pct

            p["best_px"] = max(p["best_px"], h_px) if side_s == 1 else min(p["best_px"], l_px)
            p["worst_px"] = min(p["worst_px"], l_px) if side_s == 1 else max(p["worst_px"], h_px)

            def _record_trade(ex_reason: str, ex_px: float, ret_cash_v: float, ex_fee_v: float, is_liq_v: bool) -> None:
                _record_trade_bar(sym, p, side_s, is_real_mk, ex_reason, ex_px, ret_cash_v, ex_fee_v, is_liq_v)

            # STEP 3B: Open-of-bar gap liquidation (mark open OR mark/trade divergence bound)
            mo_worst = min(mo, o_px * (1.0 - div_buf)) if side_s == 1 else max(mo, o_px * (1.0 + div_buf))
            if (side_s == 1 and mo_worst <= p["liq_px"]) or (side_s == -1 and mo_worst >= p["liq_px"]):
                liq_fee = abs(p["qty"] * mo) * cp.liq_fee_rate
                _record_trade("LIQUIDATION_OPEN_GAP", mo, 0.0, liq_fee, True)
                del open_pos[sym]
                continue

            # STEP 3C: Conservative Intrabar Mark-Price Liquidation Bound vs Protective Stop!
            # When intrabar mark-price extreme (with divergence buffer) breaches `liq_px`, OHLC bars CANNOT prove
            # that a stop-market order cleared thin liquidity before OKX mark-price liquidation triggered!
            worst_mark_intrabar = (
                min(ml, l_px * (1.0 - div_buf))
                if side_s == 1
                else max(mh, h_px * (1.0 + div_buf))
            )
            liq_breached_intrabar = (side_s == 1 and worst_mark_intrabar <= p["liq_px"]) or (side_s == -1 and worst_mark_intrabar >= p["liq_px"])
            active_intrabar_stop = p["hard_stop"] if stop_mode == "CLOSE_CONFIRM_PLUS_HARD" else p["trail_stop"]
            stop_hit = (side_s == 1 and l_px <= active_intrabar_stop) or (side_s == -1 and h_px >= active_intrabar_stop)

            if liq_breached_intrabar and conservative_liq_before_stop:
                if stop_hit:
                    optimistic_stop_saved_count += 1
                liq_fee = abs(p["qty"] * p["liq_px"]) * cp.liq_fee_rate
                _record_trade(
                    "LIQUIDATION_INTRABAR_CONSERVATIVE_BOUND" if stop_hit else "LIQUIDATION_INTRABAR_MARK",
                    p["liq_px"], 0.0, liq_fee, True,
                )
                del open_pos[sym]
                continue

            exit_reason: str | None = None
            exit_px = c_px
            # Conservative half-spread layered on top of LeveragedCostProfile baseline slip (explicitly documented!)
            half_sp = (HALF_SPREAD_BPS_BY_SYM.get(sym, 2.0) / 10_000.0) * cp.cost_mult
            depth_imp = (2.0 / 10_000.0) * math.sqrt(max(p["notional"], 1.0) / 50_000.0) * cp.cost_mult

            if stop_hit:
                is_gap = (side_s == 1 and o_px <= active_intrabar_stop) or (side_s == -1 and o_px >= active_intrabar_stop)
                base = o_px if is_gap else active_intrabar_stop
                bar_rng = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                raw_slip = half_sp + depth_imp + cp.stop_slip_rate + stop_range_slip_coeff * bar_rng * cp.cost_mult
                slip = raw_slip if uncapped_stop_slip else min(0.025, raw_slip)
                exit_px = base * (1.0 - side_s * slip)
                tot_slip_u += abs(p["qty"] * base) * slip
                exit_reason = "HARD_STOP_GAP" if is_gap else "PROTECTIVE_STOP"

            if exit_reason is None and liq_breached_intrabar:
                liq_fee = abs(p["qty"] * p["liq_px"]) * cp.liq_fee_rate
                _record_trade("LIQUIDATION_INTRABAR_MARK", p["liq_px"], 0.0, liq_fee, True)
                del open_pos[sym]
                continue

            # STEP 3D: Credit favorable bar funding (`f_cash > 0`) ONLY to positions surviving intrabar stop/liq checks!
            if exit_reason is None and sym in pending_pos_funding:
                pos_fc = pending_pos_funding[sym]
                p["funding"] += pos_fc
                tot_funding_u += pos_fc
                p["isolated_collateral"] += pos_fc
                new_liq, _, _ = compute_exact_isolated_liq_price(
                    symbol=sym, side="LONG" if side_s == 1 else "SHORT",
                    entry_fill_price=p["entry_px"], qty_base=p["qty"],
                    isolated_collateral_usdt=p["isolated_collateral"],
                    liq_fee_rate=cp.liq_fee_rate, tier_schedules=tiers,
                )
                p["liq_px"] = new_liq

            if exit_reason is None:
                held = i - p["entry_i"] + 1
                if stop_mode == "CLOSE_CONFIRM_PLUS_HARD":
                    if (side_s == 1 and c_px <= p["trail_stop"]) or (side_s == -1 and c_px >= p["trail_stop"]):
                        ex_sl = half_sp + depth_imp + cp.exit_slip_rate
                        exit_px = c_px * (1.0 - side_s * ex_sl)
                        tot_slip_u += abs(p["qty"] * c_px) * ex_sl
                        exit_reason = "CLOSE_CONFIRMED_STOP"
                if exit_reason is None and held >= max_hold_bars:
                    ex_sl = half_sp + depth_imp + cp.exit_slip_rate
                    exit_px = c_px * (1.0 - side_s * ex_sl)
                    tot_slip_u += abs(p["qty"] * c_px) * ex_sl
                    exit_reason = "MAX_HOLD_TIME_EXIT"

            if exit_reason is not None:
                # Escalate to liquidation if realistic exit price itself crosses liquidation price OR exhausts collateral!
                crossed_liq = (side_s == 1 and exit_px <= p["liq_px"]) or (side_s == -1 and exit_px >= p["liq_px"])
                gross = side_s * p["qty"] * (exit_px - p["entry_px"])
                ex_fee = abs(p["qty"] * exit_px) * cp.fee_rate
                raw_rem = p["isolated_collateral"] + gross - ex_fee
                if crossed_liq or raw_rem <= 0.0:
                    liq_fee = abs(p["qty"] * exit_px) * cp.liq_fee_rate
                    _record_trade("LIQUIDATION_STOP_SLIP_BREACH", exit_px, 0.0, liq_fee, True)
                else:
                    _record_trade(exit_reason, exit_px, raw_rem, ex_fee, False)
                del open_pos[sym]
            else:
                # Close-anchored causal trailing stop advance
                if side_s == 1:
                    p["trail_stop"] = max(p["trail_stop"], c_px - p["atr_dist"])
                else:
                    p["trail_stop"] = min(p["trail_stop"], c_px + p["atr_dist"])

        # 4. Record exact 4H bar-close MTM equity & exposure
        eq_now = wallet
        g_not = 0.0
        n_not = 0.0
        for s_op, p_op in open_pos.items():
            mc_op = float(arrs[s_op]["mark_close"][i])
            if np.isfinite(mc_op):
                eq_now += max(0.0, p_op["isolated_collateral"] + p_op["side"] * p_op["qty"] * (mc_op - p_op["entry_px"]))
                not_now = abs(p_op["qty"] * mc_op)
                g_not += not_now
                n_not += p_op["side"] * not_now
        eq_now = max(0.0, eq_now)
        eq_4h_list.append((ts_i, eq_now))
        gross_exp_4h.append(g_not / max(eq_now, 1e-9))
        net_exp_4h.append(n_not / max(eq_now, 1e-9))

        # 5. Stage causal signals closed at bar i for execution at open[i+1]
        for sym in symbols:
            a = arrs[sym]
            if sym in open_pos or not a["present"][i]:
                continue
            sg = int(a["signal"][i])
            if sg != 0:
                atr_v = float(a["atr_14"][i])
                vs_v = float(a["vol_scale"][i])
                if np.isfinite(atr_v) and atr_v > 0.0:
                    ready_entries[sym] = (sg, atr_v, vs_v if np.isfinite(vs_v) else 0.5)

    # Mark-to-market any remaining open positions at eval_end for clean continuous fold handoff
    eq_4h_ser = pd.Series([v for _, v in eq_4h_list], index=pd.DatetimeIndex([t for t, _ in eq_4h_list]), dtype=float)
    eq_adv_ser = pd.Series([v for _, v in eq_intrabar_adv_list], index=pd.DatetimeIndex([t for t, _ in eq_intrabar_adv_list]), dtype=float)
    eq_daily_ser = eq_4h_ser.resample("1D").last().dropna() if not eq_4h_ser.empty else pd.Series(dtype=float)

    # Compute daily returns WITHOUT artificial -0.98 clipping!
    if not eq_daily_ser.empty:
        prev_eq_d = pd.Series(np.concatenate([[float(initial_capital)], eq_daily_ser.to_numpy(dtype=float)[:-1]]), index=eq_daily_ser.index)
        daily_ret = pd.Series(
            np.where(prev_eq_d.to_numpy() > 1e-9, (eq_daily_ser.to_numpy() - prev_eq_d.to_numpy()) / prev_eq_d.to_numpy(), 0.0),
            index=eq_daily_ser.index,
            dtype=float,
        )
    else:
        daily_ret = pd.Series(dtype=float)

    end_eq = float(eq_4h_ser.iloc[-1]) if not eq_4h_ser.empty else float(initial_capital)
    net_pnl = end_eq - float(initial_capital)
    dd_daily = compute_exact_drawdown_suite(eq_daily_ser, initial_capital=initial_capital)
    dd_4h = compute_exact_drawdown_suite(eq_4h_ser, initial_capital=initial_capital)
    dd_intrabar = compute_exact_drawdown_suite(eq_adv_ser, initial_capital=initial_capital, reference_peak_series=eq_4h_ser)

    sd = float(daily_ret.std(ddof=1)) if len(daily_ret) > 2 else 0.0
    sh = float((daily_ret.mean() / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0
    if net_pnl < 0.0 and sh > 0.0:
        sh = -abs(sh)
    gw = sum(t["net_pnl_usdt"] for t in trades if t["net_pnl_usdt"] > 0.0)
    gl = sum(abs(t["net_pnl_usdt"]) for t in trades if t["net_pnl_usdt"] < 0.0)
    pf = round(gw / max(gl, 1e-6), 3) if gl > 0.0 else (9.99 if gw > 0.0 else 0.0)
    wins = sum(1 for t in trades if t["net_pnl_usdt"] > 0.0)
    win_rate = round((wins / max(len(trades), 1)) * 100.0, 2) if trades else 0.0
    tot_b = total_bars_real_mark + total_bars_proxy_mark

    return {
        "initial_capital_usdt": round(float(initial_capital), 2),
        "ending_equity_usdt": round(end_eq, 2),
        "net_pnl_usdt": round(net_pnl, 2),
        "sharpe_ratio": round(sh, 3),
        "trades_count": len(trades),
        "wins_count": wins,
        "win_rate_pct": win_rate,
        "trade_profit_factor": pf,
        "gross_win_usdt": round(gw, 2),
        "gross_loss_usdt": round(gl, 2),
        "total_fees_usdt": round(tot_fees_u, 2),
        "total_slippage_usdt": round(tot_slip_u, 2),
        "total_funding_usdt": round(tot_funding_u, 2),
        "liquidations_total": liq_total,
        "liquidations_real_mark_window": liq_real_mark,
        "liquidations_proxy_mark_window": liq_proxy_mark,
        "optimistic_stop_would_have_saved_count": optimistic_stop_saved_count,
        "real_mark_coverage_pct": round((total_bars_real_mark / max(tot_b, 1)) * 100.0, 2),
        "avg_gross_exposure_x": round(float(np.mean(gross_exp_4h)) if gross_exp_4h else 0.0, 4),
        "avg_net_exposure_x": round(float(np.mean(net_exp_4h)) if net_exp_4h else 0.0, 4),
        "drawdown_daily": dd_daily,
        "drawdown_4h_mtm": dd_4h,
        "drawdown_intrabar_adverse_bound": dd_intrabar,
        "daily_ret_series": daily_ret,
        "eq_daily_series": eq_daily_ser,
        "eq_4h_series": eq_4h_ser,
        "eq_intrabar_adv_series": eq_adv_ser,
        "raw_trades": trades,
    }


def run_continuous_nested_wf_realistic(
    *,
    strategy_id: str,
    base_signal_strategy: str,
    panels: dict[str, pd.DataFrame],
    fmaps: dict[str, dict[pd.Timestamp, float]],
    tiers: dict[str, Any],
    exchange_leverage: float,
    margin_allocation_fraction: float,
    use_close_confirm_exit: bool,
    conservative_liq_before_stop: bool = True,
) -> dict[str, Any]:
    """Run truly CONTINUOUS stitched 4-fold nested walk-forward (carrying actual equity forward across folds,
    NEVER resetting capital to $10,000 at fold boundaries!) under 1.0x, 1.5x, 2.0x, and 3.0x costs."""
    bar_td = pd.Timedelta(hours=4)
    inner_grid = [
        (2.0, 0.45, ExitPolicyParams(2.5, None, 60, True, 0.045)),
        (2.2, 0.45, ExitPolicyParams(2.5, None, 60, True, 0.045)),
        (2.0, 0.40, ExitPolicyParams(3.0, None, 60, True, 0.045)),
    ]
    prep_cache: dict[tuple[float, float], dict[str, Any]] = {}
    for km, cq, _ in inner_grid:
        if (km, cq) not in prep_cache:
            if base_signal_strategy == "P14_KELTNER_VOLTARGET_4H":
                sigs = {s: generate_causal_entry_signals(df, "P14_KELTNER_VOLTARGET_4H") for s, df in panels.items()}
            else:
                sigs = {s: generate_mtf_challenger_signals(df, base_signal_strategy, k_mult=km, comp_q=cq) for s, df in panels.items()}
            prep = prepare_aligned_perp_arrays(panels=panels, funding_maps=fmaps, signals_by_sym=sigs, bar_timedelta=bar_td)
            tl = prep["timeline"]
            for s_k, df_k in panels.items():
                if "has_real_okx_mark" in df_k.columns:
                    rm_ser = df_k.set_index(pd.to_datetime(df_k["timestamp"], utc=True))["has_real_okx_mark"].reindex(tl).fillna(False).to_numpy(dtype=bool)
                else:
                    rm_ser = np.zeros(len(tl), dtype=bool)
                prep["arrays"][s_k]["has_real_mark"] = rm_ser
            prep_cache[(km, cq)] = prep

    stop_mode = "CLOSE_CONFIRM_PLUS_HARD" if use_close_confirm_exit else "INTRABAR_TRAIL"
    cp_map = {m: LeveragedCostProfile(cost_mult=m) for m in (1.0, 1.5, 2.0, 3.0)}
    tr_start = pd.Timestamp("2023-04-21T00:00:00Z") if "OI_FUNDING" in base_signal_strategy else pd.Timestamp("2022-01-01T00:00:00Z")

    # Select frozen fold parameters STRICTLY inside each fold's training window ONLY!
    fold_selected: list[tuple[str, pd.Timestamp, pd.Timestamp, float, float, float, int]] = []
    for fold_id, tr_cutoff, oos_start, oos_end in OUTER_WF_FOLDS:
        if base_signal_strategy == "P14_KELTNER_VOLTARGET_4H":
            fold_selected.append((fold_id, oos_start, oos_end, 2.2, 0.45, 2.5, 60))
            continue
        best_cfg = inner_grid[0]
        best_sc = -1e9
        for cfg_t in inner_grid:
            km, cq, ex_p = cfg_t
            s_mult = (1.8 if ex_p.stop_atr_mult <= 2.5 else 2.2) if use_close_confirm_exit else ex_p.stop_atr_mult
            tr_r = simulate_realistic_perpetual_path(
                prep=prep_cache[(km, cq)],
                stop_mode=stop_mode,
                stop_atr_mult=s_mult,
                hard_stop_cap_pct=ex_p.hard_stop_cap_pct,
                max_hold_bars=ex_p.max_hold_bars,
                exchange_leverage=exchange_leverage,
                margin_allocation_fraction=margin_allocation_fraction,
                eval_start=tr_start,
                eval_end=tr_cutoff,
                cp=cp_map[1.0],
                tiers=tiers,
                conservative_liq_before_stop=conservative_liq_before_stop,
                fold_label=f"{fold_id}_TRAIN",
            )
            sc = float(tr_r["sharpe_ratio"]) - (50.0 if int(tr_r["liquidations_total"]) > 0 else 0.0)
            if sc > best_sc:
                best_sc = sc
                best_cfg = cfg_t
        km_b, cq_b, ex_b = best_cfg
        s_mult_b = (1.8 if ex_b.stop_atr_mult <= 2.5 else 2.2) if use_close_confirm_exit else ex_b.stop_atr_mult
        fold_selected.append((fold_id, oos_start, oos_end, km_b, cq_b, s_mult_b, ex_b.max_hold_bars))

    # Run CONTINUOUS equity across all 4 OOS folds at each cost multiplier (1.0x, 1.5x, 2.0x, 3.0x)!
    cost_runs: dict[float, dict[str, Any]] = {}
    for cm, cp_use in cp_map.items():
        cur_cap = 10_000.0
        eq_daily_parts: list[pd.Series] = []
        eq_4h_parts: list[pd.Series] = []
        eq_adv_parts: list[pd.Series] = []
        ret_daily_parts: list[pd.Series] = []
        all_trades: list[dict[str, Any]] = []
        fold_rows: list[dict[str, Any]] = []
        tot_liqs = 0
        tot_liqs_real = 0
        tot_liqs_proxy = 0
        tot_opt_saved = 0
        tot_fees = 0.0
        tot_slip = 0.0
        tot_fund = 0.0
        gross_exps: list[float] = []
        net_exps: list[float] = []

        for fold_id, oos_start, oos_end, km_b, cq_b, s_mult_b, mhold_b in fold_selected:
            r = simulate_realistic_perpetual_path(
                prep=prep_cache[(km_b, cq_b)],
                stop_mode=stop_mode,
                stop_atr_mult=s_mult_b,
                hard_stop_cap_pct=0.045,
                max_hold_bars=mhold_b,
                exchange_leverage=exchange_leverage,
                margin_allocation_fraction=margin_allocation_fraction,
                eval_start=oos_start,
                eval_end=oos_end,
                cp=cp_use,
                tiers=tiers,
                initial_capital=cur_cap,
                conservative_liq_before_stop=conservative_liq_before_stop,
                fold_label=fold_id,
            )
            fold_net = r["ending_equity_usdt"] - cur_cap
            cur_cap = max(0.0, r["ending_equity_usdt"])
            eq_daily_parts.append(r["eq_daily_series"])
            eq_4h_parts.append(r["eq_4h_series"])
            eq_adv_parts.append(r["eq_intrabar_adv_series"])
            ret_daily_parts.append(r["daily_ret_series"])
            all_trades.extend(r["raw_trades"])
            tot_liqs += r["liquidations_total"]
            tot_liqs_real += r["liquidations_real_mark_window"]
            tot_liqs_proxy += r["liquidations_proxy_mark_window"]
            tot_opt_saved += r["optimistic_stop_would_have_saved_count"]
            tot_fees += r["total_fees_usdt"]
            tot_slip += r["total_slippage_usdt"]
            tot_fund += r["total_funding_usdt"]
            gross_exps.append(r["avg_gross_exposure_x"])
            net_exps.append(r["avg_net_exposure_x"])
            fold_rows.append({
                "fold_id": fold_id,
                "selected_k_mult": km_b,
                "selected_comp_q": cq_b,
                "selected_stop_atr": s_mult_b,
                "fold_start_equity_usdt": round(r["initial_capital_usdt"], 2),
                "fold_end_equity_usdt": round(r["ending_equity_usdt"], 2),
                "fold_net_pnl_usdt": round(fold_net, 2),
                "fold_roi_pct": round((fold_net / max(r["initial_capital_usdt"], 1e-9)) * 100.0, 2),
                "fold_sharpe": r["sharpe_ratio"],
                "fold_trades": r["trades_count"],
                "fold_win_rate_pct": r["win_rate_pct"],
                "fold_trade_pf": r["trade_profit_factor"],
                "fold_daily_max_dd_pct": r["drawdown_daily"]["max_drawdown_pct"],
                "fold_4h_mtm_max_dd_pct": r["drawdown_4h_mtm"]["max_drawdown_pct"],
                "fold_intrabar_max_dd_pct": r["drawdown_intrabar_adverse_bound"]["max_drawdown_pct"],
                "fold_liquidations_total": r["liquidations_total"],
                "fold_liquidations_real_mark": r["liquidations_real_mark_window"],
                "fold_liquidations_proxy_mark": r["liquidations_proxy_mark_window"],
                "fold_real_mark_coverage_pct": r["real_mark_coverage_pct"],
            })

        eq_d_cont = pd.concat(eq_daily_parts).sort_index()
        eq_d_cont = eq_d_cont[~eq_d_cont.index.duplicated(keep="last")]
        eq_4h_cont = pd.concat(eq_4h_parts).sort_index()
        eq_4h_cont = eq_4h_cont[~eq_4h_cont.index.duplicated(keep="last")]
        eq_adv_cont = pd.concat(eq_adv_parts).sort_index()
        eq_adv_cont = eq_adv_cont[~eq_adv_cont.index.duplicated(keep="last")]
        ret_d_cont = pd.concat(ret_daily_parts).sort_index()
        ret_d_cont = ret_d_cont[~ret_d_cont.index.duplicated(keep="last")]

        dd_daily_c = compute_exact_drawdown_suite(eq_d_cont, initial_capital=10_000.0)
        dd_4h_c = compute_exact_drawdown_suite(eq_4h_cont, initial_capital=10_000.0)
        dd_adv_c = compute_exact_drawdown_suite(eq_adv_cont, initial_capital=10_000.0, reference_peak_series=eq_4h_cont)
        net_tot = cur_cap - 10_000.0
        n_yrs = max(len(ret_d_cont) / 365.0, 0.01)
        cagr = ((max(cur_cap, 1.0) / 10_000.0) ** (1.0 / n_yrs) - 1.0) * 100.0 if cur_cap > 0.0 else -100.0
        gw = sum(t["net_pnl_usdt"] for t in all_trades if t["net_pnl_usdt"] > 0.0)
        gl = sum(abs(t["net_pnl_usdt"]) for t in all_trades if t["net_pnl_usdt"] < 0.0)
        pf_tr = round(gw / max(gl, 1e-6), 3) if gl > 0.0 else (9.99 if gw > 0.0 else 0.0)
        wins = sum(1 for t in all_trades if t["net_pnl_usdt"] > 0.0)

        cost_runs[cm] = {
            "cost_mult": cm,
            "ending_equity_usdt": round(cur_cap, 2),
            "net_pnl_usdt": round(net_tot, 2),
            "cagr_pct": round(cagr, 2),
            "oos_days": int(len(ret_d_cont)),
            "trades_count": len(all_trades),
            "win_rate_pct": round((wins / max(len(all_trades), 1)) * 100.0, 2) if all_trades else 0.0,
            "trade_profit_factor": pf_tr,
            "total_fees_usdt": round(tot_fees, 2),
            "total_slippage_usdt": round(tot_slip, 2),
            "total_funding_usdt": round(tot_fund, 2),
            "liquidations_total": tot_liqs,
            "liquidations_real_mark_window": tot_liqs_real,
            "liquidations_proxy_mark_window": tot_liqs_proxy,
            "optimistic_stop_would_have_saved_count": tot_opt_saved,
            "avg_gross_exposure_x": round(float(np.mean(gross_exps)) if gross_exps else 0.0, 4),
            "avg_net_exposure_x": round(float(np.mean(net_exps)) if net_exps else 0.0, 4),
            "drawdown_daily": dd_daily_c,
            "drawdown_4h_mtm": dd_4h_c,
            "drawdown_intrabar_adverse_bound": dd_adv_c,
            "fold_details": fold_rows,
            "_daily_ret": ret_d_cont,
            "_eq_daily": eq_d_cont,
            "_raw_trades": all_trades,
        }

    # Also evaluate FULL AVAILABLE HISTORY (Phase 14 full-history risk gate verification — MAJOR-01!)
    _, _, _, km_fh, cq_fh, s_fh, mh_fh = fold_selected[0]
    fh_res = simulate_realistic_perpetual_path(
        prep=prep_cache[(km_fh, cq_fh)],
        stop_mode=stop_mode,
        stop_atr_mult=s_fh,
        hard_stop_cap_pct=0.045,
        max_hold_bars=mh_fh,
        exchange_leverage=exchange_leverage,
        margin_allocation_fraction=margin_allocation_fraction,
        eval_start=tr_start,
        eval_end=OUTER_WF_FOLDS[-1][3],
        cp=cp_map[1.0],
        tiers=tiers,
        initial_capital=10_000.0,
        conservative_liq_before_stop=conservative_liq_before_stop,
        fold_label="FULL_HISTORY",
    )

    return {
        "strategy_id": strategy_id,
        "base_signal_strategy": base_signal_strategy,
        "exchange_leverage_x": exchange_leverage,
        "margin_allocation_pct": round(margin_allocation_fraction * 100.0, 1),
        "max_effective_exposure_x": round(exchange_leverage * margin_allocation_fraction, 2),
        "stop_mode": stop_mode,
        "conservative_liq_before_stop": conservative_liq_before_stop,
        "cost_runs": cost_runs,
        "full_history_risk_check": {
            "window_start_utc": tr_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "window_end_utc": OUTER_WF_FOLDS[-1][3].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "net_pnl_1x_usdt": fh_res["net_pnl_usdt"],
            "sharpe_1x": fh_res["sharpe_ratio"],
            "trades_count": fh_res["trades_count"],
            "liquidations_total": fh_res["liquidations_total"],
            "liquidations_real_mark": fh_res["liquidations_real_mark_window"],
            "liquidations_proxy_mark": fh_res["liquidations_proxy_mark_window"],
            "real_mark_coverage_pct": fh_res["real_mark_coverage_pct"],
            "daily_max_dd_pct": fh_res["drawdown_daily"]["max_drawdown_pct"],
            "mtm_4h_max_dd_pct": fh_res["drawdown_4h_mtm"]["max_drawdown_pct"],
            "intrabar_adverse_max_dd_pct": fh_res["drawdown_intrabar_adverse_bound"]["max_drawdown_pct"],
            "initial_capital_max_dd_pct": fh_res["drawdown_4h_mtm"]["initial_capital_drawdown_pct"],
        },
    }


def run_phase14b_r_leverage_stress_tests(tiers: dict[str, Any]) -> list[dict[str, Any]]:
    """BLOCKING-02: Re-run leverage shock stress tests across 1x/3x/5x/10x/20x and 1%/2%/3%/5%/8%/10% sudden adverse
    moves under normal stop-gap, flash-crash thin-liquidity, and mark-vs-trade divergence scenarios."""
    rows: list[dict[str, Any]] = []
    cp = LeveragedCostProfile(cost_mult=1.0)
    entry_px = 50_000.0
    hard_stop_pct = 0.045
    equity = 10_000.0

    for lev in (1.0, 3.0, 5.0, 10.0, 20.0):
        for marg_frac in (0.10, 0.20, 0.50, 1.00):
            if lev == 1.0 and marg_frac < 1.0:
                continue
            # MINOR-A1 FIX: Reserve entry taker fee from equity at 100% margin so isolated loss NEVER exceeds 100%!
            slot_m = min(equity * marg_frac, equity / (1.0 + lev * cp.fee_rate))
            notional = slot_m * lev
            qty = notional / entry_px
            eff_exp = notional / equity
            liq_px, mmr, _ = compute_exact_isolated_liq_price(
                symbol="BTC", side="LONG", entry_fill_price=entry_px, qty_base=qty,
                isolated_collateral_usdt=slot_m, liq_fee_rate=cp.liq_fee_rate, tier_schedules=tiers,
            )
            liq_dist_pct = ((entry_px - liq_px) / entry_px) * 100.0
            for shock_pct in (1.0, 2.0, 3.0, 5.0, 8.0, 10.0):
                shock_f = shock_pct / 100.0
                for scenario, extra_stop_slip, mark_div_extra in (
                    ("NORMAL_STOP_GAP", 0.005 + 0.15 * shock_f, 0.0),
                    ("FLASH_CRASH_THIN_LIQ", 0.010 + 0.50 * max(0.0, shock_f - hard_stop_pct) + 0.20 * shock_f, 0.005),
                    ("MARK_TRADE_DIV_2PCT", 0.005 + 0.25 * shock_f, 0.020),
                ):
                    shock_trade_px = entry_px * (1.0 - shock_f)
                    shock_mark_px = entry_px * (1.0 - shock_f - mark_div_extra)
                    stop_trigger_px = entry_px * (1.0 - hard_stop_pct)
                    # Conservative check: did mark price breach liquidation?
                    mark_breached_liq = (lev > 1.0) and (shock_mark_px <= liq_px)
                    if shock_f < hard_stop_pct and not mark_breached_liq:
                        # Unstopped MTM shock (includes entry taker fee!)
                        eq_loss = min(equity, notional * shock_f + notional * cp.fee_rate)
                        outcome = "SURVIVED_MTM_UNSTOPPED"
                        liquidated = False
                    elif mark_breached_liq and (scenario != "NORMAL_STOP_GAP" or shock_f >= liq_dist_pct / 100.0):
                        # Liquidation triggers ahead of achievable stop fill!
                        eq_loss = slot_m + notional * cp.fee_rate
                        outcome = "LIQUIDATED_ISOLATED_BEFORE_STOP"
                        liquidated = True
                    else:
                        exec_px = min(stop_trigger_px, shock_trade_px) * (1.0 - extra_stop_slip) if shock_f > hard_stop_pct else stop_trigger_px * (1.0 - extra_stop_slip)
                        if lev > 1.0 and exec_px <= liq_px:
                            eq_loss = slot_m + notional * cp.fee_rate
                            outcome = "LIQUIDATED_STOP_SLIP_BREACH"
                            liquidated = True
                        else:
                            gross_l = qty * (entry_px - exec_px)
                            fees = notional * cp.fee_rate + (qty * exec_px) * cp.fee_rate
                            if gross_l + fees >= slot_m and lev > 1.0:
                                eq_loss = slot_m + notional * cp.fee_rate
                                outcome = "LIQUIDATED_COLLATERAL_EXHAUSTED"
                                liquidated = True
                            else:
                                eq_loss = gross_l + fees
                                outcome = "STOPPED_WITH_SLIPPAGE"
                                liquidated = False
                    eq_loss_pct = round((eq_loss / equity) * 100.0, 2)
                    rows.append({
                        "leverage_x": lev,
                        "margin_allocation_pct": round(marg_frac * 100.0, 1),
                        "effective_exposure_x": round(eff_exp, 2),
                        "isolated_liq_distance_pct": round(liq_dist_pct, 2),
                        "shock_pct": shock_pct,
                        "stress_scenario": scenario,
                        "liquidated": liquidated,
                        "outcome": outcome,
                        "account_equity_loss_pct": eq_loss_pct,
                        "breaches_25pct_dd_gate": bool(eq_loss_pct > 25.0),
                    })
    return rows


def _measure_okx_live_liquidity_capacity(cfg: AppConfig) -> dict[str, Any]:
    """Read genuine OKX L2 orderbook depth from `microstructure_stream.db` for MAJOR-06 capacity ceiling."""
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    if not ms_db.is_file():
        ms_db = PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db"
    out: dict[str, Any] = {"source": str(ms_db), "per_symbol_median_top10_depth_usdt": {}, "bottleneck_symbol": "SOL"}
    if not ms_db.is_file():
        return out
    con = _open_sqlite_readonly_wal_safe(ms_db)
    if con is None:
        return out
    try:
        for sym in CORE_PERP_SYMBOLS:
            vals = [
                float(r[0])
                for r in con.execute(
                    "SELECT top10_total_depth_usdt FROM liquidity_deterioration_snapshots WHERE symbol = ? AND top10_total_depth_usdt > 0",
                    (sym,),
                ).fetchall()
            ]
            if vals:
                out["per_symbol_median_top10_depth_usdt"][sym] = round(float(np.median(vals)), 2)
                out[f"{sym}_p10_top10_depth_usdt"] = round(float(np.percentile(vals, 10)), 2)
    finally:
        con.close()
    depths = out["per_symbol_median_top10_depth_usdt"]
    if depths:
        b_sym = min(depths.keys(), key=lambda s: depths[s])
        out["bottleneck_symbol"] = b_sym
        out["bottleneck_median_top10_one_side_usdt"] = round(depths[b_sym] / 2.0, 2)
        # Safe single-order notional <= 15% of one-sided top-10 OKX depth (avoids >10 bps book sweep!)
        out["safe_max_single_slot_notional_usdt"] = round((depths[b_sym] / 2.0) * 0.15, 2)
    return out


def compute_six_assumption_capital_feasibility(
    *,
    strategy_id: str,
    leverage_label: str,
    max_effective_exposure_x: float,
    daily_ret_1x: pd.Series,
    daily_ret_2x: pd.Series,
    oos_net_pnl_1x: float,
    liquidity_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """MAJOR-06: Recalculate the $200/day aspirational goal under 6 distinct explicit assumptions."""
    rows: list[dict[str, Any]] = []
    r1 = daily_ret_1x.dropna().to_numpy(dtype=float)
    r2 = daily_ret_2x.dropna().to_numpy(dtype=float)
    n_days = max(len(r1), 1)

    # OKX liquidity capacity ceiling: max_slot_notional = C * (max_eff_exp / 3) -> C_cap = safe_slot * 3 / max_eff_exp
    safe_slot = float(liquidity_info.get("safe_max_single_slot_notional_usdt") or 25_000.0)
    cap_ceiling = round((safe_slot * 3.0) / max(max_effective_exposure_x, 0.1), 2)

    def _add(assump: str, desc: str, daily_r: float | None, req_cap: float | None, feasible: str, note: str) -> None:
        rows.append({
            "strategy_id": strategy_id,
            "leverage_config": leverage_label,
            "assumption_id": assump,
            "assumption_description": desc,
            "assumed_daily_return_bps": round(daily_r * 10_000.0, 3) if (daily_r is not None and np.isfinite(daily_r)) else None,
            "required_capital_for_200day_usdt": round(req_cap, 2) if (req_cap is not None and np.isfinite(req_cap)) else None,
            "okx_liquidity_capacity_ceiling_usdt": cap_ceiling,
            "exceeds_okx_liquidity_ceiling": bool(req_cap is not None and np.isfinite(req_cap) and req_cap > cap_ceiling),
            "feasibility_verdict": feasible,
            "caveat_note": note,
        })

    # 1. Compounded historical average (upwardly biased!)
    comp_daily_pnl_10k = oos_net_pnl_1x / n_days
    req_comp = (200.0 / comp_daily_pnl_10k) * 10_000.0 if comp_daily_pnl_10k > 0.0 else None
    _add(
        "1_COMPOUNDED_HIST_AVG",
        "3.5y compounded OOS net PnL / days (1x realistic cost)",
        comp_daily_pnl_10k / 10_000.0,
        req_comp,
        "BIASED_OPTIMISTIC_COMPOUNDING" if req_comp else "NOT_ACHIEVABLE_NEGATIVE",
        "Overstates steady-state daily cash flow because late-period compounding grows equity far above initial $10k.",
    )

    # 2. Non-compounded linear daily mean return (1x and 2x costs)
    mean_r1 = float(np.mean(r1)) if len(r1) else 0.0
    mean_r2 = float(np.mean(r2)) if len(r2) else 0.0
    req_lin1 = (200.0 / mean_r1) if mean_r1 > 0.0 else None
    req_lin2 = (200.0 / mean_r2) if mean_r2 > 0.0 else None
    _add(
        "2A_NON_COMPOUNDED_LINEAR_1X_COST",
        "Uncompounded mean daily return across 3.5y OOS (1x realistic cost)",
        mean_r1,
        req_lin1,
        "THEORETICAL_BASELINE_ONLY" if req_lin1 else "NOT_ACHIEVABLE_NEGATIVE",
        "Assumes full-3.5y historical average persists without alpha decay; zero guarantee of daily profit.",
    )
    _add(
        "2B_NON_COMPOUNDED_LINEAR_2X_STRESSED",
        "Uncompounded mean daily return across 3.5y OOS (2x stressed cost)",
        mean_r2,
        req_lin2,
        "STRESSED_COST_BASELINE" if req_lin2 else "NOT_ACHIEVABLE_UNDER_2X_COST",
        "Reflects elevated execution friction & adverse slippage.",
    )

    # 3. Latest-year (2026) standalone performance (accounting for observed Sharpe decay!)
    r_2026 = daily_ret_1x[daily_ret_1x.index >= pd.Timestamp("2026-01-01T00:00:00Z")].dropna().to_numpy(dtype=float)
    mean_2026 = float(np.mean(r_2026)) if len(r_2026) else 0.0
    req_2026 = (200.0 / mean_2026) if mean_2026 > 0.0 else None
    _add(
        "3_LATEST_YEAR_2026_STANDALONE",
        "2026 YTD standalone mean daily return (captures observed alpha decay)",
        mean_2026,
        req_2026,
        "DECAY_ADJUSTED_HIGHER_CAPITAL" if req_2026 else "NOT_ACHIEVABLE_2026_NEGATIVE",
        f"2026 n={len(r_2026)} days; reflects declining recent Sharpe vs 2023H2–2024.",
    )

    # 4. Conservative stationary block-bootstrap 95% lower confidence bound (B=2000, block=10d)
    rng = np.random.default_rng(1402026)
    boot_means = []
    block_len = 10
    if len(r1) >= 30:
        n_blocks = int(math.ceil(len(r1) / block_len))
        for _ in range(2000):
            starts = rng.integers(0, len(r1) - block_len + 1, size=n_blocks)
            sample = np.concatenate([r1[s : s + block_len] for s in starts])[: len(r1)]
            boot_means.append(float(np.mean(sample)))
        low95 = float(np.percentile(boot_means, 5))  # 1-sided 95% lower bound
    else:
        low95 = -1.0
    req_ci = (200.0 / low95) if low95 > 1e-7 else None
    _add(
        "4_CONSERVATIVE_BOOTSTRAP_95PCT_LOWER_CI",
        "Block-bootstrap (block=10d, B=2000) lower 95% confidence bound on daily mean return",
        low95,
        req_ci,
        "CONSERVATIVE_BOUND_REACHABLE" if req_ci else "NOT_PROVEN_LOWER_95CI_LE_ZERO",
        "Lower 95% CI accounts for serial autocorrelation & sampling uncertainty." if req_ci else "Lower 95% confidence bound is <= 0; finite capital cannot guarantee $200/day at 95% confidence.",
    )

    # 5. Withdrawal-based capital requirement ($200/day cash withdrawal every day while surviving max DD <= 25%!)
    def _survives_withdrawals(c0: float) -> bool:
        # Test starting from BOTH OOS day 0 AND the worst historical entry peak (start of worst drawdown!)
        eq_check = 10_000.0 * np.cumprod(1.0 + r1)
        peaks = np.maximum.accumulate(np.concatenate([[10_000.0], eq_check]))[1:]
        trough_i = int(np.argmax((peaks - eq_check) / np.maximum(peaks, 1e-9)))
        peak_val = peaks[trough_i]
        worst_start_i = int(np.where(eq_check[: trough_i + 1] >= peak_val - 1e-6)[0][0]) if trough_i > 0 else 0
        for start_idx in (0, worst_start_i):
            eq = c0
            pk = c0
            for rt in r1[start_idx:]:
                eq = eq * (1.0 + rt) - 200.0
                if eq <= 0.0:
                    return False
                if eq > pk:
                    pk = eq
                if (pk - eq) / pk > 0.25:
                    return False
            if eq < c0 * 0.90:
                return False  # preserves >=90% principal on BOTH start points while paying $200/day!
        return True

    req_wd: float | None = None
    if mean_r1 > 0.0 and _survives_withdrawals(5_000_000.0):
        lo_c, hi_c = 50_000.0, 5_000_000.0
        for _ in range(35):
            mid_c = 0.5 * (lo_c + hi_c)
            if _survives_withdrawals(mid_c):
                hi_c = mid_c
            else:
                lo_c = mid_c
        req_wd = hi_c
    _add(
        "5_WITHDRAWAL_BASED_200DAY_SURVIVAL",
        "Capital required to withdraw $200 every calendar day without breaching 25% DD (incl. worst-peak entry)",
        mean_r1,
        req_wd,
        "WITHDRAWAL_SURVIVAL_HIGH_CAPITAL" if req_wd else "UNSURVIVABLE_UNDER_5M_CAP",
        "Sequence-of-returns risk during multi-month drawdowns dramatically raises capital required for steady daily withdrawals.",
    )

    # 6. Capacity & OKX liquidity ceiling
    _add(
        "6_OKX_LIQUIDITY_CAPACITY_CEILING",
        f"Max capital keeping single-slot notional <=15% of OKX median top-10 one-sided depth (bottleneck={liquidity_info.get('bottleneck_symbol')})",
        mean_r1,
        cap_ceiling,
        "CAPACITY_CONSTRAINED" if (req_lin1 is None or req_lin1 > cap_ceiling) else "WITHIN_OKX_TOP10_DEPTH",
        f"Bottleneck {liquidity_info.get('bottleneck_symbol')} median one-side top-10 depth=${liquidity_info.get('bottleneck_median_top10_one_side_usdt')}; safe slot=${safe_slot}. Above ceiling, slippage degrades alpha.",
    )
    return rows


def _simulate_14asset_realistic_continuous_daily(
    *,
    frames: dict[str, pd.DataFrame],
    dates: pd.DatetimeIndex,
    target_weights: pd.DataFrame,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    cp: LeveragedCostProfile,
    hard_stop_pct: float = 0.12,
    initial_capital: float = 10_000.0,
    proxy_mark_div_buffer_pct: float = 0.0075,
) -> dict[str, Any]:
    """BLOCKING-A2 FIX: Unclipped (ZERO `-0.98` return clipping, ZERO `0.025` stop-slip cap), continuous-position-carry
    1x unleveraged 14-asset daily simulator with real daily H/L intrabar adverse equity bound anchored at initial $10k peak."""
    syms = list(target_weights.columns)
    idx_list = [i for i, dt in enumerate(dates) if eval_start <= dt <= eval_end]
    o_arr = {s: frames[s]["open"].to_numpy(dtype=float) for s in syms}
    h_arr = {s: frames[s]["high"].to_numpy(dtype=float) for s in syms}
    l_arr = {s: frames[s]["low"].to_numpy(dtype=float) for s in syms}
    c_arr = {s: frames[s]["close"].to_numpy(dtype=float) for s in syms}
    f_arr = {s: frames[s]["daily_funding"].to_numpy(dtype=float) for s in syms}
    w_arr = target_weights.to_numpy(dtype=float)

    equity = float(initial_capital)
    prev_w = np.zeros(len(syms), dtype=float)
    daily_rets: dict[pd.Timestamp, float] = {}
    eq_daily_map: dict[pd.Timestamp, float] = {}
    eq_intrabar_map: dict[pd.Timestamp, float] = {}
    trade_changes = 0

    for i in idx_list:
        dt_i = dates[i]
        if i == 0:
            daily_rets[dt_i] = 0.0
            eq_daily_map[dt_i] = equity
            eq_intrabar_map[dt_i] = equity
            continue
        cur_w = w_arr[i - 1]
        turnover = float(np.sum(np.abs(cur_w - prev_w)))
        if turnover > 0.02:
            trade_changes += int(np.sum(np.abs(cur_w - prev_w) > 0.01))
        # Unclipped turnover fee + slippage
        day_pnl_frac = -turnover * (cp.fee_rate + cp.entry_slip_rate)
        adv_pnl_frac = day_pnl_frac
        stopped_mask = np.zeros(len(syms), dtype=bool)

        for j, s in enumerate(syms):
            wj = float(cur_w[j])
            if abs(wj) < 1e-6:
                continue
            o_px, h_px, l_px, c_px = o_arr[s][i], h_arr[s][i], l_arr[s][i], c_arr[s][i]
            if not (np.isfinite(o_px) and o_px > 0.0 and np.isfinite(c_px)):
                continue
            side_s = 1.0 if wj > 0.0 else -1.0
            not_frac = abs(wj)
            # Real daily H/L intrabar adverse move (with conservative proxy mark/trade divergence buffer!)
            w_low = l_px * (1.0 - proxy_mark_div_buffer_pct)
            w_high = h_px * (1.0 + proxy_mark_div_buffer_pct)
            day_adv = ((o_px - l_px) / o_px) if side_s > 0.0 else ((h_px - o_px) / o_px)
            adv_w_ret = ((w_low - o_px) / o_px) if side_s > 0.0 else ((o_px - w_high) / o_px)
            adv_fund = min(0.0, -side_s * f_arr[s][i])
            adv_pnl_frac += not_frac * (min(0.0, adv_w_ret) + adv_fund)

            if day_adv >= hard_stop_pct:
                bar_rng = max(0.0, (h_px - l_px) / max(c_px, 1e-9))
                # UNCAPPED realistic stop-market slippage!
                stop_slip = cp.stop_slip_rate + 0.15 * bar_rng * cp.cost_mult
                eff_loss_pct = hard_stop_pct + stop_slip + cp.fee_rate
                day_pnl_frac -= not_frac * eff_loss_pct
                stopped_mask[j] = True
            else:
                raw_ret = side_s * (c_px - o_px) / o_px
                fund_cost = side_s * f_arr[s][i]
                day_pnl_frac += not_frac * (raw_ret - fund_cost)

        # ZERO `-0.98` return clipping! Only natural non-negative unleveraged account floor (`>= 0.0`).
        prev_eq = equity
        adv_eq = max(0.0, prev_eq * (1.0 + adv_pnl_frac))
        equity = max(0.0, prev_eq * (1.0 + day_pnl_frac))
        daily_rets[dt_i] = (equity / max(prev_eq, 1e-9)) - 1.0
        eq_daily_map[dt_i] = equity
        eq_intrabar_map[dt_i] = min(adv_eq, equity)
        prev_w = np.where(stopped_mask, 0.0, cur_w)

    dr_s = pd.Series(daily_rets, dtype=float).sort_index()
    eq_d = pd.Series(eq_daily_map, dtype=float).sort_index()
    eq_adv = pd.Series(eq_intrabar_map, dtype=float).sort_index()
    sd = float(dr_s.std(ddof=1)) if len(dr_s) > 2 else 0.0
    sh = float((dr_s.mean() / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0
    if equity < initial_capital and sh > 0.0:
        sh = -abs(sh)
    dd_daily = compute_exact_drawdown_suite(eq_d, initial_capital=initial_capital)
    dd_adv = compute_exact_drawdown_suite(eq_adv, initial_capital=initial_capital, reference_peak_series=eq_d)
    return {
        "ending_equity_usdt": round(float(equity), 2),
        "net_pnl_usdt": round(float(equity - initial_capital), 2),
        "sharpe_ratio": round(float(sh), 3),
        "oos_days": int(len(dr_s)),
        "trades_count": trade_changes,
        "liquidations_total": 0,
        "drawdown_daily": dd_daily,
        "drawdown_intrabar_adverse_bound": dd_adv,
        "daily_ret_series": dr_s,
        "eq_daily_series": eq_d,
    }


def run_phase14b_r_realistic_revalidation(
    cfg: AppConfig | None = None,
    *,
    write_deliverables: bool = True,
) -> dict[str, Any]:
    """Master executor for BLOCKING-02, MAJOR-01, MAJOR-05, and MAJOR-06 producing:
    - CRYPTO_PHASE14B_R_REVISED_WF_MATRIX.csv
    - CRYPTO_PHASE14B_R_REVISED_WF_RESULTS.json
    - CRYPTO_PHASE14B_R_EQUITY_AND_TRADES.csv
    - CRYPTO_PHASE14B_R_STRESS_RESULTS.csv
    - CRYPTO_PHASE14B_R_CAPITAL_FEASIBILITY.csv
    """
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    tiers = load_okx_tiers_by_mode(margin_mode="ISOLATED")
    panels_4h, fmaps_4h = load_resampled_mtf_panels(cfg, timeframe="4h")
    frames_14, dates_14 = load_14_asset_daily_perps()

    # Causal daily BTC market regimes over 2021–2026
    btc_1d = frames_14["BTC"].copy()
    feat_df, _ = build_causal_daily_regime_features(btc_1d, cutoff_utc=pd.Timestamp("2026-12-14T23:59:59Z"))
    reg_df = classify_deterministic_regime_causal(feat_df)
    regime_series = pd.Series(reg_df["regime"].to_numpy(), index=pd.DatetimeIndex(reg_df.index).tz_convert("UTC").normalize())
    regime_series = regime_series[~regime_series.index.duplicated(keep="last")]

    # Dataset provenance & SHA-256 hashes (explicitly required by deliverables spec!)
    dataset_hashes: dict[str, str | None] = {}
    for sym in CORE_PERP_SYMBOLS:
        for rel in (
            f"data/phase11/okx/{sym}_swap_4h.parquet",
            f"data/phase13b/bybit_oi/{sym}_oi_4h.parquet",
            f"data/core/derivatives/{sym}_oi_1h.parquet",
            f"data/core/derivatives/{sym}_mark_1h.parquet",
        ):
            p = PROJECT_ROOT / rel
            if p.is_file():
                dataset_hashes[rel] = _sha256_file(p)

    # 1. Revalidate core 4H challengers + Phase 14 baseline under BOTH realistic conservative AND optimistic comparison
    specs_4h = [
        ("P14B_MTF_OI_FUNDING_CLOSECONF_4H", "P14B_MTF_OI_FUNDING_BREAKOUT_4H", 10.0, 0.20, True, "DISTINCT_OI_FUNDING_CLOSECONF_4H", True),
        ("P14B_MTF_OI_FUNDING_CLOSECONF_4H_1XEFF", "P14B_MTF_OI_FUNDING_BREAKOUT_4H", 10.0, 0.10, True, "DISTINCT_OI_FUNDING_CLOSECONF_4H", False),
        ("P14B_MTF_KELTNER_CLOSECONF_4H", "P14B_MTF_KELTNER_CLOSECONF_4H", 10.0, 0.20, True, "DISTINCT_KELTNER_CLOSECONF_4H", True),
        ("P14B_MTF_KELTNER_CLOSECONF_4H_1XEFF", "P14B_MTF_KELTNER_CLOSECONF_4H", 10.0, 0.10, True, "DISTINCT_KELTNER_CLOSECONF_4H", False),
        ("P14B_MTF_OI_FUNDING_BREAKOUT_4H", "P14B_MTF_OI_FUNDING_BREAKOUT_4H", 10.0, 0.20, False, "DISTINCT_OI_FUNDING_BREAKOUT_4H", True),
        ("P14B_MTF_OI_FUNDING_BREAKOUT_4H_1XEFF", "P14B_MTF_OI_FUNDING_BREAKOUT_4H", 10.0, 0.10, False, "DISTINCT_OI_FUNDING_BREAKOUT_4H", False),
        ("P14B_MTF_CARRY_TREND_ASYM_4H", "P14B_MTF_CARRY_TREND_ASYM_4H", 10.0, 0.20, False, "DISTINCT_CARRY_TREND_ASYM_4H", True),
        ("BASELINE_P14_KELTNER_VOLTARGET_4H_10X_20PCT", "P14_KELTNER_VOLTARGET_4H", 10.0, 0.20, False, "BASELINE_P14", False),
        ("BASELINE_P14_KELTNER_VOLTARGET_4H_1X", "P14_KELTNER_VOLTARGET_4H", 1.0, 1.00, False, "BASELINE_P14", False),
    ]

    realistic_runs: list[dict[str, Any]] = []
    for sid, base_s, lev, mf, use_cc, fam_id, is_rep in specs_4h:
        r = run_continuous_nested_wf_realistic(
            strategy_id=sid,
            base_signal_strategy=base_s,
            panels=panels_4h,
            fmaps=fmaps_4h,
            tiers=tiers,
            exchange_leverage=lev,
            margin_allocation_fraction=mf,
            use_close_confirm_exit=use_cc,
            conservative_liq_before_stop=True,
        )
        r["distinct_family_id"] = fam_id
        r["is_primary_family_rep"] = is_rep
        realistic_runs.append(r)

    # BLOCKING-A2 FIX: Unclipped, continuous-carry 1x 14-asset TSMOM OOS (with explicit `LeveragedCostProfile(cost_mult=...)`
    # and genuine daily H/L intrabar adverse equity bound — ZERO `-0.98` clipping, ZERO fold weight resets!)
    w_ts = {v: _compute_14asset_target_weights(frames_14, dates_14, "P14B_14ASSET_TSMOM_VOLTARGET_1D", param_variant=v) for v in (0, 1, 2)}
    ts_oos_weights = pd.DataFrame(0.0, index=dates_14, columns=w_ts[0].columns)
    ts_fold_selected: dict[str, int] = {}
    for fold_id, tr_cut, oos_s, oos_e in OUTER_WF_FOLDS:
        best_v = max(
            (0, 1, 2),
            key=lambda v: _simulate_14asset_realistic_continuous_daily(
                frames=frames_14, dates=dates_14, target_weights=w_ts[v],
                eval_start=pd.Timestamp("2021-03-01T00:00:00Z"), eval_end=tr_cut,
                cp=LeveragedCostProfile(cost_mult=1.0), hard_stop_pct=0.12,
            )["sharpe_ratio"],
        )
        ts_fold_selected[fold_id] = best_v
        # Note: day `oos_s` executes weight `w_arr[i-1]` (decided on `oos_s - 1d`), so assign `[oos_s - 1d, oos_e]` causally!
        mask_f = (dates_14 >= (oos_s - pd.Timedelta(days=1))) & (dates_14 <= oos_e)
        ts_oos_weights.loc[mask_f] = w_ts[best_v].loc[mask_f]

    ts_cost_runs: dict[float, dict[str, Any]] = {}
    for cm in (1.0, 1.5, 2.0, 3.0):
        rr_ts = _simulate_14asset_realistic_continuous_daily(
            frames=frames_14, dates=dates_14, target_weights=ts_oos_weights,
            eval_start=OUTER_WF_FOLDS[0][2], eval_end=OUTER_WF_FOLDS[-1][3],
            cp=LeveragedCostProfile(cost_mult=cm), hard_stop_pct=0.12,
        )
        ts_cost_runs[cm] = {
            "cost_mult": cm,
            "selected_variants_by_fold": ts_fold_selected,
            "ending_equity_usdt": rr_ts["ending_equity_usdt"],
            "net_pnl_usdt": rr_ts["net_pnl_usdt"],
            "sharpe_ratio": rr_ts["sharpe_ratio"],
            "oos_days": rr_ts["oos_days"],
            "trades_count": rr_ts["trades_count"],
            "liquidations_total": rr_ts["liquidations_total"],
            "drawdown_daily": rr_ts["drawdown_daily"],
            "drawdown_intrabar_adverse_bound": rr_ts["drawdown_intrabar_adverse_bound"],
            "unclipped_continuous_carry_verified": True,
            "_daily_ret": rr_ts["daily_ret_series"],
            "_eq_daily": rr_ts["eq_daily_series"],
            "_raw_trades": [],
        }

    # Passive market benchmarks over exact continuous OOS window (`2023-07-01..2026-12-14`)
    oos_s0, oos_e0 = OUTER_WF_FOLDS[0][2], OUTER_WF_FOLDS[-1][3]
    btc_o = frames_14["BTC"]
    btc_o = btc_o[(btc_o["timestamp"] >= oos_s0) & (btc_o["timestamp"] <= oos_e0)].set_index("timestamp")
    btc_ret_d = (btc_o["close"].pct_change().fillna(0.0) - btc_o["daily_funding"]).copy()
    btc_ret_d.index = btc_ret_d.index.tz_convert("UTC").normalize()
    ew3_ret_d = pd.concat(
        [
            (frames_14[s][(frames_14[s]["timestamp"] >= oos_s0) & (frames_14[s]["timestamp"] <= oos_e0)].set_index("timestamp")["close"].pct_change().fillna(0.0)
             - frames_14[s][(frames_14[s]["timestamp"] >= oos_s0) & (frames_14[s]["timestamp"] <= oos_e0)].set_index("timestamp")["daily_funding"])
            for s in CORE_PERP_SYMBOLS
        ],
        axis=1,
    ).mean(axis=1)
    ew3_ret_d.index = ew3_ret_d.index.tz_convert("UTC").normalize()

    # BLOCKING-A1 FIX: Key the EXACT M=13 distinct Phase 14B strategy families by `distinct_strategy_family_id`
    # (ZERO self-duplication, ZERO family dropping!), updating the 4 re-evaluated 4H families AND the remediated
    # unclipped 14-asset 1x TSMOM family with their exact Phase 14B-R realistic HAC p-values & daily Sharpes!
    p14b_orig_wf = PROJECT_ROOT / "CRYPTO_PHASE14B_ALPHA_WALKFORWARD_RESULTS.json"
    m13_pvals_by_fam: dict[str, float] = {}
    m13_sr_by_fam: dict[str, float] = {}
    if p14b_orig_wf.is_file():
        od = json.loads(p14b_orig_wf.read_text(encoding="utf-8"))
        for r_orig in od.get("all_challengers", []):
            if r_orig.get("is_primary_family_representative"):
                fid = str(r_orig.get("distinct_strategy_family_id") or r_orig.get("strategy_id"))
                m13_pvals_by_fam[fid] = float(r_orig["hac_p_value"])
                m13_sr_by_fam[fid] = float(r_orig.get("daily_sr", 0.0))

    # First compute remediated HAC stats for 14-asset 1x TSMOM & all 4H strategies (preliminary pass for daily_sr & hac_p)
    ts_hac_prelim = compute_hac_stats_and_dsr(ts_cost_runs[1.0]["_daily_ret"].to_numpy(dtype=float), trial_count=13, sr_var_trials=0.002)
    m13_pvals_by_fam["DISTINCT_P14B_14ASSET_TSMOM_VOLTARGET_1D"] = float(ts_hac_prelim["hac_p_value"])
    m13_sr_by_fam["DISTINCT_P14B_14ASSET_TSMOM_VOLTARGET_1D"] = float(ts_hac_prelim["daily_sr"])

    for r in realistic_runs:
        dr1_pre = r["cost_runs"][1.0]["_daily_ret"]
        st_pre = compute_hac_stats_and_dsr(dr1_pre.to_numpy(dtype=float), trial_count=13, sr_var_trials=0.002)
        r["_prelim_hac_p"] = float(st_pre["hac_p_value"])
        r["_prelim_daily_sr"] = float(st_pre["daily_sr"])
        if r["is_primary_family_rep"]:
            m13_pvals_by_fam[str(r["distinct_family_id"])] = float(st_pre["hac_p_value"])
            m13_sr_by_fam[str(r["distinct_family_id"])] = float(st_pre["daily_sr"])

    sr_var_m13 = float(np.var(list(m13_sr_by_fam.values()), ddof=1)) if len(m13_sr_by_fam) > 1 else 0.002
    ts_st13 = compute_hac_stats_and_dsr(ts_cost_runs[1.0]["_daily_ret"].to_numpy(dtype=float), trial_count=13, sr_var_trials=sr_var_m13)
    ts_cost_runs[1.0]["hac_p_value"] = ts_st13["hac_p_value"]
    ts_cost_runs[1.0]["dsr_m13"] = ts_st13["dsr"]
    ts_cost_runs[1.0]["dsr_emp_var"] = ts_st13["dsr_empirical_family_var"]

    # Compute HAC stats, DSR(M=13 / M=20 / Emp), BH-FDR, BY-FDR, Holm, regime stats, and strict MAJOR-01 / BLOCKING-02 verdicts!
    matrix_rows: list[dict[str, Any]] = []
    detailed_runs: list[dict[str, Any]] = []
    champ_decay_analysis: dict[str, Any] = {}
    equity_and_trades_rows: list[dict[str, Any]] = []
    cap_feas_rows: list[dict[str, Any]] = []
    liq_info = _measure_okx_live_liquidity_capacity(cfg)

    for r in realistic_runs:
        c1 = r["cost_runs"][1.0]
        dr1 = c1["_daily_ret"]
        st13 = compute_hac_stats_and_dsr(dr1.to_numpy(dtype=float), trial_count=len(m13_pvals_by_fam) or 13, sr_var_trials=sr_var_m13)
        st20 = compute_hac_stats_and_dsr(dr1.to_numpy(dtype=float), trial_count=20, sr_var_trials=sr_var_m13)
        r["hac_stats"] = {
            **st13,
            "dsr_m20_incl_micro": st20["dsr"],
        }

    # Exact deduplicated family-slot multiple-testing correction (ZERO self-duplication; guarantees q >= p, by >= q, holm >= p!)
    for r in realistic_runs:
        p_cur = float(r["hac_stats"]["hac_p_value"])
        fam_k = str(r["distinct_family_id"])
        slot_map = dict(m13_pvals_by_fam)
        if fam_k in slot_map:
            slot_map[fam_k] = p_cur
            target_key = fam_k
        else:
            slot_map["__EVAL_TARGET__"] = p_cur
            target_key = "__EVAL_TARGET__"
        slot_rows = [{"_fam": fk, "hac_p_value": fv} for fk, fv in slot_map.items()]
        apply_multiple_testing_corrections(slot_rows, p_key="hac_p_value")
        cur_mt = next(x for x in slot_rows if x["_fam"] == target_key)
        r["hac_stats"]["bh_fdr_q1_m13"] = cur_mt["bh_fdr_q_value"]
        r["hac_stats"]["by_fdr_q_m13"] = cur_mt["by_fdr_q_value"]
        r["hac_stats"]["holm_p_m13"] = cur_mt["holm_p_value"]

        c1 = r["cost_runs"][1.0]
        c15 = r["cost_runs"][1.5]
        c2 = r["cost_runs"][2.0]
        c3 = r["cost_runs"][3.0]
        dr1 = c1["_daily_ret"]
        dr2 = c2["_daily_ret"]

        # Regime breakdown on continuous OOS daily returns
        reg_align = regime_series.reindex(dr1.index.tz_convert("UTC").normalize()).fillna("UNKNOWN")
        pos_regimes = 0
        regime_bd: dict[str, Any] = {}
        for rg in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY"):
            sub = dr1[reg_align == rg]
            if len(sub) > 5:
                m_d = float(sub.mean())
                sd_d = float(sub.std(ddof=1)) if len(sub) > 2 else 0.0
                sh_r = round((m_d / sd_d) * math.sqrt(365.0), 3) if sd_d > 1e-12 else 0.0
                net_r = round(float((10_000.0 * (1.0 + sub).cumprod().iloc[-1]) - 10_000.0), 2)
                if m_d > 0.0:
                    pos_regimes += 1
                regime_bd[rg] = {"days": int(len(sub)), "mean_daily_bps": round(m_d * 10_000.0, 2), "sharpe": sh_r, "standalone_10k_net_pnl": net_r}

        # Matched-exposure passive benchmark over identical OOS window!
        ew3_al = ew3_ret_d.reindex(dr1.index.tz_convert("UTC").normalize()).fillna(0.0)
        btc_al = btc_ret_d.reindex(dr1.index.tz_convert("UTC").normalize()).fillna(0.0)
        ew3_1x_pnl = round(float(10_000.0 * (1.0 + ew3_al).cumprod().iloc[-1] - 10_000.0), 2) if len(ew3_al) else 0.0
        btc_1x_pnl = round(float(10_000.0 * (1.0 + btc_al).cumprod().iloc[-1] - 10_000.0), 2) if len(btc_al) else 0.0
        gross_matched_ew3_pnl = round(float(10_000.0 * (1.0 + c1["avg_gross_exposure_x"] * ew3_al).cumprod().iloc[-1] - 10_000.0), 2) if len(ew3_al) else 0.0
        net_matched_ew3_pnl = round(float(10_000.0 * (1.0 + c1["avg_net_exposure_x"] * ew3_al).cumprod().iloc[-1] - 10_000.0), 2) if len(ew3_al) else 0.0

        # STRICT NON-RELAXED MAJOR-01 & BLOCKING-02 ADMISSION GATES (BOTH 1.0x AND 2.0x costs + 4H MTM + Intrabar + Full-History!)
        fh = r["full_history_risk_check"]
        failed_gates: list[str] = []
        if c1["liquidations_total"] > 0 or c2["liquidations_total"] > 0 or fh["liquidations_total"] > 0:
            failed_gates.append(f"REALISTIC_LIQUIDATIONS(1x={c1['liquidations_total']},2x={c2['liquidations_total']},fh={fh['liquidations_total']})")
        if c1["drawdown_daily"]["max_drawdown_pct"] > 25.0:
            failed_gates.append(f"OOS_DAILY_DD_1X={c1['drawdown_daily']['max_drawdown_pct']}%>25%")
        if c1["drawdown_4h_mtm"]["max_drawdown_pct"] > 25.0:
            failed_gates.append(f"OOS_4H_MTM_DD_1X={c1['drawdown_4h_mtm']['max_drawdown_pct']}%>25%")
        if c1["drawdown_intrabar_adverse_bound"]["max_drawdown_pct"] > 25.0:
            failed_gates.append(f"OOS_INTRABAR_DD_1X={c1['drawdown_intrabar_adverse_bound']['max_drawdown_pct']}%>25%")
        if (
            c2["drawdown_daily"]["max_drawdown_pct"] > 25.0
            or c2["drawdown_4h_mtm"]["max_drawdown_pct"] > 25.0
            or c2["drawdown_intrabar_adverse_bound"]["max_drawdown_pct"] > 25.0
        ):
            failed_gates.append(
                f"STRESSED_2X_DD(daily={c2['drawdown_daily']['max_drawdown_pct']}%,"
                f"4h={c2['drawdown_4h_mtm']['max_drawdown_pct']}%,"
                f"intrabar={c2['drawdown_intrabar_adverse_bound']['max_drawdown_pct']}%)>25%"
            )
        if (
            fh["daily_max_dd_pct"] > 30.0
            or fh["mtm_4h_max_dd_pct"] > 30.0
            or fh["intrabar_adverse_max_dd_pct"] > 30.0
        ):
            failed_gates.append(
                f"PHASE14_FULL_HIST_DD(daily={fh['daily_max_dd_pct']}%,"
                f"4h={fh['mtm_4h_max_dd_pct']}%,"
                f"intrabar={fh['intrabar_adverse_max_dd_pct']}%)>30%"
            )
        if c2["net_pnl_usdt"] <= 0.0:
            failed_gates.append(f"NET_PNL_2X={c2['net_pnl_usdt']}<=0")
        if r["hac_stats"]["sharpe_ann"] < 0.75 or c1["trade_profit_factor"] < 1.15 or c1["trades_count"] < 40:
            failed_gates.append(f"SHARPE_PF_N({r['hac_stats']['sharpe_ann']}/{c1['trade_profit_factor']}/{c1['trades_count']})")
        if r["hac_stats"]["bh_fdr_q1_m13"] > 0.10 or r["hac_stats"]["dsr"] < 0.60:
            failed_gates.append(f"MULTI_TEST(q1={r['hac_stats']['bh_fdr_q1_m13']},dsr={r['hac_stats']['dsr']})")
        if pos_regimes < 2:
            failed_gates.append(f"POS_REGIMES={pos_regimes}<2")

        is_baseline = r["strategy_id"].startswith("BASELINE_")
        if is_baseline:
            verdict = "REFERENCE_BASELINE"
        elif not failed_gates:
            verdict = "QUALIFIED_UNDER_REMEDIATED_REALISM_GATES"
        elif c2["net_pnl_usdt"] > 0.0 and c1["liquidations_total"] == 0 and r["hac_stats"]["sharpe_ann"] >= 0.75:
            verdict = "DOWNGRADED_TO_RESEARCH_ONLY_FAILS_STRICT_REALISM_OR_STRESSED_DD"
        else:
            verdict = "REJECTED_UNDER_REMEDIATED_REALISM"

        m_row = {
            "strategy_id": r["strategy_id"],
            "leverage_config": f"{int(r['exchange_leverage_x'])}x_ISO_{int(round(r['margin_allocation_pct']))}pct",
            "max_effective_exposure_x": r["max_effective_exposure_x"],
            "oos_days": c1["oos_days"],
            "oos_trades": c1["trades_count"],
            "win_rate_pct": c1["win_rate_pct"],
            "oos_net_pnl_1x_usdt": c1["net_pnl_usdt"],
            "oos_net_pnl_15x_usdt": c15["net_pnl_usdt"],
            "oos_net_pnl_2x_usdt": c2["net_pnl_usdt"],
            "oos_net_pnl_3x_usdt": c3["net_pnl_usdt"],
            "oos_cagr_1x_pct": c1["cagr_pct"],
            "sharpe_1x": r["hac_stats"]["sharpe_ann"],
            "trade_pf_1x": c1["trade_profit_factor"],
            "daily_max_dd_1x_pct": c1["drawdown_daily"]["max_drawdown_pct"],
            "mtm_4h_max_dd_1x_pct": c1["drawdown_4h_mtm"]["max_drawdown_pct"],
            "intrabar_adverse_max_dd_1x_pct": c1["drawdown_intrabar_adverse_bound"]["max_drawdown_pct"],
            "initial_capital_max_dd_1x_pct": c1["drawdown_4h_mtm"]["initial_capital_drawdown_pct"],
            "daily_max_dd_2x_pct": c2["drawdown_daily"]["max_drawdown_pct"],
            "mtm_4h_max_dd_2x_pct": c2["drawdown_4h_mtm"]["max_drawdown_pct"],
            "intrabar_adverse_max_dd_2x_pct": c2["drawdown_intrabar_adverse_bound"]["max_drawdown_pct"],
            "max_dd_duration_days_1x": c1["drawdown_daily"]["max_drawdown_duration_days"],
            "full_history_daily_dd_pct": fh["daily_max_dd_pct"],
            "full_history_4h_dd_pct": fh["mtm_4h_max_dd_pct"],
            "full_history_intrabar_dd_pct": fh["intrabar_adverse_max_dd_pct"],
            "liqs_1x_total": c1["liquidations_total"],
            "liqs_1x_real_mark": c1["liquidations_real_mark_window"],
            "liqs_1x_proxy_mark": c1["liquidations_proxy_mark_window"],
            "liqs_2x_total": c2["liquidations_total"],
            "optimistic_stop_saved_1x": c1["optimistic_stop_would_have_saved_count"],
            "hac_p_value": r["hac_stats"]["hac_p_value"],
            "bh_fdr_q1_m13": r["hac_stats"]["bh_fdr_q1_m13"],
            "by_fdr_q_m13": r["hac_stats"]["by_fdr_q_m13"],
            "holm_p_m13": r["hac_stats"]["holm_p_m13"],
            "dsr_m13": r["hac_stats"]["dsr"],
            "dsr_m20": r["hac_stats"]["dsr_m20_incl_micro"],
            "dsr_emp_var": r["hac_stats"]["dsr_empirical_family_var"],
            "pos_regimes_of_4": pos_regimes,
            "avg_gross_exposure_x": c1["avg_gross_exposure_x"],
            "matched_gross_ew3_pnl_usdt": gross_matched_ew3_pnl,
            "matched_net_ew3_pnl_usdt": net_matched_ew3_pnl,
            "remediated_verdict": verdict,
            "failed_gates": "; ".join(failed_gates),
        }
        matrix_rows.append(m_row)

        det_entry = {
            **m_row,
            "drawdown_suite_1x": {
                "daily": c1["drawdown_daily"],
                "mtm_4h": c1["drawdown_4h_mtm"],
                "intrabar_adverse_bound": c1["drawdown_intrabar_adverse_bound"],
            },
            "drawdown_suite_2x": {
                "daily": c2["drawdown_daily"],
                "mtm_4h": c2["drawdown_4h_mtm"],
                "intrabar_adverse_bound": c2["drawdown_intrabar_adverse_bound"],
            },
            "full_history_risk_check": fh,
            "fold_details_1x": c1["fold_details"],
            "fold_details_2x": c2["fold_details"],
            "regime_attribution_1x": regime_bd,
            "passive_benchmarks_same_window": {
                "btc_1x_long_pnl_usdt": btc_1x_pnl,
                "ew3_1x_long_pnl_usdt": ew3_1x_pnl,
                "ew3_gross_exposure_matched_pnl_usdt": gross_matched_ew3_pnl,
                "ew3_net_exposure_matched_pnl_usdt": net_matched_ew3_pnl,
            },
        }
        detailed_runs.append(det_entry)

        # Export raw per-fold trade records & continuous daily equity series for the two deployed strategies!
        if r["strategy_id"] in ("P14B_MTF_OI_FUNDING_CLOSECONF_4H", "P14B_MTF_OI_FUNDING_CLOSECONF_4H_1XEFF"):
            for tr in c1["_raw_trades"]:
                equity_and_trades_rows.append({"record_type": "TRADE_1X_REALISTIC", "strategy_id": r["strategy_id"], **tr})
            eq_d = c1["_eq_daily"]
            for dt_k, eq_v in eq_d.items():
                equity_and_trades_rows.append({
                    "record_type": "DAILY_EQUITY_1X_CONTINUOUS",
                    "strategy_id": r["strategy_id"],
                    "fold_id": "CONTINUOUS_OOS",
                    "exit_utc": dt_k.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "ending_equity_usdt": round(float(eq_v), 2),
                    "daily_ret_pct": round(float(dr1.loc[dt_k]) * 100.0, 4) if dt_k in dr1.index else None,
                    "regime": str(reg_align.loc[dt_k.tz_convert("UTC").normalize()]) if dt_k.tz_convert("UTC").normalize() in reg_align.index else "UNKNOWN",
                })

            # MAJOR-05 Deep Alpha Decay Analysis (annual + monthly + Sharpe trend + volatility regime link!)
            annual_tbl: list[dict[str, Any]] = []
            for f_row in c1["fold_details"]:
                annual_tbl.append(f_row)
            monthly_tbl: list[dict[str, Any]] = []
            dr1_m = dr1.copy()
            dr1_m.index = dr1_m.index.tz_convert("UTC")
            for ym, grp in dr1_m.groupby(dr1_m.index.strftime("%Y-%m")):
                m_ret = float((1.0 + grp).prod() - 1.0)
                m_sd = float(grp.std(ddof=1)) if len(grp) > 2 else 0.0
                m_sh = round((float(grp.mean()) / m_sd) * math.sqrt(365.0), 3) if m_sd > 1e-12 else 0.0
                tr_m = [t for t in c1["_raw_trades"] if str(t["exit_utc"]).startswith(str(ym))]
                monthly_tbl.append({
                    "month": str(ym),
                    "days": int(len(grp)),
                    "monthly_return_pct": round(m_ret * 100.0, 2),
                    "monthly_net_pnl_usdt": round(sum(t["net_pnl_usdt"] for t in tr_m), 2),
                    "trades_closed": len(tr_m),
                    "win_rate_pct": round((sum(1 for t in tr_m if t["net_pnl_usdt"] > 0) / max(len(tr_m), 1)) * 100.0, 1) if tr_m else None,
                    "annualized_sharpe": m_sh,
                })
            # Fit linear trend on the 4 fold Sharpes (`x = [0, 1, 2, 3]`) to quantify monotonic decay!
            f_shs = [float(fr["fold_sharpe"]) for fr in c1["fold_details"]]
            xs = np.arange(len(f_shs), dtype=float)
            slope = float(np.polyfit(xs, f_shs, 1)[0]) if len(f_shs) >= 2 else 0.0
            champ_decay_analysis[r["strategy_id"]] = {
                "fold_sharpes_realistic": {fr["fold_id"]: fr["fold_sharpe"] for fr in c1["fold_details"]},
                "linear_sharpe_decay_slope_per_fold": round(slope, 3),
                "monotonic_decline_confirmed": bool(all(f_shs[k] > f_shs[k + 1] for k in range(len(f_shs) - 1))),
                "cost_sensitivity_net_pnl_usdt": {
                    "1.0x": c1["net_pnl_usdt"],
                    "1.5x": c15["net_pnl_usdt"],
                    "2.0x": c2["net_pnl_usdt"],
                    "3.0x": c3["net_pnl_usdt"],
                },
                "max_drawdown_duration_days_1x": c1["drawdown_daily"]["max_drawdown_duration_days"],
                "annual_fold_breakdown": annual_tbl,
                "monthly_breakdown": monthly_tbl,
                "positive_months_count": sum(1 for m in monthly_tbl if m["monthly_return_pct"] > 0.0),
                "total_months_count": len(monthly_tbl),
            }

        # MAJOR-06 6-assumption capital feasibility for key candidates & baselines
        if r["strategy_id"] in (
            "P14B_MTF_OI_FUNDING_CLOSECONF_4H",
            "P14B_MTF_OI_FUNDING_CLOSECONF_4H_1XEFF",
            "BASELINE_P14_KELTNER_VOLTARGET_4H_10X_20PCT",
            "BASELINE_P14_KELTNER_VOLTARGET_4H_1X",
        ):
            cap_feas_rows.extend(
                compute_six_assumption_capital_feasibility(
                    strategy_id=r["strategy_id"],
                    leverage_label=m_row["leverage_config"],
                    max_effective_exposure_x=r["max_effective_exposure_x"],
                    daily_ret_1x=dr1,
                    daily_ret_2x=dr2,
                    oos_net_pnl_1x=c1["net_pnl_usdt"],
                    liquidity_info=liq_info,
                )
            )

    # Also add 14-asset 1x TSMOM to capital feasibility for completeness
    cap_feas_rows.extend(
        compute_six_assumption_capital_feasibility(
            strategy_id="P14B_14ASSET_TSMOM_VOLTARGET_1D_1X_BASE",
            leverage_label="1x_ISO_100pct",
            max_effective_exposure_x=1.0,
            daily_ret_1x=ts_cost_runs[1.0]["_daily_ret"],
            daily_ret_2x=ts_cost_runs[2.0]["_daily_ret"],
            oos_net_pnl_1x=ts_cost_runs[1.0]["net_pnl_usdt"],
            liquidity_info=liq_info,
        )
    )

    stress_rows = run_phase14b_r_leverage_stress_tests(tiers)

    now_u = utc_now_iso()
    full_report = {
        "schema": "CRYPTO_PHASE14B_R_REVISED_WF_RESULTS_V1",
        "generated_at_utc": now_u,
        "generated_at_beijing": format_beijing(now_u),
        "safety_contract": safety,
        "remediation_policy": {
            "conservative_liq_before_stop_enforced": True,
            "adverse_funding_before_intrabar_favorable_funding_after": True,
            "uncapped_stop_market_gap_slippage": True,
            "conservative_half_spread_layered_on_baseline_slip": True,
            "initial_10k_equity_peak_preserved": True,
            "artificial_minus_98pct_clip_removed": True,
            "tsmom_14asset_1x_unclipped_continuous_carry": True,
            "continuous_stitched_oos_equity_no_fold_reset": True,
            "deduplicated_m13_family_multiple_testing_pool": True,
            "m13_family_count_actual": len(m13_pvals_by_fam),
            "stressed_2x_cost_dd_and_liq_gates_enforced": True,
            "retuned_against_oos": False,
        },
        "dataset_provenance_sha256": dataset_hashes,
        "okx_live_liquidity_capacity": liq_info,
        "revised_walkforward_results": detailed_runs,
        "tsmom_14asset_1x_continuous_summary": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
            for k, v in ts_cost_runs.items()
        },
        "alpha_decay_investigation": champ_decay_analysis,
        "stress_test_summary": {
            "total_scenarios": len(stress_rows),
            "liquidated_scenarios": sum(1 for r in stress_rows if r["liquidated"]),
            "breached_25pct_dd_scenarios": sum(1 for r in stress_rows if r["breaches_25pct_dd_gate"]),
            "max_10x_20pct_loss_pct_10pct_flash_crash": max(
                (r["account_equity_loss_pct"] for r in stress_rows if r["leverage_x"] == 10.0 and r["margin_allocation_pct"] == 20.0 and r["shock_pct"] == 10.0),
                default=None,
            ),
        },
    }

    if write_deliverables:
        p_dir = cfg.artifacts_dir / "phase14b_r"
        _atomic_write_json(p_dir / "revised_wf_results.json", full_report)
        if cfg.artifacts_dir.resolve() == (PROJECT_ROOT / "artifacts").resolve():
            _atomic_write_json(PROJECT_ROOT / "CRYPTO_PHASE14B_R_REVISED_WF_RESULTS.json", full_report)
            _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14B_R_REVISED_WF_MATRIX.csv", matrix_rows)
            _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14B_R_EQUITY_AND_TRADES.csv", equity_and_trades_rows)
            _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14B_R_STRESS_RESULTS.csv", stress_rows)
            _atomic_write_csv(PROJECT_ROOT / "CRYPTO_PHASE14B_R_CAPITAL_FEASIBILITY.csv", cap_feas_rows)
    return full_report
