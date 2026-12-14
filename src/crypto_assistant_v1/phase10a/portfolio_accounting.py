"""Phase 10A Section 5: Capital-Constrained Portfolio Accounting for Overlapping V1 Prospective Signals.

Strictly read-only against `artifacts/paper/paper_ledger.db` and `data/phase9/microstructure_stream.db`.
Never modifies the original prospective ledger and never presents overlapping 15m-cadence 12h hypothetical
signals as independently executable 1x profits.

Reports three cleanly separated accounting layers:
1. `raw_overlapping_signal_ledger`: raw sum across all settled actionable V1 signals (hypothetical).
2. `full_stack_funded_overlapping_portfolio`: true 1x capital required if EVERY overlapping signal were
   simultaneously funded at 10,000 USDT notional (peak concurrent exposure, required capital, capital
   utilization, minute-by-minute mark-to-market max drawdown, and capital-constrained ROI).
3. `non_overlapping_portfolio_executable`: strict 1-position-per-symbol capital-constrained execution
   policy (30,000 USDT allocated 3-asset portfolio equity @ 1x = 10,000 USDT/symbol; skips overlapping
   signals while a symbol already has an open position until exact SL/TP/horizon-expiry exit).
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now
from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

DEFAULT_NOTIONAL_USDT = 10_000.0
DEFAULT_ALLOCATED_PORTFOLIO_EQUITY_USDT = 30_000.0
DEFAULT_ROUND_TRIP_FEE_RATE = 0.0010  # 5 bps entry + 5 bps exit taker


def _atomic_write_json_10a(path: Path, payload: Any) -> None:
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _load_1m_bars_for_mtm(
    cfg: AppConfig,
    symbols: list[str],
    ms_db_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load confirmed 1m swap bars read-only from microstructure_stream.db (plus core 1m fallback)."""
    target_ms = ms_db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db")
    bars: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        frames: list[pd.DataFrame] = []
        core_1m = cfg.data_dir / "core" / "ohlcv" / f"{sym}_swap_1m.parquet"
        if core_1m.is_file():
            try:
                dfc = pd.read_parquet(core_1m)
                dfc["timestamp"] = pd.to_datetime(dfc["timestamp"], utc=True)
                frames.append(dfc[["timestamp", "open", "high", "low", "close"]])
            except Exception:
                pass
        if target_ms.is_file():
            try:
                with sqlite3.connect(f"file:{target_ms}?mode=ro", uri=True, timeout=30.0) as conn:
                    dfl = pd.read_sql_query(
                        """
                        SELECT timestamp_utc AS timestamp, open, high, low, close
                        FROM ohlcv_live
                        WHERE symbol = ? AND market_type = 'swap' AND timeframe = '1m'
                        ORDER BY ts_ms ASC
                        """,
                        conn,
                        params=(sym,),
                    )
                if not dfl.empty:
                    dfl["timestamp"] = pd.to_datetime(dfl["timestamp"], utc=True)
                    frames.append(dfl)
            except Exception:
                pass
        if frames:
            comb = (
                pd.concat(frames, ignore_index=True)
                .drop_duplicates(subset=["timestamp"], keep="last")
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            comb["bar_close"] = comb["timestamp"] + pd.Timedelta(minutes=1)
            bars[sym] = comb
        else:
            bars[sym] = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "bar_close"])
    return bars


def _infer_exact_exit_timestamp(
    trade: dict[str, Any],
    bars_1m: pd.DataFrame,
    as_of_ts: pd.Timestamp,
) -> tuple[pd.Timestamp, bool]:
    """Reconstruct exact exit timestamp (for TP/SL hits scan 1m bars; for HORIZON_EXPIRED use resolve_after_utc)."""
    if not trade["is_settled"]:
        return as_of_ts, False

    resolve_ts = pd.Timestamp(to_utc(trade["resolve_after_utc"]))
    exit_reason = str(trade["exit_reason"] or "HORIZON_EXPIRED")
    if exit_reason == "HORIZON_EXPIRED" or bars_1m.empty:
        return resolve_ts, True

    frozen_ts = pd.Timestamp(to_utc(trade["frozen_at_utc"]))
    win = bars_1m[(bars_1m["timestamp"] >= frozen_ts.ceil("min")) & (bars_1m["bar_close"] <= resolve_ts)]
    sl_px = float(trade["invalidation_price"])
    tp_px = float(trade["take_profit_price"])
    side = str(trade["direction"])

    for r in win.itertuples(index=False):
        if side == "LONG":
            if float(r.low) <= sl_px:
                return pd.Timestamp(r.bar_close), True
            if float(r.high) >= tp_px:
                return pd.Timestamp(r.bar_close), True
        else:
            if float(r.high) >= sl_px:
                return pd.Timestamp(r.bar_close), True
            if float(r.low) <= tp_px:
                return pd.Timestamp(r.bar_close), True
    return resolve_ts, True


def _simulate_mtm_portfolio_metrics(
    trades: list[dict[str, Any]],
    bars_by_sym: dict[str, pd.DataFrame],
    as_of_ts: pd.Timestamp,
    notional_per_trade: float = DEFAULT_NOTIONAL_USDT,
    explicit_allocated_capital: float | None = None,
) -> dict[str, Any]:
    """Compute minute-by-minute concurrent exposure, required capital, utilization, MTM equity & drawdown."""
    if not trades:
        cap = float(explicit_allocated_capital or DEFAULT_ALLOCATED_PORTFOLIO_EQUITY_USDT)
        return {
            "trades_included": 0,
            "settled_trades": 0,
            "pending_trades": 0,
            "terminal_open_positions": 0,
            "peak_concurrent_positions": 0,
            "peak_concurrent_positions_by_symbol": {},
            "peak_concurrent_exposure_usdt": 0.0,
            "actual_required_simulated_capital_usdt": cap,
            "mean_concurrent_exposure_usdt": 0.0,
            "capital_utilization_pct": 0.0,
            "realized_net_pnl_usdt": 0.0,
            "open_unrealized_mtm_pnl_usdt": 0.0,
            "total_mtm_pnl_usdt": 0.0,
            "terminal_curve_mtm_pnl_usdt": 0.0,
            "mtm_max_drawdown_usdt": 0.0,
            "mtm_max_drawdown_pct": 0.0,
            "capital_constrained_realized_roi_pct": 0.0,
            "capital_constrained_mtm_roi_pct": 0.0,
            "timeline_minutes_evaluated": 0,
        }

    start_min = min(pd.Timestamp(to_utc(t["frozen_at_utc"])).floor("min") for t in trades)
    settled_exits = [t["actual_exit_ts"].ceil("min") for t in trades if t["is_settled"]]
    end_min = max([as_of_ts.floor("min")] + settled_exits)
    if end_min < start_min:
        end_min = start_min
    grid = pd.date_range(start_min, end_min, freq="1min", tz="UTC")
    n_t = len(grid)

    # Align 1m close price series per symbol onto the unified 1m grid via strictly causal ffill (NO .bfill() look-ahead!)
    # Also track each tick's source bar_close_ns so a pre-entry bar is NEVER forward-filled past entry_ts!
    close_series: dict[str, np.ndarray] = {}
    close_source_ns: dict[str, np.ndarray] = {}
    for sym in sorted({t["symbol"] for t in trades}):
        bdf = bars_by_sym.get(sym, pd.DataFrame())
        if not bdf.empty:
            s = bdf.set_index("bar_close")["close"].astype(float)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            aligned = s.reindex(grid, method="ffill")
            src_ns_s = pd.Series(s.index.asi8, index=s.index).reindex(grid, method="ffill")
            close_series[sym] = aligned.to_numpy(dtype=float)
            close_source_ns[sym] = src_ns_s.fillna(-1).to_numpy(dtype=np.int64)
        else:
            close_series[sym] = np.full(n_t, np.nan, dtype=float)
            close_source_ns[sym] = np.full(n_t, -1, dtype=np.int64)

    open_cnt_total = np.zeros(n_t, dtype=int)
    open_cnt_by_sym: dict[str, np.ndarray] = {s: np.zeros(n_t, dtype=int) for s in close_series}
    mtm_pnl_curve = np.zeros(n_t, dtype=float)

    grid_ns = grid.asi8
    open_unrl_now = 0.0
    for t in trades:
        sym = t["symbol"]
        side = t["direction"]
        entry_px = float(t["observed_price_okx"])
        rt_cost = float(t["rt_cost_rate"])
        half_cost_usdt = notional_per_trade * (0.5 * rt_cost)
        f_ts = pd.Timestamp(to_utc(t["frozen_at_utc"]))
        f_open_ns = f_ts.floor("min").value
        f_causal_bar_ns = f_ts.ceil("min").value

        if t["is_settled"]:
            ex_ns = t["actual_exit_ts"].ceil("min").value
            open_mask = (grid_ns >= f_open_ns) & (grid_ns < ex_ns)
        else:
            # Pending trades remain open & marked-to-market through the final grid tick (no end-of-grid cliff!)
            ex_ns = None
            open_mask = grid_ns >= f_open_ns

        open_cnt_total += open_mask.astype(int)
        open_cnt_by_sym[sym] += open_mask.astype(int)

        raw_px_arr = close_series[sym]
        src_ns_arr = close_source_ns[sym]
        # Strictly causal mark: never use a 1m bar that closed before entry_ts (even via ffill) or a future bfilled bar!
        px_arr = np.where((src_ns_arr >= f_causal_bar_ns) & np.isfinite(raw_px_arr), raw_px_arr, entry_px)
        if side == "LONG":
            unrl_ret = (px_arr - entry_px) / entry_px
        else:
            unrl_ret = (entry_px - px_arr) / entry_px

        # Deduct entry cost upon opening; upon settlement lock exact realized net_pnl_usdt
        trade_unrl_curve = notional_per_trade * unrl_ret - half_cost_usdt
        mtm_pnl_curve += np.where(open_mask, trade_unrl_curve, 0.0)
        if t["is_settled"] and ex_ns is not None:
            closed_mask = grid_ns >= ex_ns
            mtm_pnl_curve += np.where(closed_mask, float(t["net_pnl_usdt"]), 0.0)
        elif n_t > 0 and open_mask[-1]:
            open_unrl_now += float(trade_unrl_curve[-1])

    peak_pos = int(np.max(open_cnt_total)) if n_t > 0 else 0
    peak_by_sym = {s: int(np.max(arr)) for s, arr in open_cnt_by_sym.items()}
    peak_exposure = float(peak_pos * notional_per_trade)
    mean_exposure = float(np.mean(open_cnt_total) * notional_per_trade) if n_t > 0 else 0.0
    req_cap = float(explicit_allocated_capital) if explicit_allocated_capital is not None else max(peak_exposure, notional_per_trade)
    util_pct = (mean_exposure / req_cap * 100.0) if req_cap > 0 else 0.0

    settled_list = [t for t in trades if t["is_settled"]]
    realized_net = float(sum(t["net_pnl_usdt"] for t in settled_list))
    total_mtm_now = realized_net + open_unrl_now

    # True minute-by-minute mark-to-market equity & drawdown
    eq_curve = req_cap + mtm_pnl_curve
    peak_eq = np.maximum.accumulate(np.insert(eq_curve, 0, req_cap))[1:]
    dd_usdt_arr = peak_eq - eq_curve
    dd_pct_arr = (dd_usdt_arr / np.maximum(peak_eq, 1.0)) * 100.0
    mdd_usdt = float(np.max(dd_usdt_arr)) if len(dd_usdt_arr) > 0 else 0.0
    mdd_pct = float(np.max(dd_pct_arr)) if len(dd_pct_arr) > 0 else 0.0

    return {
        "trades_included": len(trades),
        "settled_trades": len(settled_list),
        "pending_trades": len(trades) - len(settled_list),
        "terminal_open_positions": int(open_cnt_total[-1]) if n_t > 0 else 0,
        "peak_concurrent_positions": peak_pos,
        "peak_concurrent_positions_by_symbol": peak_by_sym,
        "peak_concurrent_exposure_usdt": round(peak_exposure, 2),
        "actual_required_simulated_capital_usdt": round(req_cap, 2),
        "mean_concurrent_exposure_usdt": round(mean_exposure, 2),
        "capital_utilization_pct": round(util_pct, 2),
        "realized_net_pnl_usdt": round(realized_net, 2),
        "open_unrealized_mtm_pnl_usdt": round(open_unrl_now, 2),
        "total_mtm_pnl_usdt": round(total_mtm_now, 2),
        "terminal_curve_mtm_pnl_usdt": round(float(mtm_pnl_curve[-1]), 2) if n_t > 0 else 0.0,
        "mtm_max_drawdown_usdt": round(mdd_usdt, 2),
        "mtm_max_drawdown_pct": round(mdd_pct, 3),
        "capital_constrained_realized_roi_pct": round(realized_net / req_cap * 100.0, 3) if req_cap > 0 else 0.0,
        "capital_constrained_mtm_roi_pct": round(total_mtm_now / req_cap * 100.0, 3) if req_cap > 0 else 0.0,
        "timeline_minutes_evaluated": n_t,
    }


def _summarize_trade_list(trades: list[dict[str, Any]], notional_per_trade: float = DEFAULT_NOTIONAL_USDT) -> dict[str, Any]:
    settled = [t for t in trades if t["is_settled"]]
    n_s = len(settled)
    if n_s == 0:
        return {
            "total_signals": len(trades),
            "settled_trades": 0,
            "pending_trades": len(trades),
            "wins": 0,
            "win_rate_pct": None,
            "directional_accuracy_pct": None,
            "gross_pnl_usdt": 0.0,
            "fees_usdt": 0.0,
            "slippage_usdt": 0.0,
            "execution_cost_usdt": 0.0,
            "funding_pnl_usdt": 0.0,
            "net_pnl_usdt": 0.0,
            "turnover_notional_usdt": 0.0,
        }
    wins = sum(1 for t in settled if float(t["simulated_net_return"]) > 0.0)
    dir_ok = sum(int(t["directional_correct"]) for t in settled)
    gross = sum(float(t["gross_pnl_usdt"]) for t in settled)
    fees = sum(float(t["fees_usdt"]) for t in settled)
    slip = sum(float(t["slippage_usdt"]) for t in settled)
    fund = sum(float(t["funding_pnl_usdt"]) for t in settled)
    net = sum(float(t["net_pnl_usdt"]) for t in settled)
    return {
        "total_signals": len(trades),
        "settled_trades": n_s,
        "pending_trades": len(trades) - n_s,
        "wins": wins,
        "win_rate_pct": round(wins / n_s * 100.0, 2),
        "directional_accuracy_pct": round(dir_ok / n_s * 100.0, 2),
        "gross_pnl_usdt": round(gross, 2),
        "fees_usdt": round(fees, 2),
        "slippage_usdt": round(slip, 2),
        "execution_cost_usdt": round(fees + slip, 2),
        "funding_pnl_usdt": round(fund, 2),
        "net_pnl_usdt": round(net, 2),
        "turnover_notional_usdt": round(n_s * 2.0 * notional_per_trade, 2),
    }


def compute_v1_capital_constrained_accounting(
    cfg: AppConfig | None = None,
    as_of_utc: datetime | None = None,
    paper_db_path: Path | None = None,
    ms_db_path: Path | None = None,
    out_path: Path | None = None,
    notional_per_trade: float = DEFAULT_NOTIONAL_USDT,
    allocated_portfolio_equity: float = DEFAULT_ALLOCATED_PORTFOLIO_EQUITY_USDT,
) -> dict[str, Any]:
    """Compute capital-constrained portfolio accounting for V1 prospective trades without modifying ledgers."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = as_of_utc or utc_now()
    as_of_ts = pd.Timestamp(now_dt).tz_convert("UTC") if pd.Timestamp(now_dt).tzinfo else pd.Timestamp(now_dt, tz="UTC")
    now_iso = format_utc(now_dt)

    v1_db = assert_workspace_path(paper_db_path or (cfg.artifacts_dir / "paper" / "paper_ledger.db"))
    if not v1_db.is_file():
        return {"status": "MISSING_V1_LEDGER", "computed_at_utc": now_iso}

    # Load frozen model round-trip cost estimates (read-only)
    rt_costs: dict[tuple[str, str], float] = {}
    for sym in cfg.core_instruments:
        for h in ("15m", "4h", "12h"):
            mp = cfg.artifacts_dir / "models" / f"model_{sym}_{h}.joblib"
            if mp.is_file():
                try:
                    rt_costs[(sym, h)] = float(joblib.load(mp).get("round_trip_cost_est", 0.001406066))
                except Exception:
                    rt_costs[(sym, h)] = 0.001406066

    ann_excl_ids = HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a").load_excluded_prediction_ids()
    with sqlite3.connect(f"file:{v1_db}?mode=ro", uri=True, timeout=30.0) as conn:
        conn.row_factory = sqlite3.Row
        all_act_rows = conn.execute(
            """
            SELECT p.seq_id, p.prediction_id, p.model_version, p.frozen_at_utc, p.frozen_at_beijing, p.resolve_after_utc,
                   p.symbol, p.horizon, p.direction, p.observed_price_okx, p.invalidation_price, p.take_profit_price,
                   o.outcome_id, o.reconciled_at_utc, o.exit_price_okx, o.exit_reason,
                   o.simulated_gross_return, o.simulated_net_return, o.simulated_pnl_usdt_per_10k, o.directional_correct
            FROM predictions p
            LEFT JOIN outcomes o ON o.prediction_id = p.prediction_id
            WHERE p.direction IN ('LONG', 'SHORT')
            ORDER BY p.seq_id ASC
            """
        ).fetchall()
    rows = [
        r
        for r in all_act_rows
        if str(r["model_version"]) != "v1_test" and str(r["prediction_id"]) not in ann_excl_ids
    ]
    excluded_test_trades = len(all_act_rows) - len(rows)

    symbols = sorted({str(r["symbol"]) for r in rows}) or list(cfg.core_instruments.keys())
    bars_by_sym = _load_1m_bars_for_mtm(cfg, symbols, ms_db_path=ms_db_path)

    all_trades: list[dict[str, Any]] = []
    for r in rows:
        sym = str(r["symbol"])
        h = str(r["horizon"])
        rt_c = rt_costs.get((sym, h), 0.001406066)
        is_set = r["outcome_id"] is not None
        gross_r = float(r["simulated_gross_return"]) if is_set else 0.0
        net_r = float(r["simulated_net_return"]) if is_set else 0.0
        net_pnl = (float(r["simulated_pnl_usdt_per_10k"]) * (notional_per_trade / 10_000.0)) if is_set else 0.0
        fee_usdt = notional_per_trade * DEFAULT_ROUND_TRIP_FEE_RATE if is_set else 0.0
        slip_usdt = notional_per_trade * max(0.0, rt_c - DEFAULT_ROUND_TRIP_FEE_RATE) if is_set else 0.0
        fund_pnl = notional_per_trade * (net_r - (gross_r - rt_c)) if is_set else 0.0

        t_rec: dict[str, Any] = {
            "seq_id": int(r["seq_id"]),
            "prediction_id": str(r["prediction_id"]),
            "frozen_at_utc": str(r["frozen_at_utc"]),
            "frozen_at_beijing": str(r["frozen_at_beijing"]),
            "resolve_after_utc": str(r["resolve_after_utc"]),
            "symbol": sym,
            "horizon": h,
            "direction": str(r["direction"]),
            "observed_price_okx": float(r["observed_price_okx"]),
            "invalidation_price": float(r["invalidation_price"]),
            "take_profit_price": float(r["take_profit_price"]),
            "is_settled": is_set,
            "exit_reason": str(r["exit_reason"]) if is_set else None,
            "exit_price_okx": float(r["exit_price_okx"]) if is_set else None,
            "simulated_gross_return": gross_r,
            "simulated_net_return": net_r,
            "gross_pnl_usdt": round(notional_per_trade * gross_r, 4) if is_set else 0.0,
            "fees_usdt": round(fee_usdt, 4),
            "slippage_usdt": round(slip_usdt, 4),
            "funding_pnl_usdt": round(fund_pnl, 4),
            "net_pnl_usdt": round(net_pnl, 4),
            "directional_correct": int(r["directional_correct"]) if is_set else None,
            "rt_cost_rate": rt_c,
        }
        ex_ts, _ = _infer_exact_exit_timestamp(t_rec, bars_by_sym.get(sym, pd.DataFrame()), as_of_ts)
        t_rec["actual_exit_ts"] = ex_ts
        t_rec["actual_exit_utc"] = ex_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        all_trades.append(t_rec)

    # 1. Raw overlapping signal-level ledger summary (hypothetical)
    raw_summary = _summarize_trade_list(all_trades, notional_per_trade)
    raw_summary["warning"] = (
        "OVERLAPPING_HYPOTHETICAL_SIGNALS_ONLY: V1 freezes every 15 minutes on 12h horizons; "
        "do NOT interpret summed per-10k PnL as 1x portfolio-executable return."
    )

    # 2. Full-stack funded overlapping portfolio (exact capital required to fund EVERY overlapping signal @ 1x)
    full_stack_mtm = _simulate_mtm_portfolio_metrics(
        all_trades,
        bars_by_sym,
        as_of_ts,
        notional_per_trade=notional_per_trade,
        explicit_allocated_capital=None,
    )

    # 3. Strict non-overlapping portfolio-executable simulation (max 1 open position per symbol @ 10k, 30k portfolio)
    open_until_by_sym: dict[str, pd.Timestamp] = {}
    non_overlap_trades: list[dict[str, Any]] = []
    skipped_overlap_by_sym: dict[str, int] = {}

    for t in all_trades:
        sym = t["symbol"]
        f_ts = pd.Timestamp(to_utc(t["frozen_at_utc"]))
        prev_ex = open_until_by_sym.get(sym)
        if prev_ex is not None and f_ts < prev_ex:
            skipped_overlap_by_sym[sym] = skipped_overlap_by_sym.get(sym, 0) + 1
            continue
        non_overlap_trades.append(t)
        open_until_by_sym[sym] = t["actual_exit_ts"]

    non_ov_summary = _summarize_trade_list(non_overlap_trades, notional_per_trade)
    non_ov_mtm_30k = _simulate_mtm_portfolio_metrics(
        non_overlap_trades,
        bars_by_sym,
        as_of_ts,
        notional_per_trade=notional_per_trade,
        explicit_allocated_capital=allocated_portfolio_equity,
    )
    non_ov_mtm_peak = _simulate_mtm_portfolio_metrics(
        non_overlap_trades,
        bars_by_sym,
        as_of_ts,
        notional_per_trade=notional_per_trade,
        explicit_allocated_capital=None,
    )

    indep_by_sym: dict[str, int] = {}
    for t in non_overlap_trades:
        indep_by_sym[t["symbol"]] = indep_by_sym.get(t["symbol"], 0) + 1

    # Serialize clean trade list without pd.Timestamp objects
    accepted_serializable = [
        {k: v for k, v in t.items() if k != "actual_exit_ts"}
        for t in non_overlap_trades
    ]

    report = {
        "section": "PHASE_10A_SECTION_5_CAPITAL_CONSTRAINED_PORTFOLIO_ACCOUNTING",
        "computed_at_utc": now_iso,
        "computed_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "original_prospective_ledger_preserved_unmodified": True,
        "excluded_synthetic_test_trades_count": excluded_test_trades,
        "notional_per_signal_usdt": notional_per_trade,
        "allocated_3asset_portfolio_equity_usdt": allocated_portfolio_equity,
        "independent_signal_count_total": len(non_overlap_trades),
        "independent_signal_count_by_symbol": indep_by_sym,
        "skipped_overlapping_signals_total": sum(skipped_overlap_by_sym.values()),
        "skipped_overlapping_signals_by_symbol": skipped_overlap_by_sym,
        "overlap_inflation_factor": round(len(all_trades) / max(len(non_overlap_trades), 1), 2),
        "raw_overlapping_signal_ledger": raw_summary,
        "full_stack_funded_overlapping_portfolio": full_stack_mtm,
        "non_overlapping_portfolio_executable_30k": {
            "policy": "MAX_1_OPEN_POSITION_PER_SYMBOL_10K_NOTIONAL_30K_ALLOCATED_EQUITY_1X",
            "trade_performance": non_ov_summary,
            "portfolio_mtm_and_capital": non_ov_mtm_30k,
            "peak_deployed_capital_roi_pct": non_ov_mtm_peak["capital_constrained_realized_roi_pct"],
            "peak_deployed_capital_mtm_roi_pct": non_ov_mtm_peak["capital_constrained_mtm_roi_pct"],
            "accepted_independent_trades": accepted_serializable,
        },
        "profitability_verdict": "PROFITABILITY_NOT_PROVEN_INSUFFICIENT_INDEPENDENT_SIGNALS",
    }

    target_out = out_path or (cfg.artifacts_dir / "phase10a" / "v1_capital_constrained_accounting.json")
    _atomic_write_json_10a(target_out, report)
    return report
