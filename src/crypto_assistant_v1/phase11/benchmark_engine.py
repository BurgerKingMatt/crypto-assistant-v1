"""Phase 11 Standardized 10,000 USDT Profitability Benchmark, Robustness Validation, Regime & Cost Stress Engine.

Evaluates every strategy candidate under unified, realistic, zero-lookahead execution assumptions:
- Initial capital: 10,000 USDT
- Primary exposure: 1x (plus secondary hypothetical 2x / 3x where instrument rules permit)
- Strict separation of SPOT, PERPETUAL_FUTURES, and MARKET_NEUTRAL portfolios
- Explicit dual-leg capital allocation and isolated-margin liquidation checks (including 1x short perps,
  cross-exchange both-leg liquidations, and intrabar low checks on leveraged spot/perp baskets)
- WAL-safe observed OKX L2 spread/depth calibration from microstructure_stream.db (zero fabricated L2 history)
- Consistent half-open period slicing [start, end) anchored to confirmed closed bars (<= 2026-12-13 1D close)
- End-of-day UTC MTM alignment across all strategies for strictly causal market regime attribution
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.margin import (
    check_liquidation_triggered,
    compute_isolated_liquidation_price,
    load_okx_mmr_tiers,
    lookup_mmr,
)
from crypto_assistant_v1.phase9.challengers import (
    compute_block_bootstrap_p_value,
    compute_deflated_sharpe_ratio,
)
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract

CUTOFF_TS = pd.Timestamp("2026-12-14T00:00:00Z")
INITIAL_CAPITAL_USDT = 10_000.0
OKX_SPECS_PATH = PROJECT_ROOT / "data" / "core" / "specs" / "okx_instrument_specs.json"

# Half-open intervals [start, end) anchored on confirmed closed bars through 2026-12-14T00:00:00Z
PERIOD_WINDOWS: tuple[tuple[str, str | None, str], ...] = (
    ("2022", "2022-01-01T00:00:00Z", "2023-01-01T00:00:00Z"),
    ("2023", "2023-01-01T00:00:00Z", "2024-01-01T00:00:00Z"),
    ("2024", "2024-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
    ("2025", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
    ("2026_YTD", "2026-01-01T00:00:00Z", "2026-12-14T00:00:00Z"),
    ("LAST_365D", "2025-12-14T00:00:00Z", "2026-12-14T00:00:00Z"),
    ("LAST_180D", "2026-06-17T00:00:00Z", "2026-12-14T00:00:00Z"),
    ("LAST_90D", "2026-09-15T00:00:00Z", "2026-12-14T00:00:00Z"),
    ("LAST_30D", "2026-11-14T00:00:00Z", "2026-12-14T00:00:00Z"),
    ("FULL", None, "2026-12-14T00:00:00Z"),
)


@dataclass(frozen=True)
class ExecutionCostProfile:
    spot_taker_fee: float = 0.0010     # 10 bps OKX spot taker
    spot_maker_fee: float = 0.0008     # 8 bps OKX spot maker
    perp_taker_fee: float = 0.0005     # 5 bps OKX USDT-SWAP taker
    perp_maker_fee: float = 0.0002     # 2 bps OKX USDT-SWAP maker
    spot_half_spread: float = 0.00015  # 1.5 bps half-spread (L2 calibrated)
    perp_half_spread: float = 0.00010  # 1.0 bps half-spread (L2 calibrated)
    base_slippage: float = 0.0003      # 3.0 bps market impact / latency slippage for $10k clips
    cross_venue_rebalance_fee: float = 0.0004  # 4 bps amortized cross-exchange collateral rebalance cost
    cost_multiplier: float = 1.0

    def scaled(self, mult: float) -> "ExecutionCostProfile":
        return ExecutionCostProfile(
            spot_taker_fee=self.spot_taker_fee * mult,
            spot_maker_fee=self.spot_maker_fee * mult,
            perp_taker_fee=self.perp_taker_fee * mult,
            perp_maker_fee=self.perp_maker_fee * mult,
            spot_half_spread=self.spot_half_spread * mult,
            perp_half_spread=self.perp_half_spread * mult,
            base_slippage=self.base_slippage * mult,
            cross_venue_rebalance_fee=self.cross_venue_rebalance_fee * mult,
            cost_multiplier=mult,
        )


def _load_mmr_tiers_live() -> Any:
    return load_okx_mmr_tiers(OKX_SPECS_PATH if OKX_SPECS_PATH.is_file() else None)


def _open_query_only(db_path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(str(db_path), timeout=15.0)
    c.execute("PRAGMA query_only = ON;")
    return c


def calibrate_okx_cost_profile() -> tuple[ExecutionCostProfile, dict[str, Any]]:
    """Calibrate half-spread & slippage parameters from observed OKX L2 orderbook snapshots (WAL-safe)."""
    ob_db = PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db"
    obs: dict[str, Any] = {"source": "default_fallback", "snapshots": 0}
    spot_hs = 0.00015
    perp_hs = 0.00010
    if ob_db.is_file():
        con = None
        try:
            for opener in (
                lambda: sqlite3.connect(f"file:{ob_db}?mode=ro", uri=True, timeout=15.0),
                lambda: _open_query_only(ob_db),
                lambda: sqlite3.connect(f"file:{ob_db}?mode=ro&immutable=1", uri=True, timeout=15.0),
            ):
                cand = None
                try:
                    cand = opener()
                    # Probe immediately because SQLite opens WAL mode=ro lazily and only fails on first read!
                    cand.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                    con = cand
                    break
                except sqlite3.OperationalError:
                    if cand is not None:
                        cand.close()
            if con is None:
                raise sqlite3.OperationalError("unable to open orderbook_snapshots database read-only")
            rows = con.execute(
                "SELECT inst_id, COUNT(*), AVG(spread_bps), MAX(spread_bps) FROM orderbook_snapshots GROUP BY inst_id"
            ).fetchall()
            by_inst = {
                str(inst): {"count": int(c), "avg_spread_bps": round(float(a), 4), "max_spread_bps": round(float(m), 4)}
                for inst, c, a, m in rows
            }
            swap_spreads = [v["avg_spread_bps"] for k, v in by_inst.items() if "SWAP" in k]
            if swap_spreads:
                perp_hs = max(0.00010, (float(np.mean(swap_spreads)) * 0.5) / 10_000.0)
                spot_hs = max(0.00015, perp_hs * 1.5)
            obs = {
                "source": "data/phase9/microstructure_stream.db (observed OKX L2 snapshots + conservative floor)",
                "snapshots": sum(v["count"] for v in by_inst.values()),
                "by_instrument": by_inst,
                "calibrated_perp_half_spread_bps": round(perp_hs * 10_000.0, 3),
                "calibrated_spot_half_spread_bps": round(spot_hs * 10_000.0, 3),
                "calibrated_base_slippage_bps": 3.0,
            }
        except Exception as exc:
            obs = {"source": f"fallback_due_to_error:{type(exc).__name__}", "snapshots": 0}
        finally:
            if con is not None:
                con.close()
    return ExecutionCostProfile(spot_half_spread=spot_hs, perp_half_spread=perp_hs), obs


# ---------------------------------------------------------------------------
# Unified Metrics, Bootstrap CIs, DSR, and End-of-Day Causal Regime Attribution
# ---------------------------------------------------------------------------

def compute_equity_metrics(
    eq_df: pd.DataFrame,
    trades: list[dict[str, Any]] | None = None,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    n_trials_dsr: int = 8,
    bootstrap_iters: int = 1000,
    seed: int = 42,
    anchor_initial_capital: bool = False,
    window_start_utc: pd.Timestamp | None = None,
    window_end_utc: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Compute standardized return, drawdown, Sharpe, PF, bootstrap CI, and DSR metrics."""
    if eq_df.empty or len(eq_df) < 2:
        return {
            "available": False,
            "bars": int(len(eq_df)),
            "start_utc": None,
            "end_utc": None,
            "initial_capital_usdt": initial_capital,
            "final_equity_usdt": initial_capital,
            "net_pnl_usdt": 0.0,
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "annualized_sharpe": 0.0,
            "calmar": 0.0,
            "trades_count": 0,
            "win_rate_pct": None,
            "profit_factor": None,
            "total_fees_usdt": 0.0,
            "total_slippage_usdt": 0.0,
            "total_funding_pnl_usdt": 0.0,
            "liquidations": 0,
            "bootstrap_return_ci95_pct": [None, None],
            "bootstrap_p_value": 1.0,
            "dsr_minimal": 0.0,
            "dsr_conservative_pooled": 0.0,
        }

    s = eq_df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    s_idx = s.set_index("timestamp")["equity"].astype(float)
    daily = s_idx.resample("1D").last().ffill().dropna()
    if len(daily) < 2:
        daily = s_idx

    if anchor_initial_capital:
        # Preserve exact bar-0 entry fees without rescaling away opening friction!
        start_eq = float(initial_capital)
        scale = 1.0
        scaled_eq = daily.copy()
        first_bar_ret = (float(scaled_eq.iloc[0]) / start_eq) - 1.0
        tail_rets = scaled_eq.pct_change().dropna().to_numpy(dtype=np.float64)
        daily_rets = np.concatenate([[first_bar_ret], tail_rets])
        peak_series = pd.concat([pd.Series([start_eq]), scaled_eq.reset_index(drop=True)], ignore_index=True)
    else:
        start_eq = float(daily.iloc[0])
        scale = initial_capital / max(start_eq, 1e-9)
        scaled_eq = daily * scale
        daily_rets = scaled_eq.pct_change().dropna().to_numpy(dtype=np.float64)
        peak_series = scaled_eq.reset_index(drop=True)

    net_pnl = float(scaled_eq.iloc[-1] - initial_capital)
    tot_ret_pct = float((scaled_eq.iloc[-1] / initial_capital - 1.0) * 100.0)
    days = max(1.0, (daily.index[-1] - daily.index[0]).total_seconds() / 86400.0 + (1.0 if anchor_initial_capital else 0.0))
    years = days / 365.25
    if scaled_eq.iloc[-1] <= 0:
        cagr_pct = -100.0
    else:
        cagr_pct = float(((scaled_eq.iloc[-1] / initial_capital) ** (1.0 / max(years, 1.0 / 365.25)) - 1.0) * 100.0)

    running_peak = peak_series.cummax()
    dd = (peak_series - running_peak) / running_peak.replace(0.0, np.nan)
    max_dd_pct = float(abs(dd.min()) * 100.0) if not dd.dropna().empty else 0.0

    daily_rets = daily_rets[np.isfinite(daily_rets)]
    if len(daily_rets) >= 5 and np.std(daily_rets, ddof=1) > 1e-12:
        sr_period = float(np.mean(daily_rets) / np.std(daily_rets, ddof=1))
        ann_sharpe = float(sr_period * math.sqrt(365.0))
    else:
        sr_period = 0.0
        ann_sharpe = 0.0
    calmar = float(cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else 0.0

    ci_low, ci_high = None, None
    boot_p = 1.0
    if len(daily_rets) >= 15:
        rng = np.random.default_rng(seed)
        block = min(5, max(1, len(daily_rets) // 5))
        n = len(daily_rets)
        n_blocks = int(math.ceil(n / block))
        boot_totals = np.empty(bootstrap_iters, dtype=np.float64)
        for b in range(bootstrap_iters):
            starts = rng.integers(0, n, size=n_blocks)
            idx = np.concatenate([(st + np.arange(block)) % n for st in starts])[:n]
            sample = daily_rets[idx]
            boot_totals[b] = (float(np.prod(1.0 + np.clip(sample, -0.99, 10.0))) - 1.0) * 100.0
        ci_low = round(float(np.percentile(boot_totals, 2.5)), 2)
        ci_high = round(float(np.percentile(boot_totals, 97.5)), 2)
        boot_p = float(compute_block_bootstrap_p_value(daily_rets, n_boot=bootstrap_iters, block_days=block, seed=seed))

    dsr_min = float(compute_deflated_sharpe_ratio(daily_rets, n_trials=n_trials_dsr)) if len(daily_rets) >= 15 else 0.0
    dsr_cons = 0.0
    if len(daily_rets) >= 15 and np.std(daily_rets, ddof=1) > 1e-12:
        from scipy.stats import kurtosis as _kurt, norm as _norm, skew as _skew

        sk = float(_skew(daily_rets, bias=False))
        ku = float(_kurt(daily_rets, fisher=False, bias=False))
        sd_trial_daily = 0.7 / math.sqrt(365.0)
        em = 0.5772156649
        z1 = _norm.ppf(1.0 - 1.0 / max(n_trials_dsr, 2))
        z2 = _norm.ppf(1.0 - 1.0 / (max(n_trials_dsr, 2) * math.e))
        sr0 = sd_trial_daily * ((1.0 - em) * z1 + em * z2)
        denom_sq = max(1e-9, 1.0 - sk * sr_period + ((ku - 1.0) / 4.0) * (sr_period**2))
        dsr_cons = float(_norm.cdf(((sr_period - sr0) * math.sqrt(len(daily_rets) - 1)) / math.sqrt(denom_sq)))

    tr_list = trades or []
    t0_cmp = window_start_utc if window_start_utc is not None else daily.index[0]
    t1_cmp = window_end_utc if window_end_utc is not None else (daily.index[-1] + pd.Timedelta(days=1))
    sub_tr = []
    for t in tr_list:
        ex_s = str(t.get("exit_time", ""))
        if not ex_s:
            continue
        ex_ts = pd.Timestamp(ex_s)
        if ex_ts.tzinfo is None:
            ex_ts = ex_ts.tz_localize("UTC")
        if t0_cmp <= ex_ts < t1_cmp:
            sub_tr.append(t)

    n_tr = len(sub_tr)
    if n_tr > 0:
        pnls = np.array([float(t.get("net_pnl_usdt", 0.0)) for t in sub_tr], dtype=np.float64)
        wins = pnls[pnls > 0]
        losses = pnls[pnls <= 0]
        wr = float(100.0 * len(wins) / n_tr)
        loss_sum = float(abs(losses.sum()))
        pf = float(wins.sum() / loss_sum) if loss_sum > 1e-9 else (99.0 if wins.sum() > 0 else 0.0)
        fees_sum = float(sum(float(t.get("fees_usdt", 0.0)) for t in sub_tr))
        slip_sum = float(sum(float(t.get("spread_slippage_usdt", 0.0)) for t in sub_tr))
        fund_sum = float(sum(float(t.get("funding_pnl_usdt", 0.0)) for t in sub_tr))
        liqs = int(sum(1 for t in sub_tr if t.get("liquidated")))
    else:
        wr = None
        pf = None
        fees_sum = 0.0
        slip_sum = 0.0
        fund_sum = 0.0
        liqs = 0

    return {
        "available": True,
        "bars": int(len(daily)),
        "start_utc": daily.index[0].isoformat(),
        "end_utc": daily.index[-1].isoformat(),
        "days": round(days, 1),
        "initial_capital_usdt": round(initial_capital, 2),
        "final_equity_usdt": round(float(scaled_eq.iloc[-1]), 2),
        "net_pnl_usdt": round(net_pnl, 2),
        "total_return_pct": round(tot_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "annualized_sharpe": round(ann_sharpe, 3),
        "calmar": round(calmar, 3),
        "trades_count": n_tr,
        "win_rate_pct": round(wr, 2) if wr is not None else None,
        "profit_factor": round(min(pf, 99.0), 3) if pf is not None else None,
        "total_fees_usdt": round(fees_sum * scale, 2),
        "total_slippage_usdt": round(slip_sum * scale, 2),
        "total_funding_pnl_usdt": round(fund_sum * scale, 2),
        "liquidations": liqs,
        "bootstrap_return_ci95_pct": [ci_low, ci_high],
        "bootstrap_p_value": round(boot_p, 4),
        "dsr_minimal": round(dsr_min, 4),
        "dsr_conservative_pooled": round(dsr_cons, 4),
    }


def evaluate_all_periods(
    eq_df: pd.DataFrame,
    trades: list[dict[str, Any]] | None = None,
    n_trials_dsr: int = 8,
    bootstrap_iters_full: int = 1000,
) -> dict[str, dict[str, Any]]:
    """Slice equity curve consistently into half-open [start, end) windows through confirmed 2026-12-13 close."""
    out: dict[str, dict[str, Any]] = {}
    if eq_df.empty:
        for name, _, _ in PERIOD_WINDOWS:
            out[name] = compute_equity_metrics(pd.DataFrame())
        return out
    df = eq_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # Uniform daily end-of-day series (strictly < CUTOFF_TS so partial unclosed 2026-12-14 bar is excluded)
    daily_full = df[df["timestamp"] < CUTOFF_TS].sort_values("timestamp").drop_duplicates("timestamp")
    daily_ser = daily_full.set_index("timestamp")["equity"].astype(float).resample("1D").last().ffill().dropna()
    daily_df = pd.DataFrame({"timestamp": daily_ser.index, "equity": daily_ser.to_numpy(dtype=np.float64)})

    for name, start_s, end_s in PERIOD_WINDOWS:
        t_end = pd.Timestamp(end_s)
        if start_s is None:
            sub = daily_df[daily_df["timestamp"] < t_end]
            t_start = sub["timestamp"].iloc[0] if not sub.empty else None
            anchor = True
        else:
            t_start = pd.Timestamp(start_s)
            # Include prior close (day before t_start) as starting equity so Jan 1 / boundary return is NEVER dropped!
            prior = daily_df[daily_df["timestamp"] < t_start].tail(1)
            in_win = daily_df[(daily_df["timestamp"] >= t_start) & (daily_df["timestamp"] < t_end)]
            if in_win.empty:
                sub = pd.DataFrame()
                anchor = False
            elif prior.empty:
                sub = in_win
                anchor = True
            else:
                sub = pd.concat([prior, in_win], ignore_index=True)
                anchor = False

        if len(sub) < 2:
            out[name] = {"available": False, "reason": "insufficient_bars_in_window", "bars": int(len(sub))}
        else:
            out[name] = compute_equity_metrics(
                sub,
                trades=trades,
                initial_capital=INITIAL_CAPITAL_USDT,
                n_trials_dsr=n_trials_dsr,
                bootstrap_iters=bootstrap_iters_full if name == "FULL" else 300,
                anchor_initial_capital=anchor,
                window_start_utc=t_start,
                window_end_utc=t_end,
            )
    return out


def classify_btc_market_regimes(btc_1d: pd.DataFrame) -> pd.Series:
    """Strictly causal market regime labels using trailing BTC 90d return & 30d annualized volatility."""
    df = btc_1d.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] + pd.Timedelta(days=1)) <= CUTOFF_TS]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    close = df["close"].astype(float)
    ret90 = close.pct_change(90)
    vol30 = close.pct_change().rolling(30).std() * math.sqrt(365.0)
    # Shift by 1 day: regime label for day t uses strictly information known through close of day t-1
    ret90_lag = ret90.shift(1)
    vol30_lag = vol30.shift(1)
    vol_thresh = vol30_lag.expanding(min_periods=30).quantile(0.75)

    regimes = pd.Series("SIDEWAYS", index=df.index, dtype=object)
    regimes.loc[ret90_lag >= 0.20] = "BULL"
    regimes.loc[ret90_lag <= -0.15] = "BEAR"
    regimes.loc[vol30_lag >= vol_thresh] = "HIGH_VOLATILITY"
    regimes.loc[ret90_lag.isna()] = "WARMUP"
    return regimes


def compute_regime_attribution(
    strategy_id: str,
    eq_df: pd.DataFrame,
    btc_regimes: pd.Series,
) -> list[dict[str, Any]]:
    """Attribute strictly end-of-day UTC daily net returns across BULL, BEAR, SIDEWAYS, and HIGH_VOLATILITY regimes."""
    if eq_df.empty:
        return []
    s = eq_df.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True)
    s = s[s["timestamp"] < CUTOFF_TS]
    daily = s.set_index("timestamp")["equity"].resample("1D").last().ffill().dropna()
    rets = daily.pct_change().dropna()
    reg_aligned = btc_regimes.reindex(rets.index, method="ffill").fillna("UNKNOWN")
    rows: list[dict[str, Any]] = []
    for reg in ("BULL", "BEAR", "SIDEWAYS", "HIGH_VOLATILITY"):
        r = rets[reg_aligned == reg].to_numpy(dtype=np.float64)
        r = r[np.isfinite(r)]
        if len(r) < 2:
            rows.append({
                "strategy_id": strategy_id,
                "regime": reg,
                "days": int(len(r)),
                "cumulative_return_pct": 0.0,
                "annualized_return_pct": 0.0,
                "annualized_sharpe": 0.0,
                "max_drawdown_pct": 0.0,
                "positive_days_pct": 0.0,
            })
            continue
        eq = np.cumprod(1.0 + np.clip(r, -0.99, 10.0))
        cum_ret = (eq[-1] - 1.0) * 100.0
        ann_ret = ((max(eq[-1], 1e-9)) ** (365.0 / len(r)) - 1.0) * 100.0
        std = float(np.std(r, ddof=1))
        sr = (float(np.mean(r)) / std) * math.sqrt(365.0) if std > 1e-12 else 0.0
        pk = np.maximum.accumulate(eq)
        mdd = float(np.max((pk - eq) / np.maximum(pk, 1e-12)) * 100.0)
        rows.append({
            "strategy_id": strategy_id,
            "regime": reg,
            "days": int(len(r)),
            "cumulative_return_pct": round(float(cum_ret), 2),
            "annualized_return_pct": round(float(ann_ret), 2),
            "annualized_sharpe": round(float(sr), 3),
            "max_drawdown_pct": round(float(mdd), 2),
            "positive_days_pct": round(float(100.0 * np.mean(r > 0)), 2),
        })
    return rows


# ---------------------------------------------------------------------------
# Strategy Standardized Simulators (10,000 USDT, 1x primary + 2x/3x research)
# ---------------------------------------------------------------------------

def run_quattro_donchian_standardized(
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    df_funding: pd.DataFrame | None,
    *,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    max_leverage: float = 1.0,
    entry_len: int = 20,
    exit_len: int = 10,
    risk_pct: float = 0.02,
    hard_stop_pct: float = 0.05,
    max_units: int = 4,
    cost_profile: ExecutionCostProfile | None = None,
    is_spot: bool = False,
) -> dict[str, Any]:
    """Standardized Quattro Donchian 4H Breakout with gap-aware stops, causal vols[i-1],
    post-pyramid same-bar stop re-checks, summed sub-8h funding, and OKX isolated liquidation."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    fee_side = cp.spot_taker_fee if is_spot else cp.perp_taker_fee
    slip_side = (cp.spot_half_spread if is_spot else cp.perp_half_spread) + cp.base_slippage

    df = df_4h.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] + pd.Timedelta(hours=4)) <= CUTOFF_TS]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")

    dfd = df_1d.copy()
    dfd["timestamp"] = pd.to_datetime(dfd["timestamp"], utc=True)
    dfd = dfd[(dfd["timestamp"] + pd.Timedelta(days=1)) <= CUTOFF_TS]
    dfd = dfd.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    dfd["ema200"] = dfd["close"].ewm(span=200, adjust=False).mean()
    d_avail = dfd[["ema200"]].copy()
    d_avail.index = d_avail.index + pd.Timedelta(days=1)
    df["d_ema200"] = d_avail.reindex(df.index, method="ffill")["ema200"]
    df["regime_up"] = df["close"] > df["d_ema200"]

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    df["dhigh"] = df["high"].rolling(entry_len).max().shift(1)
    df["dlow"] = df["low"].rolling(exit_len).min().shift(1)

    if (not is_spot) and df_funding is not None and not df_funding.empty:
        ff = df_funding.copy()
        ff["timestamp"] = pd.to_datetime(ff["timestamp"], utc=True)
        # Sum ALL funding settlements (including sub-8h 2h/4h intervals on SOL!) falling inside each 4H bar [t, t+4h)
        ff["bar_4h"] = ff["timestamp"].dt.floor("4h")
        f_sum = ff.groupby("bar_4h")["funding_rate"].sum()
        df["frate"] = f_sum.reindex(df.index)
    else:
        df["frate"] = np.nan

    mmr_tiers = _load_mmr_tiers_live()
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    dhighs = df["dhigh"].to_numpy(dtype=np.float64)
    dlows = df["dlow"].to_numpy(dtype=np.float64)
    atrs = df["atr14"].to_numpy(dtype=np.float64)
    regs = df["regime_up"].fillna(False).to_numpy(dtype=bool)
    frates = df["frate"].to_numpy(dtype=np.float64)
    vols = df["quote_volume"].fillna(1e9).to_numpy(dtype=np.float64)
    dates = df.index.to_list()
    n = len(df)

    equity = float(initial_capital)
    in_trade = False
    units: list[dict[str, Any]] = []
    orig_entry = orig_atr = common_stop = acct_at_entry = 0.0
    trade_fees = trade_slip = trade_funding = 0.0
    pending_exit = False
    pending_reason = ""
    pending_entry = False
    pending_atr = 0.0
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []

    def tot_qty() -> float:
        return sum(u["qty"] for u in units)

    def wavg_entry() -> float:
        q = tot_qty()
        return sum(u["fill_px"] * u["qty"] for u in units) / q if q > 0 else 0.0

    def raw_pnl_at(px: float) -> float:
        return sum((px - u["fill_px"]) * u["qty"] for u in units)

    def close_pos(raw_exit_px: float, reason: str, idx: int, liquidated: bool = False) -> None:
        nonlocal equity, in_trade, units, trade_fees, trade_slip, trade_funding, pending_exit, pending_reason
        q = tot_qty()
        fill_exit = raw_exit_px * (1.0 - slip_side)
        exit_slip = q * raw_exit_px * slip_side
        exit_fee = q * fill_exit * fee_side
        gross_pnl = sum((raw_exit_px - u["raw_px"]) * u["qty"] for u in units)
        fill_pnl = sum((fill_exit - u["fill_px"]) * u["qty"] for u in units)
        equity += fill_pnl - exit_fee
        if liquidated:
            equity = max(0.0, equity)
        trade_fees += exit_fee
        trade_slip += exit_slip
        exact_net = gross_pnl - trade_fees - trade_slip - trade_funding
        trades.append(
            {
                "symbol": symbol,
                "entry_time": dates[units[0]["bar"]].isoformat(),
                "exit_time": dates[idx].isoformat(),
                "num_units": len(units),
                "avg_entry_price": round(wavg_entry(), 4),
                "exit_price": round(fill_exit, 4),
                "exit_reason": reason,
                "liquidated": liquidated,
                "gross_pnl_usdt": round(float(gross_pnl), 4),
                "fees_usdt": round(float(trade_fees), 4),
                "spread_slippage_usdt": round(float(trade_slip), 4),
                "funding_pnl_usdt": round(float(-trade_funding), 4),
                "net_pnl_usdt": round(float(exact_net), 4),
            }
        )
        in_trade = False
        units = []
        trade_fees = trade_slip = trade_funding = 0.0
        pending_exit = False
        pending_reason = ""

    def _check_stops_and_liq(idx: int, post_pyramid: bool = False) -> bool:
        """Check isolated liquidation, hard 5% stop, and trailing ATR stop; returns True if position closed."""
        if not in_trade or equity <= 0:
            return False
        notional_entry = tot_qty() * wavg_entry()
        if (not is_spot) and max_leverage > 1.0:
            eff_lev = notional_entry / max(acct_at_entry, 1e-9)
            if eff_lev > 1.0:
                mmr_v = lookup_mmr(symbol, notional_entry, wavg_entry(), mmr_tiers)
                fund_rate_cum = -trade_funding / max(notional_entry, 1e-9)
                liq_px = compute_isolated_liquidation_price(
                    "LONG", wavg_entry(), eff_lev, mmr_v, net_funding_cashflow_rate=fund_rate_cum
                )
                if check_liquidation_triggered("LONG", highs[idx], lows[idx], liq_px):
                    close_pos(min(opens[idx], liq_px) if not post_pyramid else liq_px, "isolated_liquidation", idx, liquidated=True)
                    return True

        target_loss = -hard_stop_pct * acct_at_entry
        hard_stop_px = wavg_entry() + target_loss / max(tot_qty(), 1e-12)
        if lows[idx] <= hard_stop_px:
            fill_stop = hard_stop_px if post_pyramid else min(opens[idx], hard_stop_px)
            close_pos(fill_stop, "hard_stop_5pct", idx)
            return True

        if lows[idx] <= common_stop:
            fill_stop = common_stop if post_pyramid else min(opens[idx], common_stop)
            close_pos(fill_stop, "atr_stop_trailing", idx)
            return True
        return False

    warmup = max(entry_len, exit_len, 20)
    for i in range(n):
        ts = dates[i]
        if i < warmup:
            if ts.hour == 20 or i == n - 1:
                eq_rows.append((ts, equity))
            continue

        # Strictly causal previous-bar volume cap (never bar i's unclosed volume!)
        prev_bar_vol = vols[i - 1] if i > 0 and vols[i - 1] > 0 else 1e9

        # 1. Funding payment at bar open for positions held from earlier bar
        if (not is_spot) and in_trade and units[0]["bar"] < i and np.isfinite(frates[i]):
            f_cost = frates[i] * tot_qty() * opens[i]
            equity -= f_cost
            trade_funding += f_cost

        # 2. Pending Donchian exit at bar i OPEN
        if pending_exit and in_trade:
            close_pos(opens[i], pending_reason, i)

        # 2b. Pending Donchian entry at bar i OPEN (strictly causal: signal frozen at bar i-1 close)
        if pending_entry and (not in_trade) and equity > 50.0:
            raw_entry = opens[i]
            N = pending_atr
            pending_entry = False
            if N > 0 and raw_entry > 2.0 * N:
                desired_qty = (equity * risk_pct) / (2.0 * N)
                max_notional = min(equity * max_leverage, prev_bar_vol * 0.02)
                qty = min(desired_qty, max_notional / raw_entry)
                if qty * raw_entry >= 25.0:
                    fill_entry = raw_entry * (1.0 + slip_side)
                    ent_fee = qty * fill_entry * fee_side
                    equity -= ent_fee
                    trade_fees = ent_fee
                    trade_slip = qty * raw_entry * slip_side
                    trade_funding = 0.0
                    in_trade = True
                    orig_entry = fill_entry
                    orig_atr = N
                    acct_at_entry = equity + ent_fee
                    common_stop = fill_entry - 2.0 * N
                    units = [{"raw_px": raw_entry, "fill_px": fill_entry, "qty": qty, "bar": i}]
        else:
            pending_entry = False

        if in_trade and equity > 0:
            # 2a-2c. Pre-pyramid stops & liquidation
            if _check_stops_and_liq(i, post_pyramid=False):
                if ts.hour == 20 or i == n - 1:
                    eq_rows.append((ts, max(0.0, equity)))
                continue

            # 2d. Pyramid additions capped by max_leverage & causal prev_bar_vol
            added_unit = False
            while len(units) < max_units:
                k = len(units) + 1
                trigger = orig_entry + 0.5 * (k - 1) * orig_atr
                if highs[i] < trigger:
                    break
                raw_add_px = max(trigger, opens[i])
                desired_qty = (equity * risk_pct) / max(2.0 * orig_atr, 1e-9)
                cur_notional = tot_qty() * raw_add_px
                max_notional = min(equity * max_leverage, prev_bar_vol * 0.02)
                avail_notional = max(0.0, max_notional - cur_notional)
                add_qty = min(desired_qty, avail_notional / max(raw_add_px, 1e-9))
                if add_qty * raw_add_px < 25.0:
                    break
                fill_add = raw_add_px * (1.0 + slip_side)
                add_fee = add_qty * fill_add * fee_side
                equity -= add_fee
                trade_fees += add_fee
                trade_slip += add_qty * raw_add_px * slip_side
                units.append({"raw_px": raw_add_px, "fill_px": fill_add, "qty": add_qty, "bar": i})
                new_stop = fill_add - 2.0 * orig_atr
                if new_stop > common_stop:
                    common_stop = new_stop
                added_unit = True

            # Conservative post-pyramid same-bar stop & liquidation re-check against lows[i]!
            if added_unit and _check_stops_and_liq(i, post_pyramid=True):
                if ts.hour == 20 or i == n - 1:
                    eq_rows.append((ts, max(0.0, equity)))
                continue

            # 2e. Donchian exit signal at bar i close -> exit at bar i+1 open
            if np.isfinite(dlows[i]) and closes[i] < dlows[i]:
                pending_exit = True
                pending_reason = "donchian_exit"

        elif (not in_trade) and equity > 50.0 and i + 1 < n:
            if np.isfinite(dhighs[i]) and np.isfinite(atrs[i]) and closes[i] > dhighs[i] and regs[i]:
                pending_entry = True
                pending_atr = float(atrs[i])

        # Record strictly end-of-day UTC MTM snapshot (20:00 4H bar closes at 00:00 UTC next day)
        if ts.hour == 20 or i == n - 1:
            mtm = equity
            if in_trade:
                mtm += raw_pnl_at(closes[i]) - tot_qty() * closes[i] * (fee_side + slip_side)
            eq_rows.append((ts, max(0.0, float(mtm))))

    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity"])
    return {"equity_df": eq_df, "trades": trades}


def run_tradelab_tsmom_standardized(
    asset_1d_frames: dict[str, pd.DataFrame],
    *,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    lookbacks: tuple[int, ...] = (28, 60),
    sma_period: int = 200,
    leverage: float = 1.0,
    cost_profile: ExecutionCostProfile | None = None,
    start_utc: str = "2022-01-01T00:00:00Z",
    end_utc: str = "2026-12-14T00:00:00Z",
    use_perps_funding: dict[str, pd.DataFrame] | None = None,
    delisting_haircut_symbols: set[str] | None = None,
) -> dict[str, Any]:
    """Standardized Trade-Lab TSMOM(lookbacks) + SMA(sma_period) monthly-rebalanced basket.

    Drifts & renormalizes constituent weights daily between month-start (`MS`) rebalances so
    monthly turnover & rebalance costs match unmodified upstream `trade_lab` accurately, and
    performs intrabar low liquidation checks whenever `leverage > 1.0`.
    """
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    is_perp = leverage > 1.0 or (use_perps_funding is not None)
    fee_side = cp.perp_taker_fee if is_perp else cp.spot_taker_fee
    slip_side = (cp.perp_half_spread if is_perp else cp.spot_half_spread) + cp.base_slippage
    one_way_cost = fee_side + slip_side
    cutoff_end = pd.Timestamp(end_utc)

    close_cols: dict[str, pd.Series] = {}
    low_cols: dict[str, pd.Series] = {}
    for sym, df in asset_1d_frames.items():
        if df.empty:
            continue
        tmp = df.copy()
        tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True).dt.normalize()
        # Exclude partial unclosed daily candle (require bar_open + 1d <= cutoff_end)
        tmp = tmp[(tmp["timestamp"] + pd.Timedelta(days=1)) <= cutoff_end]
        tmp = tmp.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
        if not tmp.empty:
            close_cols[sym] = tmp["close"].astype(float)
            low_cols[sym] = tmp["low"].astype(float) if "low" in tmp.columns else tmp["close"].astype(float)
    prices = pd.DataFrame(close_cols).sort_index()
    lows_df = pd.DataFrame(low_cols).reindex(prices.index)
    if prices.empty:
        return {
            "equity_df": pd.DataFrame(columns=["timestamp", "equity"]),
            "trades": [],
            "signals": pd.Series(dtype=float),
            "cumulative_rebalance_turnover": 0.0,
        }

    dates = prices.index.to_list()
    syms = list(prices.columns)
    n_dates = len(dates)
    idx_close = np.full(n_dates, np.nan, dtype=np.float64)
    idx_low_ret = np.zeros(n_dates, dtype=np.float64)
    idx_val = 100.0
    weights: dict[str, float] = {}
    prev_active: set[str] = set()
    prev_month: tuple[int, int] | None = None
    cum_turnover = 0.0
    haircut_syms = delisting_haircut_symbols if delisting_haircut_symbols is not None else set()

    for i, dt in enumerate(dates):
        row = prices.iloc[i]
        low_row = lows_df.iloc[i]
        active = {s for s in syms if np.isfinite(row[s]) and row[s] > 0}
        if not active:
            idx_close[i] = idx_val
            continue

        if i > 0 and weights:
            prev_row = prices.iloc[i - 1]
            grown: dict[str, float] = {}
            day_ret = 0.0
            day_low_ret = 0.0
            for s, w in weights.items():
                p_prev = prev_row[s]
                p_cur = row[s]
                p_low = low_row[s]
                if np.isfinite(p_prev) and p_prev > 0 and np.isfinite(p_cur) and p_cur > 0:
                    r_s = (p_cur / p_prev) - 1.0
                    l_s = (p_low / p_prev) - 1.0 if np.isfinite(p_low) and p_low > 0 else r_s
                    day_ret += w * r_s
                    day_low_ret += w * l_s
                    grown[s] = max(0.0, w * (1.0 + r_s))
                elif np.isfinite(p_prev) and p_prev > 0 and (not np.isfinite(p_cur)):
                    # Delisted/collapsed asset: apply -50% haircut ONLY to confirmed bankruptcies/delistings
                    hc = -0.50 if s in haircut_syms else 0.0
                    day_ret += w * hc
                    day_low_ret += w * hc
                    grown[s] = 0.0
                else:
                    grown[s] = 0.0
            idx_low_ret[i] = day_low_ret
            idx_val *= max(0.001, 1.0 + day_ret)
            # CRITICAL: drift & renormalize weights daily between month-start rebalances!
            tot_g = sum(grown.values())
            if tot_g > 1e-12:
                weights = {s: v / tot_g for s, v in grown.items() if v > 0.0}
            else:
                weights = {}

        cur_ym = (dt.year, dt.month)
        if (not weights) or (cur_ym != prev_month) or (active != prev_active):
            target_w = {s: 1.0 / len(active) for s in active}
            if weights:
                all_s = set(weights.keys()) | active
                turnover = 0.5 * sum(abs(target_w.get(s, 0.0) - weights.get(s, 0.0)) for s in all_s)
                cum_turnover += turnover
                idx_val *= max(0.01, 1.0 - turnover * one_way_cost * 2.0)
            weights = target_w
            prev_active = active
            prev_month = cur_ym
        idx_close[i] = idx_val

    idx_series = pd.Series(idx_close, index=prices.index)
    low_ret_series = pd.Series(idx_low_ret, index=prices.index)
    sig_parts = [(idx_series.pct_change(L) > 0).astype(float) for L in lookbacks]
    raw_sig = sum(sig_parts) / max(len(sig_parts), 1)
    if sma_period > 0:
        sma = idx_series.rolling(sma_period).mean()
        raw_sig = raw_sig.where(idx_series > sma, 0.0)
    raw_sig = raw_sig.fillna(0.0)
    pos = raw_sig.shift(1).fillna(0.0) * leverage

    t_start = pd.Timestamp(start_utc)
    eval_mask = idx_series.index >= t_start
    idx_eval = idx_series.loc[eval_mask]
    pos_eval = pos.loc[eval_mask]
    ret_eval = idx_eval.pct_change().fillna(0.0)
    low_ret_eval = low_ret_series.loc[eval_mask]

    daily_fund = pd.Series(0.0, index=idx_eval.index)
    if is_perp and use_perps_funding:
        f_cols = []
        for sym, fdf in use_perps_funding.items():
            if not fdf.empty:
                t = fdf.copy()
                t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True).dt.normalize()
                f_cols.append(t.groupby("timestamp")["funding_rate"].sum())
        if f_cols:
            daily_fund = pd.concat(f_cols, axis=1).mean(axis=1).reindex(idx_eval.index).fillna(0.0)

    mmr_tiers = _load_mmr_tiers_live()
    eq = float(initial_capital)
    prev_p = 0.0
    eq_rows: list[tuple[pd.Timestamp, float]] = []
    trades: list[dict[str, Any]] = []
    in_tr = False
    tr_entry_t = None
    tr_entry_eq = eq
    tr_fees = tr_slip = tr_fund = 0.0

    for dt, p_cur, r_bar, l_bar, f_bar in zip(
        idx_eval.index,
        pos_eval.to_numpy(),
        ret_eval.to_numpy(),
        low_ret_eval.to_numpy(),
        daily_fund.to_numpy(),
    ):
        # Once bankrupt (eq <= 0.0), remain flat at zero equity; never open phantom $0 trades!
        if eq <= 0.0:
            prev_p = 0.0
            in_tr = False
            eq_rows.append((dt, 0.0))
            continue

        delta_p = abs(p_cur - prev_p)
        bar_fee = eq * delta_p * fee_side
        bar_slip = eq * delta_p * slip_side
        bar_fund = eq * p_cur * f_bar if is_perp and p_cur > 0 else 0.0

        # Intrabar low isolated-margin liquidation check via margin.py whenever leverage > 1x!
        liquidated = False
        if leverage > 1.0 and p_cur > 1.0 and eq > 0:
            mmr_v = lookup_mmr("BTC", eq * p_cur, 50_000.0, mmr_tiers)
            liq_px_norm = compute_isolated_liquidation_price("LONG", 1.0, float(p_cur), mmr_v)
            if (1.0 + l_bar) <= liq_px_norm:
                liquidated = True

        if liquidated:
            eq_next = 0.0
        else:
            gross_bar = eq * p_cur * r_bar
            eq_next = eq + gross_bar - bar_fee - bar_slip - bar_fund
            if eq_next <= 0.0:
                eq_next = 0.0
                liquidated = True

        if prev_p == 0.0 and p_cur > 0.0:
            in_tr = True
            tr_entry_t = dt
            tr_entry_eq = eq
            tr_fees = bar_fee
            tr_slip = bar_slip
            tr_fund = bar_fund
        elif in_tr:
            tr_fees += bar_fee
            tr_slip += bar_slip
            tr_fund += bar_fund
            if p_cur == 0.0 or liquidated:
                net_tr = eq_next - tr_entry_eq
                trades.append(
                    {
                        "symbol": "BASKET",
                        "entry_time": tr_entry_t.isoformat() if tr_entry_t is not None else dt.isoformat(),
                        "exit_time": dt.isoformat(),
                        "exit_reason": "isolated_liquidation_intrabar" if liquidated else "tsmom_flat",
                        "liquidated": liquidated,
                        "gross_pnl_usdt": round(float(net_tr + tr_fees + tr_slip + tr_fund), 4),
                        "fees_usdt": round(float(tr_fees), 4),
                        "spread_slippage_usdt": round(float(tr_slip), 4),
                        "funding_pnl_usdt": round(float(-tr_fund), 4),
                        "net_pnl_usdt": round(float(net_tr), 4),
                    }
                )
                in_tr = False

        eq = max(0.0, float(eq_next))
        prev_p = 0.0 if liquidated else float(p_cur)
        eq_rows.append((dt, eq))

    return {
        "equity_df": pd.DataFrame(eq_rows, columns=["timestamp", "equity"]),
        "trades": trades,
        "signals": raw_sig.loc[eval_mask],
        "index_close": idx_eval,
        "cumulative_rebalance_turnover": round(float(cum_turnover), 4),
    }


def run_single_venue_funding_carry_standardized(
    spot_1h: pd.DataFrame,
    perp_1h: pd.DataFrame,
    funding_8h: pd.DataFrame,
    *,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    perp_leverage: float = 1.0,
    enter_funding_8h_threshold: float = 0.0001,
    exit_funding_8h_threshold: float = 0.00003,
    continuous_hold: bool = False,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """Single-venue Market-Neutral Spot-Long + Perp-Short Funding Carry with explicit BOTH-leg capital,
    isolated SHORT perpetual liquidation checks for ALL `perp_leverage >= 1.0` (including 1x short!),
    conservative liquidation spot unwind (zero windfall profit), and 23:00 UTC end-of-day MTM alignment."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    exit_cost_rate = (cp.spot_taker_fee + cp.spot_half_spread + cp.base_slippage) + (
        cp.perp_taker_fee + cp.perp_half_spread + cp.base_slippage
    )

    s = spot_1h.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True)
    s = s[(s["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    s = s.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    p = perp_1h.copy()
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True)
    p = p[(p["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    p = p.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    f = funding_8h.copy()
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True).dt.floor("h")
    f = f.groupby("timestamp")["funding_rate"].sum().to_frame("funding_rate")

    df = pd.DataFrame(
        {
            "spot_open": s["open"],
            "spot_close": s["close"],
            "perp_open": p["open"],
            "perp_high": p["high"],
            "perp_close": p["close"],
        }
    ).dropna()
    df["frate"] = f["funding_rate"].reindex(df.index)
    f_roll = f["funding_rate"].rolling(3, min_periods=1).mean().reindex(df.index).ffill().shift(1)
    df["f_signal"] = f_roll

    mmr_tiers = _load_mmr_tiers_live()
    equity = float(initial_capital)
    in_pos = False
    qty = 0.0
    entry_spot = entry_perp = entry_margin = entry_notional = 0.0
    tr_fees = tr_slip = tr_fund = 0.0
    entry_ts = None
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []

    notional_frac = perp_leverage / (1.0 + perp_leverage)
    sp_os = df["spot_open"].to_numpy(dtype=np.float64)
    sp_cs = df["spot_close"].to_numpy(dtype=np.float64)
    pp_os = df["perp_open"].to_numpy(dtype=np.float64)
    pp_hs = df["perp_high"].to_numpy(dtype=np.float64)
    pp_cs = df["perp_close"].to_numpy(dtype=np.float64)
    frs = df["frate"].to_numpy(dtype=np.float64)
    fsigs = df["f_signal"].to_numpy(dtype=np.float64)
    dates = df.index.to_list()
    n_len = len(dates)

    for i in range(n_len):
        ts = dates[i]
        sp_o, sp_c = sp_os[i], sp_cs[i]
        pp_o, pp_h, pp_c = pp_os[i], pp_hs[i], pp_cs[i]
        fr = frs[i]
        fsig = fsigs[i]

        if in_pos:
            # 1. Check isolated SHORT perpetual liquidation for ALL perp_leverage >= 1.0 (even 1x short liquidates on ~+99% rally!)
            mmr_v = lookup_mmr(symbol, entry_notional, entry_perp, mmr_tiers)
            liq_px = compute_isolated_liquidation_price("SHORT", entry_perp, perp_leverage, mmr_v)
            if pp_h >= liq_px:
                # Conservative liquidation unwind: spot leg closed at min(sp_c, liq_px) — NEVER credit unhedged upside windfall!
                spot_unwind_px = min(sp_c, liq_px)
                spot_pnl = qty * (spot_unwind_px - entry_spot)
                perp_loss = -entry_margin  # entire short isolated margin wiped (MMR + liquidation fee absorbed)
                ex_fee = qty * spot_unwind_px * cp.spot_taker_fee
                ex_slip = qty * spot_unwind_px * (cp.spot_half_spread + cp.base_slippage)
                equity = max(0.0, equity + spot_pnl + perp_loss - ex_fee - ex_slip)
                trades.append(
                    {
                        "symbol": symbol,
                        "entry_time": entry_ts.isoformat(),
                        "exit_time": ts.isoformat(),
                        "exit_reason": "short_perp_isolated_liquidation",
                        "liquidated": True,
                        "gross_pnl_usdt": round(float(spot_pnl + perp_loss), 4),
                        "fees_usdt": round(float(tr_fees + ex_fee), 4),
                        "spread_slippage_usdt": round(float(tr_slip + ex_slip), 4),
                        "funding_pnl_usdt": round(float(tr_fund), 4),
                        "net_pnl_usdt": round(float(spot_pnl + perp_loss + tr_fund - tr_fees - ex_fee - tr_slip - ex_slip), 4),
                    }
                )
                in_pos = False
                if ts.hour == 23 or i == n_len - 1:
                    eq_rows.append((ts, equity))
                continue

            # 2. Funding cashflow received by short perp
            if np.isfinite(fr):
                f_pnl = qty * pp_o * fr
                equity += f_pnl
                tr_fund += f_pnl

            # 3. Exit condition (if non-continuous)
            if (not continuous_hold) and np.isfinite(fsig) and fsig < exit_funding_8h_threshold:
                basis_pnl = qty * ((sp_o - entry_spot) - (pp_o - entry_perp))
                ex_fee = qty * (sp_o * cp.spot_taker_fee + pp_o * cp.perp_taker_fee)
                ex_slip = qty * (sp_o * (cp.spot_half_spread + cp.base_slippage) + pp_o * (cp.perp_half_spread + cp.base_slippage))
                equity += basis_pnl - ex_fee - ex_slip
                trades.append(
                    {
                        "symbol": symbol,
                        "entry_time": entry_ts.isoformat(),
                        "exit_time": ts.isoformat(),
                        "exit_reason": "funding_below_exit_threshold",
                        "liquidated": False,
                        "gross_pnl_usdt": round(float(basis_pnl), 4),
                        "fees_usdt": round(float(tr_fees + ex_fee), 4),
                        "spread_slippage_usdt": round(float(tr_slip + ex_slip), 4),
                        "funding_pnl_usdt": round(float(tr_fund), 4),
                        "net_pnl_usdt": round(float(basis_pnl + tr_fund - tr_fees - ex_fee - tr_slip - ex_slip), 4),
                    }
                )
                in_pos = False

        elif equity > 100.0:
            should_enter = continuous_hold or (np.isfinite(fsig) and fsig >= enter_funding_8h_threshold)
            if should_enter:
                entry_notional = equity * notional_frac
                entry_margin = entry_notional / perp_leverage
                qty = entry_notional / sp_o
                entry_spot = sp_o
                entry_perp = pp_o
                tr_fees = qty * (sp_o * cp.spot_taker_fee + pp_o * cp.perp_taker_fee)
                tr_slip = qty * (sp_o * (cp.spot_half_spread + cp.base_slippage) + pp_o * (cp.perp_half_spread + cp.base_slippage))
                tr_fund = 0.0
                equity -= (tr_fees + tr_slip)
                entry_ts = ts
                in_pos = True

        # End-of-day UTC MTM snapshot (23:00 bar closes at 00:00 UTC next day)
        if ts.hour == 23 or i == n_len - 1:
            mtm = equity
            if in_pos:
                mtm += qty * ((sp_c - entry_spot) - (pp_c - entry_perp)) - qty * sp_c * exit_cost_rate
            eq_rows.append((ts, max(0.0, float(mtm))))

    return {"equity_df": pd.DataFrame(eq_rows, columns=["timestamp", "equity"]), "trades": trades}


def run_cross_exchange_funding_arb_standardized(
    perp_a_1h: pd.DataFrame,
    fund_a_8h: pd.DataFrame,
    perp_b_1h: pd.DataFrame,
    fund_b_8h: pd.DataFrame,
    *,
    symbol: str = "BTC",
    venue_a: str = "binance",
    venue_b: str = "bybit",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    leverage: float = 1.0,
    min_funding_diff_8h: float = 0.00015,
    stop_funding_diff_8h: float = -0.00005,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """Hummingbot `v2_funding_rate_arb.py` logic with explicit 50/50 dual-exchange collateral,
    isolated liquidation checks on BOTH legs, rebalance friction, and 23:00 UTC end-of-day MTM."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    side_cost_per_leg = cp.perp_taker_fee + cp.perp_half_spread + cp.base_slippage
    mmr_tiers = _load_mmr_tiers_live()

    pa = perp_a_1h.copy()
    pa["timestamp"] = pd.to_datetime(pa["timestamp"], utc=True)
    pa = pa[(pa["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    pa = pa.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    pb = perp_b_1h.copy()
    pb["timestamp"] = pd.to_datetime(pb["timestamp"], utc=True)
    pb = pb[(pb["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    pb = pb.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    fa = fund_a_8h.copy()
    fa["timestamp"] = pd.to_datetime(fa["timestamp"], utc=True).dt.floor("h")
    fa = fa.groupby("timestamp")["funding_rate"].sum().to_frame("funding_rate")
    fb = fund_b_8h.copy()
    fb["timestamp"] = pd.to_datetime(fb["timestamp"], utc=True).dt.floor("h")
    fb = fb.groupby("timestamp")["funding_rate"].sum().to_frame("funding_rate")

    df = pd.DataFrame(
        {
            "pa_o": pa["open"],
            "pa_h": pa["high"],
            "pa_l": pa["low"],
            "pa_c": pa["close"],
            "pb_o": pb["open"],
            "pb_h": pb["high"],
            "pb_l": pb["low"],
            "pb_c": pb["close"],
        }
    ).dropna()
    df["fa"] = fa["funding_rate"].reindex(df.index)
    df["fb"] = fb["funding_rate"].reindex(df.index)
    diff_last = (fa["funding_rate"].reindex(df.index).ffill() - fb["funding_rate"].reindex(df.index).ffill()).shift(1)
    df["diff_sig"] = diff_last

    equity = float(initial_capital)
    in_pos = False
    direction = 0  # +1: short A / long B, -1: long A / short B
    qty = 0.0
    ent_a = ent_b = leg_margin = leg_notional = 0.0
    tr_fees = tr_slip = tr_fund = 0.0
    ent_ts = None
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []

    pa_os = df["pa_o"].to_numpy(dtype=np.float64)
    pa_hs = df["pa_h"].to_numpy(dtype=np.float64)
    pa_ls = df["pa_l"].to_numpy(dtype=np.float64)
    pa_cs = df["pa_c"].to_numpy(dtype=np.float64)
    pb_os = df["pb_o"].to_numpy(dtype=np.float64)
    pb_hs = df["pb_h"].to_numpy(dtype=np.float64)
    pb_ls = df["pb_l"].to_numpy(dtype=np.float64)
    pb_cs = df["pb_c"].to_numpy(dtype=np.float64)
    fas = df["fa"].fillna(0.0).to_numpy(dtype=np.float64)
    fbs = df["fb"].fillna(0.0).to_numpy(dtype=np.float64)
    dsigs = df["diff_sig"].to_numpy(dtype=np.float64)
    dates = df.index.to_list()
    n_len = len(dates)

    for i in range(n_len):
        ts = dates[i]
        pao, pah, pal, pac = pa_os[i], pa_hs[i], pa_ls[i], pa_cs[i]
        pbo, pbh, pbl, pbc = pb_os[i], pb_hs[i], pb_ls[i], pb_cs[i]
        ra, rb = fas[i], fbs[i]
        dsig = dsigs[i]

        if in_pos:
            # 1. Check isolated liquidation on BOTH Venue A & Venue B legs!
            side_a = "SHORT" if direction == 1 else "LONG"
            side_b = "LONG" if direction == 1 else "SHORT"
            mmr_a = lookup_mmr(symbol, leg_notional, ent_a, mmr_tiers)
            mmr_b = lookup_mmr(symbol, leg_notional, ent_b, mmr_tiers)
            liq_a = compute_isolated_liquidation_price(side_a, ent_a, leverage, mmr_a)
            liq_b = compute_isolated_liquidation_price(side_b, ent_b, leverage, mmr_b)
            hit_a = check_liquidation_triggered(side_a, pah, pal, liq_a)
            hit_b = check_liquidation_triggered(side_b, pbh, pbl, liq_b)

            if hit_a or hit_b:
                # Liquidated leg loses its 50% isolated margin; surviving leg unwound conservatively at liq boundary
                if hit_a:
                    pnl_a = -leg_margin
                    unw_b = min(pbc, liq_a) if side_b == "LONG" else max(pbc, liq_a)
                    pnl_b = qty * ((unw_b - ent_b) if side_b == "LONG" else (ent_b - unw_b))
                    ex_fee = qty * unw_b * cp.perp_taker_fee + qty * unw_b * cp.cross_venue_rebalance_fee
                    ex_slip = qty * unw_b * (cp.perp_half_spread + cp.base_slippage)
                else:
                    pnl_b = -leg_margin
                    unw_a = min(pac, liq_b) if side_a == "LONG" else max(pac, liq_b)
                    pnl_a = qty * ((unw_a - ent_a) if side_a == "LONG" else (ent_a - unw_a))
                    ex_fee = qty * unw_a * cp.perp_taker_fee + qty * unw_a * cp.cross_venue_rebalance_fee
                    ex_slip = qty * unw_a * (cp.perp_half_spread + cp.base_slippage)
                gross_liq = pnl_a + pnl_b
                equity = max(0.0, equity + gross_liq - ex_fee - ex_slip)
                trades.append(
                    {
                        "symbol": f"{symbol}_{venue_a}_vs_{venue_b}",
                        "entry_time": ent_ts.isoformat(),
                        "exit_time": ts.isoformat(),
                        "exit_reason": "cross_venue_isolated_liquidation",
                        "liquidated": True,
                        "gross_pnl_usdt": round(float(gross_liq), 4),
                        "fees_usdt": round(float(tr_fees + ex_fee), 4),
                        "spread_slippage_usdt": round(float(tr_slip + ex_slip), 4),
                        "funding_pnl_usdt": round(float(tr_fund), 4),
                        "net_pnl_usdt": round(float(gross_liq + tr_fund - tr_fees - ex_fee - tr_slip - ex_slip), 4),
                    }
                )
                in_pos = False
                if ts.hour == 23 or i == n_len - 1:
                    eq_rows.append((ts, equity))
                continue

            if ra != 0.0 or rb != 0.0:
                f_pnl = qty * pao * direction * (ra - rb)
                equity += f_pnl
                tr_fund += f_pnl

            cur_edge = direction * dsig if np.isfinite(dsig) else 0.0
            if cur_edge <= stop_funding_diff_8h:
                spread_pnl = qty * direction * ((ent_a - pao) + (pbo - ent_b))
                ex_fee = qty * (pao + pbo) * cp.perp_taker_fee + qty * pao * cp.cross_venue_rebalance_fee
                ex_slip = qty * (pao + pbo) * (cp.perp_half_spread + cp.base_slippage)
                equity = max(0.0, equity + spread_pnl - ex_fee - ex_slip)
                trades.append(
                    {
                        "symbol": f"{symbol}_{venue_a}_vs_{venue_b}",
                        "entry_time": ent_ts.isoformat(),
                        "exit_time": ts.isoformat(),
                        "exit_reason": "funding_diff_stop_or_flip",
                        "liquidated": False,
                        "gross_pnl_usdt": round(float(spread_pnl), 4),
                        "fees_usdt": round(float(tr_fees + ex_fee), 4),
                        "spread_slippage_usdt": round(float(tr_slip + ex_slip), 4),
                        "funding_pnl_usdt": round(float(tr_fund), 4),
                        "net_pnl_usdt": round(float(spread_pnl + tr_fund - tr_fees - ex_fee - tr_slip - ex_slip), 4),
                    }
                )
                in_pos = False
        elif equity > 100.0 and np.isfinite(dsig) and abs(dsig) >= min_funding_diff_8h:
            direction = 1 if dsig > 0 else -1
            leg_margin = 0.5 * equity
            leg_notional = leg_margin * leverage
            qty = leg_notional / pao
            ent_a, ent_b = pao, pbo
            tr_fees = qty * (pao + pbo) * cp.perp_taker_fee
            tr_slip = qty * (pao + pbo) * (cp.perp_half_spread + cp.base_slippage)
            tr_fund = 0.0
            equity -= (tr_fees + tr_slip)
            ent_ts = ts
            in_pos = True

        if ts.hour == 23 or i == n_len - 1:
            mtm = equity
            if in_pos:
                mtm += qty * direction * ((ent_a - pac) + (pbc - ent_b)) - qty * (pac + pbc) * side_cost_per_leg
            eq_rows.append((ts, max(0.0, float(mtm))))

    return {"equity_df": pd.DataFrame(eq_rows, columns=["timestamp", "equity"]), "trades": trades}


def run_spot_perp_basis_arb_standardized(
    spot_1h: pd.DataFrame,
    perp_1h: pd.DataFrame,
    funding_8h: pd.DataFrame,
    *,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    perp_leverage: float = 1.0,
    enter_basis_bps: float = 35.0,
    exit_basis_bps: float = 5.0,
    max_hold_hours: int = 168,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """Single-venue OKX Spot-Long + Perp-Short Basis Convergence Arbitrage with dual-leg capital,
    isolated SHORT liquidation for ALL `perp_leverage >= 1.0`, conservative unwind, and 23:00 UTC MTM."""
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    mmr_tiers = _load_mmr_tiers_live()

    s = spot_1h.copy()
    s["timestamp"] = pd.to_datetime(s["timestamp"], utc=True)
    s = s[(s["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    s = s.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    p = perp_1h.copy()
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True)
    p = p[(p["timestamp"] + pd.Timedelta(hours=1)) <= CUTOFF_TS]
    p = p.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    f = funding_8h.copy()
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True).dt.floor("h")
    f = f.groupby("timestamp")["funding_rate"].sum().to_frame("funding_rate")

    df = pd.DataFrame(
        {
            "sp_o": s["open"],
            "sp_c": s["close"],
            "pp_o": p["open"],
            "pp_h": p["high"],
            "pp_c": p["close"],
        }
    ).dropna()
    df["frate"] = f["funding_rate"].reindex(df.index)
    df["basis_bps_prev"] = (((df["pp_c"] - df["sp_c"]) / df["sp_c"]) * 10_000.0).shift(1)

    equity = float(initial_capital)
    in_pos = False
    qty = entry_sp = entry_pp = entry_margin = entry_notional = 0.0
    entry_idx = 0
    entry_ts = None
    tr_fees = tr_slip = tr_fund = 0.0
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []

    notional_frac = perp_leverage / (1.0 + perp_leverage)
    sp_os = df["sp_o"].to_numpy(dtype=np.float64)
    sp_cs = df["sp_c"].to_numpy(dtype=np.float64)
    pp_os = df["pp_o"].to_numpy(dtype=np.float64)
    pp_hs = df["pp_h"].to_numpy(dtype=np.float64)
    pp_cs = df["pp_c"].to_numpy(dtype=np.float64)
    frs = df["frate"].to_numpy(dtype=np.float64)
    bbpss = df["basis_bps_prev"].to_numpy(dtype=np.float64)
    dates = df.index.to_list()
    n_len = len(dates)

    for i in range(n_len):
        ts = dates[i]
        spo, spc = sp_os[i], sp_cs[i]
        ppo, pph, ppc = pp_os[i], pp_hs[i], pp_cs[i]
        fr = frs[i]
        bbps = bbpss[i]

        if in_pos:
            mmr_v = lookup_mmr(symbol, entry_notional, entry_pp, mmr_tiers)
            liq_px = compute_isolated_liquidation_price("SHORT", entry_pp, perp_leverage, mmr_v)
            if pph >= liq_px:
                spot_unwind_px = min(spc, liq_px)
                spot_pnl = qty * (spot_unwind_px - entry_sp)
                perp_loss = -entry_margin
                ex_fee = qty * spot_unwind_px * cp.spot_taker_fee
                ex_slip = qty * spot_unwind_px * (cp.spot_half_spread + cp.base_slippage)
                equity = max(0.0, equity + spot_pnl + perp_loss - ex_fee - ex_slip)
                trades.append(
                    {
                        "symbol": symbol,
                        "entry_time": entry_ts.isoformat(),
                        "exit_time": ts.isoformat(),
                        "exit_reason": "short_perp_isolated_liquidation",
                        "liquidated": True,
                        "gross_pnl_usdt": round(float(spot_pnl + perp_loss), 4),
                        "fees_usdt": round(float(tr_fees + ex_fee), 4),
                        "spread_slippage_usdt": round(float(tr_slip + ex_slip), 4),
                        "funding_pnl_usdt": round(float(tr_fund), 4),
                        "net_pnl_usdt": round(float(spot_pnl + perp_loss + tr_fund - tr_fees - ex_fee - tr_slip - ex_slip), 4),
                    }
                )
                in_pos = False
                if ts.hour == 23 or i == n_len - 1:
                    eq_rows.append((ts, equity))
                continue

            if np.isfinite(fr):
                fpnl = qty * ppo * fr
                equity += fpnl
                tr_fund += fpnl

            held_h = i - entry_idx
            if (np.isfinite(bbps) and bbps <= exit_basis_bps) or held_h >= max_hold_hours:
                basis_pnl = qty * ((spo - entry_sp) - (ppo - entry_pp))
                ex_fee = qty * (spo * cp.spot_taker_fee + ppo * cp.perp_taker_fee)
                ex_slip = qty * (spo * (cp.spot_half_spread + cp.base_slippage) + ppo * (cp.perp_half_spread + cp.base_slippage))
                equity += basis_pnl - ex_fee - ex_slip
                trades.append(
                    {
                        "symbol": symbol,
                        "entry_time": entry_ts.isoformat(),
                        "exit_time": ts.isoformat(),
                        "exit_reason": "basis_converged" if (np.isfinite(bbps) and bbps <= exit_basis_bps) else "max_hold_timeout",
                        "liquidated": False,
                        "gross_pnl_usdt": round(float(basis_pnl), 4),
                        "fees_usdt": round(float(tr_fees + ex_fee), 4),
                        "spread_slippage_usdt": round(float(tr_slip + ex_slip), 4),
                        "funding_pnl_usdt": round(float(tr_fund), 4),
                        "net_pnl_usdt": round(float(basis_pnl + tr_fund - tr_fees - ex_fee - tr_slip - ex_slip), 4),
                    }
                )
                in_pos = False

        elif equity > 100.0 and np.isfinite(bbps) and bbps >= enter_basis_bps:
            entry_notional = equity * notional_frac
            entry_margin = entry_notional / perp_leverage
            qty = entry_notional / spo
            entry_sp, entry_pp = spo, ppo
            tr_fees = qty * (spo * cp.spot_taker_fee + ppo * cp.perp_taker_fee)
            tr_slip = qty * (spo * (cp.spot_half_spread + cp.base_slippage) + ppo * (cp.perp_half_spread + cp.base_slippage))
            tr_fund = 0.0
            equity -= (tr_fees + tr_slip)
            entry_idx = i
            entry_ts = ts
            in_pos = True

        if ts.hour == 23 or i == n_len - 1:
            mtm = equity
            if in_pos:
                mtm += qty * ((spc - entry_sp) - (ppc - entry_pp)) - qty * (
                    spc * (cp.spot_taker_fee + cp.spot_half_spread + cp.base_slippage)
                    + ppc * (cp.perp_taker_fee + cp.perp_half_spread + cp.base_slippage)
                )
            eq_rows.append((ts, max(0.0, float(mtm))))

    return {"equity_df": pd.DataFrame(eq_rows, columns=["timestamp", "equity"]), "trades": trades}


def run_passivbot_martingale_structural_proxy(
    perp_15m: pd.DataFrame,
    funding_8h: pd.DataFrame | None,
    *,
    symbol: str = "BTC",
    initial_capital: float = INITIAL_CAPITAL_USDT,
    wallet_exposure_limit: float = 1.0,
    initial_entry_frac: float = 0.05,
    grid_spacing_pct: float = 0.02,
    ddown_factor: float = 1.5,
    take_profit_pct: float = 0.015,
    equity_hard_stop_loss: float = 0.35,
    cost_profile: ExecutionCostProfile | None = None,
) -> dict[str, Any]:
    """Clearly-labeled Python structural proxy of Passivbot contrarian trailing-martingale long DCA.

    NOT an exact execution of compiled Rust passivbot-rust binary (blocked by missing rustc/cargo).
    Enforces gap-aware equity hard stop loss (`min(o, stop_trigger)`), isolated-margin liquidation
    checks, exit-cost-adjusted end-of-day (23:45 UTC) MTM, and 8h funding accounting.
    """
    assert_safety_contract()
    cp = cost_profile or ExecutionCostProfile()
    maker_fee = cp.perp_maker_fee
    taker_fee = cp.perp_taker_fee
    slip = cp.perp_half_spread + cp.base_slippage
    mmr_tiers = _load_mmr_tiers_live()

    df = perp_15m.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] + pd.Timedelta(minutes=15)) <= CUTOFF_TS]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    if funding_8h is not None and not funding_8h.empty:
        f = funding_8h.copy()
        f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True).dt.floor("15min")
        f = f.groupby("timestamp")["funding_rate"].sum().to_frame("funding_rate")
        df["frate"] = f["funding_rate"].reindex(df.index)
    else:
        df["frate"] = np.nan

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    frates = df["frate"].to_numpy(dtype=np.float64)
    dates = df.index.to_list()
    n_len = len(dates)

    equity = float(initial_capital)
    pos_qty = 0.0
    pos_cost = 0.0
    last_entry_px = 0.0
    next_grid_px = 0.0
    entry_ts = None
    tr_fees = tr_slip = tr_fund = 0.0
    trades: list[dict[str, Any]] = []
    eq_rows: list[tuple[pd.Timestamp, float]] = []

    for i in range(n_len):
        ts = dates[i]
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        if pos_qty > 0:
            avg_px = pos_cost / pos_qty
            if np.isfinite(frates[i]):
                fc = pos_qty * o * frates[i]
                equity -= fc
                tr_fund += fc

            eff_lev = (pos_qty * avg_px) / max(equity, 1e-9)
            if eff_lev > 1.0:
                mmr_v = lookup_mmr(symbol, pos_qty * avg_px, avg_px, mmr_tiers)
                liq_px = compute_isolated_liquidation_price("LONG", avg_px, eff_lev, mmr_v)
                if l <= liq_px:
                    loss = pos_qty * (min(o, liq_px) - avg_px)
                    equity = max(0.0, equity + loss)
                    trades.append(
                        {
                            "symbol": symbol,
                            "entry_time": entry_ts.isoformat(),
                            "exit_time": ts.isoformat(),
                            "exit_reason": "isolated_liquidation",
                            "liquidated": True,
                            "gross_pnl_usdt": round(float(loss), 4),
                            "fees_usdt": round(float(tr_fees), 4),
                            "spread_slippage_usdt": round(float(tr_slip), 4),
                            "funding_pnl_usdt": round(float(-tr_fund), 4),
                            "net_pnl_usdt": round(float(loss - tr_fees - tr_slip - tr_fund), 4),
                        }
                    )
                    pos_qty = pos_cost = 0.0
                    if (ts.hour == 23 and ts.minute == 45) or i == n_len - 1:
                        eq_rows.append((ts, equity))
                    continue

            # Gap-aware Equity Hard Stop Loss: fill strictly at min(o, stop_trigger) * (1 - slip)!
            stop_trigger = avg_px - (equity * equity_hard_stop_loss) / pos_qty
            if l <= stop_trigger:
                ex_px = min(o, stop_trigger) * (1.0 - slip)
                gross = pos_qty * (ex_px - avg_px)
                ex_fee = pos_qty * ex_px * taker_fee
                ex_slip = pos_qty * min(o, stop_trigger) * slip
                equity = max(0.0, equity + gross - ex_fee)
                trades.append(
                    {
                        "symbol": symbol,
                        "entry_time": entry_ts.isoformat(),
                        "exit_time": ts.isoformat(),
                        "exit_reason": "equity_hard_stop_loss",
                        "liquidated": False,
                        "gross_pnl_usdt": round(float(gross + ex_slip), 4),
                        "fees_usdt": round(float(tr_fees + ex_fee), 4),
                        "spread_slippage_usdt": round(float(tr_slip + ex_slip), 4),
                        "funding_pnl_usdt": round(float(-tr_fund), 4),
                        "net_pnl_usdt": round(float(gross - tr_fees - ex_fee - tr_slip - tr_fund), 4),
                    }
                )
                pos_qty = pos_cost = 0.0
            else:
                tp_px = avg_px * (1.0 + take_profit_pct)
                if h >= tp_px:
                    gross = pos_qty * (tp_px - avg_px)
                    ex_fee = pos_qty * tp_px * maker_fee
                    equity += gross - ex_fee
                    trades.append(
                        {
                            "symbol": symbol,
                            "entry_time": entry_ts.isoformat(),
                            "exit_time": ts.isoformat(),
                            "exit_reason": "martingale_tp_close",
                            "liquidated": False,
                            "gross_pnl_usdt": round(float(gross), 4),
                            "fees_usdt": round(float(tr_fees + ex_fee), 4),
                            "spread_slippage_usdt": round(float(tr_slip), 4),
                            "funding_pnl_usdt": round(float(-tr_fund), 4),
                            "net_pnl_usdt": round(float(gross - tr_fees - ex_fee - tr_slip - tr_fund), 4),
                        }
                    )
                    pos_qty = pos_cost = 0.0
                elif l <= next_grid_px and pos_cost < equity * wallet_exposure_limit:
                    add_notional = min(pos_cost * ddown_factor, equity * wallet_exposure_limit - pos_cost)
                    if add_notional >= 25.0:
                        fill_px = min(o, next_grid_px)
                        add_q = add_notional / fill_px
                        fee = add_notional * maker_fee
                        equity -= fee
                        tr_fees += fee
                        pos_qty += add_q
                        pos_cost += add_notional
                        last_entry_px = fill_px
                        next_grid_px = last_entry_px * (1.0 - grid_spacing_pct)

        elif equity > 100.0:
            init_notional = equity * wallet_exposure_limit * initial_entry_frac
            pos_qty = init_notional / o
            pos_cost = init_notional
            last_entry_px = o
            next_grid_px = o * (1.0 - grid_spacing_pct)
            tr_fees = init_notional * maker_fee
            tr_slip = 0.0
            tr_fund = 0.0
            equity -= tr_fees
            entry_ts = ts

        if (ts.hour == 23 and ts.minute == 45) or i == n_len - 1:
            mtm = equity + ((pos_qty * c - pos_cost - pos_qty * c * (taker_fee + slip)) if pos_qty > 0 else 0.0)
            eq_rows.append((ts, max(0.0, float(mtm))))

    return {"equity_df": pd.DataFrame(eq_rows, columns=["timestamp", "equity"]), "trades": trades}


def check_lookahead_truncation_invariance(
    signal_fn: Callable[[pd.DataFrame], pd.Series],
    df: pd.DataFrame,
    check_fraction: float = 0.75,
) -> dict[str, Any]:
    """Automated look-ahead bias audit: mutate future prices after cutoff_idx and assert past signals are identical."""
    if len(df) < 100:
        return {"passed": False, "reason": "insufficient_bars"}
    cut = int(len(df) * check_fraction)
    sig_full = signal_fn(df).iloc[:cut]
    df_mut = df.copy()
    for col in ("open", "high", "low", "close"):
        if col in df_mut.columns:
            df_mut.iloc[cut:, df_mut.columns.get_loc(col)] = df_mut.iloc[cut:, df_mut.columns.get_loc(col)] * 2.5 + 1234.5
    sig_mut = signal_fn(df_mut).iloc[:cut]
    both_na = sig_full.isna() & sig_mut.isna()
    eq = (sig_full == sig_mut) | both_na
    mismatches = int((~eq).sum())
    return {
        "passed": mismatches == 0,
        "bars_checked": int(cut),
        "mismatches": mismatches,
    }
