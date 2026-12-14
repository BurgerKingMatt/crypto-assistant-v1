"""Phase 10B Section 4: Observable-Evidence-First Realistic Execution, Liquidity, Slippage & Funding Model.

Strictly read-only against local exchange evidence (`data/phase9/microstructure_stream.db`,
`data/core/specs/okx_instrument_specs.json`, `data/core/derivatives/*_funding_8h_combined.parquet`,
`data/core/ohlcv/*_swap_1m.parquet`).

Key guarantees:
1. Uses actual observed OKX L2 order-book snapshots (`top20_levels_json` in USDT notional) for
   bid-ask spread, exact multi-level order-book walk slippage, available top-20 depth, and
   partial-fill / unfilled liquidity checks wherever observable snapshots exist.
2. Models explicit execution latency (`EXECUTION_LATENCY_SECONDS = 5.0`) using post-signal
   observable ticks when available, or explicit non-zero volatility-scaled latency penalties
   when post-signal tick evidence is missing (NEVER silently assuming zero latency cost).
3. Computes exact 8h UTC perpetual funding settlements (`00:00`, `08:00`, `16:00 UTC`) from
   realized historical funding parquets + pre-settlement live `funding_and_basis_snapshots`
   (matching `next_funding_time_ms == settlement_boundary_ms + 8h`). Flags any crossed 8h
   boundary without observed funding rate and applies a conservative empirical penalty
   (NEVER silently assuming zero funding when a boundary was crossed without data).
4. Explicitly flags all missing execution/cost evidence per trade and in aggregate audit reports.
5. Strictly separates `HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS` from `STRICTLY_PROSPECTIVE_LIVE_PAPER`.
"""

from __future__ import annotations

import bisect
import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.backtest.margin import InstrumentTierSchedule, load_okx_mmr_tiers
from crypto_assistant_v1.config import AppConfig, format_utc, load_config, to_utc

# Preregistered realistic execution parameters (OKX USDT-SWAP conservative taker baseline)
EXECUTION_LATENCY_SECONDS: float = 5.0
POST_EXEC_OB_WINDOW_SECONDS: float = 15.0  # Causal post-execution window [event_ts + 5s, event_ts + 20s]
POST_SIGNAL_OB_WINDOW_SECONDS: float = EXECUTION_LATENCY_SECONDS + POST_EXEC_OB_WINDOW_SECONDS
PRE_SIGNAL_OB_WINDOW_SECONDS: float = 300.0
MAX_TOP20_DEPTH_SWEEP_FRACTION: float = 0.50  # Can sweep at most 50% of visible top-20 L2 depth
MIN_PARTIAL_FILL_RATIO: float = 0.25  # Reject order as UNFILLED if fillable < 25% of desired notional
MAX_EXECUTION_SPREAD_BPS: float = 25.0  # Reject entry as UNFILLED if observed spread > 25 bps
STOP_OR_LIQ_EXIT_STRESS_MULT: float = 1.50  # Stop-loss / liquidation exits pay 1.5x book-walk / spread stress
DEFAULT_MISSING_LATENCY_MIN_BPS: float = 0.75  # Explicit conservative latency floor when post-signal tick missing
DEFAULT_MISSING_FUNDING_CONSERVATIVE_RATE: float = 0.0001  # 1 bp conservative adverse rate if 8h boundary missing


@dataclass
class OrderBookSnapshotLite:
    ts_sec: float
    snapshot_ts_utc: str
    exchange_ts_ms: int
    best_bid: float
    best_ask: float
    mid_price: float
    spread_bps: float
    bid_notional_top10: float
    ask_notional_top10: float
    bids: list[tuple[float, float]]  # [(price, level_notional_usdt), ...] descending
    asks: list[tuple[float, float]]  # [(price, level_notional_usdt), ...] ascending


@dataclass
class ExecutionFillEstimate:
    status: str  # "FULL_FILL", "PARTIAL_FILL", "UNFILLED"
    unfilled_reason: str | None
    side: str  # "BUY" (open LONG / close SHORT) or "SELL" (open SHORT / close LONG)
    desired_notional_usdt: float
    filled_notional_usdt: float
    fill_ratio: float
    reference_signal_price: float
    fill_price: float
    fee_rate: float
    fee_usdt: float
    half_spread_bps: float
    half_spread_cost_usdt: float
    book_walk_slippage_bps: float
    book_walk_slippage_usdt: float
    latency_drift_bps: float  # Positive = adverse cost against execution side; negative = favorable
    latency_cost_usdt: float
    total_friction_usdt: float  # fee + spread + slippage + latency (signed latency included)
    total_friction_bps: float
    available_top20_notional_usdt: float | None
    evidence_source: str
    matched_ob_snapshot_utc: str | None
    matched_ob_delta_seconds: float | None
    missing_evidence_flags: list[str] = field(default_factory=list)


@dataclass
class FundingScheduleEntry:
    boundary_ts: pd.Timestamp
    boundary_utc: str
    funding_rate: float
    source: str  # "OKX_HISTORICAL_PARQUET" | "LIVE_PRE_SETTLEMENT_SNAPSHOT"
    observed_ts_utc: str | None = None


class ObservableMarketEvidence:
    """Read-only indexed repository of observable 1m swap bars, L2 order-book snapshots, funding, and margin tiers."""

    def __init__(
        self,
        cfg: AppConfig,
        symbols: list[str] | tuple[str, ...] = ("BTC", "ETH", "SOL"),
        ms_db_path: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.symbols = tuple(sorted(set(symbols)))
        self.ms_db_path = ms_db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db")
        self.bars_1m: dict[str, pd.DataFrame] = {}
        self.vol_1m_bps: dict[str, float] = {}
        self.ob_by_sym: dict[str, list[OrderBookSnapshotLite]] = {s: [] for s in self.symbols}
        self.ob_ts_by_sym: dict[str, list[float]] = {s: [] for s in self.symbols}
        self.funding_by_sym: dict[str, dict[pd.Timestamp, FundingScheduleEntry]] = {s: {} for s in self.symbols}
        self.tier_schedules: dict[str, InstrumentTierSchedule] = load_okx_mmr_tiers(
            cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json"
        )
        self.cost_model = TransactionCostModel(
            CostParameters(
                market_type="perp",
                maker_fee_rate=float(cfg.fee_schedule.okx_perp_maker),
                taker_fee_rate=float(cfg.fee_schedule.okx_perp_taker),
                entry_is_maker=False,
                exit_is_maker=False,
                base_half_spread_bps=1.5,
                impact_coefficient_bps=15.0,
                max_bar_volume_participation=0.02,
                liquidation_fee_rate=float(cfg.fee_schedule.liquidation_fee_rate),
            )
        )
        self._load_all()

    def _connect_ms_ro(self) -> sqlite3.Connection | None:
        if not self.ms_db_path.is_file():
            return None
        try:
            conn = sqlite3.connect(f"file:{self.ms_db_path}?mode=ro", uri=True, timeout=30.0)
            conn.execute("SELECT 1").fetchone()
            return conn
        except Exception:
            try:
                conn = sqlite3.connect(str(self.ms_db_path), timeout=30.0)
                conn.execute("PRAGMA query_only = ON;")
                return conn
            except Exception:
                return None

    def _load_all(self) -> None:
        conn = self._connect_ms_ro()
        try:
            self._load_bars_1m(conn)
            self._load_orderbook_snapshots(conn)
            self._load_funding_schedules(conn)
        finally:
            if conn is not None:
                conn.close()

    def _load_bars_1m(self, conn: sqlite3.Connection | None) -> None:
        for sym in self.symbols:
            frames: list[pd.DataFrame] = []
            core_1m = self.cfg.data_dir / "core" / "ohlcv" / f"{sym}_swap_1m.parquet"
            if core_1m.is_file():
                try:
                    dfc = pd.read_parquet(core_1m)
                    dfc["timestamp"] = pd.to_datetime(dfc["timestamp"], utc=True)
                    if "vol_quote" not in dfc.columns:
                        dfc["vol_quote"] = dfc["close"].astype(float) * dfc.get("volume", 0.0).astype(float)
                    frames.append(dfc[["timestamp", "open", "high", "low", "close", "vol_quote"]])
                except Exception:
                    pass
            if conn is not None:
                try:
                    dfl = pd.read_sql_query(
                        """
                        SELECT timestamp_utc AS timestamp, open, high, low, close, vol_quote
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
                self.bars_1m[sym] = comb
                rets = comb["close"].astype(float).pct_change().dropna().tail(1440)
                if len(rets) >= 20:
                    self.vol_1m_bps[sym] = float(max(2.0, min(50.0, float(rets.std()) * 10_000.0)))
                else:
                    self.vol_1m_bps[sym] = 8.0
            else:
                self.bars_1m[sym] = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "vol_quote", "bar_close"])
                self.vol_1m_bps[sym] = 8.0

    def _load_orderbook_snapshots(self, conn: sqlite3.Connection | None) -> None:
        if conn is None:
            return
        for sym in self.symbols:
            try:
                rows = conn.execute(
                    """
                    SELECT snapshot_ts_utc, exchange_ts_ms, best_bid, best_ask, mid_price, spread_bps,
                           bid_notional_top10_usdt, ask_notional_top10_usdt, top20_levels_json
                    FROM orderbook_snapshots
                    WHERE symbol = ?
                    ORDER BY exchange_ts_ms ASC, id ASC
                    """,
                    (sym,),
                ).fetchall()
            except Exception:
                rows = []
            snaps: list[OrderBookSnapshotLite] = []
            ts_list: list[float] = []
            for r in rows:
                try:
                    snap_dt = to_utc(str(r[0]))
                    ts_sec = float(snap_dt.timestamp())
                    lv = json.loads(str(r[8])) if r[8] else {}
                    bids = [(float(x[0]), float(x[1])) for x in (lv.get("bids") or []) if len(x) >= 2 and float(x[0]) > 0 and float(x[1]) > 0]
                    asks = [(float(x[0]), float(x[1])) for x in (lv.get("asks") or []) if len(x) >= 2 and float(x[0]) > 0 and float(x[1]) > 0]
                    bids.sort(key=lambda pair: pair[0], reverse=True)
                    asks.sort(key=lambda pair: pair[0])
                    snaps.append(
                        OrderBookSnapshotLite(
                            ts_sec=ts_sec,
                            snapshot_ts_utc=format_utc(snap_dt),
                            exchange_ts_ms=int(r[1]),
                            best_bid=float(r[2]),
                            best_ask=float(r[3]),
                            mid_price=float(r[4]),
                            spread_bps=float(r[5]),
                            bid_notional_top10=float(r[6]),
                            ask_notional_top10=float(r[7]),
                            bids=bids,
                            asks=asks,
                        )
                    )
                    ts_list.append(ts_sec)
                except Exception:
                    continue
            self.ob_by_sym[sym] = snaps
            self.ob_ts_by_sym[sym] = ts_list

    def _load_funding_schedules(self, conn: sqlite3.Connection | None) -> None:
        for sym in self.symbols:
            sched: dict[pd.Timestamp, FundingScheduleEntry] = {}
            # 1. Historical realized 8h funding parquets
            for fname in (f"{sym}_funding_8h_combined.parquet", f"{sym}_funding_8h.parquet"):
                p = self.cfg.data_dir / "core" / "derivatives" / fname
                if p.is_file():
                    try:
                        df = pd.read_parquet(p)
                        if not df.empty and "timestamp" in df.columns:
                            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                            col = "realized_rate" if "realized_rate" in df.columns else "funding_rate"
                            for row in df.itertuples(index=False):
                                r_val = getattr(row, col, None)
                                if r_val is None or not np.isfinite(float(r_val)):
                                    r_val = getattr(row, "funding_rate", None)
                                if r_val is None or not np.isfinite(float(r_val)):
                                    continue
                                b_ts = pd.Timestamp(row.timestamp).tz_convert("UTC").floor("8h")
                                sched[b_ts] = FundingScheduleEntry(
                                    boundary_ts=b_ts,
                                    boundary_utc=b_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    funding_rate=float(r_val),
                                    source="OKX_HISTORICAL_PARQUET",
                                    observed_ts_utc=b_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                )
                    except Exception:
                        pass

            # 2. Live pre-settlement funding snapshots from microstructure_stream.db
            # CRITICAL OKX SEMANTICS: next_funding_time_ms = fundingTime + 8h.
            # Therefore the rate settling at `B = next_funding_time_ms - 8h` is captured by the
            # LAST snapshot with `snapshot_ts_utc <= B` and `next_funding_time_ms == B + 8h`!
            if conn is not None:
                try:
                    rows = conn.execute(
                        """
                        SELECT snapshot_ts_utc, funding_rate_current, next_funding_time_ms
                        FROM funding_and_basis_snapshots
                        WHERE symbol = ? AND funding_rate_current IS NOT NULL AND next_funding_time_ms IS NOT NULL
                        ORDER BY id ASC
                        """,
                        (sym,),
                    ).fetchall()
                    for ts_s, fr_v, nft_ms in rows:
                        snap_ts = pd.Timestamp(to_utc(str(ts_s)))
                        next_b = pd.Timestamp(to_utc(int(nft_ms)))
                        settled_b = (next_b - pd.Timedelta(hours=8)).floor("8h")
                        # Keep only causal pre-settlement observations within 2 hours prior to settlement
                        delta_to_settle = (settled_b - snap_ts).total_seconds()
                        if -30.0 <= delta_to_settle <= 7200.0:
                            prev = sched.get(settled_b)
                            # Always keep the latest pre-settlement observation (closest to settled_b)
                            if prev is None or prev.source != "LIVE_PRE_SETTLEMENT_SNAPSHOT" or (
                                prev.observed_ts_utc is not None and str(ts_s) >= prev.observed_ts_utc
                            ):
                                sched[settled_b] = FundingScheduleEntry(
                                    boundary_ts=settled_b,
                                    boundary_utc=settled_b.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    funding_rate=float(fr_v),
                                    source="LIVE_PRE_SETTLEMENT_SNAPSHOT",
                                    observed_ts_utc=snap_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                )
                except Exception:
                    pass
            self.funding_by_sym[sym] = sched

    def match_orderbook_snapshot(
        self,
        symbol: str,
        target_ts: pd.Timestamp,
        post_window_sec: float = POST_EXEC_OB_WINDOW_SECONDS,
        pre_window_sec: float = PRE_SIGNAL_OB_WINDOW_SECONDS,
        max_obs_ts: pd.Timestamp | None = None,
        min_post_offset_sec: float = 0.0,
    ) -> tuple[OrderBookSnapshotLite | None, str, float | None]:
        """Match an observable order-book snapshot causally near `target_ts` (never exceeding `max_obs_ts`).

        Priority 1: First snapshot in `[target_ts + min_post_offset_sec, min(target_ts + min_post_offset_sec + post_window_sec, max_obs_ts)]` -> `POST_EVENT_OBSERVED`.
        Priority 2: Last snapshot in `[target_ts - pre_window_sec, min(target_ts, max_obs_ts)]` -> `PRE_EVENT_OBSERVED`.
        Priority 3: None -> `MISSING`.
        """
        snaps = self.ob_by_sym.get(symbol) or []
        ts_arr = self.ob_ts_by_sym.get(symbol) or []
        if not snaps:
            return None, "MISSING", None
        t_sec = float(target_ts.timestamp())
        max_sec = float(max_obs_ts.timestamp()) if max_obs_ts is not None else float("inf")

        # Priority 1: causal post-execution tick strictly >= target_ts + min_post_offset_sec AND <= max_obs_ts
        post_start = t_sec + max(0.0, float(min_post_offset_sec))
        idx_post = bisect.bisect_left(ts_arr, post_start)
        if idx_post < len(snaps):
            delta_from_exec = ts_arr[idx_post] - post_start
            if 0.0 <= delta_from_exec <= post_window_sec and ts_arr[idx_post] <= max_sec:
                return snaps[idx_post], "POST_EVENT_OBSERVED", round(ts_arr[idx_post] - t_sec, 3)

        # Priority 2: nearest pre-event causal snapshot strictly <= min(target_ts, max_obs_ts)
        pre_bound = min(t_sec, max_sec)
        pre_idx = bisect.bisect_right(ts_arr, pre_bound) - 1
        if pre_idx >= 0:
            delta_pre = ts_arr[pre_idx] - t_sec  # <= 0
            if abs(delta_pre) <= pre_window_sec:
                return snaps[pre_idx], "PRE_EVENT_OBSERVED", round(delta_pre, 3)
        return None, "MISSING", None

    def estimate_1m_bar_quote_volume_near(
        self,
        symbol: str,
        target_ts: pd.Timestamp,
        max_obs_ts: pd.Timestamp | None = None,
    ) -> float:
        """Causal median 1m quote volume (scaled to hourly equivalent for CostModel) strictly <= min(target_ts, max_obs_ts)."""
        df = self.bars_1m.get(symbol, pd.DataFrame())
        if df.empty:
            return 10_000_000.0
        cutoff = min(target_ts, max_obs_ts) if max_obs_ts is not None else target_ts
        sub = df[df["bar_close"] <= cutoff].tail(60)
        if sub.empty:
            return 10_000_000.0
        med_1m = float(sub["vol_quote"].median())
        if not np.isfinite(med_1m) or med_1m <= 0:
            return 10_000_000.0
        return float(med_1m * 60.0)

    def estimate_causal_vol_1m_bps(
        self,
        symbol: str,
        target_ts: pd.Timestamp,
        max_obs_ts: pd.Timestamp | None = None,
    ) -> float:
        """Strictly causal trailing <=1440-bar 1m return std in bps using ONLY bars closed <= min(target_ts, max_obs_ts)."""
        df = self.bars_1m.get(symbol, pd.DataFrame())
        if df.empty:
            return 8.0
        cutoff = min(target_ts, max_obs_ts) if max_obs_ts is not None else target_ts
        sub = df[df["bar_close"] <= cutoff].tail(1441)
        if len(sub) < 21:
            return 8.0
        rets = sub["close"].astype(float).pct_change().dropna()
        if len(rets) < 20:
            return 8.0
        sd = float(rets.std())
        if not np.isfinite(sd):
            return 8.0
        return float(max(2.0, min(50.0, sd * 10_000.0)))

    def estimate_fallback_latency_bps(
        self,
        symbol: str,
        target_ts: pd.Timestamp | None = None,
        latency_seconds: float = EXECUTION_LATENCY_SECONDS,
        max_obs_ts: pd.Timestamp | None = None,
    ) -> float:
        """Conservative non-zero causal volatility-scaled latency cost in bps when post-execution tick is unavailable."""
        if target_ts is not None:
            sigma_1m = self.estimate_causal_vol_1m_bps(symbol, target_ts, max_obs_ts=max_obs_ts)
        else:
            sigma_1m = float(self.vol_1m_bps.get(symbol, 8.0))
        scaled = 0.25 * sigma_1m * math.sqrt(max(latency_seconds, 1.0) / 60.0)
        return float(max(DEFAULT_MISSING_LATENCY_MIN_BPS, min(10.0, scaled)))

    def causal_mark_price_at(
        self,
        symbol: str,
        at_ts: pd.Timestamp,
        fallback_price: float,
    ) -> float:
        """Return strictly causal 1m close at or before `at_ts` (for boundary mark-notional funding)."""
        df = self.bars_1m.get(symbol, pd.DataFrame())
        if df.empty:
            return float(fallback_price)
        sub = df[df["bar_close"] <= at_ts]
        if sub.empty:
            return float(fallback_price)
        px = float(sub["close"].iloc[-1])
        return px if (np.isfinite(px) and px > 0.0) else float(fallback_price)

    def compute_funding_cashflows_in_window(
        self,
        symbol: str,
        position_side: str,
        notional_usdt: float,
        entry_ts: pd.Timestamp,
        exit_ts: pd.Timestamp,
        qty_base: float | None = None,
        fallback_price: float | None = None,
    ) -> dict[str, Any]:
        """Compute exact signed 8h UTC perpetual funding cashflows crossed in `(entry_ts, exit_ts]`.

        When `qty_base` is provided, marks each 8h boundary notional to the causal 1m close at `boundary_ts`
        (`qty_base * mark_px_at_boundary`) matching OKX linear USDT-SWAP funding settlement mechanics.
        Explicitly identifies any crossed 8h boundary missing observed exchange funding data and
        applies a conservative adverse fallback instead of silently assuming zero funding.
        """
        if notional_usdt <= 0 or exit_ts <= entry_ts:
            return {
                "funding_pnl_usdt": 0.0,
                "boundaries_crossed": 0,
                "observed_boundaries": 0,
                "missing_boundaries": 0,
                "events": [],
                "missing_evidence_flags": [],
            }

        # Enumerate every exact 8h UTC boundary (00:00, 08:00, 16:00 UTC) strictly inside (entry_ts, exit_ts]
        first_b = entry_ts.floor("8h") + pd.Timedelta(hours=8)
        boundaries: list[pd.Timestamp] = []
        cur = first_b
        while cur <= exit_ts:
            boundaries.append(cur)
            cur = cur + pd.Timedelta(hours=8)

        sched = self.funding_by_sym.get(symbol, {})
        total_pnl = 0.0
        obs_cnt = 0
        miss_cnt = 0
        events: list[dict[str, Any]] = []
        flags: list[str] = []

        for b_ts in boundaries:
            if qty_base is not None and qty_base > 0:
                ref_fb = fallback_price if (fallback_price and fallback_price > 0) else (notional_usdt / qty_base)
                mark_px = self.causal_mark_price_at(symbol, b_ts, ref_fb)
                settle_notional = float(qty_base * mark_px)
            else:
                settle_notional = float(notional_usdt)

            entry = sched.get(b_ts)
            if entry is not None:
                cf = TransactionCostModel.funding_cashflow_usdt(position_side, settle_notional, entry.funding_rate)
                total_pnl += cf
                obs_cnt += 1
                events.append(
                    {
                        "boundary_utc": entry.boundary_utc,
                        "funding_rate": entry.funding_rate,
                        "settlement_notional_usdt": round(settle_notional, 4),
                        "cashflow_usdt": round(cf, 6),
                        "source": entry.source,
                    }
                )
            else:
                # Never silently assume zero when an 8h funding boundary was crossed without data!
                cf = -abs(settle_notional * DEFAULT_MISSING_FUNDING_CONSERVATIVE_RATE)
                total_pnl += cf
                miss_cnt += 1
                b_iso = b_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
                flags.append(f"MISSING_FUNDING_RATE_AT_{b_iso}")
                events.append(
                    {
                        "boundary_utc": b_iso,
                        "funding_rate": None,
                        "settlement_notional_usdt": round(settle_notional, 4),
                        "cashflow_usdt": round(cf, 6),
                        "source": "MISSING_CONSERVATIVE_PENALTY",
                    }
                )

        return {
            "funding_pnl_usdt": round(total_pnl, 6),
            "boundaries_crossed": len(boundaries),
            "observed_boundaries": obs_cnt,
            "missing_boundaries": miss_cnt,
            "events": events,
            "missing_evidence_flags": flags,
        }


def walk_orderbook_levels(
    levels: list[tuple[float, float]],
    desired_notional_usdt: float,
    max_depth_sweep_fraction: float = MAX_TOP20_DEPTH_SWEEP_FRACTION,
    min_partial_fill_ratio: float = MIN_PARTIAL_FILL_RATIO,
) -> dict[str, Any]:
    """Walk L2 order-book levels `[(price, level_notional_usdt), ...]` to compute exact VWAP fill & liquidity fill ratio."""
    if desired_notional_usdt <= 0 or not levels:
        return {
            "status": "UNFILLED",
            "unfilled_reason": "EMPTY_ORDERBOOK_LEVELS",
            "available_top20_notional_usdt": 0.0,
            "fillable_cap_notional_usdt": 0.0,
            "filled_notional_usdt": 0.0,
            "fill_ratio": 0.0,
            "vwap_fill_price": 0.0,
            "best_touch_price": 0.0,
            "levels_consumed": 0,
        }

    total_avail = float(sum(max(0.0, n_u) for _, n_u in levels))
    fillable_cap = total_avail * max_depth_sweep_fraction
    if fillable_cap <= 0.0:
        return {
            "status": "UNFILLED",
            "unfilled_reason": "ZERO_AVAILABLE_LIQUIDITY",
            "available_top20_notional_usdt": 0.0,
            "fillable_cap_notional_usdt": 0.0,
            "filled_notional_usdt": 0.0,
            "fill_ratio": 0.0,
            "vwap_fill_price": 0.0,
            "best_touch_price": float(levels[0][0]),
            "levels_consumed": 0,
        }

    target_fill = min(desired_notional_usdt, fillable_cap)
    fill_ratio = target_fill / desired_notional_usdt
    if fill_ratio < min_partial_fill_ratio:
        return {
            "status": "UNFILLED",
            "unfilled_reason": f"INSUFFICIENT_TOP20_DEPTH_RATIO_{fill_ratio:.3f}_LT_{min_partial_fill_ratio:.2f}",
            "available_top20_notional_usdt": round(total_avail, 2),
            "fillable_cap_notional_usdt": round(fillable_cap, 2),
            "filled_notional_usdt": 0.0,
            "fill_ratio": round(fill_ratio, 4),
            "vwap_fill_price": 0.0,
            "best_touch_price": float(levels[0][0]),
            "levels_consumed": 0,
        }

    rem = target_fill
    base_qty_accum = 0.0
    levels_consumed = 0
    for px, lvl_notional in levels:
        if rem <= 1e-9:
            break
        if px <= 0 or lvl_notional <= 0:
            continue
        # Conservatively cap consumption at each level by max_depth_sweep_fraction so we walk realistically deep
        avail_lvl = lvl_notional * max_depth_sweep_fraction
        take = min(rem, avail_lvl)
        if take > 0:
            base_qty_accum += take / px
            rem -= take
            levels_consumed += 1

    filled_actual = target_fill - rem
    vwap_px = filled_actual / max(base_qty_accum, 1e-12)
    actual_ratio = filled_actual / desired_notional_usdt
    status = "FULL_FILL" if actual_ratio >= 0.9999 else "PARTIAL_FILL"
    return {
        "status": status,
        "unfilled_reason": None if status == "FULL_FILL" else "PARTIAL_FILL_TOP20_LIQUIDITY_CAP",
        "available_top20_notional_usdt": round(total_avail, 2),
        "fillable_cap_notional_usdt": round(fillable_cap, 2),
        "filled_notional_usdt": round(filled_actual, 4),
        "fill_ratio": round(actual_ratio, 6),
        "vwap_fill_price": float(vwap_px),
        "best_touch_price": float(levels[0][0]),
        "levels_consumed": levels_consumed,
    }


def simulate_order_execution(
    evidence: ObservableMarketEvidence,
    symbol: str,
    exec_side: str,  # "BUY" or "SELL"
    desired_notional_usdt: float,
    reference_signal_price: float,
    event_ts: pd.Timestamp,
    is_entry: bool = True,
    stress_multiplier: float = 1.0,
    latency_seconds: float = EXECUTION_LATENCY_SECONDS,
    max_obs_ts: pd.Timestamp | None = None,
) -> ExecutionFillEstimate:
    """Estimate realistic order fill price, spread, L2 walk slippage, latency, fees, and fill ratio."""
    fee_rate = evidence.cost_model.entry_fee_rate if is_entry else evidence.cost_model.exit_fee_rate
    missing_flags: list[str] = []

    # Anchor post-event OB matching strictly at >= event_ts + latency_seconds so sub-latency (<5s) ticks
    # are NEVER treated as post-latency fills and long-horizon (>20s) moves are NEVER misattributed to 5s latency!
    snap, match_kind, delta_sec = evidence.match_orderbook_snapshot(
        symbol,
        event_ts,
        post_window_sec=POST_EXEC_OB_WINDOW_SECONDS,
        pre_window_sec=PRE_SIGNAL_OB_WINDOW_SECONDS,
        max_obs_ts=max_obs_ts,
        min_post_offset_sec=latency_seconds,
    )
    if snap is not None:
        # Spread sanity gate on entry (do not reject forced exits!)
        if is_entry and snap.spread_bps > MAX_EXECUTION_SPREAD_BPS:
            return ExecutionFillEstimate(
                status="UNFILLED",
                unfilled_reason=f"WIDE_SPREAD_{snap.spread_bps:.2f}BPS_GT_{MAX_EXECUTION_SPREAD_BPS:.1f}BPS",
                side=exec_side,
                desired_notional_usdt=round(desired_notional_usdt, 4),
                filled_notional_usdt=0.0,
                fill_ratio=0.0,
                reference_signal_price=reference_signal_price,
                fill_price=0.0,
                fee_rate=fee_rate,
                fee_usdt=0.0,
                half_spread_bps=round(0.5 * snap.spread_bps, 4),
                half_spread_cost_usdt=0.0,
                book_walk_slippage_bps=0.0,
                book_walk_slippage_usdt=0.0,
                latency_drift_bps=0.0,
                latency_cost_usdt=0.0,
                total_friction_usdt=0.0,
                total_friction_bps=0.0,
                available_top20_notional_usdt=round(
                    sum(n for _, n in (snap.asks if exec_side == "BUY" else snap.bids)), 2
                ),
                evidence_source=f"OBSERVED_L2_{match_kind}",
                matched_ob_snapshot_utc=snap.snapshot_ts_utc,
                matched_ob_delta_seconds=delta_sec,
                missing_evidence_flags=[],
            )

        levels = snap.asks if exec_side == "BUY" else snap.bids
        # Forced exits (SL/TP/horizon/liq) MUST fill completely even if sweeping deeper than 50% of top-20
        sweep_frac = MAX_TOP20_DEPTH_SWEEP_FRACTION if is_entry else 1.0
        min_ratio = MIN_PARTIAL_FILL_RATIO if is_entry else 0.0
        walk = walk_orderbook_levels(
            levels,
            desired_notional_usdt,
            max_depth_sweep_fraction=sweep_frac,
            min_partial_fill_ratio=min_ratio,
        )

        if is_entry and walk["status"] == "UNFILLED":
            return ExecutionFillEstimate(
                status="UNFILLED",
                unfilled_reason=walk["unfilled_reason"],
                side=exec_side,
                desired_notional_usdt=round(desired_notional_usdt, 4),
                filled_notional_usdt=0.0,
                fill_ratio=float(walk["fill_ratio"]),
                reference_signal_price=reference_signal_price,
                fill_price=0.0,
                fee_rate=fee_rate,
                fee_usdt=0.0,
                half_spread_bps=round(0.5 * snap.spread_bps, 4),
                half_spread_cost_usdt=0.0,
                book_walk_slippage_bps=0.0,
                book_walk_slippage_usdt=0.0,
                latency_drift_bps=0.0,
                latency_cost_usdt=0.0,
                total_friction_usdt=0.0,
                total_friction_bps=0.0,
                available_top20_notional_usdt=walk["available_top20_notional_usdt"],
                evidence_source=f"OBSERVED_L2_{match_kind}",
                matched_ob_snapshot_utc=snap.snapshot_ts_utc,
                matched_ob_delta_seconds=delta_sec,
                missing_evidence_flags=[],
            )

        filled_notional = float(walk["filled_notional_usdt"]) if is_entry else float(desired_notional_usdt)
        fill_ratio = float(walk["fill_ratio"]) if is_entry else 1.0
        status = str(walk["status"]) if is_entry else "FULL_FILL"
        unfilled_reason = walk["unfilled_reason"] if is_entry else None

        mid = max(snap.mid_price, 1e-9)
        best_touch = snap.best_ask if exec_side == "BUY" else snap.best_bid
        vwap_px = float(walk["vwap_fill_price"]) if walk["vwap_fill_price"] > 0 else best_touch

        # Exact half-spread & book-walk impact relative to mid
        half_spread_bps = max(0.0, abs(best_touch - mid) / mid * 10_000.0) * stress_multiplier
        raw_walk_bps = max(0.0, abs(vwap_px - best_touch) / mid * 10_000.0)
        # If forced exit exceeds visible top-20 depth, compute notional-weighted overflow impact WITHOUT
        # double-counting base_half_spread_bps (half-spread is already charged from observed L2 above!).
        avail_top20 = float(walk["available_top20_notional_usdt"])
        if (not is_entry) and desired_notional_usdt > max(avail_top20, 1.0):
            missing_flags.append("EXIT_EXCEEDED_VISIBLE_TOP20_DEPTH")
            overflow_notional = desired_notional_usdt - avail_top20
            qvol = evidence.estimate_1m_bar_quote_volume_near(symbol, event_ts, max_obs_ts=max_obs_ts)
            raw_tot_slip_bps = evidence.cost_model.one_way_slippage_rate(overflow_notional, qvol, stress_multiplier) * 10_000.0
            pure_impact_bps = max(0.0, raw_tot_slip_bps - evidence.cost_model.params.base_half_spread_bps * stress_multiplier)
            worst_vis_px = float(levels[-1][0]) if levels else best_touch
            worst_vis_walk_bps = max(0.0, abs(worst_vis_px - best_touch) / mid * 10_000.0) * stress_multiplier
            vis_weight = max(0.0, min(1.0, avail_top20 / max(desired_notional_usdt, 1e-9)))
            ov_weight = 1.0 - vis_weight
            book_walk_bps = vis_weight * (raw_walk_bps * stress_multiplier) + ov_weight * (worst_vis_walk_bps + pure_impact_bps)
        else:
            book_walk_bps = raw_walk_bps * stress_multiplier

        # Execution latency drift:
        # On entry: if POST_EVENT_OBSERVED (strictly in [event_ts + latency, event_ts + latency + 15s]),
        # measure exact observed L2 mid-price shift from signal_price -> snap.mid_price;
        # otherwise explicitly flag MISSING_POST_SIGNAL_LATENCY_TICK and apply strictly causal vol-scaled latency cost!
        if is_entry:
            if match_kind == "POST_EVENT_OBSERVED":
                if exec_side == "BUY":
                    raw_lat_bps = (mid - reference_signal_price) / max(reference_signal_price, 1e-9) * 10_000.0
                else:
                    raw_lat_bps = (reference_signal_price - mid) / max(reference_signal_price, 1e-9) * 10_000.0
                lat_bps = raw_lat_bps
                ev_src = "OBSERVED_POST_SIGNAL_L2_BOOK"
            else:
                missing_flags.append("MISSING_POST_SIGNAL_LATENCY_TICK")
                lat_bps = evidence.estimate_fallback_latency_bps(
                    symbol, target_ts=event_ts, latency_seconds=latency_seconds, max_obs_ts=max_obs_ts
                )
                ev_src = "OBSERVED_PRE_SIGNAL_L2_BOOK_WITH_LATENCY_MODEL"
        else:
            if match_kind == "POST_EVENT_OBSERVED":
                lat_bps = 0.25 * evidence.estimate_fallback_latency_bps(
                    symbol, target_ts=event_ts, latency_seconds=latency_seconds, max_obs_ts=max_obs_ts
                ) * stress_multiplier
                ev_src = "OBSERVED_POST_EXIT_L2_BOOK"
            else:
                missing_flags.append("MISSING_POST_EXIT_LATENCY_TICK")
                lat_bps = 0.50 * evidence.estimate_fallback_latency_bps(
                    symbol, target_ts=event_ts, latency_seconds=latency_seconds, max_obs_ts=max_obs_ts
                ) * stress_multiplier
                ev_src = "OBSERVED_PRE_EXIT_L2_BOOK_WITH_LATENCY_MODEL"

        total_price_impact_bps = half_spread_bps + book_walk_bps + lat_bps
        if exec_side == "BUY":
            eff_fill_px = reference_signal_price * (1.0 + total_price_impact_bps / 10_000.0)
        else:
            eff_fill_px = reference_signal_price * (1.0 - total_price_impact_bps / 10_000.0)

        fee_usdt = filled_notional * fee_rate
        spread_usdt = filled_notional * (half_spread_bps / 10_000.0)
        walk_usdt = filled_notional * (book_walk_bps / 10_000.0)
        lat_usdt = filled_notional * (lat_bps / 10_000.0)
        tot_fric = fee_usdt + spread_usdt + walk_usdt + lat_usdt
        tot_bps = (tot_fric / max(filled_notional, 1e-9)) * 10_000.0

        return ExecutionFillEstimate(
            status=status,
            unfilled_reason=unfilled_reason,
            side=exec_side,
            desired_notional_usdt=round(desired_notional_usdt, 4),
            filled_notional_usdt=round(filled_notional, 4),
            fill_ratio=round(fill_ratio, 6),
            reference_signal_price=reference_signal_price,
            fill_price=float(eff_fill_px),
            fee_rate=fee_rate,
            fee_usdt=round(fee_usdt, 6),
            half_spread_bps=round(half_spread_bps, 4),
            half_spread_cost_usdt=round(spread_usdt, 6),
            book_walk_slippage_bps=round(book_walk_bps, 4),
            book_walk_slippage_usdt=round(walk_usdt, 6),
            latency_drift_bps=round(lat_bps, 4),
            latency_cost_usdt=round(lat_usdt, 6),
            total_friction_usdt=round(tot_fric, 6),
            total_friction_bps=round(tot_bps, 4),
            available_top20_notional_usdt=walk["available_top20_notional_usdt"],
            evidence_source=ev_src,
            matched_ob_snapshot_utc=snap.snapshot_ts_utc,
            matched_ob_delta_seconds=delta_sec,
            missing_evidence_flags=missing_flags,
        )

    # Fallback when NO observable L2 snapshot exists near event_ts:
    # NEVER silently assume zero spread, slippage, or latency! Explicitly flag missing evidence.
    missing_flags.append("MISSING_ENTRY_ORDERBOOK_EVIDENCE" if is_entry else "MISSING_EXIT_ORDERBOOK_EVIDENCE")
    qvol = evidence.estimate_1m_bar_quote_volume_near(symbol, event_ts, max_obs_ts=max_obs_ts)
    if is_entry:
        capped = evidence.cost_model.cap_notional_by_liquidity(desired_notional_usdt, qvol)
        ratio = capped / max(desired_notional_usdt, 1e-9)
        if ratio < MIN_PARTIAL_FILL_RATIO:
            return ExecutionFillEstimate(
                status="UNFILLED",
                unfilled_reason="MISSING_OB_VOLUME_PARTICIPATION_CAP_UNFILLED",
                side=exec_side,
                desired_notional_usdt=round(desired_notional_usdt, 4),
                filled_notional_usdt=0.0,
                fill_ratio=round(ratio, 4),
                reference_signal_price=reference_signal_price,
                fill_price=0.0,
                fee_rate=fee_rate,
                fee_usdt=0.0,
                half_spread_bps=round(evidence.cost_model.params.base_half_spread_bps * stress_multiplier, 4),
                half_spread_cost_usdt=0.0,
                book_walk_slippage_bps=0.0,
                book_walk_slippage_usdt=0.0,
                latency_drift_bps=0.0,
                latency_cost_usdt=0.0,
                total_friction_usdt=0.0,
                total_friction_bps=0.0,
                available_top20_notional_usdt=None,
                evidence_source="MISSING_OB_CONSERVATIVE_FALLBACK_MODEL",
                matched_ob_snapshot_utc=None,
                matched_ob_delta_seconds=None,
                missing_evidence_flags=missing_flags,
            )
        filled_notional = float(capped)
        fill_ratio = float(ratio)
        status = "FULL_FILL" if fill_ratio >= 0.9999 else "PARTIAL_FILL"
        unfilled_reason = None if status == "FULL_FILL" else "PARTIAL_FILL_VOLUME_PARTICIPATION_CAP"
    else:
        filled_notional = float(desired_notional_usdt)
        fill_ratio = 1.0
        status = "FULL_FILL"
        unfilled_reason = None

    half_spread_bps = float(evidence.cost_model.params.base_half_spread_bps * stress_multiplier)
    total_slip_rate = evidence.cost_model.one_way_slippage_rate(filled_notional, qvol, stress_multiplier)
    impact_bps = max(0.0, total_slip_rate * 10_000.0 - half_spread_bps)
    lat_bps = evidence.estimate_fallback_latency_bps(
        symbol, target_ts=event_ts, latency_seconds=latency_seconds, max_obs_ts=max_obs_ts
    ) * stress_multiplier

    total_px_bps = half_spread_bps + impact_bps + lat_bps
    if exec_side == "BUY":
        eff_fill_px = reference_signal_price * (1.0 + total_px_bps / 10_000.0)
    else:
        eff_fill_px = reference_signal_price * (1.0 - total_px_bps / 10_000.0)

    fee_usdt = filled_notional * fee_rate
    spread_usdt = filled_notional * (half_spread_bps / 10_000.0)
    walk_usdt = filled_notional * (impact_bps / 10_000.0)
    lat_usdt = filled_notional * (lat_bps / 10_000.0)
    tot_fric = fee_usdt + spread_usdt + walk_usdt + lat_usdt
    tot_bps = (tot_fric / max(filled_notional, 1e-9)) * 10_000.0

    return ExecutionFillEstimate(
        status=status,
        unfilled_reason=unfilled_reason,
        side=exec_side,
        desired_notional_usdt=round(desired_notional_usdt, 4),
        filled_notional_usdt=round(filled_notional, 4),
        fill_ratio=round(fill_ratio, 6),
        reference_signal_price=reference_signal_price,
        fill_price=float(eff_fill_px),
        fee_rate=fee_rate,
        fee_usdt=round(fee_usdt, 6),
        half_spread_bps=round(half_spread_bps, 4),
        half_spread_cost_usdt=round(spread_usdt, 6),
        book_walk_slippage_bps=round(impact_bps, 4),
        book_walk_slippage_usdt=round(walk_usdt, 6),
        latency_drift_bps=round(lat_bps, 4),
        latency_cost_usdt=round(lat_usdt, 6),
        total_friction_usdt=round(tot_fric, 6),
        total_friction_bps=round(tot_bps, 4),
        available_top20_notional_usdt=None,
        evidence_source="MISSING_OB_CONSERVATIVE_FALLBACK_MODEL",
        matched_ob_snapshot_utc=None,
        matched_ob_delta_seconds=None,
        missing_evidence_flags=missing_flags,
    )


def summarize_observable_exchange_evidence(evidence: ObservableMarketEvidence) -> dict[str, Any]:
    """Summarize observable L2 book, funding, and 1m bar coverage for execution cost auditing."""
    per_sym: dict[str, Any] = {}
    for sym in evidence.symbols:
        snaps = evidence.ob_by_sym.get(sym, [])
        spreads = [s.spread_bps for s in snaps]
        bid10 = [s.bid_notional_top10 for s in snaps]
        ask10 = [s.ask_notional_top10 for s in snaps]
        top20_bid = [sum(n for _, n in s.bids) for s in snaps]
        top20_ask = [sum(n for _, n in s.asks) for s in snaps]
        sched = evidence.funding_by_sym.get(sym, {})
        live_fund = [e for e in sched.values() if e.source == "LIVE_PRE_SETTLEMENT_SNAPSHOT"]
        hist_fund = [e for e in sched.values() if e.source == "OKX_HISTORICAL_PARQUET"]
        bars = evidence.bars_1m.get(sym, pd.DataFrame())

        # Empirical top-20 order-book walk slippage benchmarks across 10k/30k/100k order sizes
        sample_snaps = snaps[-50:] if len(snaps) > 50 else snaps
        walk_bench: dict[str, Any] = {}
        for size_usd in (3_333.33, 10_000.0, 33_333.33, 100_000.0):
            buy_bps: list[float] = []
            sell_bps: list[float] = []
            partial_cnt = 0
            unfilled_cnt = 0
            for s in sample_snaps:
                wb = walk_orderbook_levels(s.asks, size_usd)
                ws = walk_orderbook_levels(s.bids, size_usd)
                for w, touch, arr in ((wb, s.best_ask, buy_bps), (ws, s.best_bid, sell_bps)):
                    if w["status"] == "UNFILLED":
                        unfilled_cnt += 1
                    else:
                        if w["status"] == "PARTIAL_FILL":
                            partial_cnt += 1
                        arr.append(abs(w["vwap_fill_price"] - touch) / max(s.mid_price, 1e-9) * 10_000.0)
            walk_bench[f"order_{int(round(size_usd))}usd"] = {
                "samples_evaluated": len(sample_snaps) * 2,
                "median_buy_walk_bps": round(float(np.median(buy_bps)), 4) if buy_bps else None,
                "p95_buy_walk_bps": round(float(np.percentile(buy_bps, 95)), 4) if buy_bps else None,
                "median_sell_walk_bps": round(float(np.median(sell_bps)), 4) if sell_bps else None,
                "p95_sell_walk_bps": round(float(np.percentile(sell_bps, 95)), 4) if sell_bps else None,
                "partial_fill_count": partial_cnt,
                "unfilled_count": unfilled_cnt,
            }

        per_sym[sym] = {
            "orderbook_snapshots_count": len(snaps),
            "orderbook_first_utc": snaps[0].snapshot_ts_utc if snaps else None,
            "orderbook_last_utc": snaps[-1].snapshot_ts_utc if snaps else None,
            "observed_spread_bps_median": round(float(np.median(spreads)), 4) if spreads else None,
            "observed_spread_bps_p95": round(float(np.percentile(spreads, 95)), 4) if spreads else None,
            "observed_top10_bid_depth_median_usdt": round(float(np.median(bid10)), 2) if bid10 else None,
            "observed_top10_ask_depth_median_usdt": round(float(np.median(ask10)), 2) if ask10 else None,
            "observed_top20_bid_depth_median_usdt": round(float(np.median(top20_bid)), 2) if top20_bid else None,
            "observed_top20_ask_depth_median_usdt": round(float(np.median(top20_ask)), 2) if top20_ask else None,
            "empirical_1m_volatility_bps": round(evidence.vol_1m_bps.get(sym, 8.0), 3),
            "bars_1m_count": int(len(bars)),
            "bars_1m_last_close_utc": bars["bar_close"].iloc[-1].strftime("%Y-%m-%dT%H:%M:%SZ") if not bars.empty else None,
            "funding_historical_8h_records": len(hist_fund),
            "funding_live_pre_settlement_8h_records": len(live_fund),
            "funding_live_boundaries": [
                {"boundary_utc": e.boundary_utc, "rate": e.funding_rate, "observed_ts_utc": e.observed_ts_utc}
                for e in sorted(live_fund, key=lambda x: x.boundary_ts)
            ],
            "l2_orderbook_walk_benchmarks_recent50": walk_bench,
        }

    return {
        "execution_parameters": {
            "okx_perp_taker_fee_rate": evidence.cost_model.params.taker_fee_rate,
            "okx_perp_maker_fee_rate": evidence.cost_model.params.maker_fee_rate,
            "liquidation_fee_rate": evidence.cost_model.params.liquidation_fee_rate,
            "execution_latency_seconds": EXECUTION_LATENCY_SECONDS,
            "post_signal_ob_match_window_seconds": POST_SIGNAL_OB_WINDOW_SECONDS,
            "pre_signal_ob_match_window_seconds": PRE_SIGNAL_OB_WINDOW_SECONDS,
            "max_top20_depth_sweep_fraction": MAX_TOP20_DEPTH_SWEEP_FRACTION,
            "min_partial_fill_ratio": MIN_PARTIAL_FILL_RATIO,
            "max_execution_spread_bps": MAX_EXECUTION_SPREAD_BPS,
            "stop_or_liq_exit_stress_mult": STOP_OR_LIQ_EXIT_STRESS_MULT,
            "missing_latency_floor_bps": DEFAULT_MISSING_LATENCY_MIN_BPS,
            "missing_funding_conservative_penalty_rate": DEFAULT_MISSING_FUNDING_CONSERVATIVE_RATE,
        },
        "per_symbol_evidence": per_sym,
    }
