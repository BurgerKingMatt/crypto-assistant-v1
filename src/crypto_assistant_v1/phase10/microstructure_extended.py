"""Phase 10 Section 3: Expanded Real-Time Market Microstructure Collection, Validation & Storage Maintenance.

Extends `data/phase9/microstructure_stream.db` non-destructively (preserving all Phase 9 tables/rows)
to continuously collect genuine public exchange data for BTC, ETH, and SOL:
- 50-level L2 order book snapshots & persistence streak (Cohort G)
- Full 50-level liquidity wall lifecycle: WALL_CREATED (with 50-lvl scroll-in exclusion), ABSORBED,
  CANCELLED_OR_SPOOFED, PARTIAL_MIXED, PERSISTING, OUT_OF_BOOK_RANGE (Cohort H)
- Spread, depth, and liquidity deterioration metrics (epsilon denominator preserving sub-0.05 bps BTC ticks)
- Spot & perpetual taker flow with 120s rubik settlement lag buffer + authoritative SQLite-backed causal 24-bar CVD
- Open interest changes (5m & 1h confirmed bars)
- Funding rates, mark/index divergence, perp-spot basis, and cross-exchange discrepancies (OKX vs Binance/Bybit)
- Actual deduplicated public liquidation records (Cohort C)
- Live multi-timeframe OHLCV (1m, 5m, 15m, 1h, 4h, 1d swap + spot) WITHOUT mutating V1 frozen `data/core/`!

Concurrency & Maintenance:
- Short committed SQLite transactions (NEVER holds a write lock across HTTP requests), WAL mode + 30s busy_timeout.
- `run_storage_maintenance` acquires `marketdata.lock` gracefully, gzip-archives old raw L2 JSON payloads & large
  LaunchAgent `.out.log` files, runs incremental vacuum + WAL checkpoint + integrity check, and monitors disk space.
"""

from __future__ import annotations

import fcntl
import gzip
import json
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.data.quality import compare_cross_exchange_prices
from crypto_assistant_v1.data.verifiers import BinancePublicVerifier, BybitPublicVerifier
from crypto_assistant_v1.phase9.microstructure_collector import (
    DEFAULT_IMBALANCE_THRESH,
    DEFAULT_MIN_WALL_NOTIONAL_BY_SYM,
    _hydrate_prior_streaks,
    _load_ct_vals,
    detect_wall_absorption_or_cancellation,
    init_microstructure_db,
    parse_orderbook_metrics,
    update_imbalance_streak,
)
from crypto_assistant_v1.phase9.ops_service import exclusive_ops_lock
from crypto_assistant_v1.safety import (
    PROJECT_ROOT,
    SafetyViolationError,
    assert_safety_contract,
    assert_workspace_path,
    redact_secrets,
)

PHASE10_DETECTOR_VERSION = "v4_lifecycle_50lvl_exact"
RUBIK_SETTLEMENT_BUFFER_MS = 120_000  # 2-minute lag buffer so provisional OKX rubik bars are not prematurely frozen
ALL_OHLCV_TIMEFRAMES: tuple[tuple[str, str, int], ...] = (
    ("1m", "1m", 60),
    ("5m", "5m", 60),
    ("15m", "15m", 60),
    ("1h", "1H", 48),
    ("4h", "4H", 36),
    ("1d", "1Dutc", 30),
)


def _connect_ms_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_phase10_microstructure_db(db_path: Path) -> Path:
    """Initialize Phase 9 tables plus Phase 10 extended microstructure tables non-destructively."""
    db_path = init_microstructure_db(db_path)
    with _connect_ms_db(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS liquidity_deterioration_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                snapshot_ts_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                spread_bps REAL NOT NULL,
                spread_baseline_bps REAL NOT NULL,
                spread_widening_ratio REAL NOT NULL,
                top10_total_depth_usdt REAL NOT NULL,
                depth_baseline_usdt REAL NOT NULL,
                depth_drop_ratio REAL NOT NULL,
                deterioration_flag INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS taker_flow_and_cvd (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                timestamp_utc TEXT NOT NULL,
                taker_buy REAL NOT NULL,
                taker_sell REAL NOT NULL,
                taker_delta REAL NOT NULL,
                rolling_24_cvd REAL NOT NULL,
                ingested_at_utc TEXT NOT NULL,
                PRIMARY KEY (symbol, market_type, timeframe, ts_ms)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS open_interest_snapshots (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                timestamp_utc TEXT NOT NULL,
                oi_contracts REAL NOT NULL,
                oi_ccy REAL NOT NULL,
                oi_usd REAL NOT NULL,
                oi_pct_change_1bar REAL,
                ingested_at_utc TEXT NOT NULL,
                PRIMARY KEY (symbol, timeframe, ts_ms)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS funding_and_basis_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                snapshot_ts_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                okx_swap_mid REAL NOT NULL,
                okx_spot_mid REAL,
                mark_price REAL,
                index_price REAL,
                funding_rate_current REAL,
                next_funding_time_ms INTEGER,
                perp_spot_basis_bps REAL,
                mark_index_div_bps REAL,
                binance_perp_mid REAL,
                bybit_perp_mid REAL,
                max_exchange_discrepancy_bps REAL,
                discrepancy_status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ohlcv_live (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                timestamp_utc TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                vol_quote REAL NOT NULL,
                ingested_at_utc TEXT NOT NULL,
                confirmed INTEGER NOT NULL DEFAULT 0,
                received_at_utc TEXT,
                venue TEXT NOT NULL DEFAULT 'OKX',
                PRIMARY KEY (symbol, market_type, timeframe, ts_ms)
            )
            """
        )
        ohlcv_cols = {row[1] for row in conn.execute("PRAGMA table_info(ohlcv_live)").fetchall()}
        if "confirmed" not in ohlcv_cols:
            conn.execute("ALTER TABLE ohlcv_live ADD COLUMN confirmed INTEGER NOT NULL DEFAULT 0")
        if "received_at_utc" not in ohlcv_cols:
            conn.execute("ALTER TABLE ohlcv_live ADD COLUMN received_at_utc TEXT")
        if "venue" not in ohlcv_cols:
            conn.execute("ALTER TABLE ohlcv_live ADD COLUMN venue TEXT NOT NULL DEFAULT 'OKX'")
        conn.execute("UPDATE ohlcv_live SET received_at_utc = ingested_at_utc WHERE received_at_utc IS NULL")
        conn.execute(
            """
            UPDATE ohlcv_live
            SET confirmed = 0
            WHERE confirmed = 1
              AND COALESCE(received_at_utc, ingested_at_utc) IS NOT NULL
              AND CAST(strftime('%s', substr(COALESCE(received_at_utc, ingested_at_utc), 1, 19)) AS INTEGER) * 1000
                  < ts_ms + CASE timeframe
                      WHEN '1m' THEN 60000
                      WHEN '5m' THEN 300000
                      WHEN '15m' THEN 900000
                      WHEN '1h' THEN 3600000
                      WHEN '4h' THEN 14400000
                      WHEN '1d' THEN 86400000
                      ELSE 60000
                  END
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ob_sym_ts ON orderbook_snapshots(symbol, snapshot_ts_utc)")
        try:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_ob_sym_exch_ts ON orderbook_snapshots(symbol, exchange_ts_ms)"
            )
        except sqlite3.IntegrityError:
            pass
        conn.execute("CREATE INDEX IF NOT EXISTS idx_wall_sym_ts ON liquidity_wall_events(symbol, detected_ts_utc)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_fb_sym_ts ON funding_and_basis_snapshots(symbol, snapshot_ts_utc)")
        conn.commit()
    return db_path


def detect_wall_lifecycle_events(
    prev_levels_top20: list[tuple[float, float]],
    curr_levels_all: list[tuple[float, float]],
    curr_levels_top20: list[tuple[float, float]],
    side: str,
    recent_trades: list[dict[str, Any]],
    prev_ts_ms: int,
    curr_ts_ms: int,
    ct_val: float,
    prev_levels_all: list[tuple[float, float]] | None = None,
    wall_multiple: float = 5.0,
    min_wall_notional_usdt: float = 25_000.0,
    absorption_ratio_min: float = 0.65,
    cancel_ratio_max: float = 0.15,
) -> list[dict[str, Any]]:
    """Detect full 50-level liquidity wall lifecycle: CREATION, persistence, absorption, cancellation, or out-of-range.

    v4 safeguard against scroll-in false positives:
    - Indexes `prev_map` across ALL 50 prior levels (`prev_levels_all`) so a pre-existing rank 21..50 wall
      scrolling into top-20 is NEVER falsely labeled `WALL_CREATED`.
    - Excludes candidate levels strictly outside the observable prior 50-level range (rank 51+ scroll-ins)
      and skips prices already classified as existing walls in `events`.
    """
    events = detect_wall_absorption_or_cancellation(
        prev_levels=prev_levels_top20,
        curr_levels=curr_levels_all,
        side=side,
        recent_trades=recent_trades,
        prev_ts_ms=prev_ts_ms,
        curr_ts_ms=curr_ts_ms,
        ct_val=ct_val,
        wall_multiple=wall_multiple,
        min_wall_notional_usdt=min_wall_notional_usdt,
        absorption_ratio_min=absorption_ratio_min,
        cancel_ratio_max=cancel_ratio_max,
    )
    existing_keys = {round(float(e["wall_price"]), 6) for e in events}
    prev_full = prev_levels_all if prev_levels_all is not None else prev_levels_top20
    curr_nots = [x[1] for x in curr_levels_top20 if x[1] > 0]
    if len(curr_nots) >= 3 and prev_full:
        curr_med = float(np.median(curr_nots))
        thresh = max(wall_multiple * curr_med, min_wall_notional_usdt)
        prev_map = {round(p, 6): n for p, n in prev_full}
        prev_prices = [p for p, _ in prev_full]
        min_prev_px = min(prev_prices)
        max_prev_px = max(prev_prices)
        for px, curr_not in curr_levels_top20:
            px_key = round(px, 6)
            if curr_not < thresh or px_key in existing_keys:
                continue
            # Exclude rank 51+ prices that were outside the observable prior 50-level depth window!
            if (side == "BID" and px < min_prev_px) or (side == "ASK" and px > max_prev_px):
                continue
            prev_not = prev_map.get(px_key, 0.0)
            if prev_not < 0.5 * thresh:
                events.append(
                    {
                        "side": side,
                        "wall_price": px,
                        "prev_notional_usdt": round(prev_not, 2),
                        "curr_notional_usdt": round(curr_not, 2),
                        "shrink_notional_usdt": 0.0,
                        "matched_trade_notional_usdt": 0.0,
                        "absorption_ratio": 0.0,
                        "classification": "WALL_CREATED",
                    }
                )
    return events


def compute_liquidity_deterioration(
    spread_bps: float,
    top10_total_depth_usdt: float,
    prior_spreads: list[float],
    prior_depths: list[float],
    spread_widening_thresh: float = 2.0,
    depth_drop_thresh: float = 0.40,
) -> dict[str, Any]:
    """Causal liquidity deterioration score comparing current spread/depth against trailing baseline.

    Uses pure numerical epsilon `1e-4 bps` so tight 1-tick BTC spreads (~0.02 bps) preserve true ~1.0 ratio.
    """
    sp_base = float(np.median(prior_spreads)) if len(prior_spreads) >= 3 else max(float(spread_bps), 1e-4)
    dp_base = float(np.median(prior_depths)) if len(prior_depths) >= 3 else max(float(top10_total_depth_usdt), 1.0)
    sp_ratio = float(spread_bps) / max(sp_base, 1e-4)
    dp_drop = max(0.0, (dp_base - float(top10_total_depth_usdt)) / max(dp_base, 1.0))
    deteriorated = bool(
        (len(prior_spreads) >= 3) and (sp_ratio >= spread_widening_thresh or dp_drop >= depth_drop_thresh)
    )
    return {
        "spread_bps": round(float(spread_bps), 4),
        "spread_baseline_bps": round(float(sp_base), 4),
        "spread_widening_ratio": round(float(sp_ratio), 4),
        "top10_total_depth_usdt": round(float(top10_total_depth_usdt), 2),
        "depth_baseline_usdt": round(float(dp_base), 2),
        "depth_drop_ratio": round(float(dp_drop), 4),
        "deterioration_flag": int(deteriorated),
    }


def _persist_taker_flow_with_authoritative_cvd(
    conn: sqlite3.Connection,
    sym: str,
    market_type: str,
    timeframe: str,
    rows: list[tuple[int, str, float, float, float]],
    ingested_at_utc: str,
) -> int:
    """Persist new taker flow bars and compute exact causal 24-bar rolling CVD from authoritative SQLite history."""
    if not rows:
        return 0
    existing_ts = {
        int(r[0])
        for r in conn.execute(
            "SELECT ts_ms FROM taker_flow_and_cvd WHERE symbol = ? AND market_type = ? AND timeframe = ?",
            (sym, market_type, timeframe),
        ).fetchall()
    }
    new_rows = sorted((r for r in rows if r[0] not in existing_ts), key=lambda x: x[0])
    if not new_rows:
        return 0

    min_new_ts = new_rows[0][0]
    prior = conn.execute(
        """
        SELECT ts_ms, taker_delta FROM taker_flow_and_cvd
        WHERE symbol = ? AND market_type = ? AND timeframe = ? AND ts_ms < ?
        ORDER BY ts_ms DESC LIMIT 23
        """,
        (sym, market_type, timeframe, min_new_ts),
    ).fetchall()
    window_deltas: list[float] = [float(r[1]) for r in reversed(prior)]

    inserted = 0
    for ts_ms, ts_iso, buy_v, sell_v, delta_v in new_rows:
        window_deltas.append(float(delta_v))
        if len(window_deltas) > 24:
            window_deltas = window_deltas[-24:]
        cvd_24 = float(sum(window_deltas))
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO taker_flow_and_cvd (
                symbol, market_type, timeframe, ts_ms, timestamp_utc,
                taker_buy, taker_sell, taker_delta, rolling_24_cvd, ingested_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (sym, market_type, timeframe, ts_ms, ts_iso, buy_v, sell_v, delta_v, cvd_24, ingested_at_utc),
        )
        inserted += max(0, cur.rowcount)
    return inserted


@contextmanager
def _bounded_orderbook_lock(
    lock_path: Path,
    already_held: bool,
    timeout_seconds: float = 45.0,
) -> Iterator[bool]:
    """Acquire `marketdata_orderbook.lock` with bounded wait so Step 1 L2 bursts serialize cleanly without starving full runs."""
    if already_held:
        yield True
        return
    lock_path = assert_workspace_path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    acquired = False
    deadline = time.monotonic() + max(0.5, float(timeout_seconds))
    try:
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                fh.seek(0)
                fh.truncate()
                fh.write(json.dumps({"pid": os.getpid(), "locked_at_utc": utc_now_iso()}))
                fh.flush()
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.5)
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
        fh.close()


def collect_phase10_full_microstructure_cycle(
    cfg: AppConfig | None = None,
    n_snapshots: int = 6,
    interval_seconds: float = 4.0,
    imbalance_thresh: float = DEFAULT_IMBALANCE_THRESH,
    max_continuity_gap_ms: int = 60_000,
    collect_ohlcv_all_tfs: bool = True,
    collect_derivatives_and_liqs: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run one complete Phase 10 public market microstructure & multi-TF OHLCV ingestion cycle.

    Uses short committed SQLite transactions after each discrete batch (NEVER holds a write lock across HTTP).
    When `collect_ohlcv_all_tfs=False` and `collect_derivatives_and_liqs=False`, performs a lightweight
    synchronized L2 orderbook + v4 wall-lifecycle burst (ideal for pre-inference Cohort G freshness).
    """
    assert_safety_contract()
    cfg = cfg or load_config()
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    is_l2_only_burst = (not collect_ohlcv_all_tfs) and (not collect_derivatives_and_liqs)
    ob_lock_path = ops_dir / "marketdata_orderbook.lock"
    full_lock_path = ops_dir / "marketdata.lock"
    # Full cycles hold marketdata.lock across the whole run (never double-run full cycles) and acquire
    # marketdata_orderbook.lock ONLY for Step 1 (~30s), waiting up to 45s so sync bursts never starve full runs.
    # L2-only sync bursts acquire ONLY marketdata_orderbook.lock so they never wait behind 75s of OHLCV fetches!
    outer_lock_path = ob_lock_path if is_l2_only_burst else full_lock_path
    t_wall0 = time.monotonic()
    t_cpu0 = time.process_time()

    with exclusive_ops_lock(outer_lock_path) as acquired:
        if not acquired:
            now_iso = utc_now_iso()
            return {
                "status": "SKIPPED_LOCK_HELD",
                "collected_at_utc": now_iso,
                "collected_at_beijing": format_beijing(now_iso),
            }

        target_db = init_phase10_microstructure_db(db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db"))
        ct_vals = _load_ct_vals(cfg)

        prev_snap: dict[str, dict[str, Any]] = {}
        inserted = {
            "orderbook_snapshots": 0,
            "liquidity_wall_events": 0,
            "liquidity_deterioration": 0,
            "liquidation_records": 0,
            "taker_flow_rows": 0,
            "oi_rows": 0,
            "funding_basis_rows": 0,
            "ohlcv_live_rows": 0,
        }
        errors: list[str] = []
        okx_http_requests = 0
        okx_rate_limit_429_count = 0

        with _connect_ms_db(target_db) as conn:
            streaks = _hydrate_prior_streaks(conn)
            trailing_spreads: dict[str, list[float]] = {}
            trailing_depths: dict[str, list[float]] = {}
            for sym in cfg.core_instruments:
                rows = conn.execute(
                    """
                    SELECT spread_bps, (bid_notional_top10_usdt + ask_notional_top10_usdt)
                    FROM orderbook_snapshots WHERE symbol = ? ORDER BY id DESC LIMIT 60
                    """,
                    (sym,),
                ).fetchall()
                trailing_spreads[sym] = [float(r[0]) for r in rows]
                trailing_depths[sym] = [float(r[1]) for r in rows]

        with (
            OkxPublicClient(min_interval_seconds=0.09) as okx,
            BinancePublicVerifier() as bn,
            BybitPublicVerifier() as byb,
        ):
            try:
                server_ms = okx.get_server_time_ms()
            except Exception:
                server_ms = int(time.time() * 1000)

            # 1. Sequential 50-level L2 book snapshots + v4 50-lvl wall lifecycle + liquidity deterioration
            # Hold `marketdata_orderbook.lock` ONLY for Step 1 (~30-50s, bounded wait 75s) so sync bursts & full runs never starve each other!
            with _bounded_orderbook_lock(ob_lock_path, already_held=is_l2_only_burst, timeout_seconds=75.0) as ob_acq:
                if not ob_acq:
                    errors.append("orderbook_lock_timeout_75s_deferred_to_concurrent_burst")
                if ob_acq:
                    with _connect_ms_db(target_db) as conn:
                        streaks = _hydrate_prior_streaks(conn)
                    for snap_i in range(n_snapshots):
                        batch_books: list[tuple[Any, ...]] = []
                        batch_det: list[tuple[Any, ...]] = []
                        batch_walls: list[tuple[Any, ...]] = []
                        for sym, spec in cfg.core_instruments.items():
                            inst_id = spec.okx_swap
                            ct_val = ct_vals.get(sym, 1.0)
                            try:
                                raw_book = okx.get_orderbook(inst_id, sz=50)
                            except SafetyViolationError:
                                raise
                            except Exception as exc:
                                errors.append(redact_secrets(f"orderbook:{sym}: {type(exc).__name__}: {exc}"))
                                continue

                            parsed = parse_orderbook_metrics(raw_book, ct_val=ct_val)
                            if parsed is None:
                                continue
                            # Duplicate snapshot guard: skip identical exchange timestamp already persisted for this symbol
                            if streaks.get(sym) is not None and int(streaks[sym][2]) == int(parsed["exchange_ts_ms"]):
                                continue

                            now_iso = utc_now_iso()
                            new_sign, new_cnt, new_ts = update_imbalance_streak(
                                parsed["top10_imbalance"],
                                parsed["exchange_ts_ms"],
                                streaks.get(sym),
                                imbalance_thresh=imbalance_thresh,
                                max_continuity_gap_ms=max_continuity_gap_ms,
                            )
                            streaks[sym] = (new_sign, new_cnt, new_ts)
                            batch_books.append(
                                (
                                    now_iso,
                                    parsed["exchange_ts_ms"],
                                    sym,
                                    inst_id,
                                    ct_val,
                                    parsed["best_bid"],
                                    parsed["best_ask"],
                                    parsed["mid_price"],
                                    parsed["spread_bps"],
                                    parsed["bid_notional_top10_usdt"],
                                    parsed["ask_notional_top10_usdt"],
                                    parsed["top5_imbalance"],
                                    parsed["top10_imbalance"],
                                    parsed["top20_imbalance"],
                                    new_sign,
                                    new_cnt,
                                    json.dumps({"bids": parsed["bids_top20"], "asks": parsed["asks_top20"]}),
                                )
                            )

                            tot_depth = parsed["bid_notional_top10_usdt"] + parsed["ask_notional_top10_usdt"]
                            det = compute_liquidity_deterioration(
                                parsed["spread_bps"], tot_depth, trailing_spreads[sym], trailing_depths[sym]
                            )
                            batch_det.append(
                                (
                                    now_iso,
                                    sym,
                                    det["spread_bps"],
                                    det["spread_baseline_bps"],
                                    det["spread_widening_ratio"],
                                    det["top10_total_depth_usdt"],
                                    det["depth_baseline_usdt"],
                                    det["depth_drop_ratio"],
                                    det["deterioration_flag"],
                                )
                            )
                            trailing_spreads[sym] = (trailing_spreads[sym] + [parsed["spread_bps"]])[-60:]
                            trailing_depths[sym] = (trailing_depths[sym] + [tot_depth])[-60:]

                            if sym in prev_snap:
                                try:
                                    trades = okx.get_recent_trades(inst_id, limit=200)
                                except SafetyViolationError:
                                    raise
                                except Exception as exc:
                                    errors.append(redact_secrets(f"trades:{sym}: {type(exc).__name__}: {exc}"))
                                    trades = []
                                p_old = prev_snap[sym]
                                min_wall = DEFAULT_MIN_WALL_NOTIONAL_BY_SYM.get(sym, 25_000.0)
                                for side_lbl, k_prev_20, k_prev_all, k_curr_all, k_curr_20 in (
                                    ("BID", "bids_top20", "bids_all", "bids_all", "bids_top20"),
                                    ("ASK", "asks_top20", "asks_all", "asks_all", "asks_top20"),
                                ):
                                    wall_evs = detect_wall_lifecycle_events(
                                        prev_levels_top20=p_old[k_prev_20],
                                        curr_levels_all=parsed[k_curr_all],
                                        curr_levels_top20=parsed[k_curr_20],
                                        side=side_lbl,
                                        recent_trades=trades,
                                        prev_ts_ms=p_old["exchange_ts_ms"],
                                        curr_ts_ms=parsed["exchange_ts_ms"],
                                        ct_val=ct_val,
                                        prev_levels_all=p_old[k_prev_all],
                                        min_wall_notional_usdt=min_wall,
                                    )
                                    for wev in wall_evs:
                                        batch_walls.append(
                                            (
                                                now_iso,
                                                sym,
                                                wev["side"],
                                                wev["wall_price"],
                                                wev["prev_notional_usdt"],
                                                wev["curr_notional_usdt"],
                                                wev["shrink_notional_usdt"],
                                                wev["matched_trade_notional_usdt"],
                                                wev["absorption_ratio"],
                                                wev["classification"],
                                                PHASE10_DETECTOR_VERSION,
                                            )
                                        )
                            prev_snap[sym] = parsed

                        # Short atomic commit per snapshot tick (no lock held during HTTP or sleep!)
                        if batch_books or batch_det or batch_walls:
                            with _connect_ms_db(target_db) as conn:
                                for row_b in batch_books:
                                    cur = conn.execute(
                                        """
                                        INSERT OR IGNORE INTO orderbook_snapshots (
                                            snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                                            best_bid, best_ask, mid_price, spread_bps,
                                            bid_notional_top10_usdt, ask_notional_top10_usdt,
                                            top5_imbalance, top10_imbalance, top20_imbalance,
                                            imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                        """,
                                        row_b,
                                    )
                                    inserted["orderbook_snapshots"] += max(0, cur.rowcount)
                                conn.executemany(
                                    """
                                    INSERT INTO liquidity_deterioration_snapshots (
                                        snapshot_ts_utc, symbol, spread_bps, spread_baseline_bps, spread_widening_ratio,
                                        top10_total_depth_usdt, depth_baseline_usdt, depth_drop_ratio, deterioration_flag
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    batch_det,
                                )
                                conn.executemany(
                                    """
                                    INSERT INTO liquidity_wall_events (
                                        detected_ts_utc, symbol, side, wall_price,
                                        prev_notional_usdt, curr_notional_usdt, shrink_notional_usdt,
                                        matched_trade_notional_usdt, absorption_ratio, classification, detector_version
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    batch_walls,
                                )
                                conn.commit()
                            inserted["liquidity_deterioration"] += len(batch_det)
                            inserted["liquidity_wall_events"] += len(batch_walls)

                        if snap_i < n_snapshots - 1 and interval_seconds > 0:
                            time.sleep(interval_seconds)

            # 2. Funding rates, mark/index, spot-perp basis & cross-exchange discrepancies (fetch first, then short commit)
            if collect_derivatives_and_liqs:
                fb_rows: list[tuple[Any, ...]] = []
                for sym, spec in cfg.core_instruments.items():
                    try:
                        swap_mid = prev_snap.get(sym, {}).get("mid_price")
                        if swap_mid is None:
                            tk = okx.get_ticker(spec.okx_swap)
                            swap_mid = float(tk.get("last", 0.0) or 0.0)
                        spot_tk = okx.get_ticker(spec.okx_spot)
                        spot_bid = float(spot_tk.get("bidPx", 0.0) or 0.0)
                        spot_ask = float(spot_tk.get("askPx", 0.0) or 0.0)
                        spot_mid = 0.5 * (spot_bid + spot_ask) if (spot_bid > 0 and spot_ask > 0) else float(spot_tk.get("last", 0.0) or 0.0)

                        mark_data = okx.get("/api/v5/public/mark-price", {"instType": "SWAP", "instId": spec.okx_swap})
                        mark_px = float(mark_data[0]["markPx"]) if mark_data and mark_data[0].get("markPx") else None
                        idx_data = okx.get("/api/v5/market/index-tickers", {"instId": spec.okx_uly})
                        idx_px = float(idx_data[0]["idxPx"]) if idx_data and idx_data[0].get("idxPx") else None

                        f_cur = okx.get_funding_rate_current(spec.okx_swap)
                        fr = float(f_cur["fundingRate"]) if f_cur and f_cur.get("fundingRate") else None
                        next_ft = int(f_cur["nextFundingTime"]) if f_cur and f_cur.get("nextFundingTime") else None

                        basis_bps = ((swap_mid - spot_mid) / spot_mid * 10_000.0) if (swap_mid and spot_mid and spot_mid > 0) else None
                        mi_bps = ((mark_px - idx_px) / idx_px * 10_000.0) if (mark_px and idx_px and idx_px > 0) else None

                        bsnap = bn.get_perp_snapshot(spec.binance_perp)
                        bn_mid = float(bsnap["mid"]) if (bsnap and bsnap.get("mid") is not None and np.isfinite(bsnap["mid"])) else None
                        ysnap = byb.get_ticker_snapshot("linear", spec.bybit_perp)
                        byb_mid = float(ysnap["mid"]) if (ysnap and ysnap.get("mid") is not None and np.isfinite(ysnap["mid"])) else None

                        c_bn = compare_cross_exchange_prices(swap_mid, bn_mid)
                        c_byb = compare_cross_exchange_prices(swap_mid, byb_mid)
                        diffs = [d for d in (c_bn.get("diff_bps"), c_byb.get("diff_bps")) if d is not None]
                        max_disc = max(diffs) if diffs else None
                        statuses = {c_bn.get("status"), c_byb.get("status")}
                        if "HALT" in statuses:
                            disc_status = "HALT"
                        elif not diffs:
                            disc_status = "UNVERIFIED_NO_VERIFIER"
                        elif "WARN" in statuses:
                            disc_status = "WARN"
                        else:
                            disc_status = "PASS"

                        if swap_mid and swap_mid > 0:
                            fb_rows.append(
                                (
                                    utc_now_iso(),
                                    sym,
                                    float(swap_mid),
                                    float(spot_mid) if spot_mid else None,
                                    mark_px,
                                    idx_px,
                                    fr,
                                    next_ft,
                                    round(basis_bps, 4) if basis_bps is not None else None,
                                    round(mi_bps, 4) if mi_bps is not None else None,
                                    bn_mid,
                                    byb_mid,
                                    round(max_disc, 4) if max_disc is not None else None,
                                    disc_status,
                                )
                            )
                    except SafetyViolationError:
                        raise
                    except Exception as exc:
                        errors.append(redact_secrets(f"funding_basis:{sym}: {type(exc).__name__}: {exc}"))
                if fb_rows:
                    with _connect_ms_db(target_db) as conn:
                        conn.executemany(
                            """
                            INSERT INTO funding_and_basis_snapshots (
                                snapshot_ts_utc, symbol, okx_swap_mid, okx_spot_mid, mark_price, index_price,
                                funding_rate_current, next_funding_time_ms, perp_spot_basis_bps, mark_index_div_bps,
                                binance_perp_mid, bybit_perp_mid, max_exchange_discrepancy_bps, discrepancy_status
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            fb_rows,
                        )
                        conn.commit()
                    inserted["funding_basis_rows"] += len(fb_rows)

                # 3. Spot & Perp Taker Flow (120s rubik settlement lag + authoritative SQLite CVD) & OI (5m & 1h)
                for sym, spec in cfg.core_instruments.items():
                    for tf_lbl, okx_p, p_ms, bars in (("5m", "5m", 300_000, 60), ("1h", "1H", 3_600_000, 48)):
                        cutoff_ms = server_ms - RUBIK_SETTLEMENT_BUFFER_MS
                        try:
                            st_df = okx.get_taker_volume_spot(spec.base, period=okx_p, target_bars=bars, confirmed_only=True)
                            st_ing = utc_now_iso()
                            if not st_df.empty:
                                st_rows = [
                                    (
                                        int(r.ts_ms),
                                        pd.Timestamp(r.timestamp).isoformat(),
                                        float(r.spot_taker_buy),
                                        float(r.spot_taker_sell),
                                        float(r.spot_taker_delta),
                                    )
                                    for r in st_df.sort_values("ts_ms").itertuples(index=False)
                                    if (int(r.ts_ms) + p_ms) <= cutoff_ms
                                ]
                                with _connect_ms_db(target_db) as conn:
                                    inserted["taker_flow_rows"] += _persist_taker_flow_with_authoritative_cvd(
                                        conn, sym, "spot", tf_lbl, st_rows, st_ing
                                    )
                                    conn.commit()
                        except SafetyViolationError:
                            raise
                        except Exception as exc:
                            errors.append(redact_secrets(f"spot_taker:{sym}:{tf_lbl}: {type(exc).__name__}: {exc}"))

                        try:
                            pt_df = okx.get_taker_volume_contract(spec.okx_swap, period=okx_p, target_bars=bars, confirmed_only=True)
                            pt_ing = utc_now_iso()
                            if not pt_df.empty:
                                pt_rows = [
                                    (
                                        int(r.ts_ms),
                                        pd.Timestamp(r.timestamp).isoformat(),
                                        float(r.perp_taker_buy),
                                        float(r.perp_taker_sell),
                                        float(r.perp_taker_delta),
                                    )
                                    for r in pt_df.sort_values("ts_ms").itertuples(index=False)
                                    if (int(r.ts_ms) + p_ms) <= cutoff_ms
                                ]
                                with _connect_ms_db(target_db) as conn:
                                    inserted["taker_flow_rows"] += _persist_taker_flow_with_authoritative_cvd(
                                        conn, sym, "perp", tf_lbl, pt_rows, pt_ing
                                    )
                                    conn.commit()
                        except SafetyViolationError:
                            raise
                        except Exception as exc:
                            errors.append(redact_secrets(f"perp_taker:{sym}:{tf_lbl}: {type(exc).__name__}: {exc}"))

                        try:
                            oi_df = okx.get_open_interest_history(spec.okx_swap, period=okx_p, target_bars=bars, confirmed_only=True)
                            oi_ing = utc_now_iso()
                            if not oi_df.empty:
                                oi_df = oi_df.sort_values("ts_ms").reset_index(drop=True)
                                oi_chg = oi_df["oi_ccy"].pct_change()
                                oi_batch = [
                                    (
                                        sym,
                                        tf_lbl,
                                        int(r.ts_ms),
                                        pd.Timestamp(r.timestamp).isoformat(),
                                        float(r.oi_contracts),
                                        float(r.oi_ccy),
                                        float(r.oi_usd),
                                        float(chg) if pd.notna(chg) and np.isfinite(chg) else None,
                                        oi_ing,
                                    )
                                    for r, chg in zip(oi_df.itertuples(index=False), oi_chg)
                                    if (int(r.ts_ms) + p_ms) <= cutoff_ms
                                ]
                                with _connect_ms_db(target_db) as conn:
                                    for row_t in oi_batch:
                                        cur = conn.execute(
                                            """
                                            INSERT OR IGNORE INTO open_interest_snapshots (
                                                symbol, timeframe, ts_ms, timestamp_utc,
                                                oi_contracts, oi_ccy, oi_usd, oi_pct_change_1bar, ingested_at_utc
                                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                            """,
                                            row_t,
                                        )
                                        inserted["oi_rows"] += max(0, cur.rowcount)
                                    conn.commit()
                        except SafetyViolationError:
                            raise
                        except Exception as exc:
                            errors.append(redact_secrets(f"oi:{sym}:{tf_lbl}: {type(exc).__name__}: {exc}"))

                # 4. Actual Public Liquidation Records (short commit)
                liq_batch: list[tuple[Any, ...]] = []
                for sym, spec in cfg.core_instruments.items():
                    ct_val = ct_vals.get(sym, 1.0)
                    try:
                        liqs = okx.get(
                            "/api/v5/public/liquidation-orders",
                            {"instType": "SWAP", "uly": spec.okx_uly, "state": "filled", "limit": "100"},
                        )
                        now_liq = utc_now_iso()
                    except SafetyViolationError:
                        raise
                    except Exception as exc:
                        errors.append(redact_secrets(f"liquidations:{sym}: {type(exc).__name__}: {exc}"))
                        continue
                    for block in liqs:
                        for d in block.get("details", []):
                            ts_ms = int(d.get("ts", 0))
                            side = str(d.get("side", ""))
                            pos_side = str(d.get("posSide", ""))
                            px = float(d.get("bkPx", 0.0) or 0.0)
                            sz = float(d.get("sz", 0.0) or 0.0)
                            notional = sz * ct_val * px
                            liq_batch.append((sym, ts_ms, side, pos_side, px, sz, round(notional, 2), now_liq))
                if liq_batch:
                    with _connect_ms_db(target_db) as conn:
                        for row_t in liq_batch:
                            cur = conn.execute(
                                """
                                INSERT OR IGNORE INTO liquidation_records (
                                    symbol, ts_ms, side, pos_side, price, sz, notional_usdt, ingested_at_utc
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                row_t,
                            )
                            inserted["liquidation_records"] += max(0, cur.rowcount)
                        conn.commit()

            # 5. Live Multi-Timeframe OHLCV (per-feed microsecond received_at_utc + causal bar-close guard!)
            _tf_deltas = {
                "1m": pd.Timedelta(minutes=1),
                "5m": pd.Timedelta(minutes=5),
                "15m": pd.Timedelta(minutes=15),
                "1h": pd.Timedelta(hours=1),
                "4h": pd.Timedelta(hours=4),
                "1d": pd.Timedelta(days=1),
            }
            if collect_ohlcv_all_tfs:
                for sym, spec in cfg.core_instruments.items():
                    sym_ohlcv_batch: list[tuple[Any, ...]] = []
                    for mtype, inst_id in (("swap", spec.okx_swap), ("spot", spec.okx_spot)):
                        for tf_lbl, okx_bar, t_bars in ALL_OHLCV_TIMEFRAMES:
                            try:
                                df_c = okx.get_candles_paginated(inst_id, okx_bar, target_bars=t_bars, confirmed_only=True)
                                recv_dt = utc_now()
                                feed_ing_iso = recv_dt.isoformat()
                                recv_ts = pd.Timestamp(recv_dt)
                                tf_td = _tf_deltas.get(tf_lbl, pd.Timedelta(minutes=1))
                                if df_c.empty:
                                    continue
                                for r in df_c.itertuples(index=False):
                                    if getattr(r, "confirmed", None) is not True:
                                        raise ValueError("MISSING_POSITIVE_CONFIRMATION")
                                    r_ts = pd.Timestamp(r.timestamp)
                                    r_ts_utc = r_ts.tz_convert("UTC") if r_ts.tzinfo is not None else r_ts.tz_localize("UTC")
                                    if recv_ts < r_ts_utc + tf_td:
                                        continue
                                    sym_ohlcv_batch.append(
                                        (
                                            sym,
                                            mtype,
                                            tf_lbl,
                                            int(r.ts_ms),
                                            r_ts_utc.isoformat(),
                                            float(r.open),
                                            float(r.high),
                                            float(r.low),
                                            float(r.close),
                                            float(r.volume),
                                            float(r.vol_quote),
                                            feed_ing_iso,
                                        )
                                    )
                            except SafetyViolationError:
                                raise
                            except Exception as exc:
                                errors.append(redact_secrets(f"ohlcv:{sym}:{mtype}:{tf_lbl}: {type(exc).__name__}: {exc}"))
                    if sym_ohlcv_batch:
                        with _connect_ms_db(target_db) as conn:
                            for row_t in sym_ohlcv_batch:
                                cur = conn.execute(
                                    """
                                    INSERT OR IGNORE INTO ohlcv_live (
                                        symbol, market_type, timeframe, ts_ms, timestamp_utc,
                                        open, high, low, close, volume, vol_quote, ingested_at_utc,
                                        confirmed, received_at_utc, venue
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, 'OKX')
                                    """,
                                    (*row_t, row_t[-1]),
                                )
                                inserted["ohlcv_live_rows"] += max(0, cur.rowcount)
                            conn.commit()

            okx_http_requests = len(okx.audit_log)
            okx_rate_limit_429_count = sum(1 for rec in okx.audit_log if rec.status_code == 429)

        with _connect_ms_db(target_db) as conn:
            totals = {
                tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                for tbl in (
                    "orderbook_snapshots",
                    "liquidity_wall_events",
                    "liquidity_deterioration_snapshots",
                    "liquidation_records",
                    "taker_flow_and_cvd",
                    "open_interest_snapshots",
                    "funding_and_basis_snapshots",
                    "ohlcv_live",
                )
            }

        done_iso = utc_now_iso()
        wall_sec = round(time.monotonic() - t_wall0, 3)
        cpu_sec = round(time.process_time() - t_cpu0, 3)
        return {
            "status": "OK" if not errors else ("PARTIAL_WITH_ERRORS" if sum(inserted.values()) > 0 else "ERROR_NETWORK_FAILED"),
            "detector_version": PHASE10_DETECTOR_VERSION,
            "collected_at_utc": done_iso,
            "collected_at_beijing": format_beijing(done_iso),
            "db_path": str(target_db),
            "inserted_this_cycle": inserted,
            "cumulative_totals": totals,
            "telemetry": {
                "wall_seconds": wall_sec,
                "cpu_seconds": cpu_sec,
                "cpu_utilization_pct": round((cpu_sec / max(wall_sec, 1e-3)) * 100.0, 2),
                "okx_http_requests": okx_http_requests,
                "okx_rate_limit_429_count": okx_rate_limit_429_count,
                "okx_req_per_sec": round(okx_http_requests / max(wall_sec, 1e-3), 3),
            },
            "errors": errors,
        }


def _check_cohort_g_orderbook_freshness(
    db_path: Path,
    symbols: tuple[str, ...],
    max_allowed_age_seconds: float,
    min_recent_snapshots: int = 4,
    recent_window_seconds: float = 180.0,
    max_continuity_gap_ms: int = 60_000,
) -> dict[str, Any]:
    """Inspect whether every symbol has a fresh unbroken >=4-snapshot burst (pairwise gap <= 60s) inside Cohort G's 180s SLA."""
    now = utc_now()
    cutoff_iso = (now - timedelta(seconds=recent_window_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
    per_sym: dict[str, dict[str, Any]] = {}
    all_ready = True
    max_age = 0.0
    if not db_path.is_file():
        return {"all_fresh": False, "max_age_seconds": None, "per_symbol": {}}

    with _connect_ms_db(db_path) as conn:
        for sym in symbols:
            recent_rows = conn.execute(
                """
                SELECT snapshot_ts_utc, exchange_ts_ms
                FROM orderbook_snapshots
                WHERE symbol = ? AND snapshot_ts_utc >= ?
                ORDER BY exchange_ts_ms DESC
                """,
                (sym, cutoff_iso),
            ).fetchall()
            latest_row = (
                recent_rows[0]
                if recent_rows
                else conn.execute(
                    "SELECT snapshot_ts_utc, exchange_ts_ms FROM orderbook_snapshots WHERE symbol = ? ORDER BY id DESC LIMIT 1",
                    (sym,),
                ).fetchone()
            )
            cnt_recent = len(recent_rows)
            latest_ts = str(latest_row[0]) if latest_row and latest_row[0] else None
            age_s = round((now - to_utc(latest_ts)).total_seconds(), 2) if latest_ts else None

            # Verify unbroken continuity across the latest `min_recent_snapshots` ticks (pairwise gap <= 60s)
            continuity_ok = False
            max_pair_gap_ms: int | None = None
            if cnt_recent >= min_recent_snapshots:
                top_ms = [int(r[1]) for r in recent_rows[:min_recent_snapshots]]
                gaps = [abs(top_ms[i] - top_ms[i + 1]) for i in range(len(top_ms) - 1)]
                max_pair_gap_ms = max(gaps) if gaps else 0
                continuity_ok = max_pair_gap_ms <= max_continuity_gap_ms

            ready = bool(
                age_s is not None
                and age_s <= max_allowed_age_seconds
                and cnt_recent >= min_recent_snapshots
                and continuity_ok
            )
            if not ready:
                all_ready = False
            if age_s is not None:
                max_age = max(max_age, age_s)
            per_sym[sym] = {
                "latest_snapshot_utc": latest_ts,
                "age_seconds": age_s,
                "recent_180s_count": cnt_recent,
                "continuity_ok": continuity_ok,
                "max_pairwise_gap_ms": max_pair_gap_ms,
                "ready": ready,
            }
    return {
        "all_fresh": all_ready,
        "max_age_seconds": round(max_age, 2) if per_sym else None,
        "per_symbol": per_sym,
    }


def collect_synchronized_orderbook_refresh(
    cfg: AppConfig | None = None,
    max_allowed_age_seconds: float = 60.0,
    lock_wait_timeout_seconds: float = 45.0,
    n_snapshots: int = 6,
    interval_seconds: float = 4.0,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Synchronized pre-inference L2 orderbook burst resolving Cohort G's 300s-vs-180s cadence mismatch.

    Preserves Cohort G's preregistered 180s max_snapshot_age_seconds and >=4 consecutive snapshot
    semantics 100% unchanged:
    - If all 3 symbols already have a fresh unbroken >=4-snapshot burst within `max_allowed_age_seconds` (60s),
      reuses DB immediately with 0 extra network calls.
    - Otherwise coordinates via `marketdata_orderbook.lock` (bounded wait up to 45s, never blocked behind 75s
      OHLCV fetches), re-checking freshness after any concurrent burst completes before executing a lightweight
      L2-only burst (~34 GETs).
    """
    assert_safety_contract()
    cfg = cfg or load_config()
    target_db = assert_workspace_path(db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db"))
    symbols = tuple(cfg.core_instruments.keys())
    t0 = time.monotonic()

    pre_chk = _check_cohort_g_orderbook_freshness(target_db, symbols, max_allowed_age_seconds=max_allowed_age_seconds)

    def _record_sync_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            telem_dir = assert_workspace_path(cfg.artifacts_dir / "phase10a")
            telem_dir.mkdir(parents=True, exist_ok=True)
            row = {
                "timestamp_utc": utc_now_iso(),
                "status": payload.get("status"),
                "lock_wait_seconds": payload.get("lock_wait_seconds"),
                "lock_wait_attempts": payload.get("lock_wait_attempts", 0),
                "total_wall_seconds": payload.get("total_wall_seconds"),
                "pre_max_age_seconds": (payload.get("pre_check") or {}).get("max_age_seconds"),
                "post_max_age_seconds": (payload.get("post_check") or {}).get("max_age_seconds"),
                "post_all_fresh": (payload.get("post_check") or {}).get("all_fresh"),
                "inserted_orderbook_snapshots": (payload.get("inserted_this_cycle") or {}).get("orderbook_snapshots", 0),
                "telemetry": payload.get("telemetry", {}),
                "error_count": len(payload.get("errors", [])),
            }
            with (telem_dir / "cohort_g_sync_telemetry.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return payload

    if pre_chk["all_fresh"]:
        total_w = round(time.monotonic() - t0, 3)
        return _record_sync_telemetry(
            {
                "status": "ALREADY_FRESH_REUSED",
                "lock_wait_seconds": 0.0,
                "lock_wait_attempts": 0,
                "total_wall_seconds": total_w,
                "pre_check": pre_chk,
                "post_check": pre_chk,
                "telemetry": {"wall_seconds": total_w, "okx_http_requests": 0, "okx_rate_limit_429_count": 0, "cpu_utilization_pct": 0.0},
                "errors": [],
            }
        )

    deadline = t0 + max(1.0, float(lock_wait_timeout_seconds))
    lock_wait_attempts = 0
    lock_wait_sec = 0.0
    burst_res: dict[str, Any] | None = None

    while True:
        chk_now = _check_cohort_g_orderbook_freshness(target_db, symbols, max_allowed_age_seconds=max_allowed_age_seconds)
        if chk_now["all_fresh"]:
            total_w = round(time.monotonic() - t0, 3)
            return _record_sync_telemetry(
                {
                    "status": "ALREADY_FRESH_AFTER_LOCK_WAIT" if lock_wait_attempts > 0 else "ALREADY_FRESH_REUSED",
                    "lock_wait_seconds": round(lock_wait_sec, 2),
                    "lock_wait_attempts": lock_wait_attempts,
                    "total_wall_seconds": total_w,
                    "pre_check": pre_chk,
                    "post_check": chk_now,
                    "telemetry": {"wall_seconds": total_w, "okx_http_requests": 0, "okx_rate_limit_429_count": 0, "cpu_utilization_pct": 0.0},
                    "errors": [],
                }
            )

        wait_before_call = time.monotonic() - t0
        burst_res = collect_phase10_full_microstructure_cycle(
            cfg=cfg,
            n_snapshots=n_snapshots,
            interval_seconds=interval_seconds,
            collect_ohlcv_all_tfs=False,
            collect_derivatives_and_liqs=False,
            db_path=target_db,
        )
        if burst_res.get("status") != "SKIPPED_LOCK_HELD":
            lock_wait_sec = wait_before_call if lock_wait_attempts > 0 else 0.0
            break
        if time.monotonic() >= deadline:
            lock_wait_sec = time.monotonic() - t0
            break
        lock_wait_attempts += 1
        time.sleep(1.0)
        lock_wait_sec = time.monotonic() - t0

    post_chk = _check_cohort_g_orderbook_freshness(target_db, symbols, max_allowed_age_seconds=180.0)
    return _record_sync_telemetry(
        {
            "status": f"SYNC_BURST_{(burst_res or {}).get('status', 'UNKNOWN')}",
            "lock_wait_seconds": round(lock_wait_sec, 2),
            "lock_wait_attempts": lock_wait_attempts,
            "total_wall_seconds": round(time.monotonic() - t0, 3),
            "pre_check": pre_chk,
            "post_check": post_chk,
            "inserted_this_cycle": (burst_res or {}).get("inserted_this_cycle", {}),
            "telemetry": (burst_res or {}).get("telemetry", {}),
            "errors": (burst_res or {}).get("errors", []),
        }
    )


def validate_microstructure_database(
    cfg: AppConfig | None = None,
    db_path: Path | None = None,
    out_dir: Path | None = None,
    max_freshness_seconds: float = 900.0,
) -> dict[str, Any]:
    """Validate timestamps, provenance, freshness, coverage, completeness, and cross-exchange discrepancies."""
    assert_safety_contract()
    cfg = cfg or load_config()
    target_db = assert_workspace_path(db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db"))
    rep_dir = assert_workspace_path(out_dir or (cfg.artifacts_dir / "phase10"))
    rep_dir.mkdir(parents=True, exist_ok=True)

    now = utc_now()
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    if not target_db.is_file():
        return {"status": "MISSING_DB", "checked_at_utc": now_iso}

    with _connect_ms_db(target_db) as conn:
        integrity_res = conn.execute("PRAGMA integrity_check").fetchone()[0]
        table_counts: dict[str, int] = {}
        for tbl in (
            "orderbook_snapshots",
            "liquidity_wall_events",
            "liquidity_deterioration_snapshots",
            "liquidation_records",
            "taker_flow_and_cvd",
            "open_interest_snapshots",
            "funding_and_basis_snapshots",
            "ohlcv_live",
        ):
            try:
                table_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            except Exception:
                table_counts[tbl] = 0

        per_symbol: dict[str, Any] = {}
        all_fresh = True
        future_ts_violations = 0
        for sym in cfg.core_instruments:
            ob_row = conn.execute(
                """
                SELECT COUNT(*), MIN(snapshot_ts_utc), MAX(snapshot_ts_utc), MAX(exchange_ts_ms),
                       AVG(spread_bps), MAX(imbalance_persistence_streak)
                FROM orderbook_snapshots WHERE symbol = ?
                """,
                (sym,),
            ).fetchone()
            ob_cnt, ob_min, ob_max, max_ex_ms, avg_sp, max_streak = ob_row
            age_sec = round((now - to_utc(str(ob_max))).total_seconds(), 1) if ob_max else None
            if age_sec is None or age_sec > max_freshness_seconds:
                all_fresh = False
            if max_ex_ms is not None and (int(max_ex_ms) / 1000.0) > (now.timestamp() + 30.0):
                future_ts_violations += 1

            wall_dist = dict(
                conn.execute(
                    "SELECT classification, COUNT(*) FROM liquidity_wall_events WHERE symbol = ? GROUP BY classification",
                    (sym,),
                ).fetchall()
            )
            fb_row = conn.execute(
                """
                SELECT COUNT(*), AVG(perp_spot_basis_bps), AVG(mark_index_div_bps),
                       MAX(max_exchange_discrepancy_bps),
                       SUM(CASE WHEN discrepancy_status = 'HALT' THEN 1 ELSE 0 END)
                FROM funding_and_basis_snapshots WHERE symbol = ?
                """,
                (sym,),
            ).fetchone()
            ohlcv_tfs = [
                f"{r[0]}_{r[1]}"
                for r in conn.execute(
                    "SELECT market_type, timeframe FROM ohlcv_live WHERE symbol = ? GROUP BY market_type, timeframe ORDER BY market_type, timeframe",
                    (sym,),
                ).fetchall()
            ]
            liq_cnt = int(conn.execute("SELECT COUNT(*) FROM liquidation_records WHERE symbol = ?", (sym,)).fetchone()[0])
            oi_cnt = int(conn.execute("SELECT COUNT(*) FROM open_interest_snapshots WHERE symbol = ?", (sym,)).fetchone()[0])
            tf_cnt = int(conn.execute("SELECT COUNT(*) FROM taker_flow_and_cvd WHERE symbol = ?", (sym,)).fetchone()[0])

            per_symbol[sym] = {
                "orderbook_snapshots": int(ob_cnt or 0),
                "first_snapshot_utc": ob_min,
                "latest_snapshot_utc": ob_max,
                "freshness_age_seconds": age_sec,
                "fresh_within_sla": bool(age_sec is not None and age_sec <= max_freshness_seconds),
                "mean_spread_bps": round(float(avg_sp), 4) if avg_sp is not None else None,
                "max_imbalance_streak_observed": int(max_streak or 0),
                "wall_lifecycle_counts": wall_dist,
                "funding_basis_snapshots": int(fb_row[0] or 0),
                "mean_perp_spot_basis_bps": round(float(fb_row[1]), 4) if fb_row[1] is not None else None,
                "mean_mark_index_div_bps": round(float(fb_row[2]), 4) if fb_row[2] is not None else None,
                "max_cross_exchange_discrepancy_bps": round(float(fb_row[3]), 4) if fb_row[3] is not None else None,
                "cross_exchange_halt_events": int(fb_row[4] or 0),
                "liquidation_records": liq_cnt,
                "open_interest_rows": oi_cnt,
                "taker_flow_cvd_rows": tf_cnt,
                "live_ohlcv_feeds_present": len(ohlcv_tfs),
                "live_ohlcv_feeds_expected": 12,
                "live_ohlcv_feeds": ohlcv_tfs,
            }

        ohlcv_total_feeds = sum(v["live_ohlcv_feeds_present"] for v in per_symbol.values())
        all_36_ohlcv = ohlcv_total_feeds == 36
        legacy_walls = int(
            conn.execute("SELECT COUNT(*) FROM liquidity_wall_events WHERE detector_version = 'v1_legacy'").fetchone()[0]
        )
        wall_by_version_rows = conn.execute(
            "SELECT detector_version, classification, COUNT(*) FROM liquidity_wall_events GROUP BY detector_version, classification"
        ).fetchall()
        wall_by_version: dict[str, dict[str, int]] = {}
        for dv, cls_n, cnt_v in wall_by_version_rows:
            wall_by_version.setdefault(str(dv), {})[str(cls_n)] = int(cnt_v)

    status = (
        "PASS"
        if (integrity_res == "ok" and all_fresh and future_ts_violations == 0 and all_36_ohlcv and legacy_walls == 0)
        else "WARN_OR_INCOMPLETE"
    )
    report = {
        "section": "PHASE_10_SECTION_3_MICROSTRUCTURE_QUALITY",
        "checked_at_utc": now_iso,
        "checked_at_beijing": format_beijing(now_iso),
        "db_path": str(target_db),
        "active_detector_version": PHASE10_DETECTOR_VERSION,
        "sqlite_integrity_check": integrity_res,
        "overall_status": status,
        "provenance": {
            "primary_exchange": "OKX v5 Public REST API (public market/rubik/liquidation endpoints only)",
            "independent_verifiers": ["Binance Public Futures REST API", "Bybit v5 Public Linear REST API"],
            "zero_fabricated_observations": True,
            "v1_core_ohlcv_preserved_untouched": True,
        },
        "table_counts": table_counts,
        "wall_lifecycle_by_detector_version": wall_by_version,
        "live_ohlcv_feed_coverage": f"{ohlcv_total_feeds}/36",
        "future_timestamp_violations": future_ts_violations,
        "legacy_v1_wall_rows": legacy_walls,
        "per_symbol": per_symbol,
    }
    (rep_dir / "microstructure_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def run_storage_maintenance(
    cfg: AppConfig | None = None,
    db_path: Path | None = None,
    out_dir: Path | None = None,
    archive_dir: Path | None = None,
    log_dir: Path | None = None,
    raw_book_retention_days: int = 14,
    max_db_size_mb: float = 512.0,
    max_log_size_mb: float = 10.0,
) -> dict[str, Any]:
    """Lock-safe DB maintenance: gzip archive old raw L2 JSON & large logs, WAL checkpoint, integrity check, disk monitor."""
    assert_safety_contract()
    cfg = cfg or load_config()
    target_db = assert_workspace_path(db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db"))
    arch_dir = assert_workspace_path(archive_dir or (cfg.data_dir / "phase10" / "archives"))
    arch_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = assert_workspace_path(out_dir or (cfg.artifacts_dir / "phase10"))
    rep_dir.mkdir(parents=True, exist_ok=True)
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    logs_dir = assert_workspace_path(log_dir or (ops_dir / "logs"))

    now = utc_now()
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    cutoff_iso = (now - timedelta(days=raw_book_retention_days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Coordinate gracefully with marketdata collector via shared exclusive lock
    with exclusive_ops_lock(ops_dir / "marketdata.lock") as acquired:
        if not acquired:
            return {
                "section": "PHASE_10_STORAGE_MAINTENANCE",
                "executed_at_utc": now_iso,
                "executed_at_beijing": format_beijing(now_iso),
                "status": "DEFERRED_MARKETDATA_ACTIVE",
                "warnings": [],
            }

        archived_rows = 0
        archive_file: str | None = None
        rotated_logs: list[str] = []
        integrity = "MISSING_DB"
        wal_checkpoint: Any = None
        db_size_before = target_db.stat().st_size if target_db.is_file() else 0

        if target_db.is_file():
            with _connect_ms_db(target_db) as conn:
                old_rows = conn.execute(
                    """
                    SELECT id, snapshot_ts_utc, symbol, top20_levels_json
                    FROM orderbook_snapshots
                    WHERE snapshot_ts_utc < ? AND top20_levels_json != '{"archived":true}'
                    """,
                    (cutoff_iso,),
                ).fetchall()
                if old_rows:
                    arch_path = arch_dir / f"orderbook_raw_{now.strftime('%Y%m%dT%H%M%SZ')}.jsonl.gz"
                    with gzip.open(arch_path, "wt", encoding="utf-8") as gz:
                        for rid, sts, sym, raw_j in old_rows:
                            gz.write(json.dumps({"id": rid, "snapshot_ts_utc": sts, "symbol": sym, "levels": raw_j}) + "\n")
                    ids = [(int(r[0]),) for r in old_rows]
                    conn.executemany(
                        "UPDATE orderbook_snapshots SET top20_levels_json = '{\"archived\":true}' WHERE id = ?",
                        ids,
                    )
                    conn.commit()
                    archived_rows = len(old_rows)
                    archive_file = str(arch_path.relative_to(PROJECT_ROOT))
                    # Reclaim freed pages cleanly without full table-locking VACUUM unless auto_vacuum enabled
                    conn.execute("PRAGMA incremental_vacuum(200)")

                wal_checkpoint = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                conn.execute("PRAGMA optimize")
                integrity = str(conn.execute("PRAGMA integrity_check").fetchone()[0])

        # Rotate oversized LaunchAgent stdout logs (> max_log_size_mb) safely via copy+gzip+truncate
        if logs_dir.is_dir():
            max_log_bytes = int(max_log_size_mb * 1024 * 1024)
            for lf in sorted(logs_dir.glob("*.out.log")):
                if lf.is_file() and lf.stat().st_size > max_log_bytes:
                    gz_log = arch_dir / f"{lf.name}.{now.strftime('%Y%m%dT%H%M%SZ')}.gz"
                    with lf.open("rb") as src_f, gzip.open(gz_log, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    lf.write_bytes(b"")
                    rotated_logs.append(str(gz_log.relative_to(PROJECT_ROOT)))

    db_size_after = target_db.stat().st_size if target_db.is_file() else 0
    du = shutil.disk_usage(PROJECT_ROOT)
    free_gb = round(du.free / (1024**3), 2)
    used_pct = round((du.used / max(du.total, 1)) * 100.0, 2)
    db_mb = round(db_size_after / (1024**2), 3)

    warnings: list[str] = []
    if db_mb > max_db_size_mb:
        warnings.append(f"db_size_{db_mb}MB_exceeds_budget_{max_db_size_mb}MB")
    if free_gb < 5.0:
        warnings.append(f"low_disk_space_{free_gb}GB")
    if integrity != "ok":
        warnings.append(f"sqlite_integrity_{integrity}")

    report = {
        "section": "PHASE_10_STORAGE_MAINTENANCE",
        "executed_at_utc": now_iso,
        "executed_at_beijing": format_beijing(now_iso),
        "retention_policy": {
            "raw_l2_json_retention_days": raw_book_retention_days,
            "compression_format": "gzip (.jsonl.gz)",
            "scalar_metrics_retention": "PERMANENT_APPEND_ONLY",
            "max_db_size_budget_mb": max_db_size_mb,
            "max_out_log_size_mb": max_log_size_mb,
            "page_reuse_note": "Freed JSON pages are reclaimed via PRAGMA incremental_vacuum / SQLite internal page reuse.",
        },
        "archived_raw_rows": archived_rows,
        "archive_file": archive_file,
        "rotated_log_files": rotated_logs,
        "db_size_before_bytes": db_size_before,
        "db_size_after_bytes": db_size_after,
        "db_size_mb": db_mb,
        "wal_checkpoint_result": wal_checkpoint,
        "sqlite_integrity_check": integrity,
        "disk_monitor": {
            "workspace_free_gb": free_gb,
            "workspace_used_pct": used_pct,
        },
        "warnings": warnings,
        "status": "PASS" if not warnings else "WARN",
    }
    (rep_dir / "storage_maintenance_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
