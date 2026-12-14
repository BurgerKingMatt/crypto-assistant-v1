"""Phase 9 Sections 3 & 7: Prospective Market Microstructure Stream Collector (Challengers C, G, H).

Collects genuine public real-time OKX L2 order books (depth 50), recent executed trades, and actual
liquidation orders into append-only SQLite (`data/phase9/microstructure_stream.db`) to build a
true prospective dataset for Challengers C (long liquidation cascade), G (OB imbalance persistence),
and H (liquidity wall absorption vs cancellation). NEVER fabricates historical microstructure data.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.safety import (
    SafetyViolationError,
    assert_safety_contract,
    assert_workspace_path,
    redact_secrets,
)

DETECTOR_VERSION = "v2_side_filtered_50lvl"
DEFAULT_IMBALANCE_THRESH = 0.35  # Aligned strictly with Challenger G pre-registered imbalance_thresh
DEFAULT_MIN_WALL_NOTIONAL_BY_SYM: dict[str, float] = {
    "BTC": 25_000.0,
    "ETH": 25_000.0,
    "SOL": 10_000.0,
}


def init_microstructure_db(db_path: Path) -> Path:
    db_path = assert_workspace_path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orderbook_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                snapshot_ts_utc TEXT NOT NULL,
                exchange_ts_ms INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                inst_id TEXT NOT NULL,
                ct_val REAL NOT NULL,
                best_bid REAL NOT NULL,
                best_ask REAL NOT NULL,
                mid_price REAL NOT NULL,
                spread_bps REAL NOT NULL,
                bid_notional_top10_usdt REAL NOT NULL,
                ask_notional_top10_usdt REAL NOT NULL,
                top5_imbalance REAL NOT NULL,
                top10_imbalance REAL NOT NULL,
                top20_imbalance REAL NOT NULL,
                imbalance_streak_sign INTEGER NOT NULL DEFAULT 0,
                imbalance_persistence_streak INTEGER NOT NULL,
                top20_levels_json TEXT NOT NULL
            )
            """
        )
        # Safe migration if upgrading existing SQLite schema
        ob_cols = {row[1] for row in conn.execute("PRAGMA table_info(orderbook_snapshots)").fetchall()}
        if "imbalance_streak_sign" not in ob_cols:
            conn.execute("ALTER TABLE orderbook_snapshots ADD COLUMN imbalance_streak_sign INTEGER NOT NULL DEFAULT 0")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS liquidity_wall_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detected_ts_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                wall_price REAL NOT NULL,
                prev_notional_usdt REAL NOT NULL,
                curr_notional_usdt REAL NOT NULL,
                shrink_notional_usdt REAL NOT NULL,
                matched_trade_notional_usdt REAL NOT NULL,
                absorption_ratio REAL NOT NULL,
                classification TEXT NOT NULL,
                detector_version TEXT NOT NULL DEFAULT 'v2_side_filtered_50lvl'
            )
            """
        )
        we_cols = {row[1] for row in conn.execute("PRAGMA table_info(liquidity_wall_events)").fetchall()}
        if "detector_version" not in we_cols:
            conn.execute(
                "ALTER TABLE liquidity_wall_events ADD COLUMN detector_version TEXT NOT NULL DEFAULT 'v1_legacy'"
            )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS liquidation_records (
                symbol TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                side TEXT NOT NULL,
                pos_side TEXT NOT NULL,
                price REAL NOT NULL,
                sz REAL NOT NULL,
                notional_usdt REAL NOT NULL,
                ingested_at_utc TEXT NOT NULL,
                PRIMARY KEY (symbol, ts_ms, side, price, sz)
            )
            """
        )
        conn.commit()
    return db_path


def parse_orderbook_metrics(
    raw_book: dict[str, Any],
    ct_val: float,
) -> dict[str, Any] | None:
    """Compute contract-normalized notional depth across all 50 levels plus top-5/10/20 imbalances."""
    bids_raw = raw_book.get("bids", [])
    asks_raw = raw_book.get("asks", [])
    if not bids_raw or not asks_raw:
        return None

    bids_all = [(float(b[0]), float(b[1]) * ct_val * float(b[0])) for b in bids_raw[:50]]
    asks_all = [(float(a[0]), float(a[1]) * ct_val * float(a[0])) for a in asks_raw[:50]]
    best_bid = bids_all[0][0]
    best_ask = asks_all[0][0]
    if best_bid <= 0 or best_ask <= 0 or best_bid >= best_ask:
        return None
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / mid) * 10_000.0

    def _imb(n: int) -> tuple[float, float, float]:
        bn = float(sum(x[1] for x in bids_all[:n]))
        an = float(sum(x[1] for x in asks_all[:n]))
        tot = bn + an
        return ((bn - an) / tot if tot > 0 else 0.0), bn, an

    imb5, _, _ = _imb(5)
    imb10, bn10, an10 = _imb(10)
    imb20, _, _ = _imb(20)
    ex_ts = int(raw_book.get("ts", int(time.time() * 1000)))
    return {
        "exchange_ts_ms": ex_ts,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid,
        "spread_bps": round(spread_bps, 4),
        "bid_notional_top10_usdt": round(bn10, 2),
        "ask_notional_top10_usdt": round(an10, 2),
        "top5_imbalance": round(imb5, 5),
        "top10_imbalance": round(imb10, 5),
        "top20_imbalance": round(imb20, 5),
        "bids_top20": bids_all[:20],
        "asks_top20": asks_all[:20],
        "bids_all": bids_all,
        "asks_all": asks_all,
    }


def detect_wall_absorption_or_cancellation(
    prev_levels: list[tuple[float, float]],
    curr_levels: list[tuple[float, float]],
    side: str,
    recent_trades: list[dict[str, Any]],
    prev_ts_ms: int,
    curr_ts_ms: int,
    ct_val: float,
    wall_multiple: float = 5.0,
    min_wall_notional_usdt: float = 25_000.0,
    absorption_ratio_min: float = 0.65,
    cancel_ratio_max: float = 0.15,
) -> list[dict[str, Any]]:
    """Classify resting liquidity wall evolution across consecutive 50-level snapshots using side-filtered trades.

    Safeguards (v2):
    - Enforces realistic minimum USD notional floor (`min_wall_notional_usdt`) alongside `wall_multiple * median`.
    - Inspects full `curr_levels` (up to 50 levels) and marks walls that merely scrolled strictly outside the
      current depth range as `WALL_OUT_OF_BOOK_RANGE` (NEVER falsely `WALL_ABSORBED`).
    - Filters executed trades strictly by aggressor side (`sell` hits BID walls at `t_px <= px`; `buy` lifts
      ASK walls at `t_px >= px`; when `side` is omitted in minimal test dicts, enforces strict exact price-through
      without fuzz) to eliminate cross-side trade double-counting.
    """
    if not prev_levels or not curr_levels:
        return []
    top20 = prev_levels[:20]
    notionals = [x[1] for x in top20 if x[1] > 0]
    if len(notionals) < 3:
        return []
    med = float(np.median(notionals))
    if med <= 0:
        return []

    curr_map = {round(p, 6): n for p, n in curr_levels}
    curr_prices = [p for p, _ in curr_levels]
    min_curr_px = min(curr_prices)
    max_curr_px = max(curr_prices)

    events: list[dict[str, Any]] = []
    for px, prev_not in top20:
        if prev_not < max(wall_multiple * med, min_wall_notional_usdt):
            continue

        px_key = round(px, 6)
        # If wall scrolled strictly past the back of the 50-level book because market moved away -> NOT absorbed!
        if px_key not in curr_map:
            if (side == "BID" and px < min_curr_px) or (side == "ASK" and px > max_curr_px):
                events.append(
                    {
                        "side": side,
                        "wall_price": px,
                        "prev_notional_usdt": round(prev_not, 2),
                        "curr_notional_usdt": 0.0,
                        "shrink_notional_usdt": 0.0,
                        "matched_trade_notional_usdt": 0.0,
                        "absorption_ratio": 0.0,
                        "classification": "WALL_OUT_OF_BOOK_RANGE",
                    }
                )
                continue

        curr_not = curr_map.get(px_key, 0.0)
        shrink = prev_not - curr_not
        if shrink <= 0.25 * prev_not:
            events.append(
                {
                    "side": side,
                    "wall_price": px,
                    "prev_notional_usdt": round(prev_not, 2),
                    "curr_notional_usdt": round(curr_not, 2),
                    "shrink_notional_usdt": round(max(0.0, shrink), 2),
                    "matched_trade_notional_usdt": 0.0,
                    "absorption_ratio": 0.0,
                    "classification": "WALL_PERSISTING",
                }
            )
            continue

        # Strictly aggressor-side-filtered trades occurring in [prev_ts_ms, curr_ts_ms] at/through wall_price
        matched = 0.0
        for tr in recent_trades:
            t_ms = int(tr.get("ts", 0))
            if t_ms < prev_ts_ms or t_ms > curr_ts_ms:
                continue
            tr_side = str(tr.get("side", "")).lower().strip()
            t_px = float(tr.get("px", 0.0))
            t_sz = float(tr.get("sz", 0.0))
            if side == "BID":
                if tr_side and tr_side != "sell":
                    continue
                if t_px <= px + 1e-9:
                    matched += t_sz * ct_val * t_px
            elif side == "ASK":
                if tr_side and tr_side != "buy":
                    continue
                if t_px >= px - 1e-9:
                    matched += t_sz * ct_val * t_px

        ratio = matched / max(shrink, 1e-9)
        if ratio >= absorption_ratio_min:
            cls = "WALL_ABSORBED"
        elif ratio <= cancel_ratio_max:
            cls = "WALL_CANCELLED_OR_SPOOFED"
        else:
            cls = "WALL_PARTIAL_MIXED"

        events.append(
            {
                "side": side,
                "wall_price": px,
                "prev_notional_usdt": round(prev_not, 2),
                "curr_notional_usdt": round(curr_not, 2),
                "shrink_notional_usdt": round(shrink, 2),
                "matched_trade_notional_usdt": round(matched, 2),
                "absorption_ratio": round(float(min(ratio, 10.0)), 4),
                "classification": cls,
            }
        )
    return events


def _load_ct_vals(cfg: AppConfig) -> dict[str, float]:
    """Load exact OKX swap `ctVal` contract multipliers from `okx_instrument_specs.json`."""
    spec_path = cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json"
    out = {"BTC": 0.01, "ETH": 0.1, "SOL": 1.0}
    if not spec_path.is_file():
        return out
    try:
        raw = json.loads(spec_path.read_text(encoding="utf-8"))
        swap_map = raw.get("swap", {})
        for sym, ic in cfg.core_instruments.items():
            entry = swap_map.get(ic.okx_swap, {})
            if entry.get("ctVal") is not None:
                out[sym] = float(entry["ctVal"])
    except Exception:
        pass
    return out


def _hydrate_prior_streaks(conn: sqlite3.Connection) -> dict[str, tuple[int, int, int]]:
    """Restore latest (streak_sign, streak_count, exchange_ts_ms) per symbol from SQLite."""
    out: dict[str, tuple[int, int, int]] = {}
    rows = conn.execute(
        """
        SELECT o.symbol, o.imbalance_streak_sign, o.imbalance_persistence_streak, o.exchange_ts_ms
        FROM orderbook_snapshots o
        INNER JOIN (
            SELECT symbol, MAX(id) AS max_id FROM orderbook_snapshots GROUP BY symbol
        ) latest ON o.id = latest.max_id
        """
    ).fetchall()
    for sym, sign, cnt, ts_ms in rows:
        out[str(sym)] = (int(sign), int(cnt), int(ts_ms))
    return out


def update_imbalance_streak(
    imb10: float,
    curr_ts_ms: int,
    prior: tuple[int, int, int] | None,
    imbalance_thresh: float = DEFAULT_IMBALANCE_THRESH,
    max_continuity_gap_ms: int = 60_000,
) -> tuple[int, int, int]:
    """Pure deterministic Challenger G streak transition across consecutive snapshots/daemons."""
    sign = 1 if imb10 >= imbalance_thresh else (-1 if imb10 <= -imbalance_thresh else 0)
    if sign == 0:
        return (0, 0, curr_ts_ms)
    if prior is not None:
        prev_sign, prev_cnt, prev_ts = prior
        gap_ms = curr_ts_ms - prev_ts
        if prev_sign == sign and 0 <= gap_ms <= max_continuity_gap_ms:
            return (sign, prev_cnt + 1, curr_ts_ms)
    return (sign, 1, curr_ts_ms)


def collect_live_microstructure_burst(
    cfg: AppConfig | None = None,
    n_snapshots: int = 6,
    interval_seconds: float = 5.0,
    imbalance_thresh: float = DEFAULT_IMBALANCE_THRESH,
    max_continuity_gap_ms: int = 60_000,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Collect a real prospective sequence of OKX L2 books, trades, and liquidations into SQLite."""
    assert_safety_contract()
    cfg = cfg or load_config()
    from crypto_assistant_v1.phase9.ops_service import exclusive_ops_lock

    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    lock_path = ops_dir / "marketdata.lock"

    with exclusive_ops_lock(lock_path) as acquired:
        if not acquired:
            now_iso = utc_now_iso()
            return {
                "status": "SKIPPED_LOCK_HELD",
                "collected_at_utc": now_iso,
                "collected_at_beijing": format_beijing(now_iso),
            }

        target_db = init_microstructure_db(db_path or (cfg.data_dir / "phase9" / "microstructure_stream.db"))
        ct_vals = _load_ct_vals(cfg)

        prev_snap: dict[str, dict[str, Any]] = {}
        inserted_books = 0
        inserted_walls = 0
        inserted_liqs = 0
        errors: list[str] = []

        with OkxPublicClient(min_interval_seconds=0.10) as okx, sqlite3.connect(target_db) as conn:
            streaks = _hydrate_prior_streaks(conn)

            for snap_i in range(n_snapshots):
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

                    now_iso = utc_now_iso()
                    new_sign, new_cnt, new_ts = update_imbalance_streak(
                        parsed["top10_imbalance"],
                        parsed["exchange_ts_ms"],
                        streaks.get(sym),
                        imbalance_thresh=imbalance_thresh,
                        max_continuity_gap_ms=max_continuity_gap_ms,
                    )
                    streaks[sym] = (new_sign, new_cnt, new_ts)

                    conn.execute(
                        """
                        INSERT INTO orderbook_snapshots (
                            snapshot_ts_utc, exchange_ts_ms, symbol, inst_id, ct_val,
                            best_bid, best_ask, mid_price, spread_bps,
                            bid_notional_top10_usdt, ask_notional_top10_usdt,
                            top5_imbalance, top10_imbalance, top20_imbalance,
                            imbalance_streak_sign, imbalance_persistence_streak, top20_levels_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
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
                        ),
                    )
                    inserted_books += 1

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
                        for side_lbl, k_prev, k_curr in (
                            ("BID", "bids_top20", "bids_all"),
                            ("ASK", "asks_top20", "asks_all"),
                        ):
                            wall_evs = detect_wall_absorption_or_cancellation(
                                prev_levels=p_old[k_prev],
                                curr_levels=parsed[k_curr],
                                side=side_lbl,
                                recent_trades=trades,
                                prev_ts_ms=p_old["exchange_ts_ms"],
                                curr_ts_ms=parsed["exchange_ts_ms"],
                                ct_val=ct_val,
                                min_wall_notional_usdt=min_wall,
                            )
                            for wev in wall_evs:
                                conn.execute(
                                    """
                                    INSERT INTO liquidity_wall_events (
                                        detected_ts_utc, symbol, side, wall_price,
                                        prev_notional_usdt, curr_notional_usdt, shrink_notional_usdt,
                                        matched_trade_notional_usdt, absorption_ratio, classification, detector_version
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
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
                                        DETECTOR_VERSION,
                                    ),
                                )
                                inserted_walls += 1
                    prev_snap[sym] = parsed

                conn.commit()
                if snap_i < n_snapshots - 1 and interval_seconds > 0:
                    time.sleep(interval_seconds)

            # Collect actual recent public liquidation orders once per burst (deduped by PK)
            now_liq = utc_now_iso()
            for sym, spec in cfg.core_instruments.items():
                ct_val = ct_vals.get(sym, 1.0)
                try:
                    liqs = okx.get(
                        "/api/v5/public/liquidation-orders",
                        {"instType": "SWAP", "uly": spec.okx_uly, "state": "filled", "limit": "100"},
                    )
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
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO liquidation_records (
                                symbol, ts_ms, side, pos_side, price, sz, notional_usdt, ingested_at_utc
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (sym, ts_ms, side, pos_side, px, sz, round(notional, 2), now_liq),
                        )
                        if cur.rowcount > 0:
                            inserted_liqs += 1
            conn.commit()

            totals = {
                "orderbook_snapshots_total": int(conn.execute("SELECT COUNT(*) FROM orderbook_snapshots").fetchone()[0]),
                "liquidity_wall_events_total": int(conn.execute("SELECT COUNT(*) FROM liquidity_wall_events").fetchone()[0]),
                "liquidation_records_total": int(conn.execute("SELECT COUNT(*) FROM liquidation_records").fetchone()[0]),
            }

        done_iso = utc_now_iso()
        return {
            "status": "OK" if not errors else ("PARTIAL_WITH_ERRORS" if inserted_books > 0 else "ERROR_NETWORK_FAILED"),
            "detector_version": DETECTOR_VERSION,
            "imbalance_threshold": imbalance_thresh,
            "collected_at_utc": done_iso,
            "collected_at_beijing": format_beijing(done_iso),
            "db_path": str(target_db),
            "burst_snapshots_requested": n_snapshots,
            "inserted_orderbook_snapshots": inserted_books,
            "inserted_wall_events": inserted_walls,
            "inserted_new_liquidation_records": inserted_liqs,
            "errors": errors,
            "cumulative_totals": totals,
        }
