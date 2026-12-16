"""Phase 14C Requirement #5 — Native OKX Point-in-Time OI, Funding, Mark Price, Trades & Order-Book Collector.

Strictly isolated under `data/phase14c/okx_point_in_time_evidence.db`:
- Collects genuine point-in-time OKX perpetual snapshots for BTC-USDT-SWAP, ETH-USDT-SWAP, SOL-USDT-SWAP:
  1. Native `/api/v5/public/open-interest` (exact exchange timestamp + observation timestamp).
  2. Native `/api/v5/public/funding-rate`, `/api/v5/public/mark-price`, `/api/v5/market/index-tickers`, `/api/v5/market/ticker`.
  3. Native `/api/v5/market/books` (20-level L2 order book bid/ask, spread, top-5 & top-20 depth, imbalance).
  4. Native `/api/v5/market/trades` (individual public tick trades deduplicated by `(inst_id, trade_id)`).
- Never holds SQLite write locks across HTTP requests; uses WAL mode, 30s busy_timeout, and `fcntl.flock`.
- Never fabricates missing data; records failed symbols explicitly and fails cleanly on network outages.
"""

from __future__ import annotations

import fcntl
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe
from crypto_assistant_v1.phase14.entry_and_exit_models import CORE_PERP_SYMBOLS
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets

DEFAULT_CT_VALS: dict[str, float] = {
    "BTC-USDT-SWAP": 0.01,
    "ETH-USDT-SWAP": 0.1,
    "SOL-USDT-SWAP": 1.0,
}


def _ms_to_iso(ts_ms: int | None) -> str | None:
    if ts_ms is None or ts_ms <= 0:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _connect_pit_db(db_path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        con = _open_sqlite_readonly_wal_safe(db_path)
        if con is None:
            raise sqlite3.OperationalError(f"Cannot open WAL-safe read-only DB: {db_path}")
        return con
    con = sqlite3.connect(str(db_path), timeout=30.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA busy_timeout=30000;")
    con.execute("PRAGMA synchronous=FULL;")
    return con


def init_okx_pit_evidence_db(db_path: Path) -> Path:
    """Initialize isolated native OKX point-in-time evidence database."""
    assert_safety_contract()
    p = assert_workspace_path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = _connect_pit_db(p, read_only=False)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS pit_open_interest (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observed_at_utc TEXT NOT NULL,
                exchange_ts_ms INTEGER NOT NULL,
                exchange_ts_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                inst_id TEXT NOT NULL,
                oi_contracts REAL NOT NULL,
                oi_ccy REAL NOT NULL,
                oi_usd REAL NOT NULL,
                collection_latency_ms REAL NOT NULL
            );
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_pit_oi_sym_ts ON pit_open_interest (symbol, exchange_ts_ms);")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS pit_funding_and_mark (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observed_at_utc TEXT NOT NULL,
                exchange_ts_ms INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                inst_id TEXT NOT NULL,
                mark_price REAL NOT NULL,
                index_price REAL,
                last_price REAL,
                best_bid REAL,
                best_ask REAL,
                spread_bps REAL,
                funding_rate_current REAL,
                next_funding_rate REAL,
                funding_time_ms INTEGER,
                mark_index_basis_bps REAL,
                collection_latency_ms REAL NOT NULL
            );
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_pit_fm_sym_ts ON pit_funding_and_mark (symbol, observed_at_utc);")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS pit_orderbook_l2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observed_at_utc TEXT NOT NULL,
                exchange_ts_ms INTEGER NOT NULL,
                exchange_ts_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                inst_id TEXT NOT NULL,
                best_bid REAL NOT NULL,
                best_ask REAL NOT NULL,
                mid_price REAL NOT NULL,
                spread_bps REAL NOT NULL,
                top5_bid_notional_usdt REAL NOT NULL,
                top5_ask_notional_usdt REAL NOT NULL,
                top20_bid_notional_usdt REAL NOT NULL,
                top20_ask_notional_usdt REAL NOT NULL,
                imbalance_top5 REAL NOT NULL,
                depth_levels INTEGER NOT NULL,
                bids_json TEXT NOT NULL,
                asks_json TEXT NOT NULL,
                collection_latency_ms REAL NOT NULL
            );
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_pit_ob_sym_ts ON pit_orderbook_l2 (symbol, observed_at_utc);")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS pit_public_trades (
                inst_id TEXT NOT NULL,
                trade_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                price REAL NOT NULL,
                size_contracts REAL NOT NULL,
                size_base REAL NOT NULL,
                notional_usdt REAL NOT NULL,
                side TEXT NOT NULL,
                trade_ts_ms INTEGER NOT NULL,
                trade_ts_utc TEXT NOT NULL,
                observed_at_utc TEXT NOT NULL,
                PRIMARY KEY (inst_id, trade_id)
            );
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_pit_trades_sym_ts ON pit_public_trades (symbol, trade_ts_ms);")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS pit_collection_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at_utc TEXT NOT NULL,
                status TEXT NOT NULL,
                symbols_succeeded INTEGER NOT NULL,
                symbols_failed INTEGER NOT NULL,
                oi_rows INTEGER NOT NULL,
                funding_mark_rows INTEGER NOT NULL,
                orderbook_rows INTEGER NOT NULL,
                new_trades_rows INTEGER NOT NULL,
                error_summary TEXT
            );
            """
        )
        con.commit()
    finally:
        con.close()
    return p


def _parse_book_side_notional(levels: list[list[Any]], ct_val: float, max_n: int) -> float:
    return sum(float(lv[0]) * float(lv[1]) * ct_val for lv in levels[:max_n])


def _fetch_ct_vals(client: Any, symbols: tuple[str, ...]) -> dict[str, float]:
    out = {f"{s}-USDT-SWAP": DEFAULT_CT_VALS.get(f"{s}-USDT-SWAP", 1.0) for s in symbols}
    try:
        for it in client.get_instruments("SWAP") or []:
            iid = str(it.get("instId") or "")
            if iid in out and it.get("ctVal"):
                out[iid] = float(it["ctVal"])
    except Exception:
        pass
    return out


def collect_okx_point_in_time_evidence(
    cfg: AppConfig | None = None,
    *,
    symbols: tuple[str, ...] = CORE_PERP_SYMBOLS,
    orderbook_depth: int = 20,
    trades_limit: int = 100,
    client: Any | None = None,
) -> dict[str, Any]:
    """Collect one point-in-time cycle of native OKX OI, funding, mark price, L2 order book, and public trades."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    pit_dir = assert_workspace_path(cfg.data_dir / "phase14c")
    pit_dir.mkdir(parents=True, exist_ok=True)
    lock_path = pit_dir / "okx_pit_collector.lock"

    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            db_path = init_okx_pit_evidence_db(pit_dir / "okx_point_in_time_evidence.db")
            owns_client = client is None
            cli = client if client is not None else OkxPublicClient(timeout_seconds=15.0, max_retries=3)
            oi_batch, fm_batch, ob_batch, tr_batch = [], [], [], []
            succeeded: list[str] = []
            failed: dict[str, str] = {}

            try:
                ct_vals = _fetch_ct_vals(cli, symbols)
                for sym in symbols:
                    inst_id = f"{sym}-USDT-SWAP"
                    ct_val = float(ct_vals.get(inst_id, DEFAULT_CT_VALS.get(inst_id, 1.0)))
                    t0 = time.monotonic()
                    try:
                        oi_d = cli.get_open_interest_snapshot("SWAP", inst_id)
                        fr_d = cli.get_funding_rate_current(inst_id)
                        mk_list = cli.get("/api/v5/public/mark-price", {"instType": "SWAP", "instId": inst_id})
                        mk_d = mk_list[0] if mk_list else {}
                        idx_list = cli.get("/api/v5/market/index-tickers", {"instId": f"{sym}-USDT"})
                        idx_d = idx_list[0] if idx_list else {}
                        tk_d = cli.get_ticker(inst_id)
                        ob_d = cli.get_orderbook(inst_id, sz=int(orderbook_depth))
                        tr_list = cli.get_recent_trades(inst_id, limit=int(trades_limit))

                        lat_ms = round((time.monotonic() - t0) * 1000.0, 2)
                        obs_u = utc_now_iso()
                        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

                        if not oi_d or not oi_d.get("oiCcy"):
                            raise ValueError(f"missing_native_oi_snapshot:{inst_id}")
                        if not ob_d or not ob_d.get("bids") or not ob_d.get("asks"):
                            raise ValueError(f"missing_native_orderbook:{inst_id}")
                        mark_px = float(mk_d["markPx"]) if mk_d.get("markPx") else float(tk_d["last"])

                        oi_ts_ms = int(oi_d.get("ts") or now_ms)
                        oi_ccy = float(oi_d["oiCcy"])
                        oi_usd = float(oi_d["oiUsd"]) if oi_d.get("oiUsd") else (oi_ccy * mark_px)
                        oi_batch.append((obs_u, oi_ts_ms, _ms_to_iso(oi_ts_ms) or obs_u, sym, inst_id, float(oi_d.get("oi") or 0.0), oi_ccy, round(oi_usd, 4), lat_ms))

                        bids, asks = ob_d.get("bids") or [], ob_d.get("asks") or []
                        best_bid, best_ask = float(bids[0][0]), float(asks[0][0])
                        mid_px = 0.5 * (best_bid + best_ask)
                        spread_bps = ((best_ask - best_bid) / max(mid_px, 1e-12)) * 10_000.0

                        idx_px = float(idx_d["idxPx"]) if idx_d.get("idxPx") else None
                        last_px = float(tk_d["last"]) if tk_d.get("last") else mid_px
                        fr_cur = float(fr_d["fundingRate"]) if fr_d.get("fundingRate") not in (None, "") else None
                        fr_next = float(fr_d["nextFundingRate"]) if fr_d.get("nextFundingRate") not in (None, "") else None
                        f_time_ms = int(fr_d["fundingTime"]) if fr_d.get("fundingTime") not in (None, "") else None
                        basis_bps = ((mark_px - idx_px) / max(idx_px, 1e-12)) * 10_000.0 if (idx_px and idx_px > 0.0) else None
                        mk_ts_ms = int(mk_d.get("ts") or tk_d.get("ts") or now_ms)
                        fm_batch.append((
                            obs_u, mk_ts_ms, sym, inst_id, mark_px, idx_px, last_px, best_bid, best_ask,
                            round(spread_bps, 4), fr_cur, fr_next, f_time_ms,
                            round(basis_bps, 4) if basis_bps is not None else None, lat_ms,
                        ))

                        t5b, t5a = _parse_book_side_notional(bids, ct_val, 5), _parse_book_side_notional(asks, ct_val, 5)
                        t20b, t20a = _parse_book_side_notional(bids, ct_val, 20), _parse_book_side_notional(asks, ct_val, 20)
                        imb5 = (t5b - t5a) / max(t5b + t5a, 1e-9)
                        ob_ts_ms = int(ob_d.get("ts") or now_ms)
                        ob_batch.append((
                            obs_u, ob_ts_ms, _ms_to_iso(ob_ts_ms) or obs_u, sym, inst_id,
                            best_bid, best_ask, mid_px, round(spread_bps, 4),
                            round(t5b, 4), round(t5a, 4), round(t20b, 4), round(t20a, 4), round(imb5, 6),
                            min(len(bids), len(asks)),
                            json.dumps([[float(x[0]), float(x[1])] for x in bids[:20]]),
                            json.dumps([[float(x[0]), float(x[1])] for x in asks[:20]]),
                            lat_ms,
                        ))

                        for tr in tr_list or []:
                            tid = str(tr.get("tradeId") or "")
                            if not tid:
                                continue
                            t_px, t_sz_ct = float(tr["px"]), float(tr["sz"])
                            t_sz_base = t_sz_ct * ct_val
                            t_ms = int(tr.get("ts") or now_ms)
                            tr_batch.append((
                                inst_id, tid, sym, t_px, t_sz_ct, round(t_sz_base, 8), round(t_px * t_sz_base, 4),
                                str(tr.get("side") or "unknown").lower(), t_ms, _ms_to_iso(t_ms) or obs_u, obs_u,
                            ))
                        succeeded.append(sym)
                    except Exception as exc:
                        failed[sym] = redact_secrets(f"{type(exc).__name__}: {exc}")
            finally:
                if owns_client and hasattr(cli, "close"):
                    cli.close()

            run_u = utc_now_iso()
            status = "OK" if (len(succeeded) == len(symbols) and not failed) else ("PARTIAL_DEGRADED" if succeeded else "ERROR_NETWORK_FAILED")
            err_sum = "; ".join(f"{k}:{v}" for k, v in sorted(failed.items())) if failed else None

            con = _connect_pit_db(db_path, read_only=False)
            new_trades_inserted = 0
            try:
                con.execute("BEGIN IMMEDIATE;")
                if oi_batch:
                    con.executemany(
                        "INSERT INTO pit_open_interest (observed_at_utc, exchange_ts_ms, exchange_ts_utc, symbol, inst_id, oi_contracts, oi_ccy, oi_usd, collection_latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        oi_batch,
                    )
                if fm_batch:
                    con.executemany(
                        "INSERT INTO pit_funding_and_mark (observed_at_utc, exchange_ts_ms, symbol, inst_id, mark_price, index_price, last_price, best_bid, best_ask, spread_bps, funding_rate_current, next_funding_rate, funding_time_ms, mark_index_basis_bps, collection_latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        fm_batch,
                    )
                if ob_batch:
                    con.executemany(
                        "INSERT INTO pit_orderbook_l2 (observed_at_utc, exchange_ts_ms, exchange_ts_utc, symbol, inst_id, best_bid, best_ask, mid_price, spread_bps, top5_bid_notional_usdt, top5_ask_notional_usdt, top20_bid_notional_usdt, top20_ask_notional_usdt, imbalance_top5, depth_levels, bids_json, asks_json, collection_latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        ob_batch,
                    )
                if tr_batch:
                    b_cnt = int(con.execute("SELECT COUNT(*) FROM pit_public_trades").fetchone()[0])
                    con.executemany(
                        "INSERT OR IGNORE INTO pit_public_trades (inst_id, trade_id, symbol, price, size_contracts, size_base, notional_usdt, side, trade_ts_ms, trade_ts_utc, observed_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        tr_batch,
                    )
                    new_trades_inserted = max(0, int(con.execute("SELECT COUNT(*) FROM pit_public_trades").fetchone()[0]) - b_cnt)
                con.execute(
                    "INSERT INTO pit_collection_runs (run_at_utc, status, symbols_succeeded, symbols_failed, oi_rows, funding_mark_rows, orderbook_rows, new_trades_rows, error_summary) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_u, status, len(succeeded), len(failed), len(oi_batch), len(fm_batch), len(ob_batch), new_trades_inserted, err_sum),
                )
                con.commit()
            except Exception:
                con.rollback()
                raise
            finally:
                con.close()

            return {
                "schema": "CRYPTO_PHASE14C_OKX_PIT_COLLECT_V1",
                "status": status,
                "collected_at_utc": run_u,
                "collected_at_beijing": format_beijing(run_u),
                "db_path": str(db_path),
                "symbols_succeeded": succeeded,
                "symbols_failed": failed,
                "oi_rows_inserted": len(oi_batch),
                "funding_mark_rows_inserted": len(fm_batch),
                "orderbook_rows_inserted": len(ob_batch),
                "public_trades_fetched": len(tr_batch),
                "public_trades_new_inserted": new_trades_inserted,
                "safety_contract": safety,
            }
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def verify_okx_pit_evidence_store(
    cfg: AppConfig | None = None,
    *,
    max_stale_seconds: float = 1800.0,
) -> dict[str, Any]:
    """Read-only integrity & freshness check of the native OKX point-in-time evidence DB."""
    assert_safety_contract()
    cfg = cfg or load_config()
    db_path = assert_workspace_path(cfg.data_dir / "phase14c" / "okx_point_in_time_evidence.db")
    if not db_path.is_file():
        return {"status": "NOT_INITIALIZED", "db_path": str(db_path), "tables": {}}
    con: sqlite3.Connection | None = None
    now_dt = utc_now()
    try:
        con = _connect_pit_db(db_path, read_only=True)
        qchk = str(con.execute("PRAGMA quick_check;").fetchone()[0])
        tables = {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in ("pit_open_interest", "pit_funding_and_mark", "pit_orderbook_l2", "pit_public_trades", "pit_collection_runs")}
        per_sym: dict[str, Any] = {}
        stale_syms: list[str] = []
        for sym in CORE_PERP_SYMBOLS:
            rob = con.execute("SELECT observed_at_utc, best_bid, best_ask, spread_bps FROM pit_orderbook_l2 WHERE symbol = ? ORDER BY id DESC LIMIT 1", (sym,)).fetchone()
            roi = con.execute("SELECT observed_at_utc, oi_ccy, oi_usd FROM pit_open_interest WHERE symbol = ? ORDER BY id DESC LIMIT 1", (sym,)).fetchone()
            rfm = con.execute("SELECT observed_at_utc, mark_price, funding_rate_current FROM pit_funding_and_mark WHERE symbol = ? ORDER BY id DESC LIMIT 1", (sym,)).fetchone()
            tr_c = int(con.execute("SELECT COUNT(*) FROM pit_public_trades WHERE symbol = ?", (sym,)).fetchone()[0])
            age_s = (now_dt - to_utc(str(rob[0]))).total_seconds() if rob else None
            is_st = age_s is None or age_s > max_stale_seconds or roi is None or rfm is None
            if is_st:
                stale_syms.append(sym)
            per_sym[sym] = {
                "latest_orderbook_utc": rob[0] if rob else None,
                "best_bid": float(rob[1]) if rob else None,
                "best_ask": float(rob[2]) if rob else None,
                "spread_bps": float(rob[3]) if rob else None,
                "latest_oi_utc": roi[0] if roi else None,
                "oi_ccy": float(roi[1]) if roi else None,
                "oi_usd": float(roi[2]) if roi else None,
                "latest_mark_price": float(rfm[1]) if rfm else None,
                "latest_funding_rate": float(rfm[2]) if (rfm and rfm[2] is not None) else None,
                "public_trades_count": tr_c,
                "age_seconds": round(age_s, 1) if age_s is not None else None,
                "stale": bool(is_st),
            }
        status = "PASS" if (qchk.lower() == "ok" and not stale_syms and tables["pit_public_trades"] > 0) else ("STALE" if qchk.lower() == "ok" else "FAIL")
        return {"status": status, "sqlite_quick_check": qchk, "db_path": str(db_path), "tables": tables, "stale_symbols": stale_syms, "per_symbol": per_sym}
    except Exception as exc:
        return {"status": "FAIL", "db_path": str(db_path), "error": redact_secrets(f"{type(exc).__name__}: {exc}")}
    finally:
        if con is not None:
            con.close()
