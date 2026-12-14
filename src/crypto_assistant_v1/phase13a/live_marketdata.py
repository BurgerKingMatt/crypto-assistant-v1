"""Phase 13A Isolated Live Market Data Ingestion & Causal Loaders.

Resolves the 4-asset live ingestion gap (BNB, ADA, XRP, DOGE daily spot + live 7-asset spot MTM
tickers) and collects official settled OKX 8h perpetual swap funding history (BTC, ETH, SOL)
in an isolated SQLite store (`data/phase13a/phase13a_marketdata.db`), keeping
`data/phase9/microstructure_stream.db` and V1 `data/core` completely untouched.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe, load_live_ohlcv_merged
from crypto_assistant_v1.safety import (
    PROJECT_ROOT,
    SafetyViolationError,
    assert_safety_contract,
    assert_workspace_path,
    redact_secrets,
)

TRADELAB_BASKET_ASSETS: tuple[str, ...] = ("BTC", "ETH", "BNB", "SOL", "ADA", "XRP", "DOGE")
TRADELAB_EXTRA_ASSETS: tuple[str, ...] = ("BNB", "ADA", "XRP", "DOGE")
QUATTRO_SWAP_ASSETS: tuple[str, ...] = ("BTC", "ETH", "SOL")


def phase13a_marketdata_db_path(cfg: AppConfig) -> Path:
    return assert_workspace_path(cfg.data_dir / "phase13a" / "phase13a_marketdata.db")


def init_phase13a_marketdata_db(db_path: Path) -> Path:
    """Initialize isolated Phase 13A market-data SQLite database (WAL mode)."""
    db_path = assert_workspace_path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=20.0)
    try:
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=20000;")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS basket_ohlcv_1d (
                symbol TEXT NOT NULL,
                market_type TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                timestamp_utc TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                vol_quote REAL NOT NULL,
                source TEXT NOT NULL,
                ingested_at_utc TEXT NOT NULL,
                PRIMARY KEY (symbol, market_type, ts_ms)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS basket_spot_tickers (
                symbol TEXT PRIMARY KEY,
                inst_id TEXT NOT NULL,
                bid REAL,
                ask REAL,
                mid_price REAL NOT NULL,
                last_price REAL NOT NULL,
                observed_at_utc TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS swap_funding_settled (
                symbol TEXT NOT NULL,
                inst_id TEXT NOT NULL,
                funding_time_ms INTEGER NOT NULL,
                funding_time_utc TEXT NOT NULL,
                funding_rate REAL NOT NULL,
                realized_rate REAL NOT NULL,
                source TEXT NOT NULL,
                ingested_at_utc TEXT NOT NULL,
                PRIMARY KEY (symbol, funding_time_ms)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS collection_meta (
                feed_key TEXT PRIMARY KEY,
                last_collected_utc TEXT NOT NULL
            )
            """
        )
        con.commit()
    finally:
        con.close()
    return db_path


def _should_refresh_feed(db_path: Path, feed_key: str, min_interval_minutes: int, now_dt: datetime) -> bool:
    if min_interval_minutes <= 0:
        return True
    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is None:
        return True
    try:
        row = con.execute("SELECT last_collected_utc FROM collection_meta WHERE feed_key = ?", (feed_key,)).fetchone()
        if not row or not row[0]:
            return True
        prev = to_utc(str(row[0]))
        return (now_dt - prev) >= timedelta(minutes=min_interval_minutes)
    except Exception:
        return True
    finally:
        con.close()


def collect_phase13a_market_data(
    cfg: AppConfig | None = None,
    *,
    db_path: Path | None = None,
    force_daily_refresh: bool = False,
    daily_refresh_interval_minutes: int = 15,
    client: OkxPublicClient | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Collect public OKX spot 1D bars (BNB/ADA/XRP/DOGE), live spot tickers (all 7 Trade-Lab coins),
    and official settled 8h swap funding history (BTC/ETH/SOL) into `data/phase13a/phase13a_marketdata.db`.
    """
    assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    target_db = init_phase13a_marketdata_db(db_path or phase13a_marketdata_db_path(cfg))

    t0 = time.monotonic()
    inserted_ohlcv = 0
    updated_tickers = 0
    inserted_funding = 0
    errors: list[str] = []

    do_daily = force_daily_refresh or _should_refresh_feed(target_db, "basket_1d_and_funding", daily_refresh_interval_minutes, now_dt)

    # Check if latest confirmed UTC day (yesterday 00:00 UTC) is missing for any extra asset -> force refresh!
    if not do_daily:
        expected_latest_day = (now_dt.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)).isoformat()
        con_ro = _open_sqlite_readonly_wal_safe(target_db)
        if con_ro is not None:
            try:
                for sym in TRADELAB_EXTRA_ASSETS:
                    r = con_ro.execute(
                        "SELECT MAX(timestamp_utc) FROM basket_ohlcv_1d WHERE symbol = ? AND market_type = 'spot'",
                        (sym,),
                    ).fetchone()
                    if not r or not r[0] or str(r[0]) < expected_latest_day:
                        do_daily = True
                        break
            finally:
                con_ro.close()

    own_client = client is None
    okx = client or OkxPublicClient(timeout_seconds=15.0, min_interval_seconds=0.12, max_retries=2)
    try:
        # 1. Live spot tickers for all 7 Trade-Lab assets (for continuous live MTM valuation!)
        ticker_rows: list[tuple[Any, ...]] = []
        for sym in TRADELAB_BASKET_ASSETS:
            inst_id = f"{sym}-USDT"
            try:
                tk = okx.get_ticker(inst_id)
                if not tk:
                    continue
                bid = float(tk["bidPx"]) if tk.get("bidPx") else None
                ask = float(tk["askPx"]) if tk.get("askPx") else None
                last = float(tk["last"]) if tk.get("last") else None
                mid = (0.5 * (bid + ask)) if (bid and ask and bid > 0 and ask > 0) else last
                if mid and mid > 0 and last and last > 0:
                    ticker_rows.append((sym, inst_id, bid, ask, mid, last, utc_now_iso()))
            except SafetyViolationError:
                raise
            except Exception as exc:
                errors.append(redact_secrets(f"ticker:{inst_id}:{type(exc).__name__}: {exc}"))

        if ticker_rows:
            con = sqlite3.connect(str(target_db), timeout=20.0)
            try:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO basket_spot_tickers (
                        symbol, inst_id, bid, ask, mid_price, last_price, observed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    ticker_rows,
                )
                con.commit()
                updated_tickers = len(ticker_rows)
            finally:
                con.close()

        # 2. Confirmed closed 1D UTC spot candles for extra basket coins (BNB/ADA/XRP/DOGE) + BTC/ETH/SOL backup
        #    AND official OKX settled 8h funding history for BTC/ETH/SOL perpetual swaps
        if do_daily:
            ohlcv_rows: list[tuple[Any, ...]] = []
            for sym in TRADELAB_BASKET_ASSETS:
                inst_id = f"{sym}-USDT"
                try:
                    df_c = okx.get_candles_paginated(inst_id, "1Dutc", target_bars=20, confirmed_only=True)
                    ing = utc_now_iso()
                    if not df_c.empty:
                        for r in df_c.itertuples(index=False):
                            ohlcv_rows.append(
                                (
                                    sym,
                                    "spot",
                                    int(r.ts_ms),
                                    pd.Timestamp(r.timestamp).isoformat(),
                                    float(r.open),
                                    float(r.high),
                                    float(r.low),
                                    float(r.close),
                                    float(r.volume),
                                    float(r.vol_quote),
                                    "okx_public_1dutc",
                                    ing,
                                )
                            )
                except SafetyViolationError:
                    raise
                except Exception as exc:
                    errors.append(redact_secrets(f"ohlcv_1d:{inst_id}:{type(exc).__name__}: {exc}"))

            funding_rows: list[tuple[Any, ...]] = []
            for sym in QUATTRO_SWAP_ASSETS:
                inst_id = f"{sym}-USDT-SWAP"
                try:
                    df_f = okx.get_funding_rate_history(inst_id, target_records=30)
                    ing = utc_now_iso()
                    if not df_f.empty:
                        for r in df_f.itertuples(index=False):
                            funding_rows.append(
                                (
                                    sym,
                                    inst_id,
                                    int(r.ts_ms),
                                    pd.Timestamp(r.timestamp).isoformat(),
                                    float(r.funding_rate),
                                    float(r.realized_rate),
                                    "okx_settled_funding_history",
                                    ing,
                                )
                            )
                except SafetyViolationError:
                    raise
                except Exception as exc:
                    errors.append(redact_secrets(f"funding_hist:{inst_id}:{type(exc).__name__}: {exc}"))

            con = sqlite3.connect(str(target_db), timeout=20.0)
            try:
                for row_o in ohlcv_rows:
                    cur = con.execute(
                        """
                        INSERT OR IGNORE INTO basket_ohlcv_1d (
                            symbol, market_type, ts_ms, timestamp_utc,
                            open, high, low, close, volume, vol_quote, source, ingested_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row_o,
                    )
                    inserted_ohlcv += max(0, cur.rowcount)
                for row_f in funding_rows:
                    cur = con.execute(
                        """
                        INSERT OR IGNORE INTO swap_funding_settled (
                            symbol, inst_id, funding_time_ms, funding_time_utc,
                            funding_rate, realized_rate, source, ingested_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row_f,
                    )
                    inserted_funding += max(0, cur.rowcount)
                if ohlcv_rows or funding_rows:
                    con.execute(
                        "INSERT OR REPLACE INTO collection_meta (feed_key, last_collected_utc) VALUES (?, ?)",
                        ("basket_1d_and_funding", utc_now_iso()),
                    )
                con.commit()
            finally:
                con.close()
    finally:
        if own_client:
            okx.close()

    done_iso = utc_now_iso()
    return {
        "status": "OK" if not errors else ("PARTIAL_WITH_ERRORS" if (updated_tickers + inserted_ohlcv + inserted_funding) > 0 else "ERROR_NETWORK_FAILED"),
        "collected_at_utc": done_iso,
        "collected_at_beijing": format_beijing(done_iso),
        "db_path": str(target_db),
        "daily_and_funding_refreshed": do_daily,
        "updated_tickers": updated_tickers,
        "inserted_ohlcv_1d_rows": inserted_ohlcv,
        "inserted_funding_rows": inserted_funding,
        "wall_seconds": round(time.monotonic() - t0, 3),
        "errors": errors,
    }


def load_phase13a_spot_1d_merged(
    cfg: AppConfig,
    symbol: str,
    *,
    db_path: Path | None = None,
    data_phase11_dir: Path | None = None,
) -> pd.DataFrame:
    """Merge historical OKX 1D spot parquet + live `microstructure_stream.db` + isolated `phase13a_marketdata.db`.

    Guarantees pure OKX spot execution continuity across all 7 Trade-Lab basket assets
    (BTC, ETH, BNB, SOL, ADA, XRP, DOGE) with zero contamination of V1 `data/core`.
    """
    frames: list[pd.DataFrame] = []
    sym_u = symbol.upper()

    # 1. Existing core + Phase 11 OKX + microstructure_stream.db merge (for BTC/ETH/SOL; also picks up OKX parquet for BNB/ADA/XRP/DOGE)
    if sym_u in ("BTC", "ETH", "SOL"):
        base_df = load_live_ohlcv_merged(cfg, sym_u, "spot", "1d")
        if not base_df.empty:
            frames.append(base_df[["timestamp", "open", "high", "low", "close", "volume"]])
    else:
        p11_okx = (data_phase11_dir or (PROJECT_ROOT / "data" / "phase11")) / "okx" / f"{sym_u}_spot_1d.parquet"
        if p11_okx.is_file():
            df_h = pd.read_parquet(p11_okx)
            if not df_h.empty and "timestamp" in df_h.columns:
                df_h["timestamp"] = pd.to_datetime(df_h["timestamp"], utc=True)
                frames.append(df_h[["timestamp", "open", "high", "low", "close", "volume"]])

    # 2. Isolated Phase 13A live 1D spot rows (highest freshness precedence!)
    target_db = db_path or phase13a_marketdata_db_path(cfg)
    con = _open_sqlite_readonly_wal_safe(target_db)
    if con is not None:
        try:
            rows = con.execute(
                """
                SELECT timestamp_utc, open, high, low, close, volume
                FROM basket_ohlcv_1d
                WHERE symbol = ? AND market_type = 'spot'
                ORDER BY ts_ms ASC
                """,
                (sym_u,),
            ).fetchall()
            if rows:
                df_l = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df_l["timestamp"] = pd.to_datetime(df_l["timestamp"], utc=True)
                frames.append(df_l)
        except Exception:
            pass
        finally:
            con.close()

    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    comb = pd.concat(frames, ignore_index=True)
    comb["timestamp"] = pd.to_datetime(comb["timestamp"], utc=True).dt.normalize()
    comb = comb.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    return comb


def load_phase13a_live_spot_prices(
    cfg: AppConfig,
    symbols: tuple[str, ...] = TRADELAB_BASKET_ASSETS,
    *,
    db_path: Path | None = None,
    max_ticker_age_minutes: float = 30.0,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Load freshest live OKX spot prices for MTM valuation (ticker -> microstructure funding_and_basis -> latest 1D close)."""
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    out: dict[str, dict[str, Any]] = {}

    # 1. Phase 13A live spot tickers
    target_db = db_path or phase13a_marketdata_db_path(cfg)
    con = _open_sqlite_readonly_wal_safe(target_db)
    if con is not None:
        try:
            for r in con.execute(
                "SELECT symbol, mid_price, last_price, observed_at_utc FROM basket_spot_tickers"
            ).fetchall():
                sym = str(r[0]).upper()
                if sym not in symbols:
                    continue
                obs_dt = to_utc(str(r[3]))
                age_min = (now_dt - obs_dt).total_seconds() / 60.0
                if age_min <= max_ticker_age_minutes and r[1] and float(r[1]) > 0:
                    out[sym] = {
                        "price": float(r[1]),
                        "observed_at_utc": str(r[3]),
                        "source": "okx_live_spot_ticker",
                        "fresh": True,
                    }
        except Exception:
            pass
        finally:
            con.close()

    # 2. Fallback to microstructure_stream.db `funding_and_basis_snapshots` spot_mid for BTC/ETH/SOL
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    con_ms = _open_sqlite_readonly_wal_safe(ms_db)
    if con_ms is not None:
        try:
            for sym in symbols:
                if sym in out:
                    continue
                row = con_ms.execute(
                    """
                    SELECT okx_spot_mid, snapshot_ts_utc
                    FROM funding_and_basis_snapshots
                    WHERE symbol = ? AND okx_spot_mid IS NOT NULL AND okx_spot_mid > 0
                    ORDER BY id DESC LIMIT 1
                    """,
                    (sym,),
                ).fetchone()
                if row:
                    obs_dt = to_utc(str(row[1]))
                    age_min = (now_dt - obs_dt).total_seconds() / 60.0
                    out[sym] = {
                        "price": float(row[0]),
                        "observed_at_utc": str(row[1]),
                        "source": "okx_microstructure_spot_mid",
                        "fresh": age_min <= max_ticker_age_minutes,
                    }
        except Exception:
            pass
        finally:
            con_ms.close()

    # 3. Final fallback to latest CONFIRMED closed 1D spot bar (strictly <= now_dt, marked fresh=False!)
    now_ts = pd.Timestamp(now_dt)
    for sym in symbols:
        if sym in out:
            continue
        df1 = load_phase13a_spot_1d_merged(cfg, sym, db_path=target_db)
        if not df1.empty:
            df1_conf = df1[(pd.to_datetime(df1["timestamp"], utc=True) + pd.Timedelta(days=1)) <= now_ts]
            if not df1_conf.empty:
                last_r = df1_conf.iloc[-1]
                out[sym] = {
                    "price": float(last_r["close"]),
                    "observed_at_utc": (pd.Timestamp(last_r["timestamp"]) + pd.Timedelta(days=1)).isoformat(),
                    "source": "last_confirmed_1d_close_fallback",
                    "fresh": False,
                }
    return out


def load_phase13a_live_swap_prices(
    cfg: AppConfig,
    symbols: tuple[str, ...] = QUATTRO_SWAP_ASSETS,
    *,
    max_age_minutes: float = 30.0,
    now_utc: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Load freshest live OKX perpetual swap mid prices (orderbook -> funding_and_basis -> latest 4H close)."""
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    out: dict[str, dict[str, Any]] = {}
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    con_ms = _open_sqlite_readonly_wal_safe(ms_db)
    if con_ms is not None:
        try:
            for sym in symbols:
                row = con_ms.execute(
                    """
                    SELECT mid_price, snapshot_ts_utc
                    FROM orderbook_snapshots
                    WHERE symbol = ? AND mid_price IS NOT NULL AND mid_price > 0
                    ORDER BY id DESC LIMIT 1
                    """,
                    (sym,),
                ).fetchone()
                if row:
                    obs_dt = to_utc(str(row[1]))
                    age_min = (now_dt - obs_dt).total_seconds() / 60.0
                    out[sym] = {
                        "price": float(row[0]),
                        "observed_at_utc": str(row[1]),
                        "source": "okx_live_swap_orderbook_mid",
                        "fresh": age_min <= max_age_minutes,
                    }
        except Exception:
            pass
        finally:
            con_ms.close()

    now_ts = pd.Timestamp(now_dt)
    for sym in symbols:
        if sym in out:
            continue
        d4 = load_live_ohlcv_merged(cfg, sym, "swap", "4h")
        if not d4.empty:
            d4_conf = d4[(pd.to_datetime(d4["timestamp"], utc=True) + pd.Timedelta(hours=4)) <= now_ts]
            if not d4_conf.empty:
                last_r = d4_conf.iloc[-1]
                out[sym] = {
                    "price": float(last_r["close"]),
                    "observed_at_utc": (pd.Timestamp(last_r["timestamp"]) + pd.Timedelta(hours=4)).isoformat(),
                    "source": "last_confirmed_4h_close_fallback",
                    "fresh": False,
                }
    return out


def load_phase13a_settled_funding_8h(
    cfg: AppConfig,
    symbol: str,
    *,
    db_path: Path | None = None,
    data_phase11_dir: Path | None = None,
    include_binance_history: bool = False,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Merge historical OKX 8h funding parquet (+ optional pre-OKX Binance backfill for full 2022-2026
    regime parity) + live snapshot fallback (properly shifted by -8h from OKX nextFundingTime and
    strictly <= now_utc) + official OKX settled funding-rate-history (highest precedence).

    Returns DataFrame with columns: `timestamp`, `funding_rate`, `source`.
    """
    sym_u = symbol.upper()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_ts = pd.Timestamp(now_dt)
    p11_dir = data_phase11_dir or (PROJECT_ROOT / "data" / "phase11")
    frames: list[pd.DataFrame] = []

    # 0. Optional pre-OKX Binance 2022-2026 backfill (lowest precedence; required for REGIME_STAT_GAUSSIAN_HMM_V1 parity!)
    if include_binance_history:
        p11_bn = p11_dir / "binance" / f"{sym_u}_funding_8h.parquet"
        if p11_bn.is_file():
            df_bn = pd.read_parquet(p11_bn)
            if not df_bn.empty and "timestamp" in df_bn.columns:
                df_bn = df_bn.copy()
                df_bn["timestamp"] = pd.to_datetime(df_bn["timestamp"], utc=True).dt.floor("h")
                df_bn = df_bn[df_bn["timestamp"] <= now_ts]
                df_bn["source"] = "binance_historical_funding_8h_backfill"
                frames.append(df_bn[["timestamp", "funding_rate", "source"]])
        core_comb = cfg.data_dir / "core" / "derivatives" / f"{sym_u}_funding_8h_combined.parquet"
        if core_comb.is_file():
            df_cc = pd.read_parquet(core_comb)
            if not df_cc.empty and "timestamp" in df_cc.columns and "funding_rate" in df_cc.columns:
                df_cc = df_cc.copy()
                df_cc["timestamp"] = pd.to_datetime(df_cc["timestamp"], utc=True).dt.floor("h")
                df_cc = df_cc[df_cc["timestamp"] <= now_ts]
                df_cc["source"] = "core_combined_funding_8h"
                frames.append(df_cc[["timestamp", "funding_rate", "source"]])

    # 1. Historical OKX 8h funding parquet (overwrites pre-OKX backfill where overlapping)
    p11_f = p11_dir / "okx" / f"{sym_u}_funding_8h.parquet"
    if p11_f.is_file():
        df_h = pd.read_parquet(p11_f)
        if not df_h.empty and "timestamp" in df_h.columns:
            df_h = df_h.copy()
            df_h["timestamp"] = pd.to_datetime(df_h["timestamp"], utc=True).dt.floor("h")
            df_h = df_h[df_h["timestamp"] <= now_ts]
            df_h["source"] = "okx_historical_funding_8h"
            frames.append(df_h[["timestamp", "funding_rate", "source"]])

    # 2. Fallback snapshots from microstructure_stream.db:
    #    OKX `fundingRate` settles at `fundingTime = nextFundingTime - 8h`!
    #    Strictly shift by -8h AND exclude unsettled future timestamps (> now_ts).
    ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
    con_ms = _open_sqlite_readonly_wal_safe(ms_db)
    if con_ms is not None:
        try:
            rows = con_ms.execute(
                """
                SELECT snapshot_ts_utc, funding_rate_current, next_funding_time_ms
                FROM funding_and_basis_snapshots
                WHERE symbol = ? AND funding_rate_current IS NOT NULL AND next_funding_time_ms IS NOT NULL
                ORDER BY id ASC
                """,
                (sym_u,),
            ).fetchall()
            if rows:
                by_settle: dict[pd.Timestamp, float] = {}
                for snap_ts, fr, next_ms in rows:
                    settle_ms = int(next_ms) - 8 * 3_600_000
                    s_ts = pd.to_datetime(settle_ms, unit="ms", utc=True).floor("h")
                    if s_ts <= now_ts:
                        by_settle[s_ts] = float(fr)
                if by_settle:
                    frames.append(
                        pd.DataFrame(
                            [
                                {"timestamp": k, "funding_rate": v, "source": "okx_funding_snapshot_fallback"}
                                for k, v in sorted(by_settle.items())
                            ]
                        )
                    )
        except Exception:
            pass
        finally:
            con_ms.close()

    # 3. Official OKX settled funding-rate-history (highest precedence!)
    target_db = db_path or phase13a_marketdata_db_path(cfg)
    con = _open_sqlite_readonly_wal_safe(target_db)
    if con is not None:
        try:
            rows = con.execute(
                """
                SELECT funding_time_utc, realized_rate, source
                FROM swap_funding_settled
                WHERE symbol = ?
                ORDER BY funding_time_ms ASC
                """,
                (sym_u,),
            ).fetchall()
            if rows:
                df_l = pd.DataFrame(rows, columns=["timestamp", "funding_rate", "source"])
                df_l["timestamp"] = pd.to_datetime(df_l["timestamp"], utc=True).dt.floor("h")
                df_l = df_l[df_l["timestamp"] <= now_ts]
                frames.append(df_l)
        except Exception:
            pass
        finally:
            con.close()

    if not frames:
        return pd.DataFrame(columns=["timestamp", "funding_rate", "source"])

    comb = pd.concat(frames, ignore_index=True)
    comb["timestamp"] = pd.to_datetime(comb["timestamp"], utc=True).dt.floor("h")
    comb = comb[comb["timestamp"] <= now_ts]
    comb["funding_rate"] = comb["funding_rate"].astype(float)
    comb = comb.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    return comb
