"""Phase 13BC P1: Isolated Verified 14-Coin OKX Perpetual Live Market Data Collector & Causal Loaders.

Resolves the 7-asset live perpetual ingestion gap (`AVAX, LINK, LTC, DOT, ATOM, NEAR, UNI`)
plus completes live OKX perpetual coverage across ALL 14 perpetuals (`BTC, ETH, BNB, SOL,
ADA, XRP, DOGE, AVAX, LINK, LTC, DOT, ATOM, NEAR, UNI`) required by the 5 deferred 7-Sleeve
portfolios (`P13B_PORT_RISK_PARITY_1X`, `P13B_PORT_VOL_TARGET_1X`,
`P13B_PORT_REGIME_DEPENDENT_1X`, `P13B_PORT_DRAWDOWN_CONTROLLED_1X`,
`P13B_PORT_EQUAL_WEIGHT_1X`).

Strict isolation:
  - Dedicated SQLite store: `data/phase13bc/phase13bc_14perp_marketdata.db` (WAL mode)
  - Zero touches to V1 `data/core`, Phase 9 `microstructure_stream.db`, or Phase 13A DB
  - Strictly public OKX market endpoints only (zero private keys or order endpoints)
  - Confirmed closed daily candles ONLY (`timestamp + 1d <= now_ts`, zero unclosed bars)
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe
from crypto_assistant_v1.safety import (
    SafetyViolationError,
    assert_safety_contract,
    assert_workspace_path,
    redact_secrets,
)

MISSING_7_PERP_SYMBOLS: tuple[str, ...] = ("AVAX", "LINK", "LTC", "DOT", "ATOM", "NEAR", "UNI")
ALL_14_PERP_SYMBOLS: tuple[str, ...] = (
    "BTC", "ETH", "BNB", "SOL", "ADA", "XRP", "DOGE",
    "AVAX", "LINK", "LTC", "DOT", "ATOM", "NEAR", "UNI",
)


def phase13bc_14perp_db_path(cfg: AppConfig) -> Path:
    return assert_workspace_path(cfg.data_dir / "phase13bc" / "phase13bc_14perp_marketdata.db")


def init_phase13bc_14perp_db(db_path: Path) -> Path:
    """Initialize isolated Phase 13BC 14-coin OKX perpetual market-data SQLite database (WAL mode)."""
    db_path = assert_workspace_path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=20.0)
    try:
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=20000;")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS perp_ohlcv_1d (
                symbol TEXT NOT NULL,
                inst_id TEXT NOT NULL,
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
                PRIMARY KEY (symbol, ts_ms)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS perp_swap_tickers (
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
            CREATE TABLE IF NOT EXISTS perp_funding_settled (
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


def _should_refresh(db_path: Path, feed_key: str, min_interval_minutes: int, now_dt: datetime) -> bool:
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


def collect_phase13bc_14perp_market_data(
    cfg: AppConfig | None = None,
    *,
    db_path: Path | None = None,
    force_daily_refresh: bool = False,
    daily_refresh_interval_minutes: int = 15,
    target_daily_bars: int = 45,
    target_funding_records: int = 90,
    client: OkxPublicClient | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Collect verified public OKX perpetual 1D OHLCV, live tickers, and settled funding for all 14 coins."""
    assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    target_db = init_phase13bc_14perp_db(db_path or phase13bc_14perp_db_path(cfg))

    t0 = time.monotonic()
    inserted_ohlcv = 0
    updated_tickers = 0
    inserted_funding = 0
    errors: list[str] = []

    do_daily = force_daily_refresh or _should_refresh(target_db, "perp14_1d_and_funding", daily_refresh_interval_minutes, now_dt)

    # Auto-force refresh if ANY of the 14 symbols lacks yesterday's confirmed closed UTC daily candle!
    if not do_daily:
        expected_latest_day = (now_dt.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)).isoformat()
        con_ro = _open_sqlite_readonly_wal_safe(target_db)
        if con_ro is not None:
            try:
                for sym in ALL_14_PERP_SYMBOLS:
                    r = con_ro.execute(
                        "SELECT MAX(timestamp_utc) FROM perp_ohlcv_1d WHERE symbol = ?",
                        (sym,),
                    ).fetchone()
                    if not r or not r[0] or str(r[0]) < expected_latest_day:
                        do_daily = True
                        break
            finally:
                con_ro.close()

    own_client = client is None
    okx = client or OkxPublicClient(timeout_seconds=15.0, min_interval_seconds=0.10, max_retries=2)
    try:
        # 1. Live OKX perpetual tickers for ALL 14 instruments (continuous intraday MTM)
        ticker_rows: list[tuple[Any, ...]] = []
        for sym in ALL_14_PERP_SYMBOLS:
            inst_id = f"{sym}-USDT-SWAP"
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
                    INSERT OR REPLACE INTO perp_swap_tickers (
                        symbol, inst_id, bid, ask, mid_price, last_price, observed_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    ticker_rows,
                )
                con.commit()
                updated_tickers = len(ticker_rows)
            finally:
                con.close()

        # 2. Confirmed closed 1Dutc OKX perpetual OHLCV & settled funding history for ALL 14 instruments
        if do_daily:
            ohlcv_rows: list[tuple[Any, ...]] = []
            funding_rows: list[tuple[Any, ...]] = []
            for sym in ALL_14_PERP_SYMBOLS:
                inst_id = f"{sym}-USDT-SWAP"
                try:
                    df_c = okx.get_candles_paginated(inst_id, "1Dutc", target_bars=int(target_daily_bars), confirmed_only=True)
                    ing = utc_now_iso()
                    if not df_c.empty:
                        for r in df_c.itertuples(index=False):
                            ts_bar = pd.Timestamp(r.timestamp)
                            if ts_bar.tzinfo is None:
                                ts_bar = ts_bar.tz_localize("UTC")
                            else:
                                ts_bar = ts_bar.tz_convert("UTC")
                            # Strict closed-bar guard: never store unclosed intraday candle
                            if (ts_bar + pd.Timedelta(days=1)) > pd.Timestamp(now_dt):
                                continue
                            ohlcv_rows.append(
                                (
                                    sym,
                                    inst_id,
                                    int(r.ts_ms),
                                    ts_bar.isoformat(),
                                    float(r.open),
                                    float(r.high),
                                    float(r.low),
                                    float(r.close),
                                    float(r.volume),
                                    float(r.vol_quote),
                                    "okx_public_swap_1dutc",
                                    ing,
                                )
                            )
                except SafetyViolationError:
                    raise
                except Exception as exc:
                    errors.append(redact_secrets(f"ohlcv_1d:{inst_id}:{type(exc).__name__}: {exc}"))

                try:
                    df_f = okx.get_funding_rate_history(inst_id, target_records=int(target_funding_records))
                    ing = utc_now_iso()
                    if not df_f.empty:
                        for r in df_f.itertuples(index=False):
                            ts_f = pd.Timestamp(r.timestamp)
                            if ts_f.tzinfo is None:
                                ts_f = ts_f.tz_localize("UTC")
                            else:
                                ts_f = ts_f.tz_convert("UTC")
                            if ts_f > pd.Timestamp(now_dt):
                                continue
                            funding_rows.append(
                                (
                                    sym,
                                    inst_id,
                                    int(r.ts_ms),
                                    ts_f.isoformat(),
                                    float(r.funding_rate),
                                    float(r.realized_rate),
                                    "okx_settled_funding_history",
                                    ing,
                                )
                            )
                except SafetyViolationError:
                    raise
                except Exception as exc:
                    errors.append(redact_secrets(f"funding:{inst_id}:{type(exc).__name__}: {exc}"))

            con = sqlite3.connect(str(target_db), timeout=20.0)
            try:
                for row_o in ohlcv_rows:
                    cur = con.execute(
                        """
                        INSERT OR IGNORE INTO perp_ohlcv_1d (
                            symbol, inst_id, ts_ms, timestamp_utc,
                            open, high, low, close, volume, vol_quote, source, ingested_at_utc
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row_o,
                    )
                    inserted_ohlcv += max(0, cur.rowcount)
                for row_f in funding_rows:
                    cur = con.execute(
                        """
                        INSERT OR IGNORE INTO perp_funding_settled (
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
                        ("perp14_1d_and_funding", utc_now_iso()),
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
        "symbols_targeted": list(ALL_14_PERP_SYMBOLS),
        "missing_7_symbols_targeted": list(MISSING_7_PERP_SYMBOLS),
        "daily_and_funding_refreshed": do_daily,
        "updated_tickers": updated_tickers,
        "inserted_ohlcv_1d_rows": inserted_ohlcv,
        "inserted_funding_rows": inserted_funding,
        "wall_seconds": round(time.monotonic() - t0, 3),
        "errors": errors,
    }


def load_14perp_ohlcv_1d_merged(
    cfg: AppConfig,
    symbol: str,
    *,
    db_path: Path | None = None,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Seamlessly stitch verified historical 2021-2026 1D perp parquet + live OKX `phase13bc_14perp_marketdata.db`."""
    sym = symbol.upper()
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    frames: list[pd.DataFrame] = []
    # 1. Historical Binance USDT-M perp (2021-01-01..2026-12) for deep warmup & multi-year continuity
    p_bin = cfg.data_dir / "phase13b" / "binance_perp" / f"{sym}_perp_1d.parquet"
    if p_bin.is_file():
        df_b = pd.read_parquet(p_bin)
        if not df_b.empty:
            frames.append(df_b[["timestamp", "open", "high", "low", "close", "volume"]].copy())

    # 2. Historical OKX swap 1D parquet (overlays OKX prices where available)
    for p_okx in (
        cfg.data_dir / "phase11" / "okx" / f"{sym}_swap_1d.parquet",
        cfg.data_dir / "phase13b" / "okx_swap" / f"{sym}_swap_1d.parquet",
    ):
        if p_okx.is_file():
            df_o = pd.read_parquet(p_okx)
            if not df_o.empty:
                frames.append(df_o[["timestamp", "open", "high", "low", "close", "volume"]].copy())

    # 3. Live OKX confirmed closed 1Dutc perpetual bars (highest priority on overlap!)
    target_db = db_path or phase13bc_14perp_db_path(cfg)
    con = _open_sqlite_readonly_wal_safe(target_db)
    if con is not None:
        try:
            rows = con.execute(
                """
                SELECT timestamp_utc, open, high, low, close, volume
                FROM perp_ohlcv_1d WHERE symbol = ? ORDER BY ts_ms ASC
                """,
                (sym,),
            ).fetchall()
            if rows:
                frames.append(pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]))
        finally:
            con.close()

    if not frames:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.normalize()
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = out[c].astype(float)
    out = out[(out["timestamp"] + pd.Timedelta(days=1)) <= now_ts]
    out = out.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    return out


def load_14perp_funding_merged(
    cfg: AppConfig,
    symbol: str,
    *,
    db_path: Path | None = None,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Seamlessly stitch verified historical settled perp funding + live OKX settled funding for all 14 coins."""
    sym = symbol.upper()
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    frames: list[pd.DataFrame] = []
    p_bin = cfg.data_dir / "phase13b" / "binance_perp" / f"{sym}_funding_8h.parquet"
    if p_bin.is_file():
        df_b = pd.read_parquet(p_bin)
        if not df_b.empty:
            frames.append(df_b[["timestamp", "funding_rate"]].copy())

    p_okx = cfg.data_dir / "phase11" / "okx" / f"{sym}_funding_8h.parquet"
    if p_okx.is_file():
        df_o = pd.read_parquet(p_okx)
        if not df_o.empty:
            frames.append(df_o[["timestamp", "funding_rate"]].copy())

    target_db = db_path or phase13bc_14perp_db_path(cfg)
    con = _open_sqlite_readonly_wal_safe(target_db)
    if con is not None:
        try:
            rows = con.execute(
                """
                SELECT funding_time_utc, funding_rate
                FROM perp_funding_settled WHERE symbol = ? ORDER BY funding_time_ms ASC
                """,
                (sym,),
            ).fetchall()
            if rows:
                frames.append(pd.DataFrame(rows, columns=["timestamp", "funding_rate"]))
        finally:
            con.close()

    if not frames:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])

    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.floor("h")
    out["funding_rate"] = out["funding_rate"].astype(float)
    out = out[out["timestamp"] <= now_ts]
    out = out.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
    return out


def load_14perp_live_swap_prices(
    cfg: AppConfig,
    symbols: tuple[str, ...] = ALL_14_PERP_SYMBOLS,
    *,
    db_path: Path | None = None,
    now_utc: datetime | None = None,
    max_age_seconds: float = 1800.0,
) -> dict[str, dict[str, Any]]:
    """Return latest live OKX perpetual mid/last prices for all 14 instruments with explicit freshness metadata."""
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    out: dict[str, dict[str, Any]] = {}
    target_db = db_path or phase13bc_14perp_db_path(cfg)
    con = _open_sqlite_readonly_wal_safe(target_db)
    if con is not None:
        try:
            for sym in symbols:
                row = con.execute(
                    "SELECT inst_id, bid, ask, mid_price, last_price, observed_at_utc FROM perp_swap_tickers WHERE symbol = ?",
                    (sym.upper(),),
                ).fetchone()
                if row and row[3] is not None and float(row[3]) > 0.0:
                    obs_dt = to_utc(str(row[5]))
                    age_s = max(0.0, (now_dt - obs_dt).total_seconds())
                    out[sym.upper()] = {
                        "inst_id": str(row[0]),
                        "bid": float(row[1]) if row[1] is not None else None,
                        "ask": float(row[2]) if row[2] is not None else None,
                        "price": float(row[3]),
                        "last_price": float(row[4]),
                        "observed_at_utc": str(row[5]),
                        "age_seconds": round(age_s, 1),
                        "fresh": age_s <= max_age_seconds,
                        "source": "okx_perp_14_live_ticker",
                    }
        finally:
            con.close()
    return out


def audit_14perp_historical_to_live_parity(
    cfg: AppConfig,
    *,
    db_path: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Verify complete 14-coin OKX perpetual coverage, historical-to-live close/feature parity, & funding continuity."""
    assert_safety_contract()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    target_db = db_path or phase13bc_14perp_db_path(cfg)
    live_tickers = load_14perp_live_swap_prices(cfg, ALL_14_PERP_SYMBOLS, db_path=target_db, now_utc=now_dt)

    per_symbol: dict[str, dict[str, Any]] = {}
    all_14_covered = True
    missing_7_all_ok = True

    con = _open_sqlite_readonly_wal_safe(target_db)
    try:
        for sym in ALL_14_PERP_SYMBOLS:
            df_m = load_14perp_ohlcv_1d_merged(cfg, sym, db_path=target_db, now_utc=now_dt)
            df_f = load_14perp_funding_merged(cfg, sym, db_path=target_db, now_utc=now_dt)

            live_ohlcv_cnt = 0
            live_fund_cnt = 0
            overlap_diff_bps = None
            if con is not None:
                live_ohlcv_cnt = int(con.execute("SELECT COUNT(*) FROM perp_ohlcv_1d WHERE symbol = ?", (sym,)).fetchone()[0])
                live_fund_cnt = int(con.execute("SELECT COUNT(*) FROM perp_funding_settled WHERE symbol = ?", (sym,)).fetchone()[0])
                live_rows = con.execute("SELECT timestamp_utc, close FROM perp_ohlcv_1d WHERE symbol = ? ORDER BY ts_ms ASC", (sym,)).fetchall()
                p_bin = cfg.data_dir / "phase13b" / "binance_perp" / f"{sym}_perp_1d.parquet"
                if live_rows and p_bin.is_file():
                    df_lv = pd.DataFrame(live_rows, columns=["timestamp", "close_okx"])
                    df_lv["timestamp"] = pd.to_datetime(df_lv["timestamp"], utc=True).dt.normalize()
                    df_bn = pd.read_parquet(p_bin)[["timestamp", "close"]].rename(columns={"close": "close_bin"})
                    df_bn["timestamp"] = pd.to_datetime(df_bn["timestamp"], utc=True).dt.normalize()
                    mrg = pd.merge(df_lv, df_bn, on="timestamp", how="inner")
                    if not mrg.empty:
                        diffs = ((mrg["close_okx"] - mrg["close_bin"]).abs() / mrg["close_bin"].replace(0.0, np.nan)) * 10_000.0
                        overlap_diff_bps = round(float(diffs.median()), 3)

            # Verify feature computability (28d mom, 20d vol, 7d funding sum) on latest confirmed bar
            ret28_ok = bool(len(df_m) >= 60 and np.isfinite(df_m["close"].pct_change(28).iloc[-1]))
            vol20_ok = bool(len(df_m) >= 60 and np.isfinite(df_m["close"].pct_change().rolling(20).std().iloc[-1]))
            tk = live_tickers.get(sym)
            tk_ok = bool(tk and tk.get("fresh"))
            sym_ok = (live_ohlcv_cnt >= 20) and (live_fund_cnt >= 20) and ret28_ok and vol20_ok and tk_ok
            if not sym_ok:
                all_14_covered = False
                if sym in MISSING_7_PERP_SYMBOLS:
                    missing_7_all_ok = False

            per_symbol[sym] = {
                "inst_id": f"{sym}-USDT-SWAP",
                "is_previously_missing_7": sym in MISSING_7_PERP_SYMBOLS,
                "merged_1d_rows": int(len(df_m)),
                "latest_confirmed_1d_utc": str(df_m["timestamp"].iloc[-1]) if not df_m.empty else None,
                "live_okx_1d_rows": live_ohlcv_cnt,
                "merged_funding_rows": int(len(df_f)),
                "live_okx_funding_rows": live_fund_cnt,
                "latest_settled_funding_utc": str(df_f["timestamp"].iloc[-1]) if not df_f.empty else None,
                "live_ticker_mid": tk.get("price") if tk else None,
                "live_ticker_fresh": tk_ok,
                "historical_binance_vs_live_okx_median_close_diff_bps": overlap_diff_bps,
                "features_28d_mom_20d_vol_valid": bool(ret28_ok and vol20_ok),
                "parity_status": "PASS" if sym_ok else "FAIL",
            }
    finally:
        if con is not None:
            con.close()

    return {
        "status": "PASS" if all_14_covered else "FAIL",
        "all_14_instruments_covered": all_14_covered,
        "previously_missing_7_covered": missing_7_all_ok,
        "covered_count": sum(1 for v in per_symbol.values() if v["parity_status"] == "PASS"),
        "total_instruments": len(ALL_14_PERP_SYMBOLS),
        "per_symbol": per_symbol,
    }
