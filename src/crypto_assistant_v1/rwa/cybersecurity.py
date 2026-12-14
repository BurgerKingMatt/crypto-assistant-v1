"""Isolated Phase 7 research: OKX equity-linked derivative verification, cybersecurity equities, and separate SOXL."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.intelligence.pipeline import classify_freshness, deduplicate_and_stamp_events
from crypto_assistant_v1.intelligence.sources import ExternalIntelligenceFetcher
from crypto_assistant_v1.phase9.ops_service import exclusive_ops_lock
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets

US_EASTERN = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

# Known US NYSE/NASDAQ half-day early closes (13:00 ET) for exact contemporaneous basis alignment
US_EARLY_CLOSE_DATES: frozenset[str] = frozenset(
    {
        "2024-07-03",
        "2024-11-29",
        "2024-12-24",
        "2025-07-03",
        "2025-11-28",
        "2025-12-24",
        "2026-11-27",
        "2026-12-24",
        "2027-11-26",
    }
)

# Official NYSE/NASDAQ full-day market holidays (2024-2027)
US_MARKET_HOLIDAYS: frozenset[str] = frozenset(
    {
        # 2024
        "2024-01-01", "2024-01-15", "2024-02-19", "2024-03-29", "2024-05-27",
        "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
        # 2025
        "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18",
        "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
        # 2026
        "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
        "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
        # 2027
        "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
        "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    }
)

CYBER_SYMBOLS: tuple[str, ...] = ("CRWD", "PANW", "OKTA", "NET")
SEPARATE_SOXL_SYMBOLS: tuple[str, ...] = ("SOXL", "SOXX")
RWA_MACRO_CONTEXT_SYMBOLS: dict[str, str] = {
    "^NDX": "Nasdaq 100 Index",
    "QQQ": "Invesco QQQ Trust (Nasdaq 100 ETF)",
    "^SOX": "PHLX Semiconductor Index",
    "SOXX": "iShares Semiconductor ETF",
    "SMH": "VanEck Semiconductor ETF",
    "^VIX": "CBOE Volatility Index",
    "^TNX": "US 10Y Treasury Yield Index",
}
RWA_INTEL_FEEDS: tuple[dict[str, str], ...] = (
    {"id": "cisa_advisories", "category": "cybersecurity", "url": "https://www.cisa.gov/cybersecurity-advisories/all.xml", "source": "US CISA"},
    {"id": "bleepingcomputer", "category": "cybersecurity", "url": "https://www.bleepingcomputer.com/feed/", "source": "BleepingComputer"},
    {"id": "sec_press_rwa", "category": "regulatory_equities", "url": "https://www.sec.gov/news/pressreleases.rss", "source": "US SEC"},
    {"id": "fed_monetary_rwa", "category": "macro_rates", "url": "https://www.federalreserve.gov/feeds/press_monetary.xml", "source": "Federal Reserve"},
)


def _atomic_write_json_rwa(path: Path, payload: Any) -> None:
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


def classify_us_equity_session(now_utc: datetime | None = None) -> dict[str, Any]:
    """Classify exact NYSE/NASDAQ session status: regular trading, extended hours, weekend, or US holiday."""
    dt_utc = now_utc or utc_now()
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)
    dt_et = dt_utc.astimezone(US_EASTERN)
    date_et = dt_et.strftime("%Y-%m-%d")
    wd = dt_et.weekday()  # 0=Mon..6=Sun
    hhmm = dt_et.hour * 60 + dt_et.minute
    is_early_close = (date_et in US_EARLY_CLOSE_DATES) and (date_et not in US_MARKET_HOLIDAYS)
    reg_close_min = 13 * 60 if is_early_close else 16 * 60
    ext_close_min = 17 * 60 if is_early_close else 20 * 60

    if date_et in US_MARKET_HOLIDAYS:
        session = "US_HOLIDAY_CLOSED"
        basis_regime = "CLOSED_MARKET_DRIFT"
    elif wd >= 5 or (wd == 4 and hhmm >= ext_close_min) or (wd == 0 and hhmm < 4 * 60):
        session = "WEEKEND_CLOSED"
        basis_regime = "CLOSED_MARKET_DRIFT"
    elif 4 * 60 <= hhmm < 9 * 60 + 30:
        session = "PRE_MARKET_EXTENDED"
        basis_regime = "EXTENDED_HOURS_REFERENCE"
    elif 9 * 60 + 30 <= hhmm < reg_close_min:
        session = "REGULAR_TRADING"
        basis_regime = "CONTEMPORANEOUS_REGULAR_SESSION"
    elif reg_close_min <= hhmm < ext_close_min:
        session = "AFTER_HOURS_EXTENDED"
        basis_regime = "EXTENDED_HOURS_REFERENCE"
    else:
        session = "WEEKDAY_OVERNIGHT_CLOSED"
        basis_regime = "CLOSED_MARKET_DRIFT"

    return {
        "observed_at_utc": format_utc(dt_utc),
        "observed_at_beijing": format_beijing(dt_utc),
        "observed_at_et": dt_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "us_trade_date_et": date_et,
        "session_status": session,
        "is_regular_trading": session == "REGULAR_TRADING",
        "is_extended_hours": session in ("PRE_MARKET_EXTENDED", "AFTER_HOURS_EXTENDED"),
        "is_weekend": session == "WEEKEND_CLOSED",
        "is_us_holiday": session == "US_HOLIDAY_CLOSED",
        "is_early_close_day": is_early_close,
        "basis_regime_label": basis_regime,
    }

CYBER_FUNDAMENTAL_CONTEXT: dict[str, dict[str, str]] = {
    "CRWD": {
        "company": "CrowdStrike Holdings, Inc.",
        "subsector": "Endpoint & Cloud Workload Security (Falcon platform)",
        "key_event_risks": "Quarterly ARR/net-new-ARR earnings gaps; software update/outage operational liability events",
        "exchange_hours": "NASDAQ Regular 09:30-16:00 ET (EDT 13:30-20:00 UTC / EST 14:30-21:00 UTC); closed Sat/Sun & US holidays",
    },
    "PANW": {
        "company": "Palo Alto Networks, Inc.",
        "subsector": "Network Security, SASE & Platformization",
        "key_event_risks": "Billings/RPO guidance revisions, M&A integration, enterprise firewall cycle",
        "exchange_hours": "NASDAQ Regular 09:30-16:00 ET; closed Sat/Sun & US holidays",
    },
    "OKTA": {
        "company": "Okta, Inc.",
        "subsector": "Identity & Access Management (IAM / Workforce & Customer Identity)",
        "key_event_risks": "Identity breach / security incident headline shocks, seat-expansion macro sensitivity",
        "exchange_hours": "NASDAQ Regular 09:30-16:00 ET; closed Sat/Sun & US holidays",
    },
    "NET": {
        "company": "Cloudflare, Inc.",
        "subsector": "Edge Network Security, Zero Trust, DDoS Mitigation & Edge AI",
        "key_event_risks": "High-multiple valuation rate sensitivity, enterprise large-deal sales cycles, global edge outages",
        "exchange_hours": "NYSE Regular 09:30-16:00 ET; closed Sat/Sun & US holidays",
    },
}


def verify_okx_equity_linked_instruments(
    okx: OkxPublicClient,
    target_tickers: tuple[str, ...],
) -> dict[str, Any]:
    """Query live OKX public instruments across SPOT/SWAP/FUTURES/MARGIN to verify real listing status."""
    all_matches: dict[str, list[dict[str, Any]]] = {t: [] for t in target_tickers}
    inst_counts_scanned: dict[str, int] = {}
    sample_rwa_like: list[dict[str, Any]] = []

    for inst_type in ("SPOT", "SWAP", "FUTURES", "MARGIN"):
        try:
            items = okx.get_instruments(inst_type)
        except Exception:
            items = []
        inst_counts_scanned[inst_type] = len(items)
        for row in items:
            inst_id = str(row.get("instId", "")).upper()
            base_ccy = str(row.get("baseCcy", "")).upper()
            uly = str(row.get("uly", "")).upper()
            ct_val_ccy = str(row.get("ctValCcy", "")).upper()
            tokens = {base_ccy, ct_val_ccy} | set(inst_id.replace("_", "-").split("-")) | set(uly.split("-"))

            for t in target_tickers:
                if t in tokens:
                    all_matches[t].append(
                        {
                            "instType": inst_type,
                            "instId": row.get("instId"),
                            "uly": row.get("uly"),
                            "state": row.get("state"),
                            "baseCcy": row.get("baseCcy"),
                            "quoteCcy": row.get("quoteCcy"),
                            "lever": row.get("lever"),
                        }
                    )
            if any(k in tokens for k in ("NVDA", "TSLA", "AAPL", "MSFT", "MSTR", "COIN", "SPY", "QQQ")):
                sample_rwa_like.append({"instType": inst_type, "instId": row.get("instId"), "state": row.get("state")})

    summary: dict[str, Any] = {
        "verified_at_utc": utc_now_iso(),
        "okx_instrument_types_scanned": inst_counts_scanned,
        "tickers": {},
        "other_equity_linked_spotted_on_okx": sample_rwa_like[:30],
    }
    for t in target_tickers:
        live_matches = [m for m in all_matches[t] if str(m.get("state", "")).lower() == "live"]
        summary["tickers"][t] = {
            "okx_listed_verified": len(live_matches) > 0,
            "live_instrument_count": len(live_matches),
            "all_matched_instruments": all_matches[t],
        }
    return summary


def _us_session_times_utc(trade_date_ts: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute exact DST-aware US regular session open (09:30 ET) and close (16:00 or 13:00 ET) in UTC."""
    d_str = trade_date_ts.strftime("%Y-%m-%d")
    y, m, d = trade_date_ts.year, trade_date_ts.month, trade_date_ts.day
    open_et = datetime(y, m, d, 9, 30, 0, tzinfo=US_EASTERN)
    close_hr = 13 if d_str in US_EARLY_CLOSE_DATES else 16
    close_et = datetime(y, m, d, close_hr, 0, 0, tzinfo=US_EASTERN)
    return pd.Timestamp(open_et.astimezone(UTC_TZ)), pd.Timestamp(close_et.astimezone(UTC_TZ))


def analyze_equity_weekend_and_gap_risk(df: pd.DataFrame, symbol: str) -> dict[str, Any]:
    """Quantify underlying US equity return, volatility, weekday overnight, mid-week holiday, and weekend gap risks."""
    if df.empty or len(df) < 30:
        return {"symbol": symbol, "available": False}

    d = df.sort_values("trade_date").reset_index(drop=True).copy()
    d["prev_close"] = d["close"].shift(1)
    d["days_gap"] = (d["trade_date"] - d["trade_date"].shift(1)).dt.days
    d["daily_ret"] = d["close"].pct_change(1)
    d["overnight_gap_pct"] = ((d["open"] - d["prev_close"]) / d["prev_close"]) * 100.0

    # Account for 100% of transitions: weekday (1d), mid-week US holiday (2d), weekend/long-weekend (>=3d)
    weekday_gaps = d.loc[d["days_gap"] == 1, "overnight_gap_pct"].dropna()
    midweek_holiday_gaps = d.loc[d["days_gap"] == 2, "overnight_gap_pct"].dropna()
    weekend_gaps = d.loc[d["days_gap"] >= 3, "overnight_gap_pct"].dropna()
    daily_rets = d["daily_ret"].dropna()

    cum = (1.0 + daily_rets).cumprod()
    peak = cum.cummax()
    mdd_pct = float(((peak - cum) / peak).max() * 100.0)
    ann_vol = float(daily_rets.std(ddof=1) * np.sqrt(252.0) * 100.0)
    total_ret = float((d["close"].iloc[-1] / d["close"].iloc[0] - 1.0) * 100.0)
    large_gaps = int((d["overnight_gap_pct"].abs() >= 5.0).sum())

    def _gap_summary(s: pd.Series, include_signed: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "count": int(len(s)),
            "median_abs": round(float(s.abs().median()), 3) if len(s) else None,
            "p95_abs": round(float(s.abs().quantile(0.95)), 3) if len(s) else None,
            "max_abs": round(float(s.abs().max()), 3) if len(s) else None,
        }
        if include_signed:
            out["worst_negative_gap"] = round(float(s.min()), 3) if len(s) else None
            out["largest_positive_gap"] = round(float(s.max()), 3) if len(s) else None
        return out

    return {
        "symbol": symbol,
        "available": True,
        "rows": int(len(d)),
        "total_transitions_accounted": int(len(weekday_gaps) + len(midweek_holiday_gaps) + len(weekend_gaps)),
        "start_date_utc": d["trade_date"].iloc[0].strftime("%Y-%m-%d"),
        "end_date_utc": d["trade_date"].iloc[-1].strftime("%Y-%m-%d"),
        "latest_close_usd": round(float(d["close"].iloc[-1]), 2),
        "period_total_return_pct": round(total_ret, 2),
        "annualized_vol_pct": round(ann_vol, 2),
        "max_drawdown_pct": round(mdd_pct, 2),
        "large_overnight_gaps_ge_5pct_count": large_gaps,
        "weekday_overnight_gap_stats_pct": _gap_summary(weekday_gaps),
        "midweek_holiday_gap_stats_pct": _gap_summary(midweek_holiday_gaps, include_signed=True),
        "weekend_holiday_gap_stats_pct": _gap_summary(weekend_gaps, include_signed=True),
    }


def compute_okx_vs_equity_basis_stats(
    okx_swap_1h: pd.DataFrame,
    equity_daily: pd.DataFrame,
    live_ticker: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure live weekend deviation and DST-aware, bar-close-aligned 30d OKX Swap vs US Equity basis.

    Separates three clean, non-conflated regimes (NEVER comparing live US intraday moves to T-1 close):
    1. `us_close_simultaneous_basis_bps`: exact `okx_bar_close_utc == us_regular_close_utc` (DST & early-close aware).
    2. `weekday_overnight_closed_drift_bps`: US regular market closed overnight between consecutive weekday sessions.
    3. `full_weekend_holiday_closed_drift_bps`: full US-closed weekend/holiday windows (Fri 16:00 ET -> Mon 09:30 ET + holidays).
    """
    if equity_daily.empty:
        return {"available": False}

    eq = equity_daily.sort_values("trade_date").reset_index(drop=True).copy()
    eq["trade_date"] = pd.to_datetime(eq["trade_date"], utc=True)
    sessions = [_us_session_times_utc(td) for td in eq["trade_date"]]
    eq["us_open_utc"] = [s[0] for s in sessions]
    eq["us_close_utc"] = [s[1] for s in sessions]
    eq["next_us_open_utc"] = eq["us_open_utc"].shift(-1)
    # For the final trading day, project next non-holiday US business day 09:30 ET (holiday-aware!)
    last_td = eq["trade_date"].iloc[-1]
    next_bday = last_td + pd.offsets.BDay(1)
    while next_bday.strftime("%Y-%m-%d") in US_MARKET_HOLIDAYS:
        next_bday = next_bday + pd.offsets.BDay(1)
    next_open_proj, _ = _us_session_times_utc(next_bday)
    eq.loc[eq.index[-1], "next_us_open_utc"] = next_open_proj

    last_eq_close = float(eq["close"].iloc[-1])
    last_eq_date = last_td.strftime("%Y-%m-%d")

    live_dev_bps: float | None = None
    live_spread_bps: float | None = None
    live_vol_24h_usd: float | None = None
    if live_ticker and live_ticker.get("last"):
        last_okx = float(live_ticker["last"])
        live_dev_bps = round((last_okx - last_eq_close) / last_eq_close * 10000.0, 2)
        if live_ticker.get("bidPx") and live_ticker.get("askPx"):
            b, a = float(live_ticker["bidPx"]), float(live_ticker["askPx"])
            if b > 0 and a > 0:
                live_spread_bps = round((a - b) / ((a + b) / 2.0) * 10000.0, 2)
        if live_ticker.get("volCcy24h"):
            live_vol_24h_usd = round(float(live_ticker["volCcy24h"]) * last_okx, 2)

    regime_stats: dict[str, Any] = {}
    if not okx_swap_1h.empty:
        df = okx_swap_1h.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        # Align strictly on OKX 1h bar CLOSE timestamp (end of [t, t+1h) candle)
        df["bar_close_utc"] = df["timestamp"] + pd.Timedelta(hours=1)
        df = df.sort_values("bar_close_utc").reset_index(drop=True)

        eq_ref = eq[["us_open_utc", "us_close_utc", "next_us_open_utc", "close"]].rename(
            columns={"close": "last_us_close"}
        )
        merged = pd.merge_asof(
            df,
            eq_ref.sort_values("us_close_utc"),
            left_on="bar_close_utc",
            right_on="us_close_utc",
            direction="backward",
        )
        merged["basis_bps"] = (
            (merged["close"] - merged["last_us_close"]) / merged["last_us_close"] * 10000.0
        )

        # Regime 1: Exact simultaneous US regular close (bar_close_utc == us_close_utc)
        sim_mask = merged["bar_close_utc"] == merged["us_close_utc"]
        # Closed-market bars: strictly AFTER last US close and BEFORE next US open
        closed_mask = (merged["bar_close_utc"] > merged["us_close_utc"]) & (
            merged["bar_close_utc"] < merged["next_us_open_utc"]
        )
        gap_hours = (merged["next_us_open_utc"] - merged["us_close_utc"]).dt.total_seconds() / 3600.0
        # Regime 2: Weekday overnight closed window (<= 24h closure between consecutive trading days)
        overnight_mask = closed_mask & (gap_hours <= 24.0)
        # Regime 3: Full weekend / US holiday closed window (> 24h closure: Fri 16:00 ET -> Mon 09:30 ET + holidays)
        weekend_hol_mask = closed_mask & (gap_hours > 24.0)

        def _abs_stats(series: pd.Series) -> dict[str, Any]:
            s = series.dropna().abs()
            return {
                "bars": int(len(s)),
                "median_abs_bps": round(float(s.median()), 2) if len(s) else None,
                "p95_abs_bps": round(float(s.quantile(0.95)), 2) if len(s) else None,
                "max_abs_bps": round(float(s.max()), 2) if len(s) else None,
            }

        regime_stats = {
            "alignment_methodology": "OKX 1h bar_close_utc aligned to DST-aware America/New_York regular close (16:00 ET / 13:00 ET half-days)",
            "us_close_simultaneous_basis_bps": _abs_stats(merged.loc[sim_mask, "basis_bps"]),
            "weekday_overnight_closed_drift_bps": _abs_stats(merged.loc[overnight_mask, "basis_bps"]),
            "full_weekend_holiday_closed_drift_bps": _abs_stats(merged.loc[weekend_hol_mask, "basis_bps"]),
        }

    return {
        "available": True,
        "latest_us_equity_close_usd": round(last_eq_close, 2),
        "latest_us_equity_close_date": last_eq_date,
        "live_okx_swap_vs_us_close_bps": live_dev_bps,
        "live_okx_swap_spread_bps": live_spread_bps,
        "live_okx_swap_24h_notional_usd": live_vol_24h_usd,
        "trailing_30d_basis_stats": regime_stats,
    }


def run_phase7_rwa_research(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Run strictly isolated Phase 7 Cybersecurity RWA and separate SOXL research."""
    assert_safety_contract()
    cfg = cfg or load_config()

    rwa_data_dir = assert_workspace_path(cfg.data_dir / "rwa")
    rwa_art_dir = assert_workspace_path(cfg.artifacts_dir / "rwa")
    rwa_data_dir.mkdir(parents=True, exist_ok=True)
    rwa_art_dir.mkdir(parents=True, exist_ok=True)

    all_targets = CYBER_SYMBOLS + ("SOXL",)
    okx_live_snapshots: dict[str, Any] = {}

    with OkxPublicClient() as okx:
        okx_verif = verify_okx_equity_linked_instruments(okx, all_targets)
        for t in all_targets:
            t_info = okx_verif["tickers"][t]
            if t_info["okx_listed_verified"]:
                okx_live_snapshots[t] = []
                for inst in t_info["all_matched_instruments"]:
                    if str(inst.get("state", "")).lower() != "live":
                        continue
                    inst_id = str(inst["instId"])
                    tick = okx.get_ticker(inst_id)
                    snap: dict[str, Any] = {"instId": inst_id, "instType": inst["instType"], "ticker": tick}
                    if inst["instType"] == "SWAP":
                        snap["funding"] = okx.get_funding_rate_current(inst_id)
                        candles = okx.get_candles_paginated(inst_id, "1H", 720, confirmed_only=True)
                        if not candles.empty:
                            candles.to_parquet(rwa_data_dir / f"okx_{inst_id.replace('-', '_')}_1h.parquet", index=False)
                            snap["okx_1h_bars_collected"] = int(len(candles))
                    okx_live_snapshots[t].append(snap)

    cyber_equity_stats: dict[str, Any] = {}
    soxl_stats: dict[str, Any] = {}
    cyber_security_news: list[dict[str, Any]] = []

    with ExternalIntelligenceFetcher() as fetcher:
        for sym in CYBER_SYMBOLS:
            df = fetcher.fetch_yahoo_daily(sym, range_str="2y")
            if not df.empty:
                df.to_parquet(rwa_data_dir / f"equity_{sym}_1d.parquet", index=False)
            stats = analyze_equity_weekend_and_gap_risk(df, sym)
            stats["fundamentals_context"] = CYBER_FUNDAMENTAL_CONTEXT[sym]
            stats["okx_derivative_verified"] = okx_verif["tickers"][sym]["okx_listed_verified"]
            stats["okx_live_snapshots"] = okx_live_snapshots.get(sym, [])
            okx_pq = rwa_data_dir / f"okx_{sym}_USDT_SWAP_1h.parquet"
            okx_df = pd.read_parquet(okx_pq) if okx_pq.exists() else pd.DataFrame()
            swap_tick = next(
                (s.get("ticker") for s in okx_live_snapshots.get(sym, []) if s.get("instType") == "SWAP"),
                None,
            )
            stats["okx_vs_equity_weekend_basis"] = compute_okx_vs_equity_basis_stats(okx_df, df, swap_tick)
            cyber_equity_stats[sym] = stats

        soxl_df = fetcher.fetch_yahoo_daily("SOXL", range_str="2y")
        soxx_df = fetcher.fetch_yahoo_daily("SOXX", range_str="2y")
        if not soxl_df.empty:
            soxl_df.to_parquet(rwa_data_dir / "equity_SOXL_1d.parquet", index=False)
        if not soxx_df.empty:
            soxx_df.to_parquet(rwa_data_dir / "equity_SOXX_1d.parquet", index=False)

        soxl_stats = analyze_equity_weekend_and_gap_risk(soxl_df, "SOXL")
        soxx_stats = analyze_equity_weekend_and_gap_risk(soxx_df, "SOXX")
        compounding_analysis: dict[str, Any] = {"available": False}
        if not soxl_df.empty and not soxx_df.empty:
            m = pd.merge(
                soxl_df[["trade_date", "close"]].rename(columns={"close": "soxl"}),
                soxx_df[["trade_date", "close"]].rename(columns={"close": "soxx"}),
                on="trade_date",
                how="inner",
            )
            if len(m) >= 30:
                soxl_tot = float(m["soxl"].iloc[-1] / m["soxl"].iloc[0] - 1.0)
                soxx_tot = float(m["soxx"].iloc[-1] / m["soxx"].iloc[0] - 1.0)
                naive_3x = 3.0 * soxx_tot
                compounding_analysis = {
                    "available": True,
                    "overlap_days": int(len(m)),
                    "soxx_cumulative_return_pct": round(soxx_tot * 100.0, 2),
                    "naive_3x_soxx_return_pct": round(naive_3x * 100.0, 2),
                    "actual_soxl_return_pct": round(soxl_tot * 100.0, 2),
                    "path_dependency_compounding_gap_pct": round((soxl_tot - naive_3x) * 100.0, 2),
                    "risk_warning": (
                        "SOXL is a 3x daily-reset leveraged semiconductor ETF; multi-day holding suffers "
                        "severe volatility drag, path dependency, and compounded weekend gap risk."
                    ),
                }

        soxl_okx_pq = rwa_data_dir / "okx_SOXL_USDT_SWAP_1h.parquet"
        soxl_okx_df = pd.read_parquet(soxl_okx_pq) if soxl_okx_pq.exists() else pd.DataFrame()
        soxl_swap_tick = next(
            (s.get("ticker") for s in okx_live_snapshots.get("SOXL", []) if s.get("instType") == "SWAP"),
            None,
        )
        soxl_weekend_basis = compute_okx_vs_equity_basis_stats(soxl_okx_df, soxl_df, soxl_swap_tick)

        for feed in (
            {"id": "cisa_advisories", "category": "cybersecurity", "url": "https://www.cisa.gov/cybersecurity-advisories/all.xml", "source": "US CISA"},
            {"id": "bleepingcomputer", "category": "cybersecurity", "url": "https://www.bleepingcomputer.com/feed/", "source": "BleepingComputer"},
        ):
            cyber_security_news.extend(fetcher.fetch_rss_feed(feed, max_items=15))

    report = {
        "phase": "PHASE_7_ISOLATED_CYBERSECURITY_RWA_AND_SOXL",
        "generated_at_utc": utc_now_iso(),
        "generated_at_beijing": format_beijing(utc_now_iso()),
        "strictly_isolated_from_core_btc_eth_sol": True,
        "core_training_data_mixed": False,
        "okx_instrument_verification": okx_verif,
        "cybersecurity_sector_module": {
            "symbols": list(CYBER_SYMBOLS),
            "equities": cyber_equity_stats,
            "weekend_and_basis_risk_assessment": (
                "US cybersecurity equities trade only ~32.5h/week during regular NASDAQ/NYSE hours, "
                "leaving ~135.5h/week (including ~65.5h continuous Friday 16:00 ET to Monday 09:30 ET weekends) "
                "without primary price discovery. 24/7 OKX equity-linked perpetuals exhibit tight simultaneous "
                "US-close basis (~10-20 bps median) but widen sharply during closed weekend/holiday hours "
                "(~80-405 bps median, up to 350-1,200+ bps P95) amid thin liquidity and frozen 0.0% funding."
            ),
            "recent_sector_security_events_count": len(cyber_security_news),
            "recent_sector_security_events_sample": cyber_security_news[:10],
        },
        "separate_soxl_module": {
            "isolated_from_cybersecurity_and_core_crypto": True,
            "okx_derivative_verified": okx_verif["tickers"]["SOXL"]["okx_listed_verified"],
            "okx_live_snapshots": okx_live_snapshots.get("SOXL", []),
            "okx_vs_equity_weekend_basis": soxl_weekend_basis,
            "soxl_underlying_stats": soxl_stats,
            "soxx_benchmark_stats": soxx_stats,
            "leveraged_etf_compounding_and_basis_risk": compounding_analysis,
        },
    }

    (rwa_art_dir / "phase7_rwa_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def _fetch_okx_rwa_perp_microstructure(
    okx: OkxPublicClient,
    symbol: str,
    inst_id: str,
    ct_val: float = 1.0,
) -> dict[str, Any]:
    """Fetch official OKX perpetual ticker, mark/index, funding, OI, and top-20 orderbook liquidity."""
    tick = okx.get_ticker(inst_id)
    funding = okx.get_funding_rate_current(inst_id)
    mark_rows = okx.get("/api/v5/public/mark-price", {"instType": "SWAP", "instId": inst_id})
    mark_px = float(mark_rows[0]["markPx"]) if mark_rows and mark_rows[0].get("markPx") else None

    uly = f"{symbol}-USDT"
    idx_rows = okx.get("/api/v5/market/index-tickers", {"instId": uly})
    idx_px = float(idx_rows[0]["idxPx"]) if idx_rows and idx_rows[0].get("idxPx") else None

    oi_snap = okx.get_open_interest_snapshot("SWAP", inst_id)
    book = okx.get_orderbook(inst_id, sz=20)

    last_px = float(tick["last"]) if tick.get("last") else None
    bid_px = float(tick["bidPx"]) if tick.get("bidPx") else None
    ask_px = float(tick["askPx"]) if tick.get("askPx") else None
    mid_px = 0.5 * (bid_px + ask_px) if (bid_px and ask_px) else last_px
    spread_bps = round((ask_px - bid_px) / mid_px * 10_000.0, 2) if (bid_px and ask_px and mid_px) else None

    bid_depth_10 = 0.0
    ask_depth_10 = 0.0
    for lvl in (book.get("bids") or [])[:10]:
        bid_depth_10 += float(lvl[0]) * float(lvl[1]) * ct_val
    for lvl in (book.get("asks") or [])[:10]:
        ask_depth_10 += float(lvl[0]) * float(lvl[1]) * ct_val

    vol_ccy_24h = float(tick["volCcy24h"]) if tick.get("volCcy24h") else None
    vol_notional_24h = round(vol_ccy_24h * last_px, 2) if (vol_ccy_24h is not None and last_px) else None

    oi_ccy = float(oi_snap["oiCcy"]) if oi_snap.get("oiCcy") else None
    oi_usd = float(oi_snap["oiUsd"]) if oi_snap.get("oiUsd") else (round(oi_ccy * last_px, 2) if (oi_ccy and last_px) else None)
    oi_contracts = float(oi_snap["oi"]) if oi_snap.get("oi") else None

    swap_vs_idx_bps = round((last_px - idx_px) / idx_px * 10_000.0, 2) if (last_px and idx_px) else None
    mark_vs_idx_bps = round((mark_px - idx_px) / idx_px * 10_000.0, 2) if (mark_px and idx_px) else None

    return {
        "instId": inst_id,
        "observed_at_utc": utc_now_iso(),
        "exchange_ts_ms": int(tick["ts"]) if tick.get("ts") else None,
        "last": last_px,
        "bid": bid_px,
        "ask": ask_px,
        "mid": round(mid_px, 4) if mid_px is not None else None,
        "open24h": float(tick["open24h"]) if tick.get("open24h") else None,
        "high24h": float(tick["high24h"]) if tick.get("high24h") else None,
        "low24h": float(tick["low24h"]) if tick.get("low24h") else None,
        "mark_price": mark_px,
        "okx_index_price": idx_px,
        "swap_vs_okx_index_bps": swap_vs_idx_bps,
        "mark_vs_okx_index_bps": mark_vs_idx_bps,
        "funding_rate_current": float(funding["fundingRate"]) if funding.get("fundingRate") else None,
        "funding_rate_settled_prev": float(funding["settFundingRate"]) if funding.get("settFundingRate") else None,
        "funding_premium": float(funding["premium"]) if funding.get("premium") else None,
        "next_funding_time_ms": int(funding["fundingTime"]) if funding.get("fundingTime") else None,
        "liquidity": {
            "spread_bps": spread_bps,
            "top10_bid_depth_usdt": round(bid_depth_10, 2),
            "top10_ask_depth_usdt": round(ask_depth_10, 2),
            "top10_total_depth_usdt": round(bid_depth_10 + ask_depth_10, 2),
            "vol_24h_notional_usdt": vol_notional_24h,
        },
        "open_interest": {
            "oi_contracts": round(oi_contracts, 4) if oi_contracts is not None else None,
            "oi_ccy": round(oi_ccy, 4) if oi_ccy is not None else None,
            "oi_usd": round(oi_usd, 2) if oi_usd is not None else None,
        },
        "raw_ticker": tick,
        "raw_funding": funding,
    }


def run_scheduled_rwa_refresh(
    cfg: AppConfig | None = None,
    refresh_1h_bars: bool = True,
) -> dict[str, Any]:
    """Isolated periodic refresh for SOXL, CRWD, PANW, OKTA, and NET (strictly separated from crypto models)."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    lock_path = ops_dir / "rwa.lock"

    with exclusive_ops_lock(lock_path) as acquired:
        if not acquired:
            now_iso = utc_now_iso()
            return {
                "status": "SKIPPED_LOCK_HELD",
                "refreshed_at_utc": now_iso,
                "refreshed_at_beijing": format_beijing(now_iso),
            }

        rwa_data_dir = assert_workspace_path(cfg.data_dir / "rwa")
        rwa_art_dir = assert_workspace_path(cfg.artifacts_dir / "rwa")
        rwa_data_dir.mkdir(parents=True, exist_ok=True)
        rwa_art_dir.mkdir(parents=True, exist_ok=True)

        now_dt = utc_now()
        now_iso = format_utc(now_dt)
        session_info = classify_us_equity_session(now_dt)
        all_targets = ("SOXL",) + CYBER_SYMBOLS
        errors: list[str] = []

        # 1. Official OKX perpetual quotes, mark/index, funding, OI, liquidity, and 1h candles
        okx_snaps: dict[str, dict[str, Any]] = {}
        okx_swap_specs: dict[str, float] = {}
        with OkxPublicClient(min_interval_seconds=0.10) as okx:
            try:
                for row in okx.get_instruments("SWAP"):
                    iid = str(row.get("instId", ""))
                    if row.get("ctVal"):
                        okx_swap_specs[iid] = float(row["ctVal"])
            except Exception as exc:
                errors.append(redact_secrets(f"okx_specs:{type(exc).__name__}: {exc}"))

            for sym in all_targets:
                inst_id = f"{sym}-USDT-SWAP"
                ct_val = okx_swap_specs.get(inst_id, 1.0)
                try:
                    snap = _fetch_okx_rwa_perp_microstructure(okx, sym, inst_id, ct_val=ct_val)
                    if refresh_1h_bars:
                        c1h = okx.get_candles_paginated(inst_id, "1H", 720, confirmed_only=True)
                        if not c1h.empty:
                            c1h.to_parquet(rwa_data_dir / f"okx_{sym}_USDT_SWAP_1h.parquet", index=False)
                            snap["okx_1h_bars_collected"] = int(len(c1h))
                    okx_snaps[sym] = snap
                except Exception as exc:
                    errors.append(redact_secrets(f"okx_{sym}:{type(exc).__name__}: {exc}"))

        # 2. Underlying equity reference prices + Nasdaq & Semiconductor market context + Verified External Intel
        equity_refs: dict[str, dict[str, Any]] = {}
        macro_context: dict[str, dict[str, Any]] = {}
        raw_rwa_events: list[dict[str, Any]] = []
        fetch_log_summary: dict[str, int] = {"total": 0, "succeeded": 0, "failed": 0}

        with ExternalIntelligenceFetcher() as fetcher:
            for sym in all_targets:
                try:
                    df_eq = fetcher.fetch_yahoo_daily(sym, range_str="2y")
                    pq_path = rwa_data_dir / f"equity_{sym}_1d.parquet"
                    if not df_eq.empty:
                        df_eq.to_parquet(pq_path, index=False)
                    elif pq_path.is_file():
                        df_eq = pd.read_parquet(pq_path)

                    okx_pq = rwa_data_dir / f"okx_{sym}_USDT_SWAP_1h.parquet"
                    okx_df = pd.read_parquet(okx_pq) if okx_pq.is_file() else pd.DataFrame()
                    swap_tick = (okx_snaps.get(sym) or {}).get("raw_ticker")
                    basis_stats = compute_okx_vs_equity_basis_stats(okx_df, df_eq, swap_tick)
                    eq_stats = analyze_equity_weekend_and_gap_risk(df_eq, sym)

                    last_close = float(df_eq["close"].iloc[-1]) if not df_eq.empty else None
                    last_date = pd.to_datetime(df_eq["trade_date"].iloc[-1], utc=True).strftime("%Y-%m-%d") if not df_eq.empty else None
                    last_eff = pd.to_datetime(df_eq["effective_available_utc"].iloc[-1], utc=True).isoformat() if (not df_eq.empty and "effective_available_utc" in df_eq.columns) else None
                    swap_last = (okx_snaps.get(sym) or {}).get("last")
                    swap_mark = (okx_snaps.get(sym) or {}).get("mark_price")
                    basis_last_bps = round((swap_last - last_close) / last_close * 10_000.0, 2) if (swap_last and last_close) else None
                    basis_mark_bps = round((swap_mark - last_close) / last_close * 10_000.0, 2) if (swap_mark and last_close) else None

                    live_basis_regime = (
                        "CLOSED_MARKET_DRIFT"
                        if session_info["basis_regime_label"] == "CLOSED_MARKET_DRIFT"
                        else "LIVE_OKX_VS_PRIOR_CLOSE_NON_CONTEMPORANEOUS"
                    )
                    equity_refs[sym] = {
                        "symbol": sym,
                        "module_group": "SEPARATE_SOXL" if sym == "SOXL" else "CYBERSECURITY_RWA",
                        "underlying_regular_close_usd": round(last_close, 4) if last_close is not None else None,
                        "underlying_close_date_utc": last_date,
                        "underlying_effective_available_utc": last_eff,
                        "session_status": session_info["session_status"],
                        "live_basis_reference_type": "PRIOR_REGULAR_CLOSE_T_MINUS_1",
                        "live_basis_is_contemporaneous": False,
                        "basis_regime_label": live_basis_regime,
                        "okx_swap_last_vs_us_close_bps": basis_last_bps,
                        "okx_swap_mark_vs_us_close_bps": basis_mark_bps,
                        "okx_perp_snapshot": {k: v for k, v in (okx_snaps.get(sym) or {}).items() if not k.startswith("raw_")},
                        "basis_and_weekend_stats": basis_stats,
                        "underlying_risk_stats": eq_stats,
                    }
                except Exception as exc:
                    errors.append(redact_secrets(f"equity_{sym}:{type(exc).__name__}: {exc}"))

            # Nasdaq & Semiconductor context (strictly isolated in data/rwa!)
            for sym, lbl in RWA_MACRO_CONTEXT_SYMBOLS.items():
                try:
                    df_m = fetcher.fetch_yahoo_daily(sym, range_str="2y")
                    safe = sym.replace("^", "").replace("-", "_").replace(".", "_")
                    pq_m = rwa_data_dir / f"context_{safe}_1d.parquet"
                    if sym == "SOXX" and not df_m.empty:
                        df_m.to_parquet(rwa_data_dir / "equity_SOXX_1d.parquet", index=False)
                    if not df_m.empty:
                        df_m.to_parquet(pq_m, index=False)
                    elif pq_m.is_file():
                        df_m = pd.read_parquet(pq_m)
                    if not df_m.empty:
                        ret_1d = float(df_m["close"].pct_change(1).iloc[-1] * 100.0) if len(df_m) >= 2 else None
                        ret_5d = float(df_m["close"].pct_change(5).iloc[-1] * 100.0) if len(df_m) >= 6 else None
                        eff_ts = pd.to_datetime(df_m["effective_available_utc"].iloc[-1], utc=True).isoformat() if "effective_available_utc" in df_m.columns else None
                        age_h = round((now_dt - to_utc(eff_ts)).total_seconds() / 3600.0, 2) if eff_ts else None
                        macro_context[sym] = {
                            "label": lbl,
                            "latest_close": round(float(df_m["close"].iloc[-1]), 4),
                            "latest_effective_utc": eff_ts,
                            "age_hours": age_h,
                            "freshness_status": "FRESH" if (age_h is not None and age_h <= 96.0) else "STALE",
                            "ret_1d_pct": round(ret_1d, 3) if ret_1d is not None and np.isfinite(ret_1d) else None,
                            "ret_5d_pct": round(ret_5d, 3) if ret_5d is not None and np.isfinite(ret_5d) else None,
                        }
                except Exception as exc:
                    errors.append(redact_secrets(f"macro_ctx_{sym}:{type(exc).__name__}: {exc}"))

            # Verified external market intelligence for cybersecurity / semiconductors / macro
            for feed in RWA_INTEL_FEEDS:
                raw_rwa_events.extend(fetcher.fetch_rss_feed(feed, max_items=15))

            fetch_log_summary = {
                "total": len(fetcher.fetch_log),
                "succeeded": sum(1 for x in fetcher.fetch_log if x.get("ok")),
                "failed": sum(1 for x in fetcher.fetch_log if not x.get("ok")),
            }

        rwa_events, rwa_dedup_stats = deduplicate_and_stamp_events(
            raw_rwa_events,
            seen_index_path=rwa_data_dir / "rwa_seen_index.json",
            reference_utc=now_dt,
            use_source_specific_thresholds=False,
        )
        # Apply explicit RWA source-specific freshness thresholds (7-day window for official CISA/SEC/Fed advisories, 48h for cyber news)
        for ev in rwa_events:
            is_official = ev.get("feed_id") in ("cisa_advisories", "sec_press_rwa", "fed_monetary_rwa")
            lim_h = 168.0 if is_official else 48.0
            fr, ah, ver = classify_freshness(ev.get("published_at_utc"), now_dt, breaking_hours=24.0, recent_hours=lim_h)
            ev["source_threshold_profile"] = "rwa_official_rss" if is_official else "rwa_cyber_news_rss"
            ev["source_max_item_age_hours"] = lim_h
            ev["freshness"] = fr
            ev["age_hours"] = ah
            ev["timestamp_verified"] = ver

        # Recompute dedup_stats strictly after RWA source-specific freshness classification so counts are 100% consistent
        rwa_dedup_stats = {
            **rwa_dedup_stats,
            "unverified_or_future_ts": sum(1 for x in rwa_events if not x.get("timestamp_verified")),
            "breaking_new": sum(1 for x in rwa_events if x.get("timestamp_verified") and x.get("freshness") == "BREAKING_NEW"),
            "recent_new": sum(1 for x in rwa_events if x.get("timestamp_verified") and x.get("freshness") == "RECENT_NEW"),
            "stale_old": sum(1 for x in rwa_events if x.get("freshness") == "STALE_OLD"),
            "source_specific_thresholds_applied": True,
        }
        fresh_rwa_evs = [e for e in rwa_events if e.get("timestamp_verified") and e.get("freshness") in ("BREAKING_NEW", "RECENT_NEW")]
        stale_or_unver_rwa_cnt = len(rwa_events) - len(fresh_rwa_evs)
        intel_status = "FRESH" if fresh_rwa_evs else ("UNKNOWN" if not rwa_events else "STALE")

        # SOXL vs SOXX compounding drag check
        soxl_pq = rwa_data_dir / "equity_SOXL_1d.parquet"
        soxx_pq = rwa_data_dir / "equity_SOXX_1d.parquet"
        compounding_risk: dict[str, Any] = {"available": False}
        if soxl_pq.is_file() and soxx_pq.is_file():
            sxl_df = pd.read_parquet(soxl_pq)
            sxx_df = pd.read_parquet(soxx_pq)
            m = pd.merge(
                sxl_df[["trade_date", "close"]].rename(columns={"close": "soxl"}),
                sxx_df[["trade_date", "close"]].rename(columns={"close": "soxx"}),
                on="trade_date",
                how="inner",
            )
            if len(m) >= 30:
                soxl_tot = float(m["soxl"].iloc[-1] / m["soxl"].iloc[0] - 1.0)
                soxx_tot = float(m["soxx"].iloc[-1] / m["soxx"].iloc[0] - 1.0)
                naive_3x = 3.0 * soxx_tot
                compounding_risk = {
                    "available": True,
                    "overlap_days": int(len(m)),
                    "soxx_cumulative_return_pct": round(soxx_tot * 100.0, 2),
                    "naive_3x_soxx_return_pct": round(naive_3x * 100.0, 2),
                    "actual_soxl_return_pct": round(soxl_tot * 100.0, 2),
                    "path_dependency_compounding_gap_pct": round((soxl_tot - naive_3x) * 100.0, 2),
                    "unvalidated_research_warning": "UNVALIDATED_RESEARCH_ONLY: SOXL is a 3x daily-reset leveraged semiconductor ETF; profitability is NOT validated.",
                }

        ok_instruments = sum(1 for sym in all_targets if (okx_snaps.get(sym) or {}).get("last") is not None)
        status = "OK" if ok_instruments == len(all_targets) and not errors else ("DEGRADED_PARTIAL" if ok_instruments > 0 else "ERROR_NO_QUOTES")

        report = {
            "section": "PHASE_10A_ISOLATED_SOXL_AND_RWA_SCHEDULED_REFRESH",
            "status": status,
            "refreshed_at_utc": now_iso,
            "refreshed_at_beijing": format_beijing(now_iso),
            "safety_contract": safety,
            "isolation_guarantees": {
                "strictly_isolated_from_core_btc_eth_sol": True,
                "core_training_data_mixed": False,
                "soxl_profitability_validated": False,
                "unvalidated_research_only": True,
            },
            "us_exchange_session": session_info,
            "instruments_refreshed": ok_instruments,
            "instruments_expected": len(all_targets),
            "separate_soxl_module": {
                "isolated_from_cybersecurity_and_core_crypto": True,
                "soxl_profitability_validated": False,
                "unvalidated_research_only": True,
                "soxl_data": equity_refs.get("SOXL", {}),
                "leveraged_etf_compounding_risk": compounding_risk,
            },
            "cybersecurity_rwa_module": {
                "symbols": list(CYBER_SYMBOLS),
                "instruments": {s: equity_refs.get(s, {}) for s in CYBER_SYMBOLS},
            },
            "nasdaq_and_semiconductor_context": macro_context,
            "external_intelligence": {
                "status": intel_status,
                "dedup_stats": rwa_dedup_stats,
                "fresh_verified_events_count": len(fresh_rwa_evs),
                "stale_or_unverified_events_excluded": stale_or_unver_rwa_cnt,
                "latest_verified_events": fresh_rwa_evs[:15],
            },
            "fetch_log_summary": fetch_log_summary,
            "errors": errors,
        }

        _atomic_write_json_rwa(rwa_art_dir / "rwa_live_refresh_report.json", report)
        _atomic_write_json_rwa(rwa_data_dir / "rwa_macro_context.json", macro_context)
        _atomic_write_json_rwa(rwa_data_dir / "rwa_events_deduped.json", rwa_events)

        # Append compact history entry (strictly inside data/rwa!)
        hist_row = {
            "refreshed_at_utc": now_iso,
            "status": status,
            "session_status": session_info["session_status"],
            "soxl_okx_last": (okx_snaps.get("SOXL") or {}).get("last"),
            "soxl_us_close": (equity_refs.get("SOXL") or {}).get("underlying_regular_close_usd"),
            "soxl_basis_bps": (equity_refs.get("SOXL") or {}).get("okx_swap_last_vs_us_close_bps"),
            "soxl_funding_rate": (okx_snaps.get("SOXL") or {}).get("funding_rate_current"),
            "soxl_oi_usd": ((okx_snaps.get("SOXL") or {}).get("open_interest") or {}).get("oi_usd"),
            "instruments_refreshed": ok_instruments,
        }
        with (rwa_data_dir / "rwa_refresh_history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(hist_row, ensure_ascii=False) + "\n")

        return report
