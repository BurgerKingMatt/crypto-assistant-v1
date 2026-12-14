"""Public verifiable intelligence fetchers: FRED macro, Yahoo Finance cross-asset/ETFs, RSS, DeFiLlama hacks."""

from __future__ import annotations

import io
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser
import httpx
import pandas as pd

from crypto_assistant_v1.config import format_utc, utc_now_iso
from crypto_assistant_v1.safety import assert_safety_contract

# Explicit conservative publication release lag in calendar days to eliminate look-ahead bias
FRED_SERIES_CONFIG: dict[str, dict[str, Any]] = {
    "CPIAUCSL": {"category": "macro_releases", "name": "US CPI All Urban Consumers", "release_lag_days": 45, "freq": "monthly"},
    "PPIFIS": {"category": "macro_releases", "name": "US PPI Final Demand", "release_lag_days": 46, "freq": "monthly"},
    "UNRATE": {"category": "macro_releases", "name": "US Unemployment Rate", "release_lag_days": 38, "freq": "monthly"},
    "PAYEMS": {"category": "macro_releases", "name": "US Nonfarm Payrolls", "release_lag_days": 38, "freq": "monthly"},
    "FEDFUNDS": {"category": "fed_policy", "name": "Effective Federal Funds Rate", "release_lag_days": 35, "freq": "monthly"},
    "DGS10": {"category": "usd_treasury", "name": "US 10Y Treasury Yield", "release_lag_days": 1, "freq": "daily"},
    "DGS2": {"category": "usd_treasury", "name": "US 2Y Treasury Yield", "release_lag_days": 1, "freq": "daily"},
    "DTWEXBGS": {"category": "usd_treasury", "name": "Nominal Broad USD Index", "release_lag_days": 2, "freq": "daily"},
    "NASDAQ100": {"category": "equities_semis_risk", "name": "NASDAQ 100 Index (FRED)", "release_lag_days": 1, "freq": "daily"},
    "VIXCLS": {"category": "equities_semis_risk", "name": "CBOE Volatility Index VIX (FRED)", "release_lag_days": 1, "freq": "daily"},
    "SP500": {"category": "equities_semis_risk", "name": "S&P 500 Index (FRED)", "release_lag_days": 1, "freq": "daily"},
}

STOOQ_SYMBOL_MAP: dict[str, str] = {
    "^NDX": "^ndq",
    "QQQ": "qqq.us",
    "^SOX": "soxx.us",
    "SOXX": "soxx.us",
    "SMH": "smh.us",
    "IBIT": "ibit.us",
    "FBTC": "fbtc.us",
    "GBTC": "gbtc.us",
    "ETHA": "etha.us",
    "FETH": "feth.us",
}

YAHOO_SYMBOLS_CONFIG: dict[str, dict[str, str]] = {
    # Equities / Semiconductors / Risk Sentiment
    "^NDX": {"category": "equities_semis_risk", "label": "Nasdaq 100 Index"},
    "QQQ": {"category": "equities_semis_risk", "label": "Invesco QQQ Trust (NDX ETF)"},
    "^SOX": {"category": "equities_semis_risk", "label": "PHLX Semiconductor Index / SOXX Proxy"},
    "SOXX": {"category": "equities_semis_risk", "label": "iShares Semiconductor ETF"},
    "SMH": {"category": "equities_semis_risk", "label": "VanEck Semiconductor ETF"},
    "^VIX": {"category": "equities_semis_risk", "label": "CBOE Volatility Index"},
    # USD & US Treasury Yields
    "DX-Y.NYB": {"category": "usd_treasury", "label": "ICE US Dollar Index (DXY)"},
    "^TNX": {"category": "usd_treasury", "label": "US 10Y Treasury Yield Index"},
    # BTC & ETH Spot ETFs (verifiable exchange-traded volume & price flow proxies)
    "IBIT": {"category": "crypto_etf_flows", "label": "iShares Bitcoin Trust ETF"},
    "FBTC": {"category": "crypto_etf_flows", "label": "Fidelity Wise Origin Bitcoin Fund"},
    "GBTC": {"category": "crypto_etf_flows", "label": "Grayscale Bitcoin Trust"},
    "ETHA": {"category": "crypto_etf_flows", "label": "iShares Ethereum Trust ETF"},
    "FETH": {"category": "crypto_etf_flows", "label": "Fidelity Ethereum Fund"},
}

RSS_FEEDS_CONFIG: list[dict[str, str]] = [
    {"id": "fed_monetary", "category": "fed_policy", "url": "https://www.federalreserve.gov/feeds/press_monetary.xml", "source": "Federal Reserve"},
    {"id": "fed_all", "category": "fed_policy", "url": "https://www.federalreserve.gov/feeds/press_all.xml", "source": "Federal Reserve"},
    {"id": "bls_latest", "category": "macro_releases", "url": "https://www.bls.gov/feed/bls_latest.rss", "source": "US Bureau of Labor Statistics"},
    {"id": "sec_press", "category": "regulatory_exchange", "url": "https://www.sec.gov/news/pressreleases.rss", "source": "US SEC"},
    {"id": "coindesk", "category": "crypto_news", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/", "source": "CoinDesk"},
    {"id": "cointelegraph", "category": "crypto_news", "url": "https://cointelegraph.com/rss", "source": "Cointelegraph"},
    {"id": "theblock", "category": "crypto_news", "url": "https://www.theblock.co/rss.xml", "source": "The Block"},
]


def _parse_entry_utc(entry: Any) -> str | None:
    """Parse RSS entry publication timestamp strictly into ISO-8601 UTC."""
    for attr in ("published_parsed", "updated_parsed"):
        tp = getattr(entry, attr, None)
        if tp:
            try:
                dt = datetime(*tp[:6], tzinfo=timezone.utc)
                return format_utc(dt)
            except Exception:
                pass
    for attr in ("published", "updated"):
        raw = getattr(entry, attr, None)
        if raw:
            try:
                dt = parsedate_to_datetime(str(raw))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return format_utc(dt)
            except Exception:
                pass
    return None


class ExternalIntelligenceFetcher:
    """Public-only HTTP fetcher for macro, cross-asset, ETF, regulatory, and security intelligence."""

    def __init__(self, timeout_seconds: float = 20.0) -> None:
        assert_safety_contract()
        self._client = httpx.Client(
            timeout=timeout_seconds,
            headers={
                "User-Agent": "CRYPTO_ASSISTANT_V1/1.0 (Academic Quantitative Research; contact: research@local)",
                "Accept": "application/json,text/csv,application/xml,text/xml,*/*",
            },
            follow_redirects=True,
        )
        self.fetch_log: list[dict[str, Any]] = []

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ExternalIntelligenceFetcher":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def fetch_fred_series(self, series_id: str, meta: dict[str, Any]) -> pd.DataFrame:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        t0 = time.monotonic()
        try:
            r = self._client.get(url)
            latency = (time.monotonic() - t0) * 1000.0
            ok = r.status_code == 200 and (
                "observation_date" in r.text[:100].lower() or "date" in r.text[:100].lower()
            )
            self.fetch_log.append(
                {
                    "source": "fred",
                    "series_id": series_id,
                    "url": url,
                    "status_code": r.status_code,
                    "ok": ok,
                    "latency_ms": round(latency, 1),
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            if not ok:
                return pd.DataFrame()
            df = pd.read_csv(io.StringIO(r.text))
            date_col = df.columns[0]
            val_col = df.columns[1]
            df = df.rename(columns={date_col: "observation_date", val_col: "value"})
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna(subset=["value"]).copy()
            df["observation_utc"] = pd.to_datetime(df["observation_date"], utc=True)
            lag_days = int(meta["release_lag_days"])
            # Conservative effective publication timestamp to guarantee zero look-ahead bias:
            # Daily H.15/FRED series release on the NEXT US BUSINESS DAY (~16:15 ET -> 22:00 UTC conservative),
            # preventing Friday yields from leaking onto Saturday crypto bars.
            if meta.get("freq") == "daily":
                df["effective_available_utc"] = (
                    df["observation_utc"] + pd.offsets.BDay(lag_days) + pd.Timedelta(hours=22)
                )
            else:
                df["effective_available_utc"] = df["observation_utc"] + pd.Timedelta(days=lag_days, hours=13, minutes=30)
            df["series_id"] = series_id
            df["release_lag_days"] = lag_days
            # Keep last 5 years
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365 * 5)
            df = df[df["observation_utc"] >= cutoff].reset_index(drop=True)
            return df
        except Exception as exc:
            self.fetch_log.append(
                {
                    "source": "fred",
                    "series_id": series_id,
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            return pd.DataFrame()

    def fetch_stooq_daily(self, symbol: str, stooq_code: str) -> pd.DataFrame:
        """Fetch official daily OHLCV CSV from Stooq public market data endpoint."""
        url = f"https://stooq.com/q/d/l/?s={stooq_code}&i=d"
        t0 = time.monotonic()
        try:
            r = self._client.get(url)
            latency = (time.monotonic() - t0) * 1000.0
            ok = r.status_code == 200 and r.text.strip().lower().startswith("date,open,high,low,close")
            self.fetch_log.append(
                {
                    "source": "stooq_csv",
                    "symbol": symbol,
                    "stooq_code": stooq_code,
                    "url": url,
                    "status_code": r.status_code,
                    "ok": ok,
                    "latency_ms": round(latency, 1),
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            if not ok:
                return pd.DataFrame()
            df = pd.read_csv(io.StringIO(r.text))
            df = df.rename(
                columns={
                    "Date": "trade_date",
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Volume": "volume",
                }
            )
            df["trade_date"] = pd.to_datetime(df["trade_date"], utc=True)
            for c in ("open", "high", "low", "close", "volume"):
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                else:
                    df[c] = 0.0
            df = df.dropna(subset=["close"]).sort_values("trade_date").reset_index(drop=True)
            cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365 * 2 + 30)
            df = df[df["trade_date"] >= cutoff].reset_index(drop=True)
            df["timestamp"] = df["trade_date"]
            df["adj_close"] = df["close"]
            df["effective_available_utc"] = df["trade_date"] + pd.Timedelta(hours=21, minutes=30)
            df["symbol"] = symbol
            return df
        except Exception as exc:
            self.fetch_log.append(
                {
                    "source": "stooq_csv",
                    "symbol": symbol,
                    "stooq_code": stooq_code,
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            return pd.DataFrame()

    def fetch_yahoo_daily(self, symbol: str, range_str: str = "2y") -> pd.DataFrame:
        """Fetch official daily OHLCV via Yahoo Finance public chart API, with Stooq CSV fallback."""
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        params = {"interval": "1d", "range": range_str}
        t0 = time.monotonic()
        try:
            r = self._client.get(
                url,
                params=params,
                headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
            )
            latency = (time.monotonic() - t0) * 1000.0
            ok = r.status_code == 200
            self.fetch_log.append(
                {
                    "source": "yahoo_chart",
                    "symbol": symbol,
                    "url": url,
                    "status_code": r.status_code,
                    "ok": ok,
                    "latency_ms": round(latency, 1),
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            if ok:
                payload = r.json()
                result_list = payload.get("chart", {}).get("result") or []
                if result_list:
                    res = result_list[0]
                    ts_list = res.get("timestamp") or []
                    quote = (res.get("indicators", {}).get("quote") or [{}])[0]
                    adj = (res.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose")
                    if ts_list:
                        df = pd.DataFrame(
                            {
                                "timestamp": pd.to_datetime(ts_list, unit="s", utc=True),
                                "open": quote.get("open"),
                                "high": quote.get("high"),
                                "low": quote.get("low"),
                                "close": quote.get("close"),
                                "volume": quote.get("volume"),
                                "adj_close": adj if adj is not None else quote.get("close"),
                            }
                        )
                        df = df.dropna(subset=["close"]).sort_values("timestamp").reset_index(drop=True)
                        df["trade_date"] = df["timestamp"].dt.normalize()
                        # Conservative settlement availability: 22:30 UTC for ICE DXY (17:00 EST winter close),
                        # 21:30 UTC for US equities/ETFs (16:00 EST winter close + 30m buffer).
                        avail_offset = pd.Timedelta(hours=22, minutes=30) if symbol == "DX-Y.NYB" else pd.Timedelta(hours=21, minutes=30)
                        df["effective_available_utc"] = df["trade_date"] + avail_offset
                        df["symbol"] = symbol
                        # Exclude any still-unclosed today intraday bar
                        now_utc_ts = pd.Timestamp.now(tz="UTC")
                        df = df[df["effective_available_utc"] <= now_utc_ts].reset_index(drop=True)
                        return df
        except Exception as exc:
            self.fetch_log.append(
                {
                    "source": "yahoo_chart",
                    "symbol": symbol,
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "fetched_at_utc": utc_now_iso(),
                }
            )
        if symbol in STOOQ_SYMBOL_MAP:
            return self.fetch_stooq_daily(symbol, STOOQ_SYMBOL_MAP[symbol])
        return pd.DataFrame()

    def fetch_rss_feed(self, feed_cfg: dict[str, str], max_items: int = 40) -> list[dict[str, Any]]:
        url = feed_cfg["url"]
        t0 = time.monotonic()
        try:
            r = self._client.get(url)
            latency = (time.monotonic() - t0) * 1000.0
            ok = r.status_code == 200
            self.fetch_log.append(
                {
                    "source": feed_cfg["id"],
                    "url": url,
                    "status_code": r.status_code,
                    "ok": ok,
                    "latency_ms": round(latency, 1),
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            if not ok:
                return []
            parsed = feedparser.parse(r.text)
            items: list[dict[str, Any]] = []
            ingested = utc_now_iso()
            for entry in parsed.entries[:max_items]:
                title = str(getattr(entry, "title", "")).strip()
                link = str(getattr(entry, "link", "")).strip()
                summary = str(getattr(entry, "summary", "")).strip()[:600]
                pub_utc = _parse_entry_utc(entry)
                if not title:
                    continue
                items.append(
                    {
                        "feed_id": feed_cfg["id"],
                        "source": feed_cfg["source"],
                        "base_category": feed_cfg["category"],
                        "title": title,
                        "summary": summary,
                        "url": link,
                        "published_at_utc": pub_utc,
                        "ingested_at_utc": ingested,
                    }
                )
            return items
        except Exception as exc:
            self.fetch_log.append(
                {
                    "source": feed_cfg["id"],
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            return []

    def fetch_defillama_hacks(self, recent_limit: int = 40) -> list[dict[str, Any]]:
        """Fetch verified crypto security incident timestamps from DeFiLlama public API."""
        url = "https://api.llama.fi/hacks"
        t0 = time.monotonic()
        try:
            r = self._client.get(url)
            latency = (time.monotonic() - t0) * 1000.0
            ok = r.status_code == 200
            self.fetch_log.append(
                {
                    "source": "defillama_hacks",
                    "url": url,
                    "status_code": r.status_code,
                    "ok": ok,
                    "latency_ms": round(latency, 1),
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            if not ok:
                return []
            data = r.json()
            if not isinstance(data, list):
                return []
            # Sort descending by date epoch
            valid = [x for x in data if x.get("date") is not None]
            valid.sort(key=lambda x: float(x["date"]), reverse=True)
            ingested = utc_now_iso()
            out: list[dict[str, Any]] = []
            for row in valid[:recent_limit]:
                pub_utc = format_utc(float(row["date"]))
                amt = row.get("amount")
                amt_str = f"${float(amt):,.0f}" if amt is not None else "unknown amount"
                name = str(row.get("name", "Unknown Protocol"))
                technique = str(row.get("technique", row.get("classification", "Security Incident")))
                out.append(
                    {
                        "feed_id": "defillama_hacks",
                        "source": "DeFiLlama Hacks Registry",
                        "base_category": "security_institutional",
                        "title": f"Crypto security incident: {name} ({technique}, {amt_str})",
                        "summary": f"Chain: {row.get('chain')}, Classification: {row.get('classification')}, Amount: {amt_str}",
                        "url": str(row.get("source") or url),
                        "published_at_utc": pub_utc,
                        "ingested_at_utc": ingested,
                        "amount_usd": float(amt) if amt is not None else None,
                    }
                )
            return out
        except Exception as exc:
            self.fetch_log.append(
                {
                    "source": "defillama_hacks",
                    "url": url,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "fetched_at_utc": utc_now_iso(),
                }
            )
            return []
