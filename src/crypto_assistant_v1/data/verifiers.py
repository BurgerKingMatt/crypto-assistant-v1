"""Public-only Binance and Bybit independent verification clients."""

from __future__ import annotations

import time
from typing import Any

import httpx
import pandas as pd

from crypto_assistant_v1.config import utc_now_iso
from crypto_assistant_v1.safety import assert_public_endpoint, assert_safety_contract


class BinancePublicVerifier:
    """Independent market data verification client using official public Binance endpoints."""

    SPOT_HOSTS = ("https://data-api.binance.vision", "https://api.binance.com")
    PERP_HOST = "https://fapi.binance.com"

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        assert_safety_contract()
        self._client = httpx.Client(
            timeout=timeout_seconds,
            headers={"User-Agent": "CRYPTO_ASSISTANT_V1/1.0 (public-verifier)"},
            follow_redirects=True,
        )
        self.status_log: list[dict[str, Any]] = []

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "BinancePublicVerifier":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any | None:
        assert_public_endpoint(url)
        t0 = time.monotonic()
        try:
            r = self._client.get(url, params=params)
            latency = (time.monotonic() - t0) * 1000.0
            ok = r.status_code == 200
            self.status_log.append(
                {
                    "exchange": "binance",
                    "url": url,
                    "params": params or {},
                    "status_code": r.status_code,
                    "ok": ok,
                    "latency_ms": round(latency, 1),
                    "timestamp_utc": utc_now_iso(),
                }
            )
            if ok:
                return r.json()
            return None
        except Exception as exc:
            self.status_log.append(
                {
                    "exchange": "binance",
                    "url": url,
                    "params": params or {},
                    "status_code": None,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "timestamp_utc": utc_now_iso(),
                }
            )
            return None

    def get_spot_snapshot(self, symbol: str) -> dict[str, Any] | None:
        for host in self.SPOT_HOSTS:
            data = self._get_json(f"{host}/api/v3/ticker/bookTicker", {"symbol": symbol})
            if data and "bidPrice" in data:
                bid = float(data["bidPrice"])
                ask = float(data["askPrice"])
                return {
                    "exchange": "binance",
                    "host": host,
                    "symbol": symbol,
                    "bid": bid,
                    "ask": ask,
                    "mid": (bid + ask) / 2.0,
                    "fetched_at_utc": utc_now_iso(),
                }
        return None

    def get_spot_klines(self, symbol: str, interval: str = "1h", limit: int = 500) -> pd.DataFrame:
        for host in self.SPOT_HOSTS:
            data = self._get_json(
                f"{host}/api/v3/klines",
                {"symbol": symbol, "interval": interval, "limit": min(limit, 1000)},
            )
            if isinstance(data, list) and data:
                rows = [
                    {
                        "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                        "ts_ms": int(r[0]),
                        "open": float(r[1]),
                        "high": float(r[2]),
                        "low": float(r[3]),
                        "close": float(r[4]),
                        "volume": float(r[5]),
                        "quote_volume": float(r[7]),
                        "taker_buy_base": float(r[9]),
                        "taker_buy_quote": float(r[10]),
                    }
                    for r in data
                ]
                return pd.DataFrame(rows)
        return pd.DataFrame()

    def get_perp_snapshot(self, symbol: str) -> dict[str, Any] | None:
        book = self._get_json(f"{self.PERP_HOST}/fapi/v1/ticker/bookTicker", {"symbol": symbol})
        prem = self._get_json(f"{self.PERP_HOST}/fapi/v1/premiumIndex", {"symbol": symbol})
        oi = self._get_json(f"{self.PERP_HOST}/fapi/v1/openInterest", {"symbol": symbol})
        if not book and not prem:
            return None
        bid = float(book["bidPrice"]) if book and "bidPrice" in book else float("nan")
        ask = float(book["askPrice"]) if book and "askPrice" in book else float("nan")
        return {
            "exchange": "binance_fapi",
            "ts_ms": book.get("time") if book and book.get("symbol") == symbol else None,
            "symbol": symbol,
            "bid": bid,
            "ask": ask,
            "mid": (bid + ask) / 2.0 if book else float("nan"),
            "mark_price": float(prem["markPrice"]) if prem and "markPrice" in prem else float("nan"),
            "index_price": float(prem["indexPrice"]) if prem and "indexPrice" in prem else float("nan"),
            "funding_rate": float(prem["lastFundingRate"]) if prem and "lastFundingRate" in prem else float("nan"),
            "open_interest": float(oi["openInterest"]) if oi and "openInterest" in oi else float("nan"),
            "fetched_at_utc": utc_now_iso(),
        }

    def get_perp_funding_history(
        self, symbol: str, start_time_ms: int | None = None, limit: int = 1000
    ) -> pd.DataFrame:
        """Fetch public historical 8h funding rates from Binance Futures (up to ~333 days per call)."""
        params: dict[str, Any] = {"symbol": symbol, "limit": min(limit, 1000)}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        data = self._get_json(f"{self.PERP_HOST}/fapi/v1/fundingRate", params)
        if not isinstance(data, list) or not data:
            return pd.DataFrame()
        rows = []
        for r in data:
            ts_raw = int(r["fundingTime"])
            # Snap millisecond jitter (e.g. 00:00:00.005) cleanly to exact 8h settlement boundary
            ts_snapped = int(round(ts_raw / 3_600_000) * 3_600_000)
            rows.append(
                {
                    "timestamp": pd.to_datetime(ts_snapped, unit="ms", utc=True),
                    "ts_ms": ts_snapped,
                    "funding_rate": float(r["fundingRate"]),
                    "realized_rate": float(r["fundingRate"]),
                    "funding_source": "binance_fapi_public",
                }
            )
        return pd.DataFrame(rows).drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)

    def get_perp_klines(self, symbol: str, interval: str = "1h", limit: int = 500) -> pd.DataFrame:
        data = self._get_json(
            f"{self.PERP_HOST}/fapi/v1/klines",
            {"symbol": symbol, "interval": interval, "limit": min(limit, 1000)},
        )
        if not isinstance(data, list) or not data:
            return pd.DataFrame()
        rows = [
            {
                "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                "ts_ms": int(r[0]),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
                "quote_volume": float(r[7]),
                "taker_buy_base": float(r[9]),
                "taker_buy_quote": float(r[10]),
            }
            for r in data
        ]
        return pd.DataFrame(rows)


class BybitPublicVerifier:
    """Independent market data verification client using official public Bybit v5 endpoints."""

    BASE_URL = "https://api.bybit.com"

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        assert_safety_contract()
        self._client = httpx.Client(
            base_url=self.BASE_URL,
            timeout=timeout_seconds,
            headers={"User-Agent": "CRYPTO_ASSISTANT_V1/1.0 (public-verifier)"},
            follow_redirects=True,
        )
        self.status_log: list[dict[str, Any]] = []

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "BybitPublicVerifier":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any] | None:
        url = f"{self.BASE_URL}{endpoint}"
        assert_public_endpoint(url)
        t0 = time.monotonic()
        try:
            r = self._client.get(endpoint, params=params)
            latency = (time.monotonic() - t0) * 1000.0
            payload = r.json() if r.status_code == 200 else None
            ok = bool(payload and payload.get("retCode") == 0)
            self.status_log.append(
                {
                    "exchange": "bybit",
                    "endpoint": endpoint,
                    "params": params,
                    "status_code": r.status_code,
                    "ret_code": payload.get("retCode") if isinstance(payload, dict) else None,
                    "ok": ok,
                    "latency_ms": round(latency, 1),
                    "timestamp_utc": utc_now_iso(),
                }
            )
            return payload.get("result") if ok else None
        except Exception as exc:
            self.status_log.append(
                {
                    "exchange": "bybit",
                    "endpoint": endpoint,
                    "params": params,
                    "status_code": None,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "timestamp_utc": utc_now_iso(),
                }
            )
            return None

    def get_ticker_snapshot(self, category: str, symbol: str) -> dict[str, Any] | None:
        res = self._get_json("/v5/market/tickers", {"category": category, "symbol": symbol})
        if not res or not res.get("list"):
            return None
        row = res["list"][0]
        bid = float(row["bid1Price"]) if row.get("bid1Price") else float("nan")
        ask = float(row["ask1Price"]) if row.get("ask1Price") else float("nan")
        out: dict[str, Any] = {
            "exchange": f"bybit_{category}",
            # Only a matching book event has a usable clock. HTTP time is not a quote.
            "ts_ms": row.get("cts") if row.get("symbol") == symbol else None,
            "symbol": symbol,
            "last": float(row["lastPrice"]) if row.get("lastPrice") else float("nan"),
            "bid": bid,
            "ask": ask,
            "mid": (bid + ask) / 2.0 if pd.notna(bid) and pd.notna(ask) else float("nan"),
            "fetched_at_utc": utc_now_iso(),
        }
        if category == "linear":
            out["mark_price"] = float(row["markPrice"]) if row.get("markPrice") else float("nan")
            out["index_price"] = float(row["indexPrice"]) if row.get("indexPrice") else float("nan")
            out["funding_rate"] = float(row["fundingRate"]) if row.get("fundingRate") else float("nan")
            out["open_interest"] = float(row["openInterest"]) if row.get("openInterest") else float("nan")
        return out

    def get_klines(
        self, category: str, symbol: str, interval: str = "60", limit: int = 500
    ) -> pd.DataFrame:
        res = self._get_json(
            "/v5/market/kline",
            {"category": category, "symbol": symbol, "interval": interval, "limit": str(min(limit, 1000))},
        )
        if not res or not res.get("list"):
            return pd.DataFrame()
        rows = [
            {
                "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                "ts_ms": int(r[0]),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
                "turnover": float(r[6]),
            }
            for r in res["list"]
        ]
        return pd.DataFrame(rows).sort_values("ts_ms").reset_index(drop=True)
