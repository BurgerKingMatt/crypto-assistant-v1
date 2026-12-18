"""Public-only OKX v5 REST market data client with rate-limiting and audit logging."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import pandas as pd

from crypto_assistant_v1.config import utc_now_iso
from crypto_assistant_v1.safety import assert_public_endpoint, assert_safety_contract

OKX_BASE_URL = "https://www.okx.com"


@dataclass
class ApiCallRecord:
    exchange: str
    endpoint: str
    params: dict[str, Any]
    status_code: int | None
    ok_code: str | None
    row_count: int
    latency_ms: float
    timestamp_utc: str
    error: str | None = None


@dataclass
class OkxPublicClient:
    base_url: str = OKX_BASE_URL
    timeout_seconds: float = 20.0
    min_interval_seconds: float = 0.12
    max_retries: int = 3
    audit_log: list[ApiCallRecord] = field(default_factory=list)
    _last_request_ts: float = field(default=0.0, init=False, repr=False)
    _client: httpx.Client = field(init=False, repr=False)

    def __post_init__(self) -> None:
        assert_safety_contract()
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            headers={"User-Agent": "CRYPTO_ASSISTANT_V1/1.0 (public-research-only)"},
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OkxPublicClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)
        self._last_request_ts = time.monotonic()

    def get(self, endpoint: str, params: dict[str, Any] | None = None) -> list[Any]:
        full_url = f"{self.base_url}{endpoint}"
        assert_public_endpoint(full_url)
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}

        last_err: str | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            t0 = time.monotonic()
            ts_utc = utc_now_iso()
            try:
                resp = self._client.get(endpoint, params=clean_params)
                latency = (time.monotonic() - t0) * 1000.0
                if resp.status_code == 429:
                    last_err = f"HTTP 429 rate limit on {endpoint}"
                    self.audit_log.append(
                        ApiCallRecord("okx", endpoint, clean_params, 429, None, 0, latency, ts_utc, last_err)
                    )
                    time.sleep(0.5 * attempt)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                code = str(payload.get("code", ""))
                data = payload.get("data", [])
                if code != "0":
                    msg = str(payload.get("msg", "unknown okx error"))
                    last_err = f"OKX code={code}: {msg}"
                    self.audit_log.append(
                        ApiCallRecord("okx", endpoint, clean_params, resp.status_code, code, 0, latency, ts_utc, last_err)
                    )
                    # Non-retryable client/instrument errors
                    if code in {"51001", "51000", "50014", "51006"}:
                        return []
                    time.sleep(0.4 * attempt)
                    continue
                self.audit_log.append(
                    ApiCallRecord(
                        "okx",
                        endpoint,
                        clean_params,
                        resp.status_code,
                        code,
                        len(data) if isinstance(data, list) else 1,
                        latency,
                        ts_utc,
                        None,
                    )
                )
                return data if isinstance(data, list) else [data]
            except Exception as exc:
                latency = (time.monotonic() - t0) * 1000.0
                last_err = f"{type(exc).__name__}: {exc}"
                self.audit_log.append(
                    ApiCallRecord("okx", endpoint, clean_params, None, None, 0, latency, ts_utc, last_err)
                )
                time.sleep(0.5 * attempt)

        raise RuntimeError(f"OKX public request failed after {self.max_retries} attempts: {endpoint} ({last_err})")

    def get_server_time_ms(self) -> int:
        data = self.get("/api/v5/public/time")
        return int(data[0]["ts"])

    def get_instruments(self, inst_type: str, uly: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"instType": inst_type}
        if uly:
            params["uly"] = uly
        return self.get("/api/v5/public/instruments", params)

    def get_position_tiers(
        self, inst_type: str = "SWAP", td_mode: str = "isolated", uly: str = "BTC-USDT"
    ) -> list[dict[str, Any]]:
        return self.get(
            "/api/v5/public/position-tiers",
            {"instType": inst_type, "tdMode": td_mode, "uly": uly},
        )

    def get_ticker(self, inst_id: str) -> dict[str, Any]:
        data = self.get("/api/v5/market/ticker", {"instId": inst_id})
        return data[0] if data else {}

    def get_orderbook(self, inst_id: str, sz: int = 50) -> dict[str, Any]:
        data = self.get("/api/v5/market/books", {"instId": inst_id, "sz": str(sz)})
        return data[0] if data else {}

    def get_recent_trades(self, inst_id: str, limit: int = 500) -> list[dict[str, Any]]:
        return self.get("/api/v5/market/trades", {"instId": inst_id, "limit": str(min(limit, 500))})

    def get_candles_paginated(
        self,
        inst_id: str,
        bar: str,
        target_bars: int,
        confirmed_only: bool = True,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV bars in strictly UTC chronological order."""
        rows: dict[int, list[Any]] = {}
        # Latest batch (up to 300)
        batch = self.get("/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": "300"})
        for item in batch:
            ts = int(item[0])
            rows[ts] = item

        # Paginate older bars via history-candles (max 100 per call)
        max_pages = max(1, (target_bars // 90) + 5)
        pages = 0
        while len(rows) < target_bars + 5 and rows and pages < max_pages:
            oldest_ts = min(rows.keys())
            hist = self.get(
                "/api/v5/market/history-candles",
                {"instId": inst_id, "bar": bar, "after": str(oldest_ts), "limit": "100"},
            )
            if not hist:
                break
            added = 0
            for item in hist:
                ts = int(item[0])
                if ts not in rows:
                    rows[ts] = item
                    added += 1
            if added == 0:
                break
            pages += 1

        if not rows:
            return pd.DataFrame()

        records = []
        for ts in sorted(rows.keys()):
            r = rows[ts]
            # OKX format: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
            is_confirmed = len(r) > 8 and str(r[8]) == "1"
            confirm_flag = 1 if is_confirmed else 0
            if confirmed_only and not is_confirmed:
                continue
            records.append(
                {
                    "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                    "ts_ms": ts,
                    "open": float(r[1]),
                    "high": float(r[2]),
                    "low": float(r[3]),
                    "close": float(r[4]),
                    "volume": float(r[5]),
                    "vol_ccy": float(r[6]) if len(r) > 6 else float(r[5]),
                    "vol_quote": float(r[7]) if len(r) > 7 else float(r[4]) * float(r[5]),
                    "confirm": confirm_flag,
                    "confirmed": is_confirmed,
                }
            )

        df = pd.DataFrame(records)
        if not df.empty and len(df) > target_bars:
            df = df.iloc[-target_bars:].reset_index(drop=True)
        return df

    def get_mark_or_index_candles_paginated(
        self,
        inst_id: str,
        bar: str,
        target_bars: int,
        kind: str = "mark",
        confirmed_only: bool = True,
    ) -> pd.DataFrame:
        """Fetch mark-price or index-price candles from OKX."""
        if kind == "mark":
            ep_now = "/api/v5/market/mark-price-candles"
            ep_hist = "/api/v5/market/history-mark-price-candles"
        elif kind == "index":
            ep_now = "/api/v5/market/index-candles"
            ep_hist = "/api/v5/market/history-index-candles"
        else:
            raise ValueError(f"Unsupported kind: {kind}")

        rows: dict[int, list[Any]] = {}
        batch = self.get(ep_now, {"instId": inst_id, "bar": bar, "limit": "100"})
        for item in batch:
            rows[int(item[0])] = item

        max_pages = max(1, (target_bars // 90) + 5)
        pages = 0
        while len(rows) < target_bars + 5 and rows and pages < max_pages:
            oldest_ts = min(rows.keys())
            hist = self.get(ep_hist, {"instId": inst_id, "bar": bar, "after": str(oldest_ts), "limit": "100"})
            if not hist:
                break
            added = 0
            for item in hist:
                ts = int(item[0])
                if ts not in rows:
                    rows[ts] = item
                    added += 1
            if added == 0:
                break
            pages += 1

        if not rows:
            return pd.DataFrame()

        records = []
        for ts in sorted(rows.keys()):
            r = rows[ts]
            is_confirmed = len(r) > 5 and str(r[5]) == "1"
            confirm_flag = 1 if is_confirmed else 0
            if confirmed_only and not is_confirmed:
                continue
            records.append(
                {
                    "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                    "ts_ms": ts,
                    f"{kind}_open": float(r[1]),
                    f"{kind}_high": float(r[2]),
                    f"{kind}_low": float(r[3]),
                    f"{kind}_close": float(r[4]),
                    "confirm": confirm_flag,
                    "confirmed": is_confirmed,
                }
            )
        df = pd.DataFrame(records)
        if not df.empty and len(df) > target_bars:
            df = df.iloc[-target_bars:].reset_index(drop=True)
        return df

    def get_funding_rate_current(self, inst_id: str) -> dict[str, Any]:
        data = self.get("/api/v5/public/funding-rate", {"instId": inst_id})
        return data[0] if data else {}

    def get_funding_rate_history(self, inst_id: str, target_records: int = 1150) -> pd.DataFrame:
        """Fetch historical 8-hour funding rates via backwards pagination."""
        rows: dict[int, dict[str, Any]] = {}
        after_ts: str | None = None
        max_pages = max(1, (target_records // 90) + 4)

        for _ in range(max_pages):
            params: dict[str, Any] = {"instId": inst_id, "limit": "100"}
            if after_ts is not None:
                params["after"] = after_ts
            batch = self.get("/api/v5/public/funding-rate-history", params)
            if not batch:
                break
            added = 0
            for item in batch:
                ts = int(item["fundingTime"])
                if ts not in rows:
                    rows[ts] = item
                    added += 1
            if added == 0 or len(rows) >= target_records:
                break
            after_ts = str(min(rows.keys()))

        if not rows:
            return pd.DataFrame()

        records = [
            {
                "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                "ts_ms": ts,
                "funding_rate": float(rows[ts]["fundingRate"]),
                "realized_rate": float(rows[ts].get("realizedRate") or rows[ts]["fundingRate"]),
            }
            for ts in sorted(rows.keys())
        ]
        return pd.DataFrame(records)

    def get_open_interest_snapshot(self, inst_type: str, inst_id: str) -> dict[str, Any]:
        data = self.get("/api/v5/public/open-interest", {"instType": inst_type, "instId": inst_id})
        return data[0] if data else {}

    @staticmethod
    def _period_ms(period: str) -> int:
        mapping = {"5m": 300_000, "15m": 900_000, "1H": 3_600_000, "4H": 14_400_000, "1D": 86_400_000}
        return mapping.get(period, 3_600_000)

    def get_open_interest_history(
        self,
        inst_id: str,
        period: str = "1H",
        target_bars: int = 2000,
        confirmed_only: bool = True,
    ) -> pd.DataFrame:
        """Fetch historical perpetual open interest from OKX rubik contract endpoint (confirmed bars only)."""
        server_ms = self.get_server_time_ms() if confirmed_only else None
        p_ms = self._period_ms(period)
        rows: dict[int, list[Any]] = {}
        end_ts: str | None = None
        max_pages = max(1, (target_bars // 90) + 4)
        for _ in range(max_pages):
            params: dict[str, Any] = {"instId": inst_id, "period": period, "limit": "100"}
            if end_ts is not None:
                params["end"] = end_ts
            try:
                batch = self.get("/api/v5/rubik/stat/contracts/open-interest-history", params)
            except Exception:
                break
            if not batch:
                break
            added = 0
            for item in batch:
                ts = int(item[0])
                if ts not in rows:
                    rows[ts] = item
                    added += 1
            if added == 0 or len(rows) >= target_bars:
                break
            end_ts = str(min(rows.keys()))

        if not rows:
            return pd.DataFrame()

        records = []
        for ts in sorted(rows.keys()):
            if server_ms is not None and (ts + p_ms) > server_ms:
                continue
            r = rows[ts]
            # [ts, oi, oiCcy, oiUsd]
            records.append(
                {
                    "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                    "ts_ms": ts,
                    "oi_contracts": float(r[1]),
                    "oi_ccy": float(r[2]) if len(r) > 2 else float("nan"),
                    "oi_usd": float(r[3]) if len(r) > 3 else float("nan"),
                }
            )
        return pd.DataFrame(records)

    def get_taker_volume_spot(
        self,
        ccy: str,
        period: str = "1H",
        target_bars: int = 2000,
        confirmed_only: bool = True,
    ) -> pd.DataFrame:
        """Fetch genuine historical spot taker buy/sell volume from OKX rubik API (confirmed bars only)."""
        server_ms = self.get_server_time_ms() if confirmed_only else None
        p_ms = self._period_ms(period)
        rows: dict[int, list[Any]] = {}
        end_ts: str | None = None
        max_pages = max(1, (target_bars // 90) + 4)
        for _ in range(max_pages):
            params: dict[str, Any] = {"ccy": ccy, "instType": "SPOT", "period": period}
            if end_ts is not None:
                params["end"] = end_ts
            try:
                batch = self.get("/api/v5/rubik/stat/taker-volume", params)
            except Exception:
                break
            if not batch:
                break
            added = 0
            for item in batch:
                ts = int(item[0])
                if ts not in rows:
                    rows[ts] = item
                    added += 1
            if added == 0 or len(rows) >= target_bars:
                break
            end_ts = str(min(rows.keys()))

        if not rows:
            return pd.DataFrame()

        records = []
        for ts in sorted(rows.keys()):
            if server_ms is not None and (ts + p_ms) > server_ms:
                continue
            r = rows[ts]
            # OKX rubik/stat/taker-volume returns [ts, sellVol, buyVol]
            sell_v = float(r[1])
            buy_v = float(r[2])
            records.append(
                {
                    "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                    "ts_ms": ts,
                    "spot_taker_sell": sell_v,
                    "spot_taker_buy": buy_v,
                    "spot_taker_delta": buy_v - sell_v,
                }
            )
        df = pd.DataFrame(records)
        if not df.empty:
            df["spot_cvd"] = df["spot_taker_delta"].cumsum()
        return df

    def get_taker_volume_contract(
        self,
        inst_id: str,
        period: str = "1H",
        target_bars: int = 2000,
        confirmed_only: bool = True,
    ) -> pd.DataFrame:
        """Fetch genuine historical perpetual taker buy/sell volume from OKX rubik API (confirmed bars only)."""
        server_ms = self.get_server_time_ms() if confirmed_only else None
        p_ms = self._period_ms(period)
        rows: dict[int, list[Any]] = {}
        end_ts: str | None = None
        max_pages = max(1, (target_bars // 90) + 4)
        for _ in range(max_pages):
            params: dict[str, Any] = {"instId": inst_id, "period": period, "unit": "2", "limit": "100"}
            if end_ts is not None:
                params["end"] = end_ts
            try:
                batch = self.get("/api/v5/rubik/stat/taker-volume-contract", params)
            except Exception:
                break
            if not batch:
                break
            added = 0
            for item in batch:
                ts = int(item[0])
                if ts not in rows:
                    rows[ts] = item
                    added += 1
            if added == 0 or len(rows) >= target_bars:
                break
            end_ts = str(min(rows.keys()))

        if not rows:
            return pd.DataFrame()

        records = []
        for ts in sorted(rows.keys()):
            if server_ms is not None and (ts + p_ms) > server_ms:
                continue
            r = rows[ts]
            # [ts, sellVol, buyVol]
            sell_v = float(r[1])
            buy_v = float(r[2])
            records.append(
                {
                    "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                    "ts_ms": ts,
                    "perp_taker_sell": sell_v,
                    "perp_taker_buy": buy_v,
                    "perp_taker_delta": buy_v - sell_v,
                }
            )
        df = pd.DataFrame(records)
        if not df.empty:
            df["perp_cvd"] = df["perp_taker_delta"].cumsum()
        return df

    def get_liquidation_orders(
        self, inst_type: str = "SWAP", uly: str = "BTC-USDT", max_pages: int = 4
    ) -> pd.DataFrame:
        """Fetch actual executed liquidation records from OKX (never fabricated heatmaps)."""
        records: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str, str]] = set()
        after_ts: str | None = None

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "instType": inst_type,
                "uly": uly,
                "state": "filled",
                "limit": "100",
            }
            if after_ts is not None:
                params["after"] = after_ts
            try:
                batch = self.get("/api/v5/public/liquidation-orders", params)
            except Exception:
                break
            if not batch:
                break

            oldest_ts: int | None = None
            added = 0
            for block in batch:
                inst_id = block.get("instId", "")
                for det in block.get("details", []):
                    ts_str = str(det.get("ts", ""))
                    if not ts_str:
                        continue
                    ts_int = int(ts_str)
                    oldest_ts = ts_int if oldest_ts is None else min(oldest_ts, ts_int)
                    key = (inst_id, ts_str, str(det.get("side", "")), str(det.get("sz", "")))
                    if key in seen:
                        continue
                    seen.add(key)
                    added += 1
                    records.append(
                        {
                            "timestamp": pd.to_datetime(ts_int, unit="ms", utc=True),
                            "ts_ms": ts_int,
                            "inst_id": inst_id,
                            "side": det.get("side", ""),
                            "pos_side": det.get("posSide", ""),
                            "bk_px": float(det["bkPx"]) if det.get("bkPx") else float("nan"),
                            "sz": float(det["sz"]) if det.get("sz") else float("nan"),
                            "bk_loss": float(det["bkLoss"]) if det.get("bkLoss") else 0.0,
                        }
                    )
            if added == 0 or oldest_ts is None:
                break
            after_ts = str(oldest_ts)

        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records).sort_values("ts_ms").reset_index(drop=True)

    def get_options_summary(self, uly: str) -> list[dict[str, Any]]:
        """Fetch live implied volatility summary for options underlying (e.g. BTC-USD, ETH-USD)."""
        try:
            return self.get("/api/v5/public/opt-summary", {"uly": uly})
        except Exception:
            return []
