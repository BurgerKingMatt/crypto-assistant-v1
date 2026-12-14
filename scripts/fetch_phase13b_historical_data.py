"""Phase 13B Public Historical Market Data Supplement & External Repo Metadata Verifier.

Acquires verifiable 2021-2026-12-14 public historical perpetual futures OHLCV,
8h funding rates, and multi-year Bybit/Binance/OKX Open Interest (where genuinely
available via public REST APIs — NEVER fabricating unavailable history), plus
verifies real GitHub commit SHAs and licenses for external quantitative research.

Strictly read-only public endpoints only, zero credentials, workspace-scoped writes.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from crypto_assistant_v1.safety import (
    PROJECT_ROOT,
    SafetyViolationError,
    assert_public_endpoint,
    assert_safety_contract,
    assert_workspace_path,
)

CUTOFF_UTC = pd.Timestamp("2026-12-14T00:00:00Z")
CUTOFF_MS = int(CUTOFF_UTC.timestamp() * 1000)
START_2021_MS = int(pd.Timestamp("2021-01-01T00:00:00Z").timestamp() * 1000)

OUT_DIR = assert_workspace_path(PROJECT_ROOT / "data" / "phase13b")
REPO_META_PATH = assert_workspace_path(PROJECT_ROOT / "artifacts" / "phase13b" / "external_repos_verified.json")

CROSS_SECTIONAL_PERP_SYMBOLS: tuple[str, ...] = (
    "BTC",
    "ETH",
    "BNB",
    "SOL",
    "ADA",
    "XRP",
    "DOGE",
    "AVAX",
    "LINK",
    "LTC",
    "DOT",
    "ATOM",
    "NEAR",
    "UNI",
)

EXTERNAL_GITHUB_REPOS: tuple[dict[str, str], ...] = (
    {
        "repo": "abailey81/Crypto-Statistical-Arbitrage",
        "category": "SIDEWAYS_STAT_ARB",
        "focus": "Multi-venue cointegration pairs trading & statistical arbitrage",
    },
    {
        "repo": "MarkRobertson67/Quant_Capstone",
        "category": "SIDEWAYS_STAT_ARB",
        "focus": "Crypto cointegration pairs trading with z-score thresholds and costs",
    },
    {
        "repo": "noterminusgit/statarb",
        "category": "MARKET_NEUTRAL_STAT_ARB",
        "focus": "Cross-sectional stat-arb alpha & PCA residual relative-value framework",
    },
    {
        "repo": "koriyoshi2041/momentum-backtest",
        "category": "PERP_MOMENTUM_AND_COSTS",
        "focus": "Perpetual futures momentum/breakout backtesting with explicit cost decomposition",
    },
    {
        "repo": "lilechen/trend-trading",
        "category": "CTA_TREND_REGIME",
        "focus": "Systematic CTA trend-following with ATR sizing and regime gating",
    },
    {
        "repo": "chrisgqy/crypto_trading_strategy",
        "category": "DONCHIAN_EMA_TREND",
        "focus": "Donchian channel breakouts and moving-average trend filters",
    },
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_json(client: httpx.Client, url: str, params: dict[str, Any] | None = None, retries: int = 4) -> Any:
    assert_public_endpoint(url)
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params)
            assert_public_endpoint(str(resp.url))
            if resp.status_code in (429, 418) or resp.status_code >= 500:
                time.sleep(0.6 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except SafetyViolationError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Exhausted retries for {url}")


def _clean_ohlcv(df: pd.DataFrame, end_ms: int = CUTOFF_MS) -> pd.DataFrame:
    cols = ["timestamp", "ts_ms", "open", "high", "low", "close", "volume", "quote_volume"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df.drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
    df = df[df["ts_ms"] <= end_ms].reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    return df[cols]


def fetch_binance_perp_1d(symbol: str, start_ms: int = START_2021_MS, end_ms: int = CUTOFF_MS) -> pd.DataFrame:
    url = "https://fapi.binance.com/fapi/v1/klines"
    pair = f"{symbol}USDT"
    rows: list[dict[str, Any]] = []
    cur = start_ms
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        while cur <= end_ms:
            data = _get_json(
                client,
                url,
                {"symbol": pair, "interval": "1d", "startTime": cur, "endTime": end_ms, "limit": 1500},
            )
            if not data:
                break
            for r in data:
                ts = int(r[0])
                if start_ms <= ts <= end_ms:
                    rows.append(
                        {
                            "ts_ms": ts,
                            "open": float(r[1]),
                            "high": float(r[2]),
                            "low": float(r[3]),
                            "close": float(r[4]),
                            "volume": float(r[5]),
                            "quote_volume": float(r[7]),
                        }
                    )
            last_ts = int(data[-1][0])
            if last_ts < cur or len(data) < 1500:
                break
            cur = last_ts + 86_400_000
            time.sleep(0.05)
    return _clean_ohlcv(pd.DataFrame(rows), end_ms=end_ms)


def fetch_binance_perp_funding_8h(symbol: str, start_ms: int = START_2021_MS, end_ms: int = CUTOFF_MS) -> pd.DataFrame:
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    pair = f"{symbol}USDT"
    rows: list[dict[str, Any]] = []
    cur = start_ms
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        while cur <= end_ms:
            data = _get_json(
                client,
                url,
                {"symbol": pair, "startTime": cur, "endTime": end_ms, "limit": 1000},
            )
            if not data:
                break
            for r in data:
                ts = int(r["fundingTime"])
                if start_ms <= ts <= end_ms:
                    rows.append({"ts_ms": ts, "funding_rate": float(r["fundingRate"])})
            last_ts = int(data[-1]["fundingTime"])
            if last_ts < cur or len(data) < 1000:
                break
            cur = last_ts + 1
            time.sleep(0.05)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "ts_ms", "funding_rate"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.floor("h")
    df = df.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    return df[["timestamp", "ts_ms", "funding_rate"]]


def fetch_okx_swap_1d(symbol: str, start_ms: int = START_2021_MS, end_ms: int = CUTOFF_MS) -> pd.DataFrame:
    inst_id = f"{symbol}-USDT-SWAP"
    rows: list[dict[str, Any]] = []
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        try:
            j0 = _get_json(
                client,
                "https://www.okx.com/api/v5/market/candles",
                {"instId": inst_id, "bar": "1Dutc", "limit": "300"},
            )
            for r in j0.get("data", []):
                ts = int(r[0])
                if start_ms <= ts <= end_ms:
                    rows.append(
                        {
                            "ts_ms": ts,
                            "open": float(r[1]),
                            "high": float(r[2]),
                            "low": float(r[3]),
                            "close": float(r[4]),
                            "volume": float(r[5]),
                            "quote_volume": float(r[7]),
                        }
                    )
        except Exception:
            pass
        cursor = end_ms + 86_400_000
        for _ in range(30):
            j = _get_json(
                client,
                "https://www.okx.com/api/v5/market/history-candles",
                {"instId": inst_id, "bar": "1Dutc", "after": str(cursor), "limit": "100"},
            )
            data = j.get("data", [])
            if not data:
                break
            min_ts = cursor
            for r in data:
                ts = int(r[0])
                min_ts = min(min_ts, ts)
                if start_ms <= ts <= end_ms:
                    rows.append(
                        {
                            "ts_ms": ts,
                            "open": float(r[1]),
                            "high": float(r[2]),
                            "low": float(r[3]),
                            "close": float(r[4]),
                            "volume": float(r[5]),
                            "quote_volume": float(r[7]),
                        }
                    )
            if min_ts <= start_ms or min_ts >= cursor:
                break
            cursor = min_ts
            time.sleep(0.08)
    return _clean_ohlcv(pd.DataFrame(rows), end_ms=end_ms)


def fetch_bybit_oi_history(symbol: str, interval: str = "1d", start_ms: int = START_2021_MS, end_ms: int = CUTOFF_MS) -> pd.DataFrame:
    """Fetch real verified historical open interest from Bybit v5 public REST API."""
    url = "https://api.bybit.com/v5/market/open-interest"
    pair = f"{symbol}USDT"
    rows: list[dict[str, Any]] = []
    cursor = ""
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for _ in range(40):
            params: dict[str, Any] = {
                "category": "linear",
                "symbol": pair,
                "intervalTime": interval,
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor
            j = _get_json(client, url, params)
            res = j.get("result") or {}
            lst = res.get("list") or []
            if not lst:
                break
            for item in lst:
                ts = int(item["timestamp"])
                if start_ms <= ts <= end_ms:
                    rows.append({"ts_ms": ts, "open_interest_ccy": float(item["openInterest"])})
            nxt = str(res.get("nextPageCursor") or "")
            if not nxt or nxt == cursor:
                break
            cursor = nxt
            time.sleep(0.06)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "ts_ms", "open_interest_ccy"])
    df = pd.DataFrame(rows).drop_duplicates(subset=["ts_ms"]).sort_values("ts_ms").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df[["timestamp", "ts_ms", "open_interest_ccy"]]


def verify_github_repo_metadata() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "crypto-assistant-research-audit"}
    with httpx.Client(timeout=15.0, follow_redirects=True, headers=headers) as client:
        for item in EXTERNAL_GITHUB_REPOS:
            repo = item["repo"]
            rec: dict[str, Any] = {
                "repo": repo,
                "url": f"https://github.com/{repo}",
                "category": item["category"],
                "focus": item["focus"],
                "verified_via_github_api": False,
                "default_branch": None,
                "pinned_commit_sha": None,
                "license": None,
                "stars": None,
                "pushed_at": None,
                "error": None,
            }
            try:
                info = _get_json(client, f"https://api.github.com/repos/{repo}")
                branch = str(info.get("default_branch") or "main")
                rec["default_branch"] = branch
                lic = info.get("license") or {}
                rec["license"] = lic.get("spdx_id") or lic.get("name") or "UNSPECIFIED"
                rec["stars"] = info.get("stargazers_count")
                rec["pushed_at"] = info.get("pushed_at")
                commit = _get_json(client, f"https://api.github.com/repos/{repo}/commits/{branch}")
                rec["pinned_commit_sha"] = commit.get("sha")
                rec["verified_via_github_api"] = bool(rec["pinned_commit_sha"])
            except Exception as exc:
                rec["error"] = str(exc)[:200]
            results.append(rec)
            time.sleep(0.15)
    return results


def main() -> None:
    assert_safety_contract()
    (OUT_DIR / "binance_perp").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "okx_swap").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "bybit_oi").mkdir(parents=True, exist_ok=True)
    REPO_META_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binance_perp_1d": {},
        "binance_perp_funding_8h": {},
        "okx_swap_1d": {},
        "bybit_oi": {},
        "errors": [],
    }

    def _task_binance_1d(sym: str) -> tuple[str, int, str | None]:
        out_p = OUT_DIR / "binance_perp" / f"{sym}_perp_1d.parquet"
        try:
            df = fetch_binance_perp_1d(sym)
            if not df.empty:
                df.to_parquet(out_p, index=False)
            return sym, len(df), None
        except Exception as exc:
            return sym, 0, str(exc)

    def _task_binance_funding(sym: str) -> tuple[str, int, str | None]:
        out_p = OUT_DIR / "binance_perp" / f"{sym}_funding_8h.parquet"
        try:
            df = fetch_binance_perp_funding_8h(sym)
            if not df.empty:
                df.to_parquet(out_p, index=False)
            return sym, len(df), None
        except Exception as exc:
            return sym, 0, str(exc)

    def _task_okx_swap(sym: str) -> tuple[str, int, str | None]:
        out_p = OUT_DIR / "okx_swap" / f"{sym}_swap_1d.parquet"
        try:
            df = fetch_okx_swap_1d(sym)
            if not df.empty:
                df.to_parquet(out_p, index=False)
            return sym, len(df), None
        except Exception as exc:
            return sym, 0, str(exc)

    def _task_bybit_oi(sym: str, interval: str) -> tuple[str, int, str | None]:
        out_p = OUT_DIR / "bybit_oi" / f"{sym}_oi_{interval}.parquet"
        try:
            df = fetch_bybit_oi_history(sym, interval=interval)
            if not df.empty:
                df.to_parquet(out_p, index=False)
            return f"{sym}_{interval}", len(df), None
        except Exception as exc:
            return f"{sym}_{interval}", 0, str(exc)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs_b1d = [pool.submit(_task_binance_1d, s) for s in CROSS_SECTIONAL_PERP_SYMBOLS]
        futs_bf = [pool.submit(_task_binance_funding, s) for s in CROSS_SECTIONAL_PERP_SYMBOLS]
        futs_okx = [pool.submit(_task_okx_swap, s) for s in ("BNB", "ADA", "XRP", "DOGE", "AVAX", "LINK", "LTC", "DOT")]
        futs_oi = [pool.submit(_task_bybit_oi, s, iv) for s in ("BTC", "ETH", "SOL") for iv in ("1d", "4h")]

        for f in as_completed(futs_b1d):
            sym, n, err = f.result()
            summary["binance_perp_1d"][sym] = {"rows": n, "error": err}
            if err:
                summary["errors"].append(f"binance_1d:{sym}:{err}")
        for f in as_completed(futs_bf):
            sym, n, err = f.result()
            summary["binance_perp_funding_8h"][sym] = {"rows": n, "error": err}
            if err:
                summary["errors"].append(f"binance_funding:{sym}:{err}")
        for f in as_completed(futs_okx):
            sym, n, err = f.result()
            summary["okx_swap_1d"][sym] = {"rows": n, "error": err}
            if err:
                summary["errors"].append(f"okx_swap:{sym}:{err}")
        for f in as_completed(futs_oi):
            k, n, err = f.result()
            summary["bybit_oi"][k] = {"rows": n, "error": err}
            if err:
                summary["errors"].append(f"bybit_oi:{k}:{err}")

    repos = verify_github_repo_metadata()
    REPO_META_PATH.write_text(json.dumps({"verified_at_utc": summary["fetched_at_utc"], "repositories": repos}, indent=2), encoding="utf-8")
    summary["external_repos_verified_count"] = sum(1 for r in repos if r["verified_via_github_api"])
    summary["external_repos"] = repos
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
