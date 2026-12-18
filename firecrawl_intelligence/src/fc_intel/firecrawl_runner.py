"""Firecrawl CLI & Local-Endpoint Runner with cache controls, rate limits, budgets, and credit tracking."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .quality import format_utc, utc_now
from .safety import MODULE_ROOT, assert_isolated_write_path, assert_safety_contract, redact_secrets


class FirecrawlBudgetAndStateStore:
    """Persistent SQLite store for per-source rate limits, backoff, HTTP/scrape cache, and credit usage."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = assert_isolated_write_path(db_path or (MODULE_ROOT / "data" / "state" / "intel_state.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS source_rate_state (
                    source_id TEXT PRIMARY KEY,
                    last_attempt_epoch REAL NOT NULL DEFAULT 0,
                    last_success_epoch REAL NOT NULL DEFAULT 0,
                    consecutive_failures INTEGER NOT NULL DEFAULT 0,
                    backoff_until_epoch REAL NOT NULL DEFAULT 0,
                    last_error TEXT
                );
                CREATE TABLE IF NOT EXISTS firecrawl_usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    called_at_utc TEXT NOT NULL,
                    called_epoch REAL NOT NULL,
                    source_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    max_age_ms INTEGER NOT NULL,
                    ok INTEGER NOT NULL,
                    scrape_id TEXT,
                    cache_state TEXT,
                    credits_used REAL,
                    duration_ms REAL,
                    error_text TEXT
                );
                CREATE TABLE IF NOT EXISTS seen_articles (
                    dedup_key TEXT PRIMARY KEY,
                    title_fingerprint TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    published_at_utc TEXT NOT NULL,
                    first_seen_at_utc TEXT NOT NULL
                );
                """
            )
            con.commit()
        finally:
            con.close()

    def can_poll_source(self, source_id: str, min_interval_seconds: float, now_epoch: float | None = None) -> tuple[bool, str]:
        now_e = now_epoch if now_epoch is not None else time.time()
        con = self._connect()
        try:
            row = con.execute(
                "SELECT last_success_epoch, backoff_until_epoch FROM source_rate_state WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            if not row:
                return True, "READY_FIRST_RUN"
            last_ok, backoff_until = float(row[0]), float(row[1])
            if now_e < backoff_until:
                return False, f"BACKOFF_ACTIVE({int(backoff_until - now_e)}s_left)"
            if (now_e - last_ok) < min_interval_seconds:
                return False, f"MIN_INTERVAL_COOLDOWN({int(min_interval_seconds - (now_e - last_ok))}s_left)"
            return True, "READY"
        finally:
            con.close()

    def record_source_outcome(
        self,
        source_id: str,
        ok: bool,
        backoff_base: float = 60.0,
        backoff_max: float = 1800.0,
        error_text: str | None = None,
        now_epoch: float | None = None,
    ) -> None:
        now_e = now_epoch if now_epoch is not None else time.time()
        con = self._connect()
        try:
            row = con.execute(
                "SELECT last_success_epoch, consecutive_failures FROM source_rate_state WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            prev_ok = float(row[0]) if row else 0.0
            prev_fail = int(row[1]) if row else 0
            if ok:
                con.execute(
                    """
                    INSERT INTO source_rate_state (source_id, last_attempt_epoch, last_success_epoch, consecutive_failures, backoff_until_epoch, last_error)
                    VALUES (?, ?, ?, 0, 0, NULL)
                    ON CONFLICT(source_id) DO UPDATE SET
                        last_attempt_epoch = excluded.last_attempt_epoch,
                        last_success_epoch = excluded.last_success_epoch,
                        consecutive_failures = 0,
                        backoff_until_epoch = 0,
                        last_error = NULL
                    """,
                    (source_id, now_e, now_e),
                )
            else:
                fails = prev_fail + 1
                delay = min(backoff_max, backoff_base * (2 ** min(fails - 1, 6)))
                con.execute(
                    """
                    INSERT INTO source_rate_state (source_id, last_attempt_epoch, last_success_epoch, consecutive_failures, backoff_until_epoch, last_error)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id) DO UPDATE SET
                        last_attempt_epoch = excluded.last_attempt_epoch,
                        consecutive_failures = excluded.consecutive_failures,
                        backoff_until_epoch = excluded.backoff_until_epoch,
                        last_error = excluded.last_error
                    """,
                    (source_id, now_e, prev_ok, fails, now_e + delay, redact_secrets(error_text or "ERROR")[:300]),
                )
            con.commit()
        finally:
            con.close()

    def check_firecrawl_budget(self, max_per_hour: int, max_per_day: int, now_epoch: float | None = None) -> tuple[bool, dict[str, Any]]:
        now_e = now_epoch if now_epoch is not None else time.time()
        con = self._connect()
        try:
            used_1h = con.execute(
                "SELECT COUNT(*) FROM firecrawl_usage_log WHERE called_epoch >= ?",
                (now_e - 3600.0,),
            ).fetchone()[0]
            used_24h = con.execute(
                "SELECT COUNT(*) FROM firecrawl_usage_log WHERE called_epoch >= ?",
                (now_e - 86400.0,),
            ).fetchone()[0]
            credits_24h = con.execute(
                "SELECT COALESCE(SUM(credits_used), 0.0) FROM firecrawl_usage_log WHERE called_epoch >= ? AND credits_used IS NOT NULL",
                (now_e - 86400.0,),
            ).fetchone()[0]
            allowed = (int(used_1h) < max_per_hour) and (int(used_24h) < max_per_day)
            return allowed, {
                "requests_last_1h": int(used_1h),
                "requests_last_24h": int(used_24h),
                "max_per_hour": max_per_hour,
                "max_per_day": max_per_day,
                "observable_credits_used_24h": float(credits_24h),
                "budget_ok": allowed,
            }
        finally:
            con.close()

    def log_firecrawl_call(self, entry: dict[str, Any]) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                INSERT INTO firecrawl_usage_log (
                    called_at_utc, called_epoch, source_id, url, execution_mode,
                    max_age_ms, ok, scrape_id, cache_state, credits_used, duration_ms, error_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry["called_at_utc"],
                    entry["called_epoch"],
                    entry["source_id"],
                    entry["url"],
                    entry["execution_mode"],
                    int(entry["max_age_ms"]),
                    1 if entry["ok"] else 0,
                    entry.get("scrape_id"),
                    entry.get("cache_state"),
                    entry.get("credits_used"),
                    entry.get("duration_ms"),
                    redact_secrets(entry.get("error_text") or "")[:300] or None,
                ),
            )
            con.commit()
        finally:
            con.close()

    def register_or_check_article_duplicate(
        self,
        dedup_key: str,
        title_fingerprint: str,
        source_id: str,
        url: str,
        published_at_utc: str,
        seen_at_utc: str,
    ) -> tuple[bool, str]:
        """Return (is_duplicate, first_seen_at_utc). Match on either exact dedup_key or identical title_fingerprint."""
        con = self._connect()
        try:
            row = con.execute(
                "SELECT first_seen_at_utc FROM seen_articles WHERE dedup_key = ? OR (title_fingerprint != '' AND title_fingerprint = ?) LIMIT 1",
                (dedup_key, title_fingerprint),
            ).fetchone()
            if row:
                return True, str(row[0])
            con.execute(
                """
                INSERT INTO seen_articles (dedup_key, title_fingerprint, source_id, url, published_at_utc, first_seen_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (dedup_key, title_fingerprint, source_id, url, published_at_utc, seen_at_utc),
            )
            con.commit()
            return False, seen_at_utc
        finally:
            con.close()


class FirecrawlRunner:
    """Executes Firecrawl scrapes preferring a local self-hosted server when active, else direct Node firecrawl-cli."""

    def __init__(self, cfg: dict[str, Any], state_store: FirecrawlBudgetAndStateStore) -> None:
        assert_safety_contract(cfg.get("safety_contract"))
        self.cfg = cfg
        self.store = state_store
        rt = cfg.get("runtime", {})
        self.node_bin = Path(rt.get("node_binary", "/opt/homebrew/bin/node"))
        cli_raw = str(rt.get("firecrawl_cli_entry", "~/.npm/_npx/f19f78a55038d137/node_modules/firecrawl-cli/dist/index.js"))
        self.cli_entry = Path(cli_raw).expanduser()
        self.prefer_local_url = os.environ.get("FIRECRAWL_API_URL", "").strip() or str(rt.get("prefer_local_api_url", "http://127.0.0.1:3002"))
        self.local_probe_timeout = float(rt.get("local_probe_timeout_seconds", 0.5))
        self.proxy_cfg = rt.get("proxy", {})
        budgets = rt.get("budgets", {})
        self.timeout_s = float(budgets.get("firecrawl_timeout_seconds", 35.0))
        self.max_per_cycle = int(budgets.get("max_firecrawl_requests_per_cycle", 6))
        self.max_per_hour = int(budgets.get("max_firecrawl_requests_per_hour", 36))
        self.max_per_day = int(budgets.get("max_firecrawl_requests_per_day", 220))
        import threading
        self._limit_lock=threading.Lock()
        self.cycle_calls = 0
        self._local_server_available: bool | None = None

    def detect_execution_mode(self) -> dict[str, Any]:
        """Verify installed Firecrawl CLI version, local server availability, and auth mode without exposing secrets."""
        if self._local_server_available is None:
            try:
                with httpx.Client(timeout=self.local_probe_timeout, trust_env=False) as client:
                    r = client.get(self.prefer_local_url)
                    self._local_server_available = r.status_code < 500
            except Exception:
                self._local_server_available = False

        cli_exists = self.node_bin.is_file() and self.cli_entry.is_file()
        pkg_json = self.cli_entry.parent.parent / "package.json"
        cli_version = "unknown"
        if pkg_json.is_file():
            try:
                cli_version = str(json.loads(pkg_json.read_text(encoding="utf-8")).get("version", "unknown"))
            except Exception:
                pass

        has_api_key = bool(os.environ.get("FIRECRAWL_API_KEY", "").strip())
        if self._local_server_available:
            mode = "LOCAL_SELF_HOSTED_API"
        elif has_api_key:
            mode = "FIRECRAWL_CLI_AUTHENTICATED_CLOUD"
        else:
            mode = "FIRECRAWL_CLI_KEYLESS_FREE_TIER"

        return {
            "cli_installed": cli_exists,
            "cli_version": cli_version,
            "direct_node_invocation_no_npx": True,
            "local_self_hosted_probed_url": self.prefer_local_url,
            "local_self_hosted_available": bool(self._local_server_available),
            "selected_execution_mode": mode,
            "paid_subscription_enabled": False,
        }

    def scrape_url(self, source_id: str, url: str, max_age_ms: int = 0) -> dict[str, Any]:
        with self._limit_lock:
            return self._scrape(source_id,url,max_age_ms)

    def _scrape(self,source_id,url,max_age_ms):
        """Run a single bounded Firecrawl scrape with explicit --max-age cache control and JSON metadata capture."""
        now_dt = utc_now()
        now_ep = now_dt.timestamp()
        mode_info = self.detect_execution_mode()
        mode = mode_info["selected_execution_mode"]

        if self.cycle_calls >= self.max_per_cycle:
            return {"ok": False, "error": "CYCLE_FIRECRAWL_BUDGET_REACHED", "retrieved_at_utc": format_utc(now_dt)}

        budget_ok, budget_meta = self.store.check_firecrawl_budget(self.max_per_hour, self.max_per_day, now_ep)
        if not budget_ok:
            return {"ok": False, "error": "ROLLING_FIRECRAWL_BUDGET_REACHED", "budget": budget_meta, "retrieved_at_utc": format_utc(now_dt)}

        if not mode_info["cli_installed"]:
            return {"ok": False, "error": "FIRECRAWL_CLI_NOT_FOUND", "retrieved_at_utc": format_utc(now_dt)}

        self.cycle_calls += 1
        env={k:v for k,v in os.environ.items() if k in
            ("HOME","PATH","LANG","TMPDIR","HTTPS_PROXY","HTTP_PROXY","ALL_PROXY","FIRECRAWL_API_KEY")}
        if self.proxy_cfg.get("http_proxy"):
            env.setdefault("HTTP_PROXY", str(self.proxy_cfg["http_proxy"]))
        if self.proxy_cfg.get("https_proxy"):
            env.setdefault("HTTPS_PROXY", str(self.proxy_cfg["https_proxy"]))
        if self.proxy_cfg.get("all_proxy"):
            env.setdefault("ALL_PROXY", str(self.proxy_cfg["all_proxy"]))
        env["NO_COLOR"] = "1"

        tmp_dir = MODULE_ROOT / "data" / "state" / "tmp_scrapes"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, out_file = tempfile.mkstemp(prefix="fc_", suffix=".json", dir=str(tmp_dir))
        os.close(fd)

        cmd = [
            str(self.node_bin),
            str(self.cli_entry),
            "scrape",
            url,
            "--format",
            "markdown",
            "--only-main-content",
            "--max-age",
            str(int(max_age_ms)),
            "--json",
            "-o",
            out_file,
        ]
        if self._local_server_available:
            cmd.extend(["--api-url", self.prefer_local_url])

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
            retr_dt = utc_now()
            out_p = Path(out_file)
            raw_txt = out_p.read_text(encoding="utf-8", errors="replace").strip() if out_p.is_file() else ""
            if proc.returncode != 0 or not raw_txt:
                err_msg = redact_secrets((proc.stderr or proc.stdout or "EMPTY_FIRECRAWL_OUTPUT").strip())[:300]
                self.store.log_firecrawl_call(
                    {
                        "called_at_utc": format_utc(retr_dt),
                        "called_epoch": retr_dt.timestamp(),
                        "source_id": source_id,
                        "url": url,
                        "execution_mode": mode,
                        "max_age_ms": max_age_ms,
                        "ok": False,
                        "duration_ms": dur_ms,
                        "error_text": err_msg,
                    }
                )
                return {"ok": False, "error": err_msg, "duration_ms": dur_ms, "retrieved_at_utc": format_utc(retr_dt)}

            payload = json.loads(raw_txt)
            data_obj = payload.get("data") if isinstance(payload.get("data"), dict) else payload
            meta = data_obj.get("metadata") if isinstance(data_obj.get("metadata"), dict) else {}
            scrape_id = meta.get("scrapeId")
            cache_state = meta.get("cacheState")
            credits_used = meta.get("creditsUsed")
            markdown = str(data_obj.get("markdown") or "")

            self.store.log_firecrawl_call(
                {
                    "called_at_utc": format_utc(retr_dt),
                    "called_epoch": retr_dt.timestamp(),
                    "source_id": source_id,
                    "url": url,
                    "execution_mode": mode,
                    "max_age_ms": max_age_ms,
                    "ok": True,
                    "scrape_id": scrape_id,
                    "cache_state": cache_state,
                    "credits_used": float(credits_used) if isinstance(credits_used, (int, float)) else None,
                    "duration_ms": dur_ms,
                    "error_text": None,
                }
            )
            return {
                "ok": True,
                "url": url,
                "execution_mode": mode,
                "max_age_ms": max_age_ms,
                "markdown": markdown,
                "metadata": meta,
                "scrape_id": scrape_id,
                "cache_state": cache_state,
                "credits_used": credits_used,
                "duration_ms": dur_ms,
                "retrieved_at_utc": format_utc(retr_dt),
                "retrieved_dt": retr_dt,
            }
        except Exception as exc:
            dur_ms = round((time.monotonic() - t0) * 1000.0, 1)
            retr_dt = utc_now()
            err_msg = redact_secrets(f"{type(exc).__name__}: {exc}")[:300]
            self.store.log_firecrawl_call(
                {
                    "called_at_utc": format_utc(retr_dt),
                    "called_epoch": retr_dt.timestamp(),
                    "source_id": source_id,
                    "url": url,
                    "execution_mode": mode,
                    "max_age_ms": max_age_ms,
                    "ok": False,
                    "duration_ms": dur_ms,
                    "error_text": err_msg,
                }
            )
            return {"ok": False, "error": err_msg, "duration_ms": dur_ms, "retrieved_at_utc": format_utc(retr_dt)}
        finally:
            try:
                Path(out_file).unlink(missing_ok=True)
            except Exception:
                pass
