"""ServerChan WeChat notification dispatcher with cross-process locking, persistent deduplication,
paid-subscription quota & per-minute API rate-limit accounting, retry backoff, and secret redaction.

Reads the ServerChan SendKey strictly at runtime from `~/.config/crypto-assistant/serverchan.key`
(or an explicit config/test override path), never persists or prints the key, serializes all
concurrent LaunchAgent dispatches with an exclusive `fcntl.flock` lock, enforces configurable
paid-plan daily API quota and rolling per-minute rate limits (never assuming unlimited capacity,
with ZERO reserved-slot blocking so valid signals push immediately), retains scheduled 08:00 and
20:00 Asia/Shanghai profitability summaries, and clearly separates historical backtest results
from strictly prospective paper-trading results.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config
from crypto_assistant_v1.notifications.bilingual_ux import (
    ACTION_TITLES,
    BILINGUAL_DISCLAIMER,
    LIFECYCLE_ACTION_TITLES,
    format_cst_time,
    render_bilingual_market_risk_alert,
    render_bilingual_phase14_leveraged_daily_summary,
    render_bilingual_phase14b_research_signal,
    render_bilingual_phase14c_prospective_daily_report,
    render_bilingual_profitability_report,
    render_bilingual_settlement_notification,
    render_bilingual_signal_notification,
    render_bilingual_system_alert,
    render_bilingual_system_recovery,
    translate_strategy_name,
)
from crypto_assistant_v1.phase13bc.recommendation_lifecycle import (
    WeChatRecommendationProspectiveLedger,
    classify_notification_severity,
)
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets

CST_TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_SERVERCHAN_KEY_PATH = Path.home() / ".config" / "crypto-assistant" / "serverchan.key"
# Official paid ServerChan Turbo API limit: 1,000 req/day per SendKey & 50 req/min.
# Use conservative local safety margins (900/day, 20/min) — never assume unlimited capacity.
DEFAULT_DAILY_QUOTA_LIMIT = 900
DEFAULT_RATE_LIMIT_PER_MINUTE = 20
DEFAULT_MIN_INTERVAL_SECONDS = 1.5
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 2.0
SCHEDULED_SLOTS_CST: tuple[str, ...] = ("08:00", "20:00")

IMMEDIATE_SIGNAL_EVENT_TYPES: tuple[str, ...] = (
    "LONG",
    "SHORT",
    "CLOSE",
    "STOP_LOSS",
    "TAKE_PROFIT",
    "POSITION_REVERSAL",
    "CRITICAL_MARKET_RISK",
    "CRITICAL_SYSTEM_FAILURE",
)

CATEGORY_PRIORITY: dict[str, str] = {
    "critical_ops_failure": "CRITICAL",
    "critical_system_failure": "CRITICAL",
    "system_recovery": "CRITICAL",
    "critical_market_risk": "CRITICAL",
    "position_reversal": "IMMEDIATE",
    "stop_loss": "IMMEDIATE",
    "take_profit": "IMMEDIATE",
    "position_settlement": "IMMEDIATE",
    "research_signal": "IMMEDIATE",
    "phase14b_research_signal": "IMMEDIATE",
    "phase11_initial_report": "SCHEDULED",
    "scheduled_daily_report": "SCHEDULED",
    "phase14_leveraged_daily_report": "SCHEDULED",
    "phase14c_prospective_daily_report": "SCHEDULED",
}


def _cst_now(now_utc: datetime | None = None) -> datetime:
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(CST_TZ)


def _build_serverchan_endpoint(sendkey: str) -> tuple[str, str]:
    """Return (real_endpoint_url, redacted_endpoint_url) supporting ServerChan Turbo & ServerChan3."""
    key = sendkey.strip()
    m3 = re.match(r"^(?i:sctp)(\d+)t", key)
    if m3:
        uid = m3.group(1)
        return (
            f"https://{uid}.push.ft07.com/send/{key}.send",
            f"https://{uid}.push.ft07.com/send/[REDACTED_SERVERCHAN_KEY].send",
        )
    return (
        f"https://sctapi.ftqq.com/{key}.send",
        "https://sctapi.ftqq.com/[REDACTED_SERVERCHAN_KEY].send",
    )


def _scrub_key(text: str, sendkey: str) -> str:
    cleaned = redact_secrets(text)
    if sendkey and len(sendkey) >= 4:
        cleaned = cleaned.replace(sendkey, "[REDACTED_SERVERCHAN_KEY]")
    return cleaned


class ServerChanWeChatNotifier:
    """Persistent, lock-serialized, quota-enforced, deduplicated ServerChan WeChat notification service."""

    def __init__(
        self,
        notif_dir: Path,
        key_file: Path | None = None,
        daily_quota_limit: int = DEFAULT_DAILY_QUOTA_LIMIT,
        scheduled_slots_cst: tuple[str, ...] = SCHEDULED_SLOTS_CST,
        enabled: bool = True,
        dry_run: bool = False,
        transport: httpx.BaseTransport | None = None,
        *,
        subscription_tier: str = "paid_turbo",
        rate_limit_per_minute: int = DEFAULT_RATE_LIMIT_PER_MINUTE,
        min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    ) -> None:
        assert_safety_contract()
        self.notif_dir = assert_workspace_path(notif_dir)
        self.notif_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.notif_dir / "wechat_serverchan.db"
        self.outbox_path = self.notif_dir / "wechat_outbox.jsonl"
        self.lock_path = self.notif_dir / ".wechat_dispatch.lock"
        self.enabled = bool(enabled)
        self.subscription_tier = str(subscription_tier or "paid_turbo")
        self.daily_quota_limit = max(1, int(daily_quota_limit))
        self.rate_limit_per_minute = max(1, int(rate_limit_per_minute))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self.scheduled_slots_cst = tuple(str(s) for s in scheduled_slots_cst)
        self.explicit_dry_run = bool(dry_run)
        self._transport = transport

        env_override = os.environ.get("CRYPTO_SERVERCHAN_KEY_FILE", "").strip()
        self.key_file = key_file or (Path(env_override).expanduser() if env_override else DEFAULT_SERVERCHAN_KEY_PATH)
        self._sendkey = self._load_sendkey()
        self.credentials_configured = bool(self._sendkey)
        self.dry_run = self.explicit_dry_run or (not self.credentials_configured)
        self._init_db()

    @classmethod
    def from_config(
        cls,
        cfg: AppConfig | None = None,
        *,
        dry_run: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> "ServerChanWeChatNotifier":
        """Construct notifier honoring all `configs/default.yaml` `notifications.wechat_serverchan` settings."""
        cfg = cfg or load_config()
        wcfg = dict((cfg.notifications or {}).get("wechat_serverchan") or {})
        enabled = bool(wcfg.get("enabled", True))
        tier = str(wcfg.get("subscription_tier", "paid_turbo"))
        quota = int(wcfg.get("daily_quota_limit", DEFAULT_DAILY_QUOTA_LIMIT))
        rpm = int(wcfg.get("rate_limit_per_minute", DEFAULT_RATE_LIMIT_PER_MINUTE))
        min_int = float(wcfg.get("min_interval_seconds", DEFAULT_MIN_INTERVAL_SECONDS))
        max_ret = int(wcfg.get("max_retries", DEFAULT_MAX_RETRIES))
        backoff = float(wcfg.get("retry_backoff_seconds", DEFAULT_RETRY_BACKOFF_SECONDS))
        slots = tuple(wcfg.get("scheduled_times_beijing") or SCHEDULED_SLOTS_CST)
        env_override = os.environ.get("CRYPTO_SERVERCHAN_KEY_FILE", "").strip()
        if env_override:
            kf = Path(env_override).expanduser()
        elif wcfg.get("key_file"):
            kf = Path(str(wcfg["key_file"])).expanduser()
        else:
            kf = DEFAULT_SERVERCHAN_KEY_PATH
        return cls(
            notif_dir=assert_workspace_path(cfg.artifacts_dir / "notifications"),
            key_file=kf,
            daily_quota_limit=quota,
            scheduled_slots_cst=slots,
            enabled=enabled,
            dry_run=dry_run,
            transport=transport,
            subscription_tier=tier,
            rate_limit_per_minute=rpm,
            min_interval_seconds=min_int,
            max_retries=max_ret,
            retry_backoff_seconds=backoff,
        )

    def _load_sendkey(self) -> str:
        try:
            if self.key_file.is_file():
                val = self.key_file.read_text(encoding="utf-8").strip()
                if val:
                    return val
        except OSError:
            pass
        return ""

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=15000;")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS wechat_delivery_receipts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_key TEXT NOT NULL,
                    quota_day_cst TEXT NOT NULL,
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    delivery_mode TEXT NOT NULL,
                    counted_against_quota INTEGER NOT NULL DEFAULT 0,
                    delivered INTEGER NOT NULL DEFAULT 0,
                    http_status INTEGER,
                    api_code INTEGER,
                    api_message TEXT,
                    pushid TEXT,
                    endpoint_redacted TEXT,
                    sent_at_utc TEXT NOT NULL,
                    sent_at_beijing TEXT NOT NULL,
                    error_redacted TEXT,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_wechat_day_quota ON wechat_delivery_receipts(quota_day_cst, counted_against_quota)"
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_wechat_dedup ON wechat_delivery_receipts(dedup_key, delivery_mode)"
            )
            con.commit()
        finally:
            con.close()

    def get_quota_status(self, now_utc: datetime | None = None) -> dict[str, Any]:
        dt_utc = now_utc or datetime.now(timezone.utc)
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        cst = dt_utc.astimezone(CST_TZ)
        day_str = cst.strftime("%Y-%m-%d")
        now_iso = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        one_min_ago_iso = (dt_utc - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        con = self._connect()
        try:
            used_today = int(
                con.execute(
                    "SELECT COUNT(*) FROM wechat_delivery_receipts WHERE quota_day_cst = ? AND counted_against_quota = 1",
                    (day_str,),
                ).fetchone()[0]
            )
            used_last_60s = int(
                con.execute(
                    """
                    SELECT COUNT(*) FROM wechat_delivery_receipts
                    WHERE delivery_mode = 'SERVERCHAN_LIVE_API'
                      AND sent_at_utc >= ?
                      AND sent_at_utc <= ?
                    """,
                    (one_min_ago_iso, now_iso),
                ).fetchone()[0]
            )
            last_live_row = con.execute(
                """
                SELECT sent_at_utc FROM wechat_delivery_receipts
                WHERE delivery_mode = 'SERVERCHAN_LIVE_API'
                ORDER BY id DESC LIMIT 1
                """
            ).fetchone()
            last_live_sent_utc = str(last_live_row[0]) if last_live_row else None
        finally:
            con.close()

        # Paid subscription tier: ZERO reserved slots (valid signals push immediately without delay!),
        # while strictly respecting the daily API quota ceiling and per-minute API rate limit.
        remaining_total = max(0, self.daily_quota_limit - used_today)
        remaining_this_minute = max(0, self.rate_limit_per_minute - used_last_60s)
        return {
            "enabled": self.enabled,
            "subscription_tier": self.subscription_tier,
            "quota_day_cst": day_str,
            "daily_quota_limit": self.daily_quota_limit,
            "used_today": used_today,
            "remaining_total": remaining_total,
            "reserved_for_upcoming_scheduled_reports": 0,
            "remaining_for_intraday_events": remaining_total,
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "used_last_60s": used_last_60s,
            "remaining_this_minute": remaining_this_minute,
            "last_live_sent_utc": last_live_sent_utc,
            "credentials_configured": self.credentials_configured,
            "key_file_path": str(self.key_file),
            "key_exposed": False,
        }

    def _has_duplicate(self, dedup_key: str) -> dict[str, Any] | None:
        con = self._connect()
        try:
            # In live mode, ONLY a successfully delivered live send suppresses subsequent retries of the same dedup_key!
            # Transient failures never permanently poison a valid signal's dedup_key.
            if self.dry_run:
                row = con.execute(
                    """
                    SELECT id, delivery_mode, delivered, sent_at_utc, pushid
                    FROM wechat_delivery_receipts
                    WHERE dedup_key = ?
                      AND ((delivery_mode = 'SERVERCHAN_LIVE_API' AND delivered = 1) OR delivery_mode = 'DRY_RUN_OUTBOX')
                    ORDER BY id DESC LIMIT 1
                    """,
                    (dedup_key,),
                ).fetchone()
            else:
                row = con.execute(
                    """
                    SELECT id, delivery_mode, delivered, sent_at_utc, pushid
                    FROM wechat_delivery_receipts
                    WHERE dedup_key = ? AND delivery_mode = 'SERVERCHAN_LIVE_API' AND delivered = 1
                    ORDER BY id DESC LIMIT 1
                    """,
                    (dedup_key,),
                ).fetchone()
            if row:
                return {
                    "prior_id": int(row[0]),
                    "prior_delivery_mode": str(row[1]),
                    "prior_delivered": bool(row[2]),
                    "prior_sent_at_utc": str(row[3]),
                    "prior_pushid": row[4],
                }
            return None
        finally:
            con.close()

    def _record_receipt(
        self,
        *,
        dedup_key: str,
        quota_day_cst: str,
        category: str,
        priority: str,
        title: str,
        content_sha256: str,
        delivery_mode: str,
        counted_against_quota: bool,
        delivered: bool,
        http_status: int | None,
        api_code: int | None,
        api_message: str | None,
        pushid: str | None,
        endpoint_redacted: str | None,
        sent_at_utc: str,
        sent_at_beijing: str,
        error_redacted: str | None,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        safe_meta = json.loads(_scrub_key(json.dumps(metadata, ensure_ascii=False, default=str), self._sendkey))
        con = self._connect()
        try:
            cur = con.execute(
                """
                INSERT INTO wechat_delivery_receipts (
                    dedup_key, quota_day_cst, category, priority, title, content_sha256,
                    delivery_mode, counted_against_quota, delivered, http_status, api_code,
                    api_message, pushid, endpoint_redacted, sent_at_utc, sent_at_beijing,
                    error_redacted, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dedup_key,
                    quota_day_cst,
                    category,
                    priority,
                    title[:128],
                    content_sha256,
                    delivery_mode,
                    1 if counted_against_quota else 0,
                    1 if delivered else 0,
                    http_status,
                    api_code,
                    _scrub_key(api_message, self._sendkey) if api_message else None,
                    str(pushid) if pushid is not None else None,
                    endpoint_redacted,
                    sent_at_utc,
                    sent_at_beijing,
                    _scrub_key(error_redacted, self._sendkey) if error_redacted else None,
                    json.dumps(safe_meta, ensure_ascii=False),
                ),
            )
            receipt_id = int(cur.lastrowid)
            con.commit()
        finally:
            con.close()

        rec = {
            "receipt_id": receipt_id,
            "dedup_key": dedup_key,
            "quota_day_cst": quota_day_cst,
            "category": category,
            "priority": priority,
            "title": title[:128],
            "content_sha256": content_sha256,
            "delivery_mode": delivery_mode,
            "counted_against_quota": counted_against_quota,
            "delivered": delivered,
            "http_status": http_status,
            "api_code": api_code,
            "api_message": _scrub_key(api_message, self._sendkey) if api_message else None,
            "pushid": str(pushid) if pushid is not None else None,
            "endpoint_redacted": endpoint_redacted,
            "sent_at_utc": sent_at_utc,
            "sent_at_beijing": sent_at_beijing,
            "error_redacted": _scrub_key(error_redacted, self._sendkey) if error_redacted else None,
            "metadata": safe_meta,
        }
        with self.outbox_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def send_markdown(
        self,
        title: str,
        markdown_body: str,
        *,
        category: str = "scheduled_daily_report",
        dedup_key: str | None = None,
        metadata: dict[str, Any] | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Atomically serialize cross-process dedup, quota check, HTTP POST, and receipt write."""
        assert_safety_contract()
        dt_utc = now_utc or datetime.now(timezone.utc)
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        sent_at_utc = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        sent_at_beijing = format_beijing(sent_at_utc)
        cst = dt_utc.astimezone(CST_TZ)
        quota_day_cst = cst.strftime("%Y-%m-%d")

        safe_title = _scrub_key(title.strip(), self._sendkey)[:100]
        safe_body = _scrub_key(markdown_body.strip(), self._sendkey)
        content_sha256 = hashlib.sha256(f"{safe_title}\n{safe_body}".encode("utf-8")).hexdigest()
        effective_dedup = dedup_key or f"{category}:{quota_day_cst}:{content_sha256[:16]}"
        priority = CATEGORY_PRIORITY.get(category, "EVENT")
        meta = dict(metadata or {})

        # Cross-process exclusive lock prevents TOCTOU quota/dedup races across concurrent LaunchAgents!
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if not self.enabled:
                    return self._record_receipt(
                        dedup_key=effective_dedup,
                        quota_day_cst=quota_day_cst,
                        category=category,
                        priority=priority,
                        title=safe_title,
                        content_sha256=content_sha256,
                        delivery_mode="WECHAT_DISABLED",
                        counted_against_quota=False,
                        delivered=False,
                        http_status=None,
                        api_code=None,
                        api_message="ServerChan WeChat disabled by configuration; zero HTTP request sent",
                        pushid=None,
                        endpoint_redacted=None,
                        sent_at_utc=sent_at_utc,
                        sent_at_beijing=sent_at_beijing,
                        error_redacted=None,
                        metadata=meta,
                    )

                prior = self._has_duplicate(effective_dedup)
                if prior is not None:
                    return self._record_receipt(
                        dedup_key=effective_dedup,
                        quota_day_cst=quota_day_cst,
                        category=category,
                        priority=priority,
                        title=safe_title,
                        content_sha256=content_sha256,
                        delivery_mode="SKIPPED_DUPLICATE",
                        counted_against_quota=False,
                        delivered=False,
                        http_status=None,
                        api_code=None,
                        api_message="Duplicate dedup_key suppressed",
                        pushid=prior.get("prior_pushid"),
                        endpoint_redacted=None,
                        sent_at_utc=sent_at_utc,
                        sent_at_beijing=sent_at_beijing,
                        error_redacted=None,
                        metadata={**meta, "duplicate_of": prior},
                    )

                quota = self.get_quota_status(dt_utc)
                if quota["remaining_total"] <= 0:
                    return self._record_receipt(
                        dedup_key=effective_dedup,
                        quota_day_cst=quota_day_cst,
                        category=category,
                        priority=priority,
                        title=safe_title,
                        content_sha256=content_sha256,
                        delivery_mode="SKIPPED_QUOTA_EXCEEDED",
                        counted_against_quota=False,
                        delivered=False,
                        http_status=None,
                        api_code=None,
                        api_message=f"Daily ServerChan quota exhausted ({quota['used_today']}/{quota['daily_quota_limit']})",
                        pushid=None,
                        endpoint_redacted=None,
                        sent_at_utc=sent_at_utc,
                        sent_at_beijing=sent_at_beijing,
                        error_redacted=None,
                        metadata={**meta, "quota_snapshot": quota},
                    )

                if quota["remaining_this_minute"] <= 0:
                    return self._record_receipt(
                        dedup_key=effective_dedup,
                        quota_day_cst=quota_day_cst,
                        category=category,
                        priority=priority,
                        title=safe_title,
                        content_sha256=content_sha256,
                        delivery_mode="SKIPPED_RATE_LIMITED",
                        counted_against_quota=False,
                        delivered=False,
                        http_status=None,
                        api_code=None,
                        api_message=(
                            f"Per-minute API rate limit reached ({quota['used_last_60s']}/{quota['rate_limit_per_minute']} in 60s)"
                        ),
                        pushid=None,
                        endpoint_redacted=None,
                        sent_at_utc=sent_at_utc,
                        sent_at_beijing=sent_at_beijing,
                        error_redacted=None,
                        metadata={**meta, "quota_snapshot": quota},
                    )

                if self.dry_run:
                    note = (
                        "Explicit dry_run=True; persisted safely to wechat_outbox.jsonl"
                        if self.explicit_dry_run and self.credentials_configured
                        else f"ServerChan key file not found or empty at {self.key_file}; dry-run fallback preserved"
                    )
                    return self._record_receipt(
                        dedup_key=effective_dedup,
                        quota_day_cst=quota_day_cst,
                        category=category,
                        priority=priority,
                        title=safe_title,
                        content_sha256=content_sha256,
                        delivery_mode="DRY_RUN_OUTBOX",
                        counted_against_quota=False,
                        delivered=False,
                        http_status=None,
                        api_code=None,
                        api_message=note,
                        pushid=None,
                        endpoint_redacted="https://sctapi.ftqq.com/[REDACTED_SERVERCHAN_KEY].send",
                        sent_at_utc=sent_at_utc,
                        sent_at_beijing=sent_at_beijing,
                        error_redacted=None,
                        metadata={**meta, "body_length_chars": len(safe_body)},
                    )

                # Gentle pacing between consecutive live HTTP requests (respects ServerChan API burst limits)
                if self.min_interval_seconds > 0.0 and self._transport is None and quota.get("last_live_sent_utc"):
                    try:
                        prev_dt = datetime.strptime(str(quota["last_live_sent_utc"]), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                        elapsed = (datetime.now(timezone.utc) - prev_dt).total_seconds()
                        if 0.0 <= elapsed < self.min_interval_seconds:
                            time.sleep(self.min_interval_seconds - elapsed)
                    except Exception:
                        pass

                real_url, redacted_url = _build_serverchan_endpoint(self._sendkey)
                http_status: int | None = None
                api_code: int | None = None
                api_message: str | None = None
                pushid: str | None = None
                delivered = False
                err_msg: str | None = None
                attempts = 0
                total_allowed_attempts = 1 + self.max_retries

                client_kwargs: dict[str, Any] = {"timeout": 20.0}
                if self._transport is not None:
                    client_kwargs["transport"] = self._transport

                with httpx.Client(**client_kwargs) as client:
                    for attempt_idx in range(total_allowed_attempts):
                        attempts = attempt_idx + 1
                        retryable = False
                        retry_delay = self.retry_backoff_seconds * (2 ** attempt_idx)
                        http_status = None
                        api_code = None
                        api_message = None
                        pushid = None
                        err_msg = None
                        try:
                            resp = client.post(
                                real_url,
                                data={"title": safe_title, "desp": safe_body},
                            )
                            http_status = int(resp.status_code)
                            if http_status == 429 or http_status >= 500:
                                retryable = True
                                ra = resp.headers.get("Retry-After")
                                if ra:
                                    try:
                                        retry_delay = max(retry_delay, min(float(ra), 30.0))
                                    except ValueError:
                                        pass
                            try:
                                j = resp.json()
                                api_code = int(j.get("code")) if j.get("code") is not None else None
                                api_message = str(j.get("message") or j.get("info") or "")[:200]
                                data_obj = j.get("data") if isinstance(j.get("data"), dict) else {}
                                if data_obj.get("pushid") is not None:
                                    pushid = str(data_obj.get("pushid"))
                                elif data_obj.get("errno") == 0:
                                    pushid = str(data_obj.get("id") or "accepted")
                                delivered = http_status == 200 and api_code == 0
                                if not delivered:
                                    err_msg = f"ServerChan API non-zero response: http={http_status} code={api_code} msg={api_message}"
                                    # Respect upstream API rate limit errors while NEVER blindly retrying quota exhaustion or auth errors
                                    low_msg = (api_message or "").lower()
                                    if ("rate" in low_msg or "频繁" in low_msg or "too many" in low_msg) and ("quota" not in low_msg and "上限" not in low_msg):
                                        retryable = True
                            except Exception:
                                delivered = False
                                err_msg = f"Non-JSON ServerChan response http={http_status}: {resp.text[:200]}"
                        except (httpx.TimeoutException, httpx.TransportError) as exc:
                            delivered = False
                            retryable = True
                            err_msg = f"{type(exc).__name__}: {exc}"
                        except Exception as exc:
                            delivered = False
                            retryable = False
                            err_msg = f"{type(exc).__name__}: {exc}"

                        if delivered or (not retryable) or (attempt_idx + 1 >= total_allowed_attempts):
                            break
                        if retry_delay > 0.0:
                            time.sleep(min(retry_delay, 30.0))

                return self._record_receipt(
                    dedup_key=effective_dedup,
                    quota_day_cst=quota_day_cst,
                    category=category,
                    priority=priority,
                    title=safe_title,
                    content_sha256=content_sha256,
                    delivery_mode="SERVERCHAN_LIVE_API",
                    counted_against_quota=(http_status is not None),
                    delivered=delivered,
                    http_status=http_status,
                    api_code=api_code,
                    api_message=api_message,
                    pushid=pushid,
                    endpoint_redacted=redacted_url,
                    sent_at_utc=sent_at_utc,
                    sent_at_beijing=sent_at_beijing,
                    error_redacted=err_msg,
                    metadata={**meta, "body_length_chars": len(safe_body), "attempts": attempts},
                )
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def list_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        con = self._connect()
        try:
            rows = con.execute(
                """
                SELECT id, dedup_key, quota_day_cst, category, priority, title,
                       delivery_mode, counted_against_quota, delivered, http_status,
                       api_code, api_message, pushid, endpoint_redacted, sent_at_utc,
                       sent_at_beijing, error_redacted
                FROM wechat_delivery_receipts
                ORDER BY id DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            cols = [
                "receipt_id", "dedup_key", "quota_day_cst", "category", "priority", "title",
                "delivery_mode", "counted_against_quota", "delivered", "http_status",
                "api_code", "api_message", "pushid", "endpoint_redacted", "sent_at_utc",
                "sent_at_beijing", "error_redacted",
            ]
            return [dict(zip(cols, r)) for r in rows]
        finally:
            con.close()


def format_wechat_profitability_report_zh(
    *,
    historical_ranking: list[dict[str, Any]],
    prospective_existing: list[dict[str, Any]],
    prospective_phase11: list[dict[str, Any]],
    quota_status: dict[str, Any],
    report_slot_label: str = "每日汇总 / Daily",
    now_utc: datetime | None = None,
    live_regime_and_signals: dict[str, Any] | None = None,
    prospective_phase13a: list[dict[str, Any]] | None = None,
    prospective_phase13b: list[dict[str, Any]] | None = None,
    prospective_phase13bc_7sleeve: list[dict[str, Any]] | None = None,
    wechat_rec_summary: dict[str, Any] | None = None,
    digest_items: list[dict[str, Any]] | None = None,
    system_health: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Delegate scheduled profitability report to shared bilingual mobile-friendly renderer."""
    _ = quota_status  # Retained in signature & logged in internal audit metadata
    combined_prospective: list[dict[str, Any]] = list(prospective_existing)
    seen_ids = {str(r.get("strategy_id", "")) for r in combined_prospective}
    for ch in prospective_phase11 or []:
        sid = str(ch.get("strategy_id", ""))
        if not sid or sid in seen_ids:
            continue
        seen_ids.add(sid)
        real_p = float(ch.get("prospective_net_pnl_10k_usdt", ch.get("realized_net_pnl_usdt", 0.0)) or 0.0)
        unreal_p = float(ch.get("unrealized_net_pnl_usdt", 0.0) or 0.0)
        total_p = float(ch.get("total_mtm_pnl_usdt", real_p + unreal_p) or 0.0)
        combined_prospective.append(
            {
                "strategy_id": sid,
                "settled_trades": int(ch.get("settled_trades", 0) or 0),
                "open_positions": int(ch.get("open_positions", 0) or 0),
                "realized_net_pnl_usdt": real_p,
                "unrealized_net_pnl_usdt": unreal_p,
                "total_mtm_pnl_usdt": total_p,
                "mtm_roi_pct": float(ch.get("mtm_roi_pct", (total_p / 10000.0) * 100.0) or 0.0),
                "max_drawdown_pct": float(ch.get("max_drawdown_pct", 0.0) or 0.0),
            }
        )
    return render_bilingual_profitability_report(
        prospective_strategies=combined_prospective,
        phase13a_strategies=prospective_phase13a,
        phase13b_strategies=prospective_phase13b,
        phase13bc_7sleeve_strategies=prospective_phase13bc_7sleeve,
        wechat_rec_summary=wechat_rec_summary,
        digest_items=digest_items,
        historical_ranking=historical_ranking,
        live_regime_and_signals=live_regime_and_signals,
        system_health=system_health,
        report_slot_label=report_slot_label,
        now_utc=now_utc,
    )


def classify_settlement_event_type(exit_reason: str | None) -> str:
    """Classify a paper settlement exit_reason into STOP_LOSS, TAKE_PROFIT, or POSITION_SETTLEMENT."""
    raw = str(exit_reason or "").upper()
    if any(tok in raw for tok in ("STOP_LOSS", "HARD_STOP", "INVALIDAT", "LIQUIDAT")):
        return "STOP_LOSS"
    if any(tok in raw for tok in ("TAKE_PROFIT", "TARGET_HIT", "TARGET_PROFIT", "PROFIT_TARGET")):
        return "TAKE_PROFIT"
    return "POSITION_SETTLEMENT"


def format_wechat_event_alert_zh(
    event_kind: str,
    headline: str,
    details: dict[str, Any],
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Shared bilingual renderer for event alerts (market risk, system alert, or generic event)."""
    kind = str(event_kind or "").lower()
    if kind == "critical_market_risk":
        return render_bilingual_market_risk_alert(
            primary_regime=str(details.get("primary_regime", "HIGH_VOLATILITY")),
            statistical_regime=details.get("statistical_regime"),
            btc_rv20_ann_pct=details.get("btc_rv20_ann_pct"),
            btc_rv20_pct_rank=details.get("btc_rv20_pct_rank"),
            observed_at_utc=details.get("observed_at_utc"),
            now_utc=now_utc,
        )
    if kind in ("critical_system_failure", "critical_ops_failure"):
        areas = details.get("affected_areas_bilingual")
        if isinstance(areas, list) and areas:
            area_list = [str(x) for x in areas]
        else:
            area_list = [f"{k}：{v}" for k, v in details.items()]
        return render_bilingual_system_alert(
            summary_zh=str(details.get("summary_zh") or headline),
            summary_en=str(details.get("summary_en") or "System health or pipeline issue detected"),
            affected_areas_bilingual=area_list,
            now_utc=now_utc,
        )
    if kind == "system_recovery":
        areas = details.get("resolved_areas_bilingual")
        area_list = [str(x) for x in areas] if isinstance(areas, list) else []
        return render_bilingual_system_recovery(
            summary_zh=str(details.get("summary_zh") or headline),
            summary_en=str(details.get("summary_en") or "System health confirmed recovered"),
            resolved_areas_bilingual=area_list,
            incident_started_at_utc=details.get("incident_started_at_utc"),
            now_utc=now_utc,
        )

    side_hint = str(details.get("side") or "").upper()
    explicit_close_title = LIFECYCLE_ACTION_TITLES["CLOSE_SHORT"] if side_hint == "SHORT" else LIFECYCLE_ACTION_TITLES["CLOSE_LONG"]
    title_prefix = {
        "research_signal": LIFECYCLE_ACTION_TITLES["NO_ACTION"],
        "position_reversal": explicit_close_title,
        "stop_loss": LIFECYCLE_ACTION_TITLES["STOP_LOSS"],
        "take_profit": LIFECYCLE_ACTION_TITLES["TAKE_PROFIT"],
        "position_settlement": explicit_close_title,
    }.get(kind, ACTION_TITLES["MARKET_RISK"])
    title = f"{title_prefix} · {headline}"[:96]
    lines = [
        f"- **事件 / Event**：{headline}",
        f"- **时间 / Time**：{format_cst_time(now_utc)}",
    ]
    for k, v in details.items():
        lines.append(f"- **{k}**：{v}")
    body = "\n".join(lines) + f"\n\n---\n{BILINGUAL_DISCLAIMER}"
    return title, body


def format_wechat_settlement_alert_zh(
    settlements: list[dict[str, Any]],
    *,
    now_utc: datetime | None = None,
) -> tuple[str, str, str]:
    """Delegate STOP_LOSS / TAKE_PROFIT / CLOSE settlement alerts to shared bilingual renderer."""
    return render_bilingual_settlement_notification(settlements, now_utc=now_utc)


def format_wechat_phase12_research_signal_zh(
    signals: list[dict[str, Any]],
    *,
    open_positions: list[dict[str, Any]] | None = None,
    observed_at_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Delegate unified research signal(s) to shared bilingual Phase 12B renderer."""
    return render_bilingual_signal_notification(
        signals,
        open_positions=open_positions,
        observed_at_utc=observed_at_utc,
        now_utc=now_utc,
    )


def _load_live_open_positions(cfg: AppConfig) -> list[dict[str, Any]]:
    """Read current open paper positions read-only from `artifacts/latest/PORTFOLIO_STATUS.json`
    (combining Phase 10B baseline positions AND Phase 13A candidate positions for status awareness)."""
    p = cfg.artifacts_dir / "latest" / "PORTFOLIO_STATUS.json"
    if not p.is_file():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = []
        for key in ("open_positions", "phase13a_open_positions", "phase13b_open_positions"):
            ops = d.get(key)
            if isinstance(ops, list):
                out.extend(ops)
        return out
    except Exception:
        return []


def _load_live_prospective_10k_existing(cfg: AppConfig) -> list[dict[str, Any]]:
    """Prefer live-refreshed `phase10b_dashboard_latest.json` (10k/1x exact) over static CSV fallback."""
    prospective_existing: list[dict[str, Any]] = []
    live_dash = cfg.artifacts_dir / "phase10b" / "phase10b_dashboard_latest.json"
    if live_dash.is_file():
        try:
            d = json.loads(live_dash.read_text(encoding="utf-8"))
            strats = ((d.get("portfolio_matrix_full_lifecycle") or {}).get("PORTFOLIO_10K_1X") or {}).get("strategies") or {}
            for sid, info in strats.items():
                pnl_s = info.get("pnl_summary") or {}
                risk_s = info.get("risk_and_margin_accounting") or {}
                real_pnl = float(pnl_s.get("realized_net_pnl_usdt", 0.0) or 0.0)
                unreal_pnl = float(pnl_s.get("unrealized_open_mtm_pnl_usdt", pnl_s.get("unrealized_net_pnl_usdt", 0.0)) or 0.0)
                total_mtm = float(pnl_s.get("total_mtm_pnl_usdt", real_pnl + unreal_pnl) or 0.0)
                mtm_roi = float(pnl_s.get("mtm_roi_pct", (total_mtm / 10000.0) * 100.0) or 0.0)
                prospective_existing.append(
                    {
                        "strategy_id": str(sid),
                        "settled_trades": int(info.get("settled_executable_trades", 0) or 0),
                        "open_positions": int(info.get("pending_executable_trades", 0) or 0),
                        "realized_net_pnl_usdt": real_pnl,
                        "unrealized_net_pnl_usdt": unreal_pnl,
                        "total_mtm_pnl_usdt": total_mtm,
                        "mtm_roi_pct": mtm_roi,
                        "net_pnl_10k_usdt": real_pnl,
                        "max_drawdown_pct": float(risk_s.get("mtm_max_drawdown_pct", 0.0) or 0.0),
                        "status": "PROFITABILITY_NOT_PROVEN",
                        "source": "live_phase10b_dashboard_10k_1x",
                    }
                )
            if prospective_existing:
                prospective_existing.sort(key=lambda r: (-r["total_mtm_pnl_usdt"], -r["settled_trades"], r["strategy_id"]))
                return prospective_existing
        except Exception:
            prospective_existing = []

    # Fallback ONLY when live dashboard JSON is absent
    p10b_csv = cfg.artifacts_dir.parent / "CRYPTO_PHASE10B_STRATEGY_COMPARISON.csv"
    if p10b_csv.is_file():
        import pandas as pd

        try:
            pdf = pd.read_csv(p10b_csv)
            for r in pdf.to_dict(orient="records"):
                real_p = float(r.get("exec_10k_1x_realized_net_pnl_usdt", 0.0) or 0.0)
                prospective_existing.append(
                    {
                        "strategy_id": r.get("strategy_id"),
                        "settled_trades": int(r.get("exec_30k_1x_settled_trades", 0) or 0),
                        "open_positions": 0,
                        "realized_net_pnl_usdt": real_p,
                        "unrealized_net_pnl_usdt": 0.0,
                        "total_mtm_pnl_usdt": real_p,
                        "mtm_roi_pct": (real_p / 10000.0) * 100.0,
                        "net_pnl_10k_usdt": real_p,
                        "max_drawdown_pct": float(r.get("exec_10k_1x_max_drawdown_pct", 0.0) or 0.0),
                        "status": str(r.get("profitability_status", "PROFITABILITY_NOT_PROVEN")),
                        "source": "static_csv_fallback",
                    }
                )
        except Exception:
            prospective_existing = []
    return prospective_existing


def dispatch_scheduled_wechat_profitability_summary(
    cfg: AppConfig | None = None,
    *,
    category: str = "scheduled_daily_report",
    slot_label: str | None = None,
    dedup_key: str | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Assemble live prospective + Phase 11 historical comparison and dispatch via ServerChan WeChat."""
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    cst = _cst_now(dt_utc)

    historical_ranking: list[dict[str, Any]] = []
    sel_path = cfg.artifacts_dir.parent / "CRYPTO_PHASE11_STRATEGY_SELECTION.json"
    rank_csv = cfg.artifacts_dir.parent / "CRYPTO_PHASE11_PROFITABILITY_RANKING.csv"
    if rank_csv.is_file():
        import pandas as pd

        try:
            historical_ranking = pd.read_csv(rank_csv).to_dict(orient="records")
        except Exception:
            historical_ranking = []
    elif sel_path.is_file():
        try:
            sdata = json.loads(sel_path.read_text(encoding="utf-8"))
            historical_ranking = list(sdata.get("candidates", []))
        except Exception:
            historical_ranking = []

    prospective_existing = _load_live_prospective_10k_existing(cfg)

    prospective_phase11: list[dict[str, Any]] = []
    p11_state_path = cfg.artifacts_dir / "phase11" / "phase11_prospective_status.json"
    if p11_state_path.is_file():
        try:
            p11_st = json.loads(p11_state_path.read_text(encoding="utf-8"))
            prospective_phase11 = list(p11_st.get("challengers", []))
        except Exception:
            prospective_phase11 = []

    prospective_phase13a: list[dict[str, Any]] = []
    p13a_state_path = cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json"
    if p13a_state_path.is_file():
        try:
            p13a_st = json.loads(p13a_state_path.read_text(encoding="utf-8"))
            prospective_phase13a = list(p13a_st.get("strategies", []))
        except Exception:
            prospective_phase13a = []

    prospective_phase13b: list[dict[str, Any]] = []
    p13b_live_p = cfg.artifacts_dir / "phase13b" / "phase13b_live_status.json"
    if p13b_live_p.is_file():
        try:
            d13b = json.loads(p13b_live_p.read_text(encoding="utf-8"))
            if isinstance(d13b.get("strategies"), list):
                prospective_phase13b = list(d13b["strategies"])
        except Exception:
            prospective_phase13b = []

    prospective_phase13bc_7s: list[dict[str, Any]] = []
    p13bc_7s_p = cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_live_status.json"
    if p13bc_7s_p.is_file():
        try:
            d7s = json.loads(p13bc_7s_p.read_text(encoding="utf-8"))
            if isinstance(d7s.get("strategies"), list):
                prospective_phase13bc_7s = list(d7s["strategies"])
        except Exception:
            prospective_phase13bc_7s = []

    wechat_rec_summary: dict[str, Any] | None = None
    digest_items: list[dict[str, Any]] = []
    try:
        rec_led_ro = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=True)
        if rec_led_ro.db_path.is_file():
            wechat_rec_summary = rec_led_ro.compute_profitability_summary(initial_capital_usdt=10_000.0)
            digest_items = rec_led_ro.list_pending_digest_items(limit=12)
    except Exception:
        wechat_rec_summary = None
        digest_items = []

    notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run, transport=transport)
    quota_before = notifier.get_quota_status(dt_utc)

    slots_cfg = sorted(notifier.scheduled_slots_cst) if notifier.scheduled_slots_cst else list(SCHEDULED_SLOTS_CST)
    now_mins_cst = cst.hour * 60 + cst.minute
    best_slot = slots_cfg[0]
    best_dist = 10**9
    for sl in slots_cfg:
        sh, sm = (int(x) for x in sl.split(":"))
        dist = abs(now_mins_cst - (sh * 60 + sm))
        if dist < best_dist:
            best_dist = dist
            best_slot = sl

    if slot_label is None:
        slot_str = best_slot
        if best_slot == "08:00":
            slot_label = "08:00 早报 / Morning"
        elif best_slot == "20:00":
            slot_label = "20:00 晚报 / Evening"
        else:
            slot_label = f"{slot_str} CST"
    else:
        slot_str = slot_label

    if dedup_key is None:
        if category == "scheduled_daily_report":
            dedup_key = f"scheduled_daily_report:{cst.strftime('%Y-%m-%d')}:{best_slot}"
        else:
            dedup_key = f"{category}:{cst.strftime('%Y-%m-%d')}:{slot_str}"

    live_reg_sig: dict[str, Any] | None = None
    latest_sig_p = cfg.artifacts_dir / "latest" / "CRYPTO_SIGNALS.json"
    if latest_sig_p.is_file():
        try:
            lsd = json.loads(latest_sig_p.read_text(encoding="utf-8"))
            live_reg_sig = {
                "primary_regime": lsd.get("market_regime_primary", "UNKNOWN"),
                "statistical_regime": lsd.get("market_regime_statistical", "UNKNOWN"),
                "signals": lsd.get("signals") or [],
            }
        except Exception:
            live_reg_sig = None

    sys_health: dict[str, Any] | None = None
    try:
        from crypto_assistant_v1.phase13b.annual_reselection import verify_all_ten_ledgers_readonly
        from crypto_assistant_v1.phase13d.parameter_freeze import verify_prospective_parameter_freeze

        all_10_ok, lmap = verify_all_ten_ledgers_readonly(cfg)
        frz_v = verify_prospective_parameter_freeze(cfg)
        p14_cov = "UNKNOWN/14"
        if p13bc_7s_p.is_file():
            d7_meta = json.loads(p13bc_7s_p.read_text(encoding="utf-8")).get("marketdata_14perp_parity") or {}
            if d7_meta.get("covered_count") is not None:
                p14_cov = f"{d7_meta.get('covered_count')}/{d7_meta.get('total_instruments', 14)}"
        sys_health = {
            "all_healthy": bool(all_10_ok and frz_v.get("status") in ("PASS", "NOT_INITIALIZED")),
            "ledgers_passed": sum(1 for v in lmap.values() if v == "PASS"),
            "ledgers_total": len(lmap),
            "parameter_freeze_status": str(frz_v.get("status", "UNKNOWN")),
            "perp_14_coverage": p14_cov,
        }
    except Exception:
        sys_health = None

    title, body = format_wechat_profitability_report_zh(
        historical_ranking=historical_ranking,
        prospective_existing=prospective_existing,
        prospective_phase11=prospective_phase11,
        prospective_phase13a=prospective_phase13a,
        prospective_phase13b=prospective_phase13b,
        prospective_phase13bc_7sleeve=prospective_phase13bc_7s,
        wechat_rec_summary=wechat_rec_summary,
        digest_items=digest_items,
        system_health=sys_health,
        quota_status=quota_before,
        report_slot_label=slot_label,
        now_utc=dt_utc,
        live_regime_and_signals=live_reg_sig,
    )
    receipt = notifier.send_markdown(
        title,
        body,
        category=category,
        dedup_key=dedup_key,
        metadata={
            "historical_candidates_count": len(historical_ranking),
            "prospective_existing_count": len(prospective_existing),
            "prospective_existing_source": prospective_existing[0].get("source") if prospective_existing else "none",
            "prospective_phase11_count": len(prospective_phase11),
            "prospective_phase13a_count": len(prospective_phase13a),
            "prospective_phase13a_ids": [s.get("strategy_id") for s in prospective_phase13a],
            "prospective_phase13b_count": len(prospective_phase13b),
            "prospective_phase13b_ids": [s.get("strategy_id") for s in prospective_phase13b],
            "prospective_phase13bc_7sleeve_count": len(prospective_phase13bc_7s),
            "prospective_phase13bc_7sleeve_ids": [s.get("strategy_id") for s in prospective_phase13bc_7s],
            "digest_items_included": len(digest_items),
            "wechat_rec_settled": (wechat_rec_summary or {}).get("settled_recommendations", 0),
            "telegram_delivery_disabled": True,
        },
        now_utc=dt_utc,
    )
    if receipt.get("delivered") and digest_items and not dry_run:
        try:
            rec_led_rw = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=False)
            rec_led_rw.mark_digest_items_sent([int(d["id"]) for d in digest_items], sent_at_utc=receipt.get("sent_at_utc"))
        except Exception:
            pass
    quota_after = notifier.get_quota_status(dt_utc)
    return {
        "channel": "WECHAT_SERVERCHAN",
        "telegram_delivery_disabled": True,
        "receipt": receipt,
        "quota_before": quota_before,
        "quota_after": quota_after,
    }


def dispatch_phase12a_immediate_signal_alerts(
    cfg: AppConfig | None,
    p12_cycle_res: dict[str, Any],
    *,
    notifier: ServerChanWeChatNotifier | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Immediately push ALL newly-changed valid Phase 12 signals (LONG, SHORT, CLOSE, POSITION_REVERSAL)
    plus CRITICAL_MARKET_RISK escalations without delaying to scheduled summaries."""
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    wx = notifier or ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run)
    receipts: list[dict[str, Any]] = []

    open_positions = _load_live_open_positions(cfg)
    obs_ts = p12_cycle_res.get("updated_at_utc") or dt_utc
    handled_rec_keys: set[tuple[str, str]] = set()

    # 1. Process explicit Primary Unified Recommendation lifecycle transitions FIRST:
    #    - `CLOSED` (STOP_LOSS / TAKE_PROFIT / EXPIRED / CLOSE_LONG / CLOSE_SHORT): render via
    #      `render_bilingual_settlement_notification` so exit price, realized net P&L, friction, and
    #      `recommendation_id` are delivered cleanly with exact `stop_loss`/`take_profit`/`position_settlement` category!
    #    - `PENDING_OPEN` (OPEN_LONG / OPEN_SHORT): push to WeChat FIRST, and ONLY upon confirmed
    #      delivery (`delivered=True`) call `rec_ledger.open_recommendation(..., wechat_receipt_id=...)` (ZERO write-before-publish!).
    for tr in p12_cycle_res.get("newly_transitioned_recommendations") or []:
        t_type = str(tr.get("transition_type", "")).upper()
        rid = str(tr.get("recommendation_id") or "")
        inst_t = str(tr.get("instrument") or "")
        act_t = str(tr.get("action") or "").upper()
        sig_t = dict(tr.get("signal") or {})

        if t_type == "CLOSED" and rid:
            handled_rec_keys.add((inst_t, act_t))
            st_sum = dict(tr.get("settlement") or {})
            settle_item = {
                "recommendation_id": rid,
                "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                "instrument": inst_t,
                "symbol": inst_t.split("-")[0],
                "side": str(st_sum.get("original_side") or ""),
                "strategy_id": str(st_sum.get("owner_strategy_id") or sig_t.get("strategy_id") or ""),
                "signal_origin": str(sig_t.get("signal_origin") or "EXISTING_BASELINE"),
                "horizon": str(sig_t.get("prediction_horizon") or "12h"),
                "entry_fill_price": st_sum.get("entry_fill_price"),
                "exit_price": st_sum.get("exit_price"),
                "exit_reason": str(st_sum.get("exit_reason") or act_t),
                "actual_exit_utc": str(obs_ts),
                "total_friction_usdt": st_sum.get("total_friction_usdt", 0.0),
                "net_pnl_usdt": st_sum.get("net_pnl_usdt", 0.0),
            }
            cat_c, ttl_c, body_c = render_bilingual_settlement_notification([settle_item], now_utc=dt_utc)
            rec_c = wx.send_markdown(
                ttl_c,
                body_c,
                category=cat_c,
                dedup_key=f"p13bc_rec_close:{rid}:{act_t}",
                metadata={
                    "event_type": act_t,
                    "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                    "severity": "HIGH",
                    "recommendation_id": rid,
                    "instrument": inst_t,
                    "strategy_id": settle_item["strategy_id"],
                    "exit_price": settle_item["exit_price"],
                    "net_pnl_usdt": settle_item["net_pnl_usdt"],
                },
                now_utc=dt_utc,
            )
            if rec_c.get("delivered") and not dry_run:
                try:
                    WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=False).link_wechat_receipt(
                        recommendation_id=rid,
                        receipt_id=rec_c.get("receipt_id"),
                        pushid=rec_c.get("pushid"),
                        published_at_utc=str(rec_c.get("sent_at_utc") or dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")),
                        delivery_mode=str(rec_c.get("delivery_mode") or "SERVERCHAN_LIVE_API"),
                    )
                except Exception:
                    pass
            receipts.append(rec_c)

        elif t_type == "PENDING_OPEN" and rid and act_t in ("OPEN_LONG", "OPEN_SHORT"):
            handled_rec_keys.add((inst_t, act_t))
            sig_t.setdefault("channel", "PRIMARY_UNIFIED_RECOMMENDATION")
            sig_t.setdefault("notification_severity", "HIGH")
            # Pass open_positions=[] for brand-new Primary Unified OPEN_LONG/OPEN_SHORT so independent
            # Phase 10B baseline positions NEVER mislabel a new primary recommendation as Existing Position!
            ttl_o, body_o = format_wechat_phase12_research_signal_zh(
                [sig_t], open_positions=[], observed_at_utc=obs_ts, now_utc=dt_utc
            )
            rec_o = wx.send_markdown(
                ttl_o,
                body_o,
                category="research_signal",
                dedup_key=f"p13bc_rec_open:{rid}",
                metadata={
                    "event_type": act_t,
                    "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                    "severity": "HIGH",
                    "recommendation_id": rid,
                    "instrument": inst_t,
                    "strategy_id": tr.get("owner_strategy_id") or sig_t.get("strategy_id"),
                },
                now_utc=dt_utc,
            )
            # Write-after-publish guarantee: open in immutable WeChat Recommendation Ledger ONLY on confirmed delivery!
            if rec_o.get("delivered") and not dry_run:
                try:
                    WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=False).open_recommendation(
                        recommendation_id=rid,
                        instrument=inst_t,
                        side=str(tr.get("side") or ("LONG" if act_t == "OPEN_LONG" else "SHORT")),
                        owner_strategy_id=str(tr.get("owner_strategy_id") or sig_t.get("strategy_id")),
                        signal_origin=str(tr.get("signal_origin") or "EXISTING_BASELINE"),
                        source_ref=str(tr.get("source_ref") or rid),
                        opened_at_utc=str(tr.get("opened_at_utc") or sig_t.get("signal_timestamp_utc")),
                        expiration_utc=str(tr.get("expiration_utc") or sig_t.get("signal_expiration_utc")),
                        entry_reference=tr.get("entry_reference"),
                        paper_fill_price=float(tr.get("paper_fill_price") or sig_t.get("observed_price")),
                        notional_usdt=float(tr.get("notional_usdt") or round(10_000.0 / 3.0, 2)),
                        stop_loss=tr.get("stop_loss"),
                        take_profit=tr.get("take_profit"),
                        calibrated_prob=tr.get("calibrated_prob"),
                        expected_net_return=tr.get("expected_net_return"),
                        wechat_receipt_id=rec_o.get("receipt_id"),
                        wechat_pushid=rec_o.get("pushid"),
                        wechat_published_at_utc=str(rec_o.get("sent_at_utc") or dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")),
                    )
                except Exception:
                    pass
            receipts.append(rec_o)

        elif t_type in ("REDUCED", "INVALIDATED") and rid and act_t in ("REDUCE_LONG", "REDUCE_SHORT", "INVALIDATED"):
            handled_rec_keys.add((inst_t, act_t))
            sig_t.setdefault("channel", "PRIMARY_UNIFIED_RECOMMENDATION")
            sig_t.setdefault("notification_severity", "HIGH")
            ttl_ri, body_ri = format_wechat_phase12_research_signal_zh(
                [sig_t], open_positions=[], observed_at_utc=obs_ts, now_utc=dt_utc
            )
            cat_ri = "position_reduction" if act_t in ("REDUCE_LONG", "REDUCE_SHORT") else "signal_invalidated"
            rec_ri = wx.send_markdown(
                ttl_ri,
                body_ri,
                category=cat_ri,
                dedup_key=f"p13d_rec_{t_type.lower()}:{rid}:{act_t}:{str(obs_ts)}",
                metadata={
                    "event_type": act_t,
                    "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                    "severity": "HIGH",
                    "recommendation_id": rid,
                    "instrument": inst_t,
                    "strategy_id": tr.get("owner_strategy_id") or sig_t.get("strategy_id"),
                },
                now_utc=dt_utc,
            )
            if rec_ri.get("delivered") and not dry_run:
                try:
                    WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=False).link_wechat_receipt(
                        recommendation_id=rid,
                        receipt_id=rec_ri.get("receipt_id"),
                        pushid=rec_ri.get("pushid"),
                        published_at_utc=str(rec_ri.get("sent_at_utc") or dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")),
                        delivery_mode=str(rec_ri.get("delivery_mode") or "SERVERCHAN_LIVE_API"),
                    )
                except Exception:
                    pass
            receipts.append(rec_ri)

    reversals: list[dict[str, Any]] = []
    regular_signals: list[dict[str, Any]] = []
    immediate_actions = {
        "LONG", "SHORT", "CLOSE",
        "OPEN_LONG", "OPEN_SHORT", "REDUCE_LONG", "REDUCE_SHORT",
        "CLOSE_LONG", "CLOSE_SHORT",
        "TAKE_PROFIT", "STOP_LOSS", "EXPIRED", "INVALIDATED",
    }
    for ev in p12_cycle_res.get("newly_appended_signals") or []:
        if not ev.get("action_changed"):
            continue
        act = str(ev.get("action", "")).upper()
        inst_e = str(ev.get("instrument", ""))
        if (inst_e, act) in handled_rec_keys:
            continue
        if act not in immediate_actions:
            # HOLD_LONG / HOLD_SHORT / NO_ACTION are INFO severity -> never spam immediate WeChat alerts!
            continue
        prev_act = str(ev.get("previous_action", "NONE")).upper()
        sig_obj = dict(ev.get("signal") or {})
        sig_obj.setdefault("channel", "PRIMARY_UNIFIED_RECOMMENDATION")
        sig_obj.setdefault(
            "notification_severity",
            classify_notification_severity(
                channel="PRIMARY_UNIFIED_RECOMMENDATION",
                action_or_event=act,
                strategy_id=sig_obj.get("strategy_id"),
            ),
        )
        is_rev = (prev_act in ("LONG", "OPEN_LONG", "HOLD_LONG") and act in ("SHORT", "OPEN_SHORT")) or (
            prev_act in ("SHORT", "OPEN_SHORT", "HOLD_SHORT") and act in ("LONG", "OPEN_LONG")
        )
        sig_obj["event_type"] = "POSITION_REVERSAL" if is_rev else act
        sig_obj["previous_action"] = prev_act
        if is_rev:
            reversals.append(sig_obj)
        else:
            regular_signals.append(sig_obj)

    def _link_receipts_for_signals(sigs: list[dict[str, Any]], rec: dict[str, Any]) -> None:
        if not rec.get("delivered") or dry_run:
            return
        try:
            rec_led = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=False)
            for s_i in sigs:
                rid = s_i.get("recommendation_id")
                if rid:
                    rec_led.link_wechat_receipt(
                        recommendation_id=str(rid),
                        receipt_id=rec.get("receipt_id"),
                        pushid=rec.get("pushid"),
                        published_at_utc=str(rec.get("sent_at_utc") or dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")),
                        delivery_mode=str(rec.get("delivery_mode") or "SERVERCHAN_LIVE_API"),
                    )
        except Exception:
            pass

    if reversals:
        ttl, body = format_wechat_phase12_research_signal_zh(
            reversals, open_positions=open_positions, observed_at_utc=obs_ts, now_utc=dt_utc
        )
        key_rev = "+".join(sorted(f"{s['instrument']}:{s['action']}:{s['signal_timestamp_utc']}" for s in reversals))
        rec_rev = wx.send_markdown(
            ttl,
            body,
            category="position_reversal",
            dedup_key=f"p12_reversal:{key_rev}",
            metadata={
                "event_type": "POSITION_REVERSAL",
                "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                "severity": "HIGH",
                "count": len(reversals),
                "recommendation_ids": [s.get("recommendation_id") for s in reversals],
                "strategy_ids": [s.get("strategy_id") for s in reversals],
                "instruments": [s.get("instrument") for s in reversals],
            },
            now_utc=dt_utc,
        )
        _link_receipts_for_signals(reversals, rec_rev)
        receipts.append(rec_rev)

    if regular_signals:
        ttl, body = format_wechat_phase12_research_signal_zh(
            regular_signals, open_positions=open_positions, observed_at_utc=obs_ts, now_utc=dt_utc
        )
        key_sig = "+".join(sorted(f"{s['instrument']}:{s['action']}:{s['signal_timestamp_utc']}" for s in regular_signals))
        rec_reg = wx.send_markdown(
            ttl,
            body,
            category="research_signal",
            dedup_key=f"p12_sig_batch:{key_sig}",
            metadata={
                "event_types": sorted({s["event_type"] for s in regular_signals}),
                "channel": "PRIMARY_UNIFIED_RECOMMENDATION",
                "severity": "HIGH",
                "count": len(regular_signals),
                "recommendation_ids": [s.get("recommendation_id") for s in regular_signals],
                "strategy_ids": [s.get("strategy_id") for s in regular_signals],
                "instruments": [s.get("instrument") for s in regular_signals],
            },
            now_utc=dt_utc,
        )
        _link_receipts_for_signals(regular_signals, rec_reg)
        receipts.append(rec_reg)

    # CRITICAL_MARKET_RISK immediate alert on HIGH_VOLATILITY / UNKNOWN regime (bilingual UX, zero raw debug dump!)
    prim_reg = str(p12_cycle_res.get("primary_regime", "")).upper()
    if prim_reg in ("HIGH_VOLATILITY", "UNKNOWN"):
        bar_4h = dt_utc.replace(hour=(dt_utc.hour // 4) * 4, minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00:00Z")
        reg_path = cfg.artifacts_dir / "latest" / "MARKET_REGIME.json"
        rv20_pct = None
        rv20_rank = None
        raw_rationale = None
        if reg_path.is_file():
            try:
                rd = json.loads(reg_path.read_text(encoding="utf-8"))
                bf = rd.get("btc_causal_features") or {}
                rv20_pct = bf.get("rv20_ann_pct")
                rv20_rank = bf.get("rv20_pct_rank")
                raw_rationale = rd.get("primary_rationale")
            except Exception:
                pass
        ttl_r, body_r = render_bilingual_market_risk_alert(
            primary_regime=prim_reg,
            statistical_regime=p12_cycle_res.get("statistical_regime"),
            btc_rv20_ann_pct=rv20_pct,
            btc_rv20_pct_rank=rv20_rank,
            observed_at_utc=obs_ts,
            now_utc=dt_utc,
        )
        receipts.append(
            wx.send_markdown(
                ttl_r,
                body_r,
                category="critical_market_risk",
                dedup_key=f"critical_market_risk:{prim_reg}:{bar_4h}",
                metadata={
                    "event_type": "CRITICAL_MARKET_RISK",
                    "primary_regime": prim_reg,
                    "statistical_regime": p12_cycle_res.get("statistical_regime"),
                    "btc_rv20_ann_pct": rv20_pct,
                    "primary_rationale": raw_rationale,
                },
                now_utc=dt_utc,
            )
        )

    return receipts


def dispatch_phase10b_settlement_alerts(
    cfg: AppConfig | None,
    recorded_at_utc: str,
    *,
    notifier: ServerChanWeChatNotifier | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Immediately push newly-settled Phase 10B 10k/1x paper positions, distinguishing STOP_LOSS and TAKE_PROFIT."""
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    db_path = cfg.artifacts_dir / "phase10b" / "capital_constrained_portfolios.db"
    if not db_path.is_file():
        return []

    con = sqlite3.connect(str(db_path), timeout=15.0)
    try:
        rows = con.execute(
            """
            SELECT s.strategy_id, s.symbol, a.side, a.horizon, a.entry_fill_price,
                   s.exit_reason, s.actual_exit_utc, s.total_friction_usdt, s.net_pnl_usdt, s.signal_id
            FROM portfolio_settlements s
            LEFT JOIN portfolio_admissions a
              ON s.portfolio_id = a.portfolio_id AND s.strategy_id = a.strategy_id AND s.signal_id = a.signal_id
            WHERE s.portfolio_id = 'PORTFOLIO_10K_1X'
              AND s.recorded_at_utc = ?
            ORDER BY s.seq ASC
            """,
            (str(recorded_at_utc),),
        ).fetchall()
    finally:
        con.close()

    if not rows:
        return []

    wx = notifier or ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run)
    grouped: dict[str, list[dict[str, Any]]] = {"STOP_LOSS": [], "TAKE_PROFIT": [], "POSITION_SETTLEMENT": []}
    digest_routed: list[dict[str, Any]] = []
    for r in rows:
        sid = str(r[0])
        ev_t = classify_settlement_event_type(str(r[5]))
        sev = classify_notification_severity(
            channel="INDEPENDENT_STRATEGY_EVENT",
            action_or_event=ev_t,
            strategy_id=sid,
        )
        item = {
            "strategy_id": sid,
            "channel": "INDEPENDENT_STRATEGY_EVENT",
            "notification_severity": sev,
            "signal_origin": "EXISTING_BASELINE",
            "symbol": str(r[1]),
            "instrument": f"{r[1]}-USDT",
            "side": str(r[2] or "N/A"),
            "horizon": str(r[3] or "N/A"),
            "entry_fill_price": round(float(r[4]), 4) if r[4] is not None else "N/A",
            "exit_reason": str(r[5]),
            "actual_exit_utc": str(r[6]),
            "total_friction_usdt": round(float(r[7] or 0.0), 4),
            "net_pnl_usdt": round(float(r[8] or 0.0), 4),
            "signal_id": str(r[9]),
        }
        if sev in ("MEDIUM", "INFO"):
            # Strictly group noisy/unqualified sub-cohorts (COHORT_H / G / C / PHASE10_ALL_COHORTS) into 08:00/20:00 digest!
            digest_routed.append(item)
        else:
            grouped[ev_t].append(item)

    if digest_routed:
        try:
            rec_led = WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=False)
            for d_it in digest_routed:
                s_name = translate_strategy_name(d_it["strategy_id"])
                pnl_s = f"{float(d_it['net_pnl_usdt']):+.2f}U"
                side_zh = "平多" if d_it["side"] == "LONG" else ("平空" if d_it["side"] == "SHORT" else "结算")
                rec_led.enqueue_digest_item(
                    event_key=f"p10b_digest:{d_it['strategy_id']}:{d_it['signal_id']}",
                    severity=d_it["notification_severity"],
                    channel="INDEPENDENT_STRATEGY_EVENT",
                    strategy_id=d_it["strategy_id"],
                    instrument=d_it["instrument"],
                    summary_zh=f"{s_name.split(' / ')[0]} · {d_it['instrument']} {side_zh}结算 ({pnl_s}，非主推荐平仓)",
                    summary_en=f"{s_name.split(' / ')[-1]} · {d_it['instrument']} {d_it['side']} settled ({pnl_s}, standalone event)",
                )
        except Exception:
            pass

    receipts: list[dict[str, Any]] = []
    for ev_t in ("STOP_LOSS", "TAKE_PROFIT", "POSITION_SETTLEMENT"):
        items = grouped[ev_t]
        if not items:
            continue
        cat, ttl, body = format_wechat_settlement_alert_zh(items, now_utc=dt_utc)
        sig_ids = "+".join(sorted(f"{x['strategy_id']}:{x['signal_id']}" for x in items))
        dkey_hash = hashlib.sha256(sig_ids.encode("utf-8")).hexdigest()[:16]
        receipts.append(
            wx.send_markdown(
                ttl,
                body,
                category=cat,
                dedup_key=f"p10b_settle:{ev_t}:{dkey_hash}",
                metadata={
                    "event_type": ev_t,
                    "channel": "INDEPENDENT_STRATEGY_EVENT",
                    "severity": "HIGH",
                    "count": len(items),
                    "recorded_at_utc": recorded_at_utc,
                    "strategy_ids": [x.get("strategy_id") for x in items],
                    "signal_ids": [x.get("signal_id") for x in items],
                },
                now_utc=dt_utc,
            )
        )
    return receipts


def dispatch_latest_valid_unified_signal_to_wechat(
    cfg: AppConfig | None = None,
    *,
    dry_run: bool = False,
    dedup_prefix: str = "p12a_latest_signal",
    now_utc: datetime | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Immediately push the latest valid actionable unified research signal(s) (LONG/SHORT/CLOSE) to WeChat."""
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    sig_path = cfg.artifacts_dir / "latest" / "CRYPTO_SIGNALS.json"
    if not sig_path.is_file():
        return {"status": "NO_SIGNALS_FILE", "delivered": False, "signals_count": 0}
    bundle = json.loads(sig_path.read_text(encoding="utf-8"))
    actionable = [
        s for s in (bundle.get("signals") or [])
        if str(s.get("action", "")).upper() in (
            "LONG", "SHORT", "CLOSE",
            "OPEN_LONG", "OPEN_SHORT", "HOLD_LONG", "HOLD_SHORT",
            "REDUCE_LONG", "REDUCE_SHORT",
            "CLOSE_LONG", "CLOSE_SHORT", "TAKE_PROFIT", "STOP_LOSS", "EXPIRED", "INVALIDATED",
        )
    ]
    if not actionable:
        return {
            "status": "NO_ACTIONABLE_SIGNAL",
            "delivered": False,
            "signals_count": 0,
            "market_regime_primary": bundle.get("market_regime_primary"),
        }

    notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run, transport=transport)
    quota_before = notifier.get_quota_status(dt_utc)
    open_positions = _load_live_open_positions(cfg)
    title, body = format_wechat_phase12_research_signal_zh(
        actionable,
        open_positions=open_positions,
        observed_at_utc=bundle.get("generated_at_utc"),
        now_utc=dt_utc,
    )
    key_sig = "+".join(sorted(f"{s['instrument']}:{s['action']}:{s['signal_timestamp_utc']}" for s in actionable))
    receipt = notifier.send_markdown(
        title,
        body,
        category="research_signal",
        dedup_key=f"{dedup_prefix}:{key_sig}",
        metadata={
            "event_types": sorted({str(s.get("action")).upper() for s in actionable}),
            "instruments": [s.get("instrument") for s in actionable],
            "strategy_ids": [s.get("strategy_id") for s in actionable],
            "signals_generated_at_utc": bundle.get("generated_at_utc"),
            "open_positions_checked": len(open_positions),
            "safety_contract": bundle.get("safety_contract"),
        },
        now_utc=dt_utc,
    )
    quota_after = notifier.get_quota_status(dt_utc)
    return {
        "status": "DISPATCHED" if receipt.get("delivered") else str(receipt.get("delivery_mode")),
        "signals_count": len(actionable),
        "title_rendered": title,
        "body_rendered": body,
        "signals_pushed": [
            {
                "instrument": s.get("instrument"),
                "action": s.get("action"),
                "observed_price": s.get("observed_price"),
                "entry_reference": s.get("entry_reference"),
                "stop_loss": s.get("stop_loss"),
                "take_profit": s.get("take_profit"),
                "prediction_horizon": s.get("prediction_horizon"),
                "strategy_id": s.get("strategy_id"),
                "market_regime": s.get("market_regime"),
            }
            for s in actionable
        ],
        "receipt": receipt,
        "quota_before": quota_before,
        "quota_after": quota_after,
    }


def dispatch_phase13a_immediate_alerts(
    cfg: AppConfig | None,
    p13a_status: dict[str, Any],
    *,
    notifier: ServerChanWeChatNotifier | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Immediately push bilingual WeChat alerts for genuine Phase 13A strategy position transitions
    (POSITION_OPENED, POSITION_SCALED [reduction -> CLOSE / scale-up -> LONG], POSITION_CLOSED /
    STOP_LOSS / TAKE_PROFIT) with zero delay to scheduled summaries, accurate live market regime,
    human-readable basket names (zero raw tokens or mislabeled BTC prices), and per-event timestamps."""
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    emitted = list(p13a_status.get("newly_emitted_events") or [])
    if not emitted:
        return []

    wx = notifier or ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run)
    receipts: list[dict[str, Any]] = []
    strat_map = {str(s.get("strategy_id")): s for s in (p13a_status.get("strategies") or [])}

    def _resolve_live_regime(payload_reg: Any, latest_sig: dict[str, Any]) -> tuple[str, str]:
        cand = str(payload_reg or "").strip().upper()
        if not cand or cand == "UNCONDITIONAL":
            cand = str(latest_sig.get("observed_market_regime") or p13a_status.get("latest_det_regime") or "UNKNOWN").strip().upper()
        if cand not in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN"):
            cand = "UNKNOWN"
        risk = (
            "EXTREME"
            if cand == "UNKNOWN"
            else ("HIGH" if cand == "HIGH_VOLATILITY" else ("MEDIUM" if cand in ("BULL_TREND", "BEAR_TREND") else "LOW"))
        )
        return cand, risk

    for ev in emitted:
        ev_type = str(ev.get("event_type", "")).upper()
        ev_id = str(ev.get("event_id", ""))
        sid = str(ev.get("strategy_id", ""))
        payload = dict(ev.get("payload") or {})
        st_info = strat_map.get(sid) or {}
        latest_sig = st_info.get("latest_signal") or {}
        tf = str(st_info.get("native_timeframe") or payload.get("horizon") or "1d")
        ev_bar_close = ev.get("bar_close_utc") or payload.get("actual_exit_utc") or payload.get("closed_at_utc") or latest_sig.get("bar_close_utc") or dt_utc.isoformat()
        ev_next_close = ev.get("next_bar_close_utc") or latest_sig.get("next_bar_close_utc")
        obs_regime, risk_lvl = _resolve_live_regime(payload.get("market_regime"), latest_sig)

        if ev_type == "POSITION_CLOSED":
            exit_rsn = str(payload.get("exit_reason", "CLOSE"))
            settle_item = {
                "symbol": str(payload.get("symbol", "BASKET_7")),
                "instrument": str(payload.get("instrument", f"{payload.get('symbol', 'BTC')}-USDT")),
                "side": str(payload.get("side", "LONG")),
                "strategy_id": sid,
                "signal_origin": "HISTORICAL_PROFITABLE_CANDIDATE",
                "horizon": tf,
                "entry_fill_price": payload.get("entry_fill_price"),
                "exit_price": payload.get("exit_price"),
                "exit_reason": exit_rsn,
                "actual_exit_utc": payload.get("actual_exit_utc") or payload.get("closed_at_utc") or ev_bar_close,
                "total_friction_usdt": payload.get("total_friction_usdt", float(payload.get("fees_usdt", 0.0)) + float(payload.get("slippage_usdt", 0.0))),
                "net_pnl_usdt": payload.get("net_pnl_usdt", 0.0),
            }
            cat, ttl, body = render_bilingual_settlement_notification([settle_item], now_utc=dt_utc)
            receipts.append(
                wx.send_markdown(
                    ttl,
                    body,
                    category=cat,
                    dedup_key=f"p13a_ev:{ev_id}",
                    metadata={
                        "event_type": ev_type,
                        "event_id": ev_id,
                        "strategy_id": sid,
                        "exit_reason": exit_rsn,
                        "net_pnl_usdt": payload.get("net_pnl_usdt"),
                    },
                    now_utc=dt_utc,
                )
            )
        elif ev_type in ("POSITION_OPENED", "POSITION_SCALED"):
            inst = str(payload.get("instrument", "7-ASSET-SPOT-BASKET"))
            is_basket = inst.upper() in ("7-ASSET-SPOT-BASKET", "BASKET_7")
            # NEVER mislabel BTC's USD price as the price of a 7-asset basket!
            obs_px = None if is_basket else payload.get("entry_price")
            ent_ref = None if is_basket else payload.get("entry_price")
            rsn = str(payload.get("reason", "")).lower()
            t_exp = float(payload.get("target_exposure_x", 1.0) or 1.0)
            exp_pct_s = f"{t_exp * 100:.0f}%"

            if ev_type == "POSITION_SCALED" and rsn == "regime_scale_down":
                # Risk-control exposure reduction MUST render as explicit 🟡 平多信号 | CLOSE LONG (ZERO generic CLOSE!)
                sig_action = "CLOSE_LONG"
                wx_cat = "position_settlement"
                custom_code = "EXPOSURE_REDUCTION"
                custom_txt = f"🟡 风控部分减仓（目标仓位调降至 {exp_pct_s}，非新开仓） / Risk-Control Exposure Reduction (Target {exp_pct_s})"
            elif ev_type == "POSITION_SCALED":
                sig_action = "OPEN_LONG"
                wx_cat = "research_signal"
                custom_code = "EXPOSURE_SCALE_UP"
                custom_txt = f"📌 既有模拟持仓加仓（目标仓位调升至 {exp_pct_s}，非首次开仓） / Existing Position Scaled Up (Target {exp_pct_s})"
            else:
                sig_action = "OPEN_LONG"
                wx_cat = "research_signal"
                custom_code = "NEW_ENTRY"
                custom_txt = (
                    f"🆕 新开仓研究信号（等权七币种组合，目标仓位 {exp_pct_s}） / New Entry Signal (7-Asset Basket, Target {exp_pct_s})"
                    if is_basket
                    else "🆕 新开仓研究信号 / New Entry Signal"
                )

            sev_13a = classify_notification_severity(
                channel="INDEPENDENT_STRATEGY_EVENT",
                action_or_event=("CLOSE_LONG" if (ev_type == "POSITION_SCALED" and rsn == "regime_scale_down") else ev_type),
                strategy_id=sid,
            )
            sig_obj = {
                "channel": "INDEPENDENT_STRATEGY_EVENT",
                "notification_severity": sev_13a,
                "instrument": inst,
                "exchange": "OKX",
                "action": sig_action,
                "observed_price": obs_px,
                "entry_reference": ent_ref,
                "take_profit": payload.get("take_profit"),
                "stop_loss": payload.get("stop_loss"),
                "calibrated_directional_probability": None,  # Rule strategy: NEVER invent probability!
                "expected_net_return_after_costs": None,     # Rule strategy: NEVER invent EV!
                "prediction_horizon": tf,
                "signal_timestamp_utc": ev_bar_close,
                "signal_expiration_utc": ev_next_close,
                "risk_level": risk_lvl,
                "market_regime": obs_regime,
                "strategy_id": sid,
                "signal_origin": "HISTORICAL_PROFITABLE_CANDIDATE",
                "custom_status_code": custom_code,
                "custom_status_text": custom_txt,
            }
            ttl, body = render_bilingual_signal_notification(
                [sig_obj], open_positions=[], observed_at_utc=ev_bar_close, now_utc=dt_utc
            )
            receipts.append(
                wx.send_markdown(
                    ttl,
                    body,
                    category=wx_cat,
                    dedup_key=f"p13a_ev:{ev_id}",
                    metadata={
                        "event_type": ev_type,
                        "event_id": ev_id,
                        "strategy_id": sid,
                        "instrument": inst,
                        "reason": rsn,
                        "target_exposure_x": t_exp,
                    },
                    now_utc=dt_utc,
                )
            )

    return receipts


def dispatch_phase13b_immediate_alerts(
    cfg: AppConfig | None,
    p13b_status: dict[str, Any],
    *,
    notifier: ServerChanWeChatNotifier | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Immediately push bilingual WeChat alerts for genuine Phase 13B all-regime challenger events
    (LONG, SHORT, CLOSE, STOP_LOSS, TAKE_PROFIT) tagged as NEW_PHASE13B_CHALLENGER."""
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    emitted = list(p13b_status.get("newly_emitted_events") or [])
    if not emitted:
        return []

    wx = notifier or ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run)
    receipts: list[dict[str, Any]] = []
    strat_map = {str(s.get("strategy_id")): s for s in (p13b_status.get("strategies") or [])}

    for ev in emitted:
        ev_type = str(ev.get("event_type", "")).upper()
        ev_id = str(ev.get("event_id", ""))
        sid = str(ev.get("strategy_id", ""))
        payload = dict(ev.get("payload") or {})
        st_info = strat_map.get(sid) or {}
        latest_sig = st_info.get("latest_signal") or {}
        tf = str(st_info.get("native_timeframe") or payload.get("horizon") or "4h")
        ev_bar_close = ev.get("bar_close_utc") or payload.get("actual_exit_utc") or latest_sig.get("bar_close_utc") or dt_utc.isoformat()
        ev_next_close = ev.get("next_bar_close_utc") or latest_sig.get("next_bar_close_utc")
        obs_regime = str(payload.get("market_regime") or p13b_status.get("latest_det_regime") or "UNKNOWN").upper()
        if obs_regime not in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN"):
            obs_regime = "UNKNOWN"
        risk_lvl = (
            "EXTREME"
            if obs_regime == "UNKNOWN"
            else ("HIGH" if obs_regime == "HIGH_VOLATILITY" else ("MEDIUM" if obs_regime in ("BULL_TREND", "BEAR_TREND") else "LOW"))
        )

        if ev_type == "POSITION_CLOSED":
            exit_rsn = str(payload.get("exit_reason", "CLOSE"))
            settle_item = {
                "symbol": str(payload.get("symbol", "BTC")),
                "instrument": str(payload.get("instrument", f"{payload.get('symbol', 'BTC')}-USDT")),
                "side": str(payload.get("side", "LONG")),
                "strategy_id": sid,
                "signal_origin": str(payload.get("signal_origin") or "NEW_PHASE13B_CHALLENGER"),
                "horizon": tf,
                "entry_fill_price": payload.get("entry_fill_price"),
                "exit_price": payload.get("exit_price"),
                "exit_reason": exit_rsn,
                "actual_exit_utc": payload.get("actual_exit_utc") or ev_bar_close,
                "total_friction_usdt": payload.get("total_friction_usdt", 0.0),
                "net_pnl_usdt": payload.get("net_pnl_usdt", 0.0),
            }
            cat, ttl, body = render_bilingual_settlement_notification([settle_item], now_utc=dt_utc)
            receipts.append(
                wx.send_markdown(
                    ttl,
                    body,
                    category=cat,
                    dedup_key=f"p13b_ev:{ev_id}",
                    metadata={
                        "event_type": ev_type,
                        "event_id": ev_id,
                        "strategy_id": sid,
                        "signal_origin": "NEW_PHASE13B_CHALLENGER",
                        "exit_reason": exit_rsn,
                        "net_pnl_usdt": payload.get("net_pnl_usdt"),
                    },
                    now_utc=dt_utc,
                )
            )
        elif ev_type == "POSITION_OPENED":
            inst = str(payload.get("instrument", f"{payload.get('symbol', 'BTC')}-USDT"))
            side_act = str(payload.get("side", "LONG")).upper()
            explicit_open = "OPEN_SHORT" if side_act == "SHORT" else "OPEN_LONG"
            sev_13b = classify_notification_severity(
                channel="INDEPENDENT_STRATEGY_EVENT",
                action_or_event=explicit_open,
                strategy_id=sid,
            )
            sig_obj = {
                "channel": "INDEPENDENT_STRATEGY_EVENT",
                "notification_severity": sev_13b,
                "instrument": inst,
                "exchange": "OKX",
                "action": explicit_open,
                "observed_price": payload.get("entry_price"),
                "entry_reference": payload.get("entry_price"),
                "take_profit": payload.get("take_profit"),
                "stop_loss": payload.get("stop_loss"),
                "calibrated_directional_probability": None,
                "probability_tp_before_sl": None,
                "expected_net_return_after_costs": None,
                "prediction_horizon": tf,
                "signal_timestamp_utc": ev_bar_close,
                "signal_expiration_utc": ev_next_close,
                "risk_level": risk_lvl,
                "market_regime": obs_regime,
                "strategy_id": sid,
                "signal_origin": "NEW_PHASE13B_CHALLENGER",
                "custom_status_code": "NEW_ENTRY",
                "custom_status_text": "🆕 新开仓研究信号 / New Entry Signal",
            }
            ttl, body = render_bilingual_signal_notification(
                [sig_obj], open_positions=[], observed_at_utc=ev_bar_close, now_utc=dt_utc
            )
            receipts.append(
                wx.send_markdown(
                    ttl,
                    body,
                    category="research_signal",
                    dedup_key=f"p13b_ev:{ev_id}",
                    metadata={
                        "event_type": ev_type,
                        "event_id": ev_id,
                        "strategy_id": sid,
                        "signal_origin": "NEW_PHASE13B_CHALLENGER",
                        "instrument": inst,
                        "side": side_act,
                    },
                    now_utc=dt_utc,
                )
            )

    return receipts


def dispatch_phase14_leveraged_daily_summary(
    cfg: AppConfig | None = None,
    *,
    category: str = "phase14_leveraged_daily_report",
    slot_label: str | None = None,
    dedup_key: str | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Dispatch the SEPARATE Phase 14 10x leveraged perpetual research daily WeChat summary.

    Strictly separate from the standard 1x daily profitability summary (`scheduled_daily_report`).
    Reads live status from `artifacts/phase14/phase14_10x_live_status.json` and historical benchmark
    metadata from `CRYPTO_PHASE14_CAPITAL_200DAY_FEASIBILITY.json` / `CRYPTO_PHASE14_LEVERAGE_MARGIN_MATRIX.csv`.
    """
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    cst = _cst_now(dt_utc)

    p14_status: dict[str, Any] | None = None
    p14_path = cfg.artifacts_dir / "phase14" / "phase14_10x_live_status.json"
    if p14_path.is_file():
        try:
            p14_status = json.loads(p14_path.read_text(encoding="utf-8"))
        except Exception:
            p14_status = None

    hist_summary: dict[str, Any] = {}
    feas_path = cfg.artifacts_dir.parent / "CRYPTO_PHASE14_CAPITAL_200DAY_FEASIBILITY.json"
    if feas_path.is_file():
        try:
            fdoc = json.loads(feas_path.read_text(encoding="utf-8"))
            for row in fdoc.get("capital_tier_results") or []:
                if (
                    str(row.get("profile_id")) == "10X_10PCT_ISOLATED_EFF1.0X"
                    and abs(float(row.get("initial_equity_usdt", 0.0)) - 10_000.0) < 1.0
                ):
                    hist_summary["implied_capital_for_200day_usdt"] = (
                        row.get("implied_capital_for_200_day_cagr_y1_usdt")
                        or row.get("implied_capital_for_200_day_5y_avg_usdt")
                        or 736_630.0
                    )
                    break
            for crow in fdoc.get("cost_stress_tests") or []:
                if str(crow.get("profile")) == "10X_10PCT_ISOLATED_EFF1X" and abs(float(crow.get("cost_multiplier", 0.0)) - 1.0) < 1e-6:
                    hist_summary["primary_10x_10pct_cagr_pct"] = crow.get("cagr_pct", 9.91)
                    hist_summary["primary_10x_10pct_max_dd_pct"] = crow.get("max_dd_pct", 16.49)
                    break
        except Exception:
            pass
    mat_csv = cfg.artifacts_dir.parent / "CRYPTO_PHASE14_LEVERAGE_MARGIN_MATRIX.csv"
    if mat_csv.is_file():
        try:
            import pandas as pd

            mdf = pd.read_csv(mat_csv)
            sub = mdf[
                (mdf["strategy_id"] == "P14_KELTNER_VOLTARGET_4H")
                & (mdf["margin_mode"] == "ISOLATED")
                & (mdf["exchange_leverage_x"] == 10.0)
                & (mdf["margin_allocation_pct"] == 10.0)
            ]
            if not sub.empty:
                r0 = sub.iloc[0]
                hist_summary["primary_10x_10pct_cagr_pct"] = float(r0["full_cagr_pct"])
                hist_summary["primary_10x_10pct_max_dd_pct"] = float(r0["full_max_dd_pct"])
                hist_summary["primary_10x_10pct_oos_pnl_usdt"] = float(r0["oos_net_pnl_usdt"])
        except Exception:
            pass

    notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run, transport=transport)
    quota_before = notifier.get_quota_status(dt_utc)

    slots_cfg = sorted(notifier.scheduled_slots_cst) if notifier.scheduled_slots_cst else list(SCHEDULED_SLOTS_CST)
    now_mins_cst = cst.hour * 60 + cst.minute
    best_slot = min(
        slots_cfg,
        key=lambda sl: abs(now_mins_cst - (int(sl.split(":")[0]) * 60 + int(sl.split(":")[1]))),
    )
    if slot_label is None:
        slot_label = "08:00 早报 / Morning" if best_slot == "08:00" else ("20:00 晚报 / Evening" if best_slot == "20:00" else f"{best_slot} CST")
    if dedup_key is None:
        dedup_key = f"phase14_lev_daily:{cst.strftime('%Y-%m-%d')}:{best_slot}"

    title, body = render_bilingual_phase14_leveraged_daily_summary(
        phase14_live_status=p14_status,
        historical_summary=hist_summary or None,
        report_slot_label=slot_label,
        now_utc=dt_utc,
    )
    receipt = notifier.send_markdown(
        title,
        body,
        category=category,
        dedup_key=dedup_key,
        metadata={
            "report_type": "PHASE14_SEPARATE_LEVERAGED_RESEARCH_DAILY_SUMMARY",
            "portfolios_count": len((p14_status or {}).get("portfolios") or []),
            "ledger_integrity": ((p14_status or {}).get("ledger_integrity") or {}).get("status"),
            "telegram_delivery_disabled": True,
        },
        now_utc=dt_utc,
    )
    quota_after = notifier.get_quota_status(dt_utc)
    return {
        "channel": "WECHAT_SERVERCHAN",
        "separate_leveraged_summary": True,
        "telegram_delivery_disabled": True,
        "title_rendered": title,
        "body_rendered": body,
        "receipt": receipt,
        "quota_before": quota_before,
        "quota_after": quota_after,
    }


def dispatch_phase14b_separate_research_signals(
    cfg: AppConfig | None = None,
    p14b_status: dict[str, Any] | None = None,
    *,
    emit_no_action_verification: bool = False,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Phase 14C Req #9 — Publish Phase 14B paper signals strictly through a SEPARATE WeChat research channel
    (`category='phase14b_research_signal'`, dedup prefix `p14b_sep_res:`), NEVER mixing with primary recommendations.

    Records every dispatch immutably into `Phase14CValidationLedger.append_research_dispatch(...)` so post-publication
    bid/ask execution audits can trace every published Phase 14B signal independently.
    """
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe
    from crypto_assistant_v1.phase14c.prospective_validation import Phase14CValidationLedger

    p14b_dir = cfg.artifacts_dir / "phase14b"
    db_path = p14b_dir / "phase14b_paper_ledger.db"
    if not db_path.is_file():
        return []

    st_doc = p14b_status
    if st_doc is None and (p14b_dir / "phase14b_live_status.json").is_file():
        try:
            st_doc = json.loads((p14b_dir / "phase14b_live_status.json").read_text(encoding="utf-8"))
        except Exception:
            st_doc = None
    port_state_map = {str(p.get("portfolio_id")): p for p in ((st_doc or {}).get("portfolios") or [])}

    notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run, transport=transport)
    p14c_ledger = Phase14CValidationLedger(cfg.artifacts_dir / "phase14c", read_only=False)
    receipts: list[dict[str, Any]] = []

    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is None:
        return []
    try:
        rows = con.execute(
            "SELECT event_id, portfolio_id, strategy_id, event_type, bar_close_utc, recorded_at_utc, payload_json "
            "FROM p14b_paper_events WHERE event_type NOT IN ('PORTFOLIO_ACTIVATED', 'MISSED_SIGNAL') ORDER BY seq_id DESC LIMIT 20"
        ).fetchall()
    finally:
        con.close()

    existing_dispatches = {
        str(d.get("dispatch_id"))
        for d in p14c_ledger.list_research_dispatches()
        if d.get("delivered")
    }

    def _already_dispatched(dkey: str) -> bool:
        if dkey in existing_dispatches or any(x.startswith(f"{dkey}:") for x in existing_dispatches):
            return True
        try:
            if notifier._has_duplicate(dkey) is not None:
                return True
        except Exception:
            pass
        return False

    emitted_any_trade = False
    for ev_id, pid, sid, etype, bar_cl_iso, rec_iso, pjson in reversed(rows):
        et = str(etype)
        pl = json.loads(pjson or "{}")
        if pl.get("fill_classification") == "HISTORICAL_RECONSTRUCTION":
            continue
        # Only push recent events (<= 6h old) to prevent stale replay blasts
        rec_dt = datetime.fromisoformat(str(rec_iso).replace("Z", "+00:00"))
        if abs((dt_utc - rec_dt).total_seconds()) > 6.0 * 3600.0:
            continue
        dedup_k = f"p14b_sep_res:{ev_id}"
        # BLOCKING-B2 FIX: Skip already-delivered events BEFORE calling send_markdown or appending to immutable ledger!
        if _already_dispatched(dedup_k):
            emitted_any_trade = True
            continue
        sym = str(pl.get("symbol") or "BTC").upper()
        inst = f"{sym}-USDT"
        p_st = port_state_map.get(str(pid)) or {}
        lev_x = float(p_st.get("exchange_leverage_x") or 10.0)
        cap_marg_pct = float(p_st.get("margin_allocation_pct") or (20.0 if "20PCT" in str(pid) else 10.0))
        alloc_m_val = float(pl.get("allocated_margin_usdt")) if pl.get("allocated_margin_usdt") is not None else None
        cur_eq_val = float(p_st.get("wallet_balance_usdt") or 0.0) + float(p_st.get("allocated_margin_usdt") or 0.0)
        eq_ref = cur_eq_val if cur_eq_val > 0.0 else 10_000.0
        pos_marg_pct = round((alloc_m_val / eq_ref) * 100.0, 1) if (alloc_m_val is not None and alloc_m_val > 0.0) else 0.0
        eff_exp = float(p_st.get("effective_exposure_x") or 0.0)
        lbl_zh = "10x逐仓·20%保证金 OI+费率突破v2" if "20PCT" in str(pid) else "10x逐仓·10%保证金 OI+费率突破v2"
        lbl_en = "10x ISO / 20% Margin OI+Funding v2" if "20PCT" in str(pid) else "10x ISO / 10% Margin OI+Funding v2"

        obs_px = pl.get("entry_fill_price") or pl.get("exit_price")
        ref_close = pl.get("bar_close_reference_price") or obs_px
        e_rng = [round(float(ref_close) * 0.9975, 4), round(float(ref_close) * 1.0025, 4)] if (et in ("OPEN_LONG", "OPEN_SHORT") and ref_close) else None
        sig_exp = str(pl.get("signal_expiration_utc") or (datetime.fromisoformat(str(bar_cl_iso).replace("Z", "+00:00")) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ"))
        hard_s = pl.get("hard_stop")
        trail_s = pl.get("trail_stop")
        sl_zh = f"盘中4.5%硬灾难止损 {hard_s} + 4H收盘确认软止损 {trail_s}" if hard_s else "盘中4.5%硬灾难止损 + 1.8 ATR 4H收盘确认跟踪止损"
        sl_en = f"4.5% hard stop {hard_s} + 4H close-confirmed trail {trail_s}" if hard_s else "4.5% hard stop + 1.8 ATR 4H close-confirmed trail"
        ex_zh = "无固定止盈，采用 1.8 ATR 4H 收盘确认跟踪退出，最长持仓 60 根 4H K线（10天）"
        ex_en = "1.8 ATR 4H close-confirmed trailing exit, max hold 60x 4H bars (10d)"

        title, body = render_bilingual_phase14b_research_signal(
            portfolio_label_zh=lbl_zh,
            portfolio_label_en=lbl_en,
            instrument=inst,
            action="LONG" if et == "OPEN_LONG" else ("SHORT" if et == "OPEN_SHORT" else et),
            observed_price=float(obs_px) if obs_px is not None else None,
            entry_range=e_rng,
            stop_loss_text_zh=sl_zh,
            stop_loss_text_en=sl_en,
            exit_rule_zh=ex_zh,
            exit_rule_en=ex_en,
            signal_expiration_utc=sig_exp,
            exchange_leverage_x=lev_x,
            allocated_margin_usdt=alloc_m_val,
            allocated_margin_pct=pos_marg_pct,
            portfolio_margin_cap_pct=cap_marg_pct,
            effective_exposure_x=eff_exp,
            estimated_liq_price=float(pl.get("liq_price_est")) if pl.get("liq_price_est") is not None else None,
            observed_at_utc=rec_iso,
            now_utc=dt_utc,
        )
        rec = notifier.send_markdown(
            title,
            body,
            category="phase14b_research_signal",
            dedup_key=dedup_k,
            metadata={
                "separate_channel": "PHASE14B_SEPARATE_RESEARCH_CHANNEL",
                "mixed_with_primary_channel": False,
                "event_id": ev_id,
                "portfolio_id": pid,
                "strategy_id": sid,
                "instrument": inst,
                "action": et,
            },
            now_utc=dt_utc,
        )
        if rec.get("delivery_mode") != "SKIPPED_DUPLICATE":
            p14c_ledger.append_research_dispatch({
                "dispatch_id": dedup_k if rec.get("delivered") else f"{dedup_k}:attempt_{rec.get('receipt_id', '0')}",
                "channel": "PHASE14B_SEPARATE_RESEARCH_CHANNEL",
                "wechat_category": "phase14b_research_signal",
                "portfolio_id": str(pid),
                "strategy_id": str(sid),
                "instrument": inst,
                "action": "LONG" if et == "OPEN_LONG" else ("SHORT" if et == "OPEN_SHORT" else et),
                "bar_close_utc": str(bar_cl_iso),
                "signal_expiration_utc": sig_exp,
                "observed_price": float(obs_px) if obs_px is not None else None,
                "entry_range": e_rng,
                "stop_loss_rule": {"hard_stop": hard_s, "trail_stop": trail_s},
                "exit_rule_text": ex_en,
                "exchange_leverage_x": lev_x,
                "allocated_margin_usdt": alloc_m_val,
                "allocated_margin_pct": pos_marg_pct,
                "effective_exposure_x": eff_exp,
                "estimated_liq_price": pl.get("liq_price_est"),
                "delivery_mode": rec.get("delivery_mode", "UNKNOWN"),
                "delivered": bool(rec.get("delivered")),
                "wechat_pushid": rec.get("pushid"),
                "published_at_utc": rec.get("sent_at_utc") or dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "payload": {"title": title, "event_id": ev_id, "portfolio_margin_cap_pct": cap_marg_pct, "fill_classification": pl.get("fill_classification")},
            })
            if rec.get("delivered"):
                existing_dispatches.add(dedup_k)
        receipts.append({"event_id": ev_id, "portfolio_id": pid, "channel": "PHASE14B_SEPARATE_RESEARCH_CHANNEL", "receipt": rec})
        emitted_any_trade = True

    # Optional verified NO_ACTION channel acceptance status push (when no active trade signal fired on latest closed bar!)
    if emit_no_action_verification and not emitted_any_trade and port_state_map:
        p0 = port_state_map.get("P14B_LIVE_OI_FUND_CLOSECONF_10X_20PCT") or next(iter(port_state_map.values()))
        last_bar_iso = str(p0.get("last_bar_close_utc") or dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))
        dedup_na = f"p14b_sep_res:NO_ACTION:{last_bar_iso}"
        if not _already_dispatched(dedup_na):
            next_exp_iso = (datetime.fromisoformat(last_bar_iso.replace("Z", "+00:00")) + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
            # Fetch latest observed BTC mark price read-only (zero fabrication!)
            obs_btc = None
            ms_db = cfg.data_dir / "phase9" / "microstructure_stream.db"
            if ms_db.is_file():
                con_m = _open_sqlite_readonly_wal_safe(ms_db)
                if con_m is not None:
                    try:
                        rr = con_m.execute("SELECT mark_price FROM funding_and_basis_snapshots WHERE symbol='BTC' ORDER BY id DESC LIMIT 1").fetchone()
                        if rr and rr[0] is not None:
                            obs_btc = float(rr[0])
                    finally:
                        con_m.close()

            title_na, body_na = render_bilingual_phase14b_research_signal(
                portfolio_label_zh="10x逐仓·20% & 10%保证金 OI+费率突破v2（独立研究频道校验）",
                portfolio_label_en="10x ISO 20% & 10% Margin OI+Funding v2 (Separate Channel Verification)",
                instrument="BTC-USDT",
                action="NO_ACTION",
                observed_price=obs_btc,
                entry_range=None,
                stop_loss_text_zh="开仓后触发盘中 4.5% 硬灾难止损 + 1.8 ATR 4H 收盘确认跟踪止损",
                stop_loss_text_en="4.5% intrabar hard catastrophe stop + 1.8 ATR 4H close-confirmed trailing stop on entry",
                exit_rule_zh="无固定止盈目标，按 1.8 ATR 4H 收盘确认跟踪止盈止损，最长持仓 60 根 4H K线（10天）",
                exit_rule_en="Defined trailing exit: 1.8 ATR 4H close-confirmed trail, max hold 60x 4H bars (10d)",
                signal_expiration_utc=next_exp_iso,
                exchange_leverage_x=10.0,
                allocated_margin_usdt=0.0,
                allocated_margin_pct=0.0,
                portfolio_margin_cap_pct=20.0,
                effective_exposure_x=0.0,
                estimated_liq_price=None,
                observed_at_utc=last_bar_iso,
                now_utc=dt_utc,
            )
            rec_na = notifier.send_markdown(
                title_na,
                body_na,
                category="phase14b_research_signal",
                dedup_key=dedup_na,
                metadata={
                    "separate_channel": "PHASE14B_SEPARATE_RESEARCH_CHANNEL",
                    "mixed_with_primary_channel": False,
                    "action": "NO_ACTION",
                    "bar_close_utc": last_bar_iso,
                    "portfolios": list(port_state_map.keys()),
                },
                now_utc=dt_utc,
            )
            if rec_na.get("delivery_mode") != "SKIPPED_DUPLICATE":
                p14c_ledger.append_research_dispatch({
                    "dispatch_id": dedup_na if rec_na.get("delivered") else f"{dedup_na}:attempt_{rec_na.get('receipt_id', '0')}",
                    "channel": "PHASE14B_SEPARATE_RESEARCH_CHANNEL",
                    "wechat_category": "phase14b_research_signal",
                    "portfolio_id": str(p0.get("portfolio_id")),
                    "strategy_id": str(p0.get("strategy_id")),
                    "instrument": "BTC-USDT",
                    "action": "NO_ACTION",
                    "bar_close_utc": last_bar_iso,
                    "signal_expiration_utc": next_exp_iso,
                    "observed_price": obs_btc,
                    "entry_range": None,
                    "stop_loss_rule": {"hard_stop_pct": 0.045, "soft_atr_mult": 1.8},
                    "exit_rule_text": "1.8 ATR 4H close-confirmed trailing exit, max hold 60x 4H bars (10d)",
                    "exchange_leverage_x": 10.0,
                    "allocated_margin_usdt": 0.0,
                    "allocated_margin_pct": 0.0,
                    "effective_exposure_x": 0.0,
                    "estimated_liq_price": None,
                    "delivery_mode": rec_na.get("delivery_mode", "UNKNOWN"),
                    "delivered": bool(rec_na.get("delivered")),
                    "wechat_pushid": rec_na.get("pushid"),
                    "published_at_utc": rec_na.get("sent_at_utc") or dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "payload": {"title": title_na, "channel_verification": True, "bar_close_utc": last_bar_iso},
                })
            receipts.append({"event_id": dedup_na, "portfolio_id": str(p0.get("portfolio_id")), "channel": "PHASE14B_SEPARATE_RESEARCH_CHANNEL", "title_rendered": title_na, "body_rendered": body_na, "receipt": rec_na})

    return receipts


def dispatch_phase14c_prospective_daily_report(
    cfg: AppConfig | None = None,
    *,
    category: str = "phase14c_prospective_daily_report",
    slot_label: str | None = None,
    dedup_key: str | None = None,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Phase 14C Req #10 — Dispatch SEPARATE daily prospective validation report covering realized/unrealized PnL,
    win rate, drawdown, fees, funding, liquidations, matched benchmarks, and cumulative forward sample size."""
    assert_safety_contract()
    cfg = cfg or load_config()
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    cst = _cst_now(dt_utc)

    p14c_st: dict[str, Any] | None = None
    p14c_p = cfg.artifacts_dir / "phase14c" / "phase14c_live_status.json"
    if p14c_p.is_file():
        try:
            p14c_st = json.loads(p14c_p.read_text(encoding="utf-8"))
        except Exception:
            p14c_st = None

    notifier = ServerChanWeChatNotifier.from_config(cfg, dry_run=dry_run, transport=transport)
    quota_before = notifier.get_quota_status(dt_utc)
    slots_cfg = sorted(notifier.scheduled_slots_cst) if notifier.scheduled_slots_cst else list(SCHEDULED_SLOTS_CST)
    now_mins = cst.hour * 60 + cst.minute
    best_slot = min(slots_cfg, key=lambda sl: abs(now_mins - (int(sl.split(":")[0]) * 60 + int(sl.split(":")[1]))))
    if slot_label is None:
        slot_label = "08:00 早报 / Morning" if best_slot == "08:00" else ("20:00 晚报 / Evening" if best_slot == "20:00" else f"{best_slot} CST")
    if dedup_key is None:
        dedup_key = f"p14c_prosp_daily:{cst.strftime('%Y-%m-%d')}:{best_slot}"

    title, body = render_bilingual_phase14c_prospective_daily_report(
        phase14c_live_status=p14c_st,
        report_slot_label=slot_label,
        now_utc=dt_utc,
    )
    receipt = notifier.send_markdown(
        title,
        body,
        category=category,
        dedup_key=dedup_key,
        metadata={
            "report_type": "PHASE14C_SEPARATE_PROSPECTIVE_DAILY_VALIDATION_REPORT",
            "mixed_with_primary_channel": False,
            "telegram_delivery_disabled": True,
        },
        now_utc=dt_utc,
    )
    return {
        "channel": "WECHAT_SERVERCHAN",
        "separate_prospective_report": True,
        "telegram_delivery_disabled": True,
        "title_rendered": title,
        "body_rendered": body,
        "receipt": receipt,
        "quota_before": quota_before,
        "quota_after": notifier.get_quota_status(dt_utc),
    }
