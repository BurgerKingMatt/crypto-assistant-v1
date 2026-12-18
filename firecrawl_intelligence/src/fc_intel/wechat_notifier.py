"""Isolated ServerChan WeChat notifier for verified material market intelligence events."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from .quality import CST, format_utc, parse_to_utc, utc_now
from .safety import MODULE_ROOT, assert_isolated_write_path, assert_safety_contract, redact_secrets

DEFAULT_KEY_PATH = Path.home() / ".config" / "crypto-assistant" / "serverchan.key"


def _resolve_serverchan_endpoint(sendkey: str) -> tuple[str, str]:
    key = sendkey.strip()
    m3 = re.match(r"^(?i:sctp)(\d+)t", key)
    if m3:
        uid = m3.group(1)
        return (
            f"https://{uid}.push.ft07.com/send/{key}.send",
            f"https://{uid}.push.ft07.com/send/[REDACTED_KEY].send",
        )
    return (
        f"https://sctapi.ftqq.com/{key}.send",
        "https://sctapi.ftqq.com/[REDACTED_KEY].send",
    )


def format_concise_chinese_intel_message(event: dict[str, Any]) -> tuple[str, str]:
    """Render concise Chinese market intelligence alert strictly per Section 8 format."""
    sev = event.get("risk_severity", "HIGH")
    sev_zh = "极高风险" if sev == "CRITICAL" else ("高风险" if sev == "HIGH" else "重要提示")
    title = f"【市场情报｜{sev_zh}】"

    assets = " / ".join((event.get("affected_assets") or ["BTC", "ETH"])[:4])
    dir_zh = event.get("interpretation_zh") or "中性"
    pub_dt = parse_to_utc(event.get("published_at_utc"))
    if pub_dt is None:
        raise ValueError("MISSING_PUBLICATION")
    bj_hm = pub_dt.astimezone(CST).strftime("%Y-%m-%d %H:%M")

    basis = "官方来源" if event.get("is_official_primary_source") else (
        f"多源交叉验证（{event.get('source_name')}等）"
        if event.get("cross_source_verified")
        else str(event.get("source_name") or "公开来源")
    )
    headline = str(event.get("title") or "").strip()[:88]

    lines = [
        title,
        f"影响：{assets}",
        f"方向：{dir_zh}",
        f"事件：{headline}",
        f"时间：北京时间 {bj_hm}",
        f"依据：{basis}",
        "状态：研究参考，非交易指令",
    ]
    return title, "\n".join(lines)


class IsolatedIntelWeChatNotifier:
    """Persistent deduplicated WeChat sender isolated from trading signal notification databases."""

    def __init__(
        self,
        db_path: Path | None = None,
        key_file: Path | None = None,
        max_daily_alerts: int = 12,
    ) -> None:
        assert_safety_contract()
        self.db_path = assert_isolated_write_path(
            db_path or (MODULE_ROOT / "data" / "state" / "firecrawl_wechat_receipts.db")
        )
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.db_path.with_suffix(".lock")
        self.key_file = key_file or DEFAULT_KEY_PATH
        self.max_daily_alerts = max_daily_alerts
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS intel_wechat_receipts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedup_key TEXT NOT NULL UNIQUE,
                    event_id TEXT NOT NULL,
                    day_cst TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body_sha256 TEXT NOT NULL,
                    delivery_mode TEXT NOT NULL,
                    delivered INTEGER NOT NULL,
                    http_status INTEGER,
                    api_code INTEGER,
                    pushid TEXT,
                    endpoint_redacted TEXT,
                    sent_at_utc TEXT NOT NULL,
                    error_redacted TEXT
                );
                """
            )
            con.commit()
        finally:
            con.close()

    def _read_sendkey(self) -> str | None:
        env_k = os.environ.get("SERVERCHAN_SENDKEY", "").strip()
        if env_k:
            return env_k
        if self.key_file and self.key_file.is_file():
            val = self.key_file.read_text(encoding="utf-8").strip()
            return val or None
        return None

    def dispatch_event(
        self,
        event: dict[str, Any],
        *,
        dry_run: bool = False,
        controlled_test: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> dict[str, Any]:
        """Send only verified, fresh, non-duplicate material intelligence (or 1 explicit controlled acceptance test)."""
        if event.get("prompt_injection_detected"):
            return {"status": "BLOCKED_PROMPT_INJECTION", "delivered": False}
        assert_safety_contract()
        if controlled_test:
            title="【市场情报｜通道验收】"
            body="一次性通道测试。仅核验去重与服务端回执，无市场事件或交易建议。PAPER_RESEARCH_ONLY"
            event={"event_id":"FC_CHANNEL_ACCEPTANCE_V2"}
            dedup_seed=event["event_id"]
        else:
            published=parse_to_utc(event.get("published_at_utc"))
            if not published or not 0<=(utc_now()-published).total_seconds()<=7200:
                return {"status":"BLOCKED_UNVERIFIED_TIMESTAMP","delivered":False}
            if (event.get("cross_source_verified") is not True or event.get("risk_severity") not in ("HIGH","CRITICAL")
                    or event.get("calendar_schedule_snapshot") or event.get("is_duplicate")
                    or not set(event.get("affected_assets",[])) & {"BTC","ETH","SOL"}):
                return {"status":"SKIPPED_LOW_MATERIALITY_OR_UNVERIFIED","delivered":False}
            title,body=format_concise_chinese_intel_message(event)
            body+="\nPAPER_RESEARCH_ONLY"
            dedup_seed="LIVE|"+str(event.get("topic") or event["event_id"])+"|"+published.date().isoformat()
        dedup_key = hashlib.sha256(dedup_seed.encode("utf-8")).hexdigest()[:28]
        body_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        now_dt = utc_now()
        now_iso = format_utc(now_dt)
        day_cst = now_dt.astimezone(CST).strftime("%Y-%m-%d")

        lock_fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        try:
            con = self._connect()
            try:
                dup = con.execute(
                    "SELECT pushid, sent_at_utc, delivered FROM intel_wechat_receipts WHERE dedup_key = ?",
                    (dedup_key,),
                ).fetchone()
                if dup:
                    return {
                        "status": "SKIPPED_DUPLICATE",
                        "delivered": False,
                        "confirmed":bool(dup[2]),
                        "prior_sent_at_utc": dup[1],
                    }

                sent_today = con.execute(
                    "SELECT COUNT(*) FROM intel_wechat_receipts WHERE day_cst = ?",
                    (day_cst,),
                ).fetchone()[0]
                if int(sent_today) >= self.max_daily_alerts:
                    return {"status": "SKIPPED_DAILY_BUDGET_REACHED", "delivered": False, "sent_today": int(sent_today)}

                sendkey = self._read_sendkey()
                if dry_run or not sendkey:
                    mode = "DRY_RUN" if dry_run else "NO_KEY_FALLBACK"
                    return {"status": mode, "delivered": False, "title": title, "body_preview": body}

                real_url, red_url = _resolve_serverchan_endpoint(sendkey)
                # Reserve before sending. An interrupted attempt remains uncertain and must not replay.
                con.execute("""INSERT INTO intel_wechat_receipts
                    (dedup_key,event_id,day_cst,title,body_sha256,delivery_mode,delivered,sent_at_utc)
                    VALUES (?,?,?,?,?,'PENDING_CONFIRMATION',0,?)""",
                    (dedup_key,event["event_id"],day_cst,title,body_sha,now_iso))
                con.commit()
                client_kwargs: dict[str, Any] = {"timeout": 15.0,"trust_env":False}
                proxy=os.environ.get("HTTPS_PROXY")
                if transport is None and proxy and re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]+/?",proxy):
                    client_kwargs["proxy"]=proxy
                if transport is not None:
                    client_kwargs["transport"] = transport
                try:
                    with httpx.Client(**client_kwargs) as client:
                        resp = client.post(real_url, data={"title": title, "desp": body})
                    http_code = resp.status_code
                    rj = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else json.loads(resp.text)
                    api_code = int(rj.get("code", -1))
                    pushid = str((rj.get("data") or {}).get("pushid") or "") or None
                    ok = (http_code == 200 and api_code == 0 and pushid is not None)
                    err_s = None if ok else redact_secrets(str(rj.get("message") or f"HTTP_{http_code}"), (sendkey,))[:200]
                except Exception as exc:
                    http_code, api_code, pushid, ok = None, None, None, False
                    err_s = redact_secrets(f"{type(exc).__name__}: {exc}", (sendkey,))[:200]

                now_iso=format_utc(utc_now())
                con.execute("""UPDATE intel_wechat_receipts SET delivery_mode='SERVERCHAN_LIVE',
                    delivered=?,http_status=?,api_code=?,pushid=?,endpoint_redacted=?,sent_at_utc=?,error_redacted=?
                    WHERE dedup_key=? AND delivery_mode='PENDING_CONFIRMATION'""",
                    (int(ok),http_code,api_code,pushid,red_url,now_iso,err_s,dedup_key))
                con.commit()
                return {
                    "status": "DELIVERED" if ok else "FAILED",
                    "delivered": ok,
                    "http_status": http_code,
                    "api_code": api_code,
                    "pushid":pushid if transport is not None else None, "receipt_present":bool(pushid),
                    "endpoint_redacted": red_url,
                    "sent_at_utc": now_iso,
                    "title": title,
                    "body_rendered": body,
                    "error": err_s,
                }
            finally:
                con.close()
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
