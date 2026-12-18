"""Critical Data Quality Controls: timestamps, sessions, cache/stale quote rejection, cross-source verification."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .safety import MODULE_ROOT, assert_isolated_write_path, atomic_write_json, redact_secrets

UTC = timezone.utc
CST = ZoneInfo("Asia/Shanghai")
US_EASTERN = ZoneInfo("America/New_York")

US_MARKET_HOLIDAYS: frozenset[str] = frozenset(
    {
        "2025-01-01", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26",
        "2025-06-19", "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
        "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
        "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
        "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
        "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    }
)
US_EARLY_CLOSE_DATES: frozenset[str] = frozenset({"2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"})

_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def utc_now() -> datetime:
    return datetime.now(UTC)


def format_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_beijing(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(CST).strftime("%Y-%m-%d %H:%M CST")


def parse_to_utc(raw: Any) -> datetime | None:
    """Strictly parse explicit timestamp strings/epoch seconds/ms to UTC; return None if ambiguous/missing."""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.astimezone(UTC) if raw.tzinfo is not None else None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val <= 0:
            return None
        if val > 1e11:
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=UTC)
    s = str(raw).strip()
    if not s:
        return None
    if s.isdigit():
        return parse_to_utc(int(s))
    # ISO-8601 with explicit offset or Z
    if s.endswith("Z"):
        s_iso = s[:-1] + "+00:00"
    else:
        s_iso = s
    try:
        dt = datetime.fromisoformat(s_iso)
        if dt.tzinfo is None:
            return None  # Reject naive timestamps without explicit timezone
        return dt.astimezone(UTC)
    except ValueError:
        pass
    # RFC-2822 (RSS pubDate)
    try:
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            return None
        return dt.astimezone(UTC)
    except Exception:
        return None


def classify_market_session(now_utc: datetime | None = None, profile: str = "US_EQUITY") -> dict[str, Any]:
    """Identify market session accurately in US Eastern time."""
    dt_u = (now_utc or utc_now()).astimezone(UTC)
    if profile == "CRYPTO_24_7":
        return {"session": "CRYPTO_24_7_OPEN", "is_active": True, "observed_at_utc": format_utc(dt_u)}

    dt_et = dt_u.astimezone(US_EASTERN)
    date_et = dt_et.strftime("%Y-%m-%d")
    wd = dt_et.weekday()
    mins = dt_et.hour * 60 + dt_et.minute

    if profile == "FUTURES_GLOBEX":
        # CME Globex: Sun 18:00 ET -> Fri 17:00 ET with daily 17:00-18:00 ET maintenance halt
        if (wd == 5) or (wd == 4 and mins >= 17 * 60) or (wd == 6 and mins < 18 * 60):
            sess, active = "FUTURES_WEEKEND_CLOSED", False
        elif 17 * 60 <= mins < 18 * 60:
            sess, active = "FUTURES_DAILY_MAINTENANCE", False
        else:
            sess, active = "FUTURES_GLOBEX_OPEN", True
        return {
            "session": sess,
            "is_active": active,
            "observed_at_utc": format_utc(dt_u),
            "observed_at_et": dt_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }

    is_early = (date_et in US_EARLY_CLOSE_DATES) and (date_et not in US_MARKET_HOLIDAYS)
    reg_close = 13 * 60 if is_early else 16 * 60
    ext_close = 17 * 60 if is_early else 20 * 60

    if date_et in US_MARKET_HOLIDAYS:
        sess, active = "US_HOLIDAY_CLOSED", False
    elif wd >= 5 or (wd == 4 and mins >= ext_close) or (wd == 0 and mins < 4 * 60):
        sess, active = "WEEKEND_CLOSED", False
    elif 4 * 60 <= mins < 9 * 60 + 30:
        sess, active = "PRE_MARKET_EXTENDED", True
    elif 9 * 60 + 30 <= mins < reg_close:
        sess, active = "REGULAR_TRADING", True
    elif reg_close <= mins < ext_close:
        sess, active = "AFTER_HOURS_EXTENDED", True
    else:
        sess, active = "WEEKDAY_OVERNIGHT_CLOSED", False

    return {
        "session": sess,
        "is_active": active,
        "observed_at_utc": format_utc(dt_u),
        "observed_at_et": dt_et.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


def last_completed_us_trading_date(dt_et: datetime) -> datetime.date:
    """Return the most recent calendar date prior to dt_et.date() that was a US equity trading day."""
    cur = dt_et.date() - timedelta(days=1)
    for _ in range(10):
        if cur.weekday() < 5 and cur.strftime("%Y-%m-%d") not in US_MARKET_HOLIDAYS:
            return cur
        cur -= timedelta(days=1)
    return cur


def _parse_gmt_offset_tz(sign_str: str, hours_str: str, mins_str: str | None = None) -> timezone:
    sign = -1 if sign_str in ("-", "−") else 1
    hh = int(hours_str)
    mm = int(mins_str) if mins_str else 0
    return timezone(timedelta(minutes=sign * (hh * 60 + mm)))


def parse_and_validate_tradingview_markdown(
    symbol_key: str,
    markdown: str,
    retrieved_at_utc: datetime,
    firecrawl_metadata: dict[str, Any] | None = None,
    session_profile: str = "US_EQUITY",
    max_active_quote_age_seconds: float = 1800.0,
    max_cache_age_seconds: float = 60.0,
) -> dict[str, Any]:
    """Deterministically parse TradingView markdown and reject stale/cached/ambiguous quotes.

    Handles the exact stale-snapshot pathologies observed in /tmp/market-*.txt:
    - Rejects Firecrawl server-cache hits older than max_cache_age_seconds.
    - Rejects anchor dates older than the last completed US trading day (e.g. Dec 16 on Dec 18 for NVDA).
    - Resolves time-only timestamps ('Last update at 06:52 GMT-5' / '19:02 GMT-5') WITHOUT assuming
      retrieval date when HH:MM exceeds current local-offset time (assigning prior day and rejecting as stale,
      eliminating both look-ahead bias and stale-cache false positives).
    - Rejects session contradictions (e.g. 'Post-market' or 'Overnight via BOATS 02:03' during active Pre-market).
    - Flags delayed feeds ('10 min delayed' / 'DUSD') explicitly.
    """
    retr_u = retrieved_at_utc.astimezone(UTC)
    meta = firecrawl_metadata or {}
    cache_state = str(meta.get("cacheState") or "unknown").lower()
    cached_at_raw = meta.get("cachedAt")
    cached_at_dt = parse_to_utc(cached_at_raw) if cached_at_raw else None
    cache_age_sec = (retr_u - cached_at_dt).total_seconds() if cached_at_dt else None

    sess_info = classify_market_session(retr_u, profile=session_profile)
    live_session = sess_info["session"]

    if cache_state == "hit" and (cache_age_sec is None or cache_age_sec < 0 or cache_age_sec > max_cache_age_seconds):
        return {
            "symbol": symbol_key,
            "valid_current_quote": False,
            "rejection_reason": f"FIRECRAWL_SERVER_CACHE_HIT(age_s={cache_age_sec})",
            "cache_state": cache_state,
            "cached_at_utc": format_utc(cached_at_dt) if cached_at_dt else None,
            "retrieved_at_utc": format_utc(retr_u),
            "market_quote_at_utc": None,
            "market_session": live_session,
        }

    is_delayed = bool(re.search(r"\b(\d+\s*min\s*delayed|[0-9,.]+DUSD)\b", markdown, re.IGNORECASE))

    # Extract page-reported session badge
    page_session = "REGULAR_OR_OPEN"
    if re.search(r"Pre-market", markdown, re.IGNORECASE):
        page_session = "PRE_MARKET_EXTENDED"
    elif re.search(r"Post-market", markdown, re.IGNORECASE):
        page_session = "AFTER_HOURS_EXTENDED"
    elif re.search(r"Overnight", markdown, re.IGNORECASE):
        page_session = "WEEKDAY_OVERNIGHT_CLOSED"

    # Extract all price lines: e.g. '42.56USD', '27,401.25USD', '137.77RUSD'
    prices: list[float] = []
    for m_px in re.finditer(r"(?m)^([0-9][0-9,]*\.[0-9]+)[RD]?USD\s*$", markdown):
        prices.append(float(m_px.group(1).replace(",", "")))

    # 1. Explicit dated update: 'Last update at/on Dec 17, 20:00 GMT-5'
    dated_matches = list(
        re.finditer(
            r"Last update (?:at|on)\s+([A-Za-z]{3})\s+(\d{1,2}),\s*(\d{1,2}):(\d{2})\s*GMT([+\-−])(\d{1,2})(?::(\d{2}))?",
            markdown,
        )
    )
    anchor_dt_u: datetime | None = None
    anchor_date_local = None
    if dated_matches:
        dm = dated_matches[0]
        mon = _MONTH_MAP.get(dm.group(1).lower())
        day = int(dm.group(2))
        hh, mm = int(dm.group(3)), int(dm.group(4))
        tz_off = _parse_gmt_offset_tz(dm.group(5), dm.group(6), dm.group(7))
        retr_loc = retr_u.astimezone(tz_off)
        yr = retr_loc.year
        cand = datetime(yr, mon, day, hh, mm, tzinfo=tz_off)
        if cand > retr_loc + timedelta(days=2):
            cand = datetime(yr - 1, mon, day, hh, mm, tzinfo=tz_off)
        anchor_dt_u = cand.astimezone(UTC)
        anchor_date_local = cand.date()

    # 2. Intraday / extended-hours time-only update:
    # 'Last update at 04:22 GMT-5' or 'As of today at 01:47 GMT-5'
    time_only_matches = list(
        re.finditer(
            r"(?:Last update at|As of today at)\s+(\d{1,2}):(\d{2})\s*GMT([+\-−])(\d{1,2})(?::(\d{2}))?",
            markdown,
        )
    )
    intraday_dt_u: datetime | None = None
    if time_only_matches:
        tm = time_only_matches[-1]
        hh, mm = int(tm.group(1)), int(tm.group(2))
        tz_off = _parse_gmt_offset_tz(tm.group(3), tm.group(4), tm.group(5))
        retr_loc = retr_u.astimezone(tz_off)
        cand_today = datetime(retr_loc.year, retr_loc.month, retr_loc.day, hh, mm, tzinfo=tz_off)
        # CRITICAL LOOK-AHEAD & CACHE GUARD:
        # If time-only HH:MM is in the future relative to retrieval time (+90s tolerance),
        # it CANNOT be today's quote — it is a cached snapshot from a previous day!
        if cand_today > retr_loc + timedelta(seconds=90):
            cand_today -= timedelta(days=1)
        intraday_dt_u = cand_today.astimezone(UTC)

    effective_quote_dt = intraday_dt_u or anchor_dt_u
    if effective_quote_dt is None or not prices:
        return {
            "symbol": symbol_key,
            "valid_current_quote": False,
            "rejection_reason": "TIMESTAMP_OR_PRICE_MISSING",
            "cache_state": cache_state,
            "retrieved_at_utc": format_utc(retr_u),
            "market_quote_at_utc": None,
            "market_session": live_session,
        }

    # Check future timestamp (look-ahead guard)
    quote_age_sec = (retr_u - effective_quote_dt).total_seconds()
    if quote_age_sec < 0:
        return {
            "symbol": symbol_key,
            "valid_current_quote": False,
            "rejection_reason": f"FUTURE_QUOTE_TIMESTAMP_REJECTED({quote_age_sec:.1f}s)",
            "cache_state": cache_state,
            "retrieved_at_utc": format_utc(retr_u),
            "market_quote_at_utc": format_utc(effective_quote_dt),
            "market_session": live_session,
        }

    # Validate anchor trading date for US equities during pre-market/overnight:
    # e.g., on Friday Dec 18 pre-market, regular close anchor MUST be >= Dec 17 (rejects Dec 16 NVDA cache!)
    if session_profile == "US_EQUITY" and anchor_date_local is not None:
        retr_et = retr_u.astimezone(US_EASTERN)
        min_expected_anchor = last_completed_us_trading_date(retr_et)
        if anchor_date_local < min_expected_anchor:
            return {
                "symbol": symbol_key,
                "valid_current_quote": False,
                "rejection_reason": f"STALE_ANCHOR_DATE({anchor_date_local}<{min_expected_anchor})",
                "cache_state": cache_state,
                "retrieved_at_utc": format_utc(retr_u),
                "market_quote_at_utc": format_utc(effective_quote_dt),
                "market_session": live_session,
                "page_reported_session": page_session,
            }

    # Validate session consistency and intraday freshness when market is active
    if sess_info["is_active"]:
        if session_profile == "US_EQUITY" and live_session == "PRE_MARKET_EXTENDED":
            if page_session in ("AFTER_HOURS_EXTENDED", "WEEKDAY_OVERNIGHT_CLOSED"):
                return {
                    "symbol": symbol_key,
                    "valid_current_quote": False,
                    "rejection_reason": f"STALE_SESSION_MISMATCH(page={page_session},live={live_session})",
                    "cache_state": cache_state,
                    "retrieved_at_utc": format_utc(retr_u),
                    "market_quote_at_utc": format_utc(effective_quote_dt),
                    "market_session": live_session,
                    "page_reported_session": page_session,
                }
        if quote_age_sec > max_active_quote_age_seconds:
            return {
                "symbol": symbol_key,
                "valid_current_quote": False,
                "rejection_reason": f"STALE_ACTIVE_QUOTE(age_s={quote_age_sec:.0f}>{max_active_quote_age_seconds:.0f})",
                "cache_state": cache_state,
                "retrieved_at_utc": format_utc(retr_u),
                "market_quote_at_utc": format_utc(effective_quote_dt),
                "quote_age_seconds": round(quote_age_sec, 1),
                "market_session": live_session,
                "page_reported_session": page_session,
            }

    # Price selection: on TradingView extended-hours pages, prices[0]/prices[1] are regular/close price,
    # and the trailing distinct price (when intraday_dt_u is present and len(prices) >= 3) is extended-hours price.
    regular_price = prices[0]
    reported=classify_market_session(effective_quote_dt,profile=session_profile)
    expected="REGULAR_OR_OPEN" if live_session=="REGULAR_TRADING" else live_session
    if (is_delayed or not sess_info["is_active"] or reported["session"]!=live_session or
            (session_profile=="US_EQUITY" and (page_session!=expected or
             (live_session.endswith("EXTENDED") and (intraday_dt_u is None or len(prices)<3))))):
        return dict(symbol=symbol_key, valid_current_quote=False, rejection_reason="STALE_SESSION_MISMATCH",
                    market_session=live_session,market_quote_at_utc=format_utc(effective_quote_dt),retrieved_at_utc=format_utc(retr_u))
    extended_price = prices[2] if (intraday_dt_u is not None and len(prices) >= 3 and page_session != "REGULAR_OR_OPEN") else None
    active_price = extended_price if extended_price is not None else regular_price

    return {
        "symbol": symbol_key,
        "valid_current_quote": True,
        "rejection_reason": None,
        "price": active_price,
        "regular_close_price": regular_price,
        "extended_session_price": extended_price,
        "is_delayed_feed": is_delayed,
        "cache_state": cache_state,
        "cached_at_utc": format_utc(cached_at_dt) if cached_at_dt else None,
        "market_quote_at_utc": format_utc(effective_quote_dt),
        "retrieved_at_utc": format_utc(retr_u),
        "quote_age_seconds": round(max(0.0, quote_age_sec), 1),
        "market_session": live_session,
        "page_reported_session": page_session,
    }


def compute_article_fingerprint(title: str) -> str:
    cleaned = _NON_ALNUM.sub(" ", (title or "").lower()).strip()
    tokens = [t for t in cleaned.split() if len(t) > 2][:14]
    return " ".join(tokens)


def validate_event_timestamp_and_freshness(
    published_raw: Any,
    retrieved_at_utc: datetime,
    max_age_seconds: float,
    clock_skew_tolerance_seconds: float = 60.0,
) -> dict[str, Any]:
    """Never substitute retrieval time for missing/ambiguous publication time."""
    retr_u = retrieved_at_utc.astimezone(UTC)
    pub_dt = parse_to_utc(published_raw)
    if pub_dt is None:
        return {
            "timestamp_valid": False,
            "fresh": False,
            "status": "REJECTED_MISSING_OR_AMBIGUOUS_TIMESTAMP",
            "published_at_utc": None,
            "retrieved_at_utc": format_utc(retr_u),
            "age_seconds": None,
        }
    age_s = (retr_u - pub_dt).total_seconds()
    if age_s < 0:
        return {
            "timestamp_valid": False,
            "fresh": False,
            "status": "REJECTED_FUTURE_LOOKAHEAD_TIMESTAMP",
            "published_at_utc": format_utc(pub_dt),
            "retrieved_at_utc": format_utc(retr_u),
            "age_seconds": round(age_s, 1),
        }
    is_fresh = age_s <= max_age_seconds
    return {
        "timestamp_valid": True,
        "fresh": is_fresh,
        "status": "FRESH" if is_fresh else "STALE_REJECTED",
        "published_at_utc": format_utc(pub_dt),
        "retrieved_at_utc": format_utc(retr_u),
        "age_seconds": round(max(0.0, age_s), 1),
    }


def save_raw_evidence(source_id: str, raw_payload: dict[str, Any], retrieved_at_utc: datetime) -> str:
    """Persist raw evidence separately from normalized records and return relative evidence path."""
    day_str = retrieved_at_utc.astimezone(UTC).strftime("%Y%m%d")
    ts_str = retrieved_at_utc.astimezone(UTC).strftime("%H%M%SZ")
    sanitized_str = redact_secrets(json.dumps(raw_payload, sort_keys=True, ensure_ascii=False))
    digest12 = hashlib.sha256(sanitized_str.encode("utf-8")).hexdigest()[:12]
    rel_path = Path("data") / "raw_evidence" / day_str / f"{source_id}_{ts_str}_{digest12}.json"
    full_path = assert_isolated_write_path(MODULE_ROOT / rel_path)
    atomic_write_json(full_path, json.loads(sanitized_str))
    return rel_path.as_posix()
