"""Registry-driven collectors for Crypto (A), Macroeconomic (B), and Cross-Market (C) intelligence."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any

import feedparser
import httpx

from .firecrawl_runner import FirecrawlBudgetAndStateStore, FirecrawlRunner
from .quality import (
    classify_market_session,
    compute_article_fingerprint,
    format_utc,
    parse_and_validate_tradingview_markdown,
    parse_to_utc,
    save_raw_evidence,
    utc_now,
    validate_event_timestamp_and_freshness,
)
from .safety import redact_secrets, sanitize_untrusted_scraped_text


def _build_http_client(cfg: dict[str, Any]) -> httpx.Client:
    rt = cfg.get("runtime", {})
    proxy_cfg = rt.get("proxy", {})
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or proxy_cfg.get("https_proxy")
    timeout_s = float(rt.get("budgets", {}).get("http_timeout_seconds", 15.0))
    kwargs: dict[str, Any] = {
        "timeout": timeout_s,
        "follow_redirects": True,
        "headers": {
            "User-Agent": "CRYPTO_ASSISTANT_FIRECRAWL_INTEL/1.0 (Quantitative Research; contact: research@local)",
            "Accept": "application/json,application/xml,text/xml,text/html,*/*",
        },
    }
    if proxy_url:
        kwargs["proxy"] = proxy_url
    return httpx.Client(**kwargs)


def _extract_rss_entry_timestamp(entry: Any) -> Any:
    for attr in ("published", "updated", "pubDate"):
        v = entry.get(attr) if isinstance(entry, dict) else getattr(entry, attr, None)
        if v:
            return v
    for attr in ("published_parsed", "updated_parsed"):
        tp = entry.get(attr) if isinstance(entry, dict) else getattr(entry, attr, None)
        if tp:
            try:
                return datetime(*tp[:6], tzinfo=timezone.utc)
            except Exception:
                pass
    return None


class MultiDomainCollector:
    """Collects official APIs/RSS first and uses Firecrawl selectively for webpage extraction."""

    def __init__(
        self,
        cfg: dict[str, Any],
        store: FirecrawlBudgetAndStateStore,
        fc_runner: FirecrawlRunner,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.fc = fc_runner
        self.fresh_cfg = cfg.get("freshness_thresholds_seconds", {})
        self.budgets = cfg.get("runtime", {}).get("budgets", {})

    def _max_age_for_source(self, tier: str, category: str) -> float:
        if tier == "TIER1_OFFICIAL" or category in ("fed_policy", "regulatory", "macro_cpi_employment", "macro_pce_rates", "economic_calendar", "etf_flows"):
            return float(self.fresh_cfg.get("official_announcement_max_age", 172800.0))
        return float(self.fresh_cfg.get("standard_news_max_age", 43200.0))

    def _normalize_raw_item(
        self,
        *,
        source: dict[str, Any],
        title: str,
        summary: str,
        url: str,
        published_raw: Any,
        retrieved_dt: datetime,
        raw_evidence_rel: str,
        extraction_engine: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        san_title = sanitize_untrusted_scraped_text(title, max_chars=300)
        san_sum = sanitize_untrusted_scraped_text(summary, max_chars=1200)
        clean_title = san_title["clean_text"]
        if not clean_title:
            return None, "EMPTY_TITLE"

        max_age_s = self._max_age_for_source(source.get("tier", ""), source.get("category", ""))
        ts_check = validate_event_timestamp_and_freshness(
            published_raw=published_raw,
            retrieved_at_utc=retrieved_dt,
            max_age_seconds=max_age_s,
            clock_skew_tolerance_seconds=float(self.fresh_cfg.get("future_clock_skew_tolerance", 60.0)),
        )
        fp = compute_article_fingerprint(clean_title)
        dedup_seed = f"{source['id']}|{url}|{clean_title[:120]}"
        dedup_key = hashlib.sha256(dedup_seed.encode("utf-8")).hexdigest()[:24]

        pub_iso = ts_check["published_at_utc"]
        retr_iso = ts_check["retrieved_at_utc"]

        is_dup = False
        first_seen = retr_iso
        if ts_check["timestamp_valid"] and pub_iso:
            is_dup, first_seen = self.store.register_or_check_article_duplicate(
                dedup_key=dedup_key,
                title_fingerprint=fp,
                source_id=source["id"],
                url=url,
                published_at_utc=pub_iso,
                seen_at_utc=retr_iso,
            )

        rec = {
            "event_id": f"fci_{dedup_key[:16]}",
            "dedup_key": dedup_key,
            "title_fingerprint": fp,
            "source_id": source["id"],
            "source_name": source["name"],
            "source_tier": source["tier"],
            "base_category": source["category"],
            "default_assets": list(source.get("default_assets", ["BTC", "ETH", "SOL"])),
            "extraction_engine": extraction_engine,
            "title": clean_title,
            "summary": san_sum["clean_text"],
            "evidence_url": url,
            "source_published_at_utc": pub_iso,
            "retrieved_at_utc": retr_iso,
            "first_seen_at_utc": first_seen,
            "age_seconds": ts_check["age_seconds"],
            "timestamp_valid": ts_check["timestamp_valid"],
            "is_fresh": ts_check["fresh"],
            "freshness_status": ts_check["status"],
            "is_duplicate": is_dup,
            "prompt_injection_detected": bool(san_title["injection_detected"] or san_sum["injection_detected"]),
            "prompt_injection_rules": sorted(set(san_title["matched_rules"] + san_sum["matched_rules"])),
            "raw_evidence_path": raw_evidence_rel,
        }
        return rec, None if (ts_check["timestamp_valid"] and ts_check["fresh"]) else ts_check["status"]

    def collect_event_source(self, source: dict[str, Any], client: httpx.Client, force: bool = False) -> dict[str, Any]:
        sid = source["id"]
        min_int = float(source.get("min_interval_seconds", 280.0))
        if not force:
            can_run, reason = self.store.can_poll_source(sid, min_int)
            if not can_run:
                return {"source_id": sid, "status": "SKIPPED_RATE_LIMIT", "reason": reason, "records": [], "rejected": []}

        method = source["method"]
        retr_dt = utc_now()
        records: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []

        try:
            if method == "okx_rest_plus_firecrawl_fallback":
                r = client.get(source["url"], params={"page": "1"})
                if r.status_code == 200 and r.json().get("code") == "0":
                    body = r.json()
                    details = (body.get("data") or [{}])[0].get("details") or []
                    ev_rel = save_raw_evidence(sid, {"api_url": source["url"], "items": details[:15]}, retr_dt)
                    for it in details[:12]:
                        rec, rej = self._normalize_raw_item(
                            source=source,
                            title=str(it.get("title") or ""),
                            summary=str(it.get("annType") or ""),
                            url=str(it.get("url") or source["fallback_url"]),
                            published_raw=it.get("pTime"),
                            retrieved_dt=retr_dt,
                            raw_evidence_rel=ev_rel,
                            extraction_engine="okx_official_rest",
                        )
                        if rec:
                            (records if not rej else rejected).append(rec)
                elif source.get("fallback_url"):
                    fc_res = self.fc.scrape_url(sid, source["fallback_url"], max_age_ms=0)
                    if not fc_res.get("ok"):
                        raise RuntimeError(fc_res.get("error", "OKX_FALLBACK_FAILED"))
                    ev_rel = save_raw_evidence(sid, {"url": source["fallback_url"], "scrape_id": fc_res.get("scrape_id"), "metadata": fc_res.get("metadata"), "markdown_head": fc_res["markdown"][:3000]}, fc_res["retrieved_dt"])
                    # Without explicit per-item UTC timestamp on index markdown, reject time-sensitive promotion
                    rec, _ = self._normalize_raw_item(
                        source=source,
                        title="OKX Announcements Webpage Snapshot",
                        summary=fc_res["markdown"][:500],
                        url=source["fallback_url"],
                        published_raw=fc_res.get("metadata", {}).get("publishedTime"),
                        retrieved_dt=fc_res["retrieved_dt"],
                        raw_evidence_rel=ev_rel,
                        extraction_engine="firecrawl_cli",
                    )
                    if rec:
                        (records if rec["is_fresh"] else rejected).append(rec)

            elif method == "binance_cms_or_firecrawl":
                used_cms = False
                try:
                    r = client.get(source["url"])
                    if r.status_code == 200:
                        b = r.json()
                        catalogs = (b.get("data") or {}).get("catalogs") or []
                        articles = []
                        for cat in catalogs:
                            for art in (cat.get("articles") or [])[:6]:
                                articles.append((cat.get("catalogName", ""), art))
                        if articles:
                            used_cms = True
                            ev_rel = save_raw_evidence(sid, {"api_url": source["url"], "count": len(articles), "sample": [a[1] for a in articles[:10]]}, retr_dt)
                            for cat_name, art in articles[:12]:
                                code = art.get("code") or ""
                                a_url = f"https://www.binance.com/en/support/announcement/{code}" if code else source["fallback_url"]
                                rec, rej = self._normalize_raw_item(
                                    source=source,
                                    title=str(art.get("title") or ""),
                                    summary=str(cat_name),
                                    url=a_url,
                                    published_raw=art.get("releaseDate"),
                                    retrieved_dt=retr_dt,
                                    raw_evidence_rel=ev_rel,
                                    extraction_engine="binance_official_cms",
                                )
                                if rec:
                                    (records if not rej else rejected).append(rec)
                except Exception:
                    used_cms = False

                if not used_cms and source.get("fallback_url"):
                    fc_res = self.fc.scrape_url(sid, source["fallback_url"], max_age_ms=0)
                    if not fc_res.get("ok"):
                        raise RuntimeError(fc_res.get("error", "BINANCE_FIRECRAWL_FAILED"))
                    ev_rel = save_raw_evidence(sid, {"url": source["fallback_url"], "scrape_id": fc_res.get("scrape_id"), "metadata": fc_res.get("metadata"), "markdown_head": fc_res["markdown"][:3000]}, fc_res["retrieved_dt"])
                    for m_dt in re.finditer(r"\[([^\]]{12,160})\]\((https://www\.binance\.com/[^)]+)\)\s*(?:202\d-\d{2}-\d{2})?", fc_res["markdown"]):
                        title_s, link_s = m_dt.group(1), m_dt.group(2)
                        d_m = re.search(r"(202\d-\d{2}-\d{2})", m_dt.group(0))
                        pub_r = f"{d_m.group(1)}T00:00:00Z" if d_m else None
                        rec, rej = self._normalize_raw_item(
                            source=source,
                            title=title_s,
                            summary="Binance Announcement (Firecrawl Webpage Extraction)",
                            url=link_s,
                            published_raw=pub_r,
                            retrieved_dt=fc_res["retrieved_dt"],
                            raw_evidence_rel=ev_rel,
                            extraction_engine="firecrawl_cli",
                        )
                        if rec:
                            (records if not rej else rejected).append(rec)

            elif method == "json_api" and sid == "defillama_security_hacks":
                r = client.get(source["url"])
                r.raise_for_status()
                hacks = r.json()
                recent = sorted([h for h in hacks if isinstance(h, dict) and h.get("date")], key=lambda x: x["date"], reverse=True)[:12]
                ev_rel = save_raw_evidence(sid, {"url": source["url"], "recent": recent}, retr_dt)
                for h in recent:
                    amt_m = round(float(h.get("amount") or 0.0) / 1e6, 2)
                    title_s = f"Security Incident: {h.get('name', 'Protocol')} ({h.get('classification', 'Exploit')}, ${amt_m}M)"
                    rec, rej = self._normalize_raw_item(
                        source=source,
                        title=title_s,
                        summary=f"Target={h.get('targetType')} Chain={h.get('chain')} Technique={h.get('technique')}",
                        url=str(h.get("source") or source["url"]),
                        published_raw=h.get("date"),
                        retrieved_dt=retr_dt,
                        raw_evidence_rel=ev_rel,
                        extraction_engine="defillama_rest",
                    )
                    if rec:
                        (records if not rej else rejected).append(rec)

            elif method == "rss":
                r = client.get(source["url"])
                r.raise_for_status()
                parsed = feedparser.parse(r.text)
                entries = list(parsed.entries or [])[:15]
                ev_rel = save_raw_evidence(
                    sid,
                    {
                        "url": source["url"],
                        "status_code": r.status_code,
                        "entries_count": len(entries),
                        "entries_preview": [{"title": getattr(e, "title", ""), "link": getattr(e, "link", ""), "published": str(_extract_rss_entry_timestamp(e) or "")} for e in entries[:10]],
                    },
                    retr_dt,
                )
                for e in entries:
                    rec, rej = self._normalize_raw_item(
                        source=source,
                        title=str(getattr(e, "title", "") or ""),
                        summary=str(getattr(e, "summary", "") or "")[:900],
                        url=str(getattr(e, "link", "") or source["url"]),
                        published_raw=_extract_rss_entry_timestamp(e),
                        retrieved_dt=retr_dt,
                        raw_evidence_rel=ev_rel,
                        extraction_engine="official_rss",
                    )
                    if rec:
                        (records if not rej else rejected).append(rec)

            elif method == "firecrawl_calendar":
                max_age_ms = int(self.fresh_cfg.get("firecrawl_calendar_max_age_ms", 900000))
                fc_res = self.fc.scrape_url(sid, source["url"], max_age_ms=max_age_ms)
                if not fc_res.get("ok"):
                    raise RuntimeError(fc_res.get("error", "CALENDAR_FIRECRAWL_FAILED"))
                md = fc_res["markdown"]
                ev_rel = save_raw_evidence(
                    sid,
                    {"url": source["url"], "scrape_id": fc_res.get("scrape_id"), "cache_state": fc_res.get("cache_state"), "metadata": fc_res.get("metadata"), "markdown_excerpt": md[:4000]},
                    fc_res["retrieved_dt"],
                )
                # Extract explicit 'Last Update: Month DD, YYYY' from Federal Reserve page if present
                m_upd = re.search(r"Last Update:\s*([A-Za-z]+\s+\d{1,2},\s*\d{4})", md, re.IGNORECASE)
                pub_dt_cal = None
                if m_upd:
                    try:
                        pub_dt_cal = datetime.strptime(m_upd.group(1), "%B %d, %Y").replace(tzinfo=timezone.utc)
                    except Exception:
                        pub_dt_cal = None
                meetings = re.findall(r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:[-–]\d{1,2})?\*?", md)
                summary_s = f"Official Fed FOMC schedule verified via Firecrawl ({len(meetings)} meeting window markers extracted)."
                if pub_dt_cal:
                    rec, rej = self._normalize_raw_item(
                        source=source,
                        title=f"Federal Reserve Official FOMC Calendar ({m_upd.group(1)})",
                        summary=summary_s,
                        url=source["url"],
                        published_raw=pub_dt_cal,
                        retrieved_dt=fc_res["retrieved_dt"],
                        raw_evidence_rel=ev_rel,
                        extraction_engine="firecrawl_cli",
                    )
                    if rec:
                        # Official structural calendar remains valid reference context even when updated >48h ago
                        rec["calendar_schedule_snapshot"] = True
                        (records if rec["timestamp_valid"] else rejected).append(rec)

            elif method == "etf_flows_hybrid":
                etf_summary: dict[str, Any] = {}
                for tk in source.get("etf_tickers", ["IBIT", "FBTC", "ETHA"]):
                    q = self._fetch_yahoo_quote_single(client, tk, tk, "US_EQUITY")
                    if q.get("valid_current_quote"):
                        etf_summary[tk] = {
                            "price": q["price"],
                            "change_pct": q.get("change_pct"),
                            "volume": q.get("volume"),
                            "market_quote_at_utc": q["market_quote_at_utc"],
                        }
                farside_url = (source.get("urls") or {}).get("btc_farside")
                fc_meta: dict[str, Any] = {}
                if farside_url:
                    fc_res = self.fc.scrape_url(sid, farside_url, max_age_ms=int(self.fresh_cfg.get("firecrawl_calendar_max_age_ms", 900000)))
                    if fc_res.get("ok"):
                        fc_meta = {
                            "farside_scrape_id": fc_res.get("scrape_id"),
                            "farside_cache_state": fc_res.get("cache_state"),
                            "markdown_excerpt": fc_res["markdown"][:2500],
                        }
                ev_rel = save_raw_evidence(sid, {"etf_quotes": etf_summary, "firecrawl_farside": fc_meta}, retr_dt)
                latest_etf_ts = max((v["market_quote_at_utc"] for v in etf_summary.values() if v.get("market_quote_at_utc")), default=None)
                if etf_summary and latest_etf_ts:
                    parts = [f"{k}={v['price']} ({v.get('change_pct', 0.0):+.2f}%)" for k, v in etf_summary.items() if v.get("change_pct") is not None]
                    rec, rej = self._normalize_raw_item(
                        source=source,
                        title="Spot BTC & ETH ETF Market Flow Proxy Snapshot (" + ", ".join(parts[:4]) + ")",
                        summary=f"Verified ETF quotes: {json.dumps(etf_summary)}" + (" + Farside Firecrawl table scraped" if fc_meta else ""),
                        url=farside_url or "https://query1.finance.yahoo.com",
                        published_raw=latest_etf_ts,
                        retrieved_dt=retr_dt,
                        raw_evidence_rel=ev_rel,
                        extraction_engine="firecrawl_plus_yahoo_etf" if fc_meta else "yahoo_etf_api",
                    )
                    if rec:
                        (records if not rej else rejected).append(rec)

            self.store.record_source_outcome(
                sid,
                ok=True,
                backoff_base=float(self.budgets.get("backoff_base_seconds", 60.0)),
                backoff_max=float(self.budgets.get("backoff_max_seconds", 1800.0)),
            )
            return {"source_id": sid, "status": "OK", "records": records, "rejected": rejected}
        except Exception as exc:
            err = redact_secrets(f"{type(exc).__name__}: {exc}")[:300]
            self.store.record_source_outcome(
                sid,
                ok=False,
                backoff_base=float(self.budgets.get("backoff_base_seconds", 60.0)),
                backoff_max=float(self.budgets.get("backoff_max_seconds", 1800.0)),
                error_text=err,
            )
            return {"source_id": sid, "status": "ERROR", "error": err, "records": [], "rejected": []}

    def _fetch_yahoo_quote_single(
        self,
        client: httpx.Client,
        key: str,
        yahoo_sym: str,
        session_profile: str,
    ) -> dict[str, Any]:
        retr_dt = utc_now()
        sess = classify_market_session(retr_dt, profile=session_profile)
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}"
        r = client.get(url, params={"interval": "5m", "range": "2d", "includePrePost": "true"})
        if r.status_code != 200:
            return {
                "symbol": key,
                "yahoo_symbol": yahoo_sym,
                "valid_current_quote": False,
                "rejection_reason": f"HTTP_{r.status_code}",
                "retrieved_at_utc": format_utc(retr_dt),
                "market_quote_at_utc": None,
                "market_session": sess["session"],
                "source": "yahoo_v8_chart",
            }
        data = r.json()
        res_list = (data.get("chart") or {}).get("result") or []
        if not res_list:
            return {
                "symbol": key,
                "yahoo_symbol": yahoo_sym,
                "valid_current_quote": False,
                "rejection_reason": "EMPTY_CHART_RESULT",
                "retrieved_at_utc": format_utc(retr_dt),
                "market_quote_at_utc": None,
                "market_session": sess["session"],
                "source": "yahoo_v8_chart",
            }
        meta = res_list[0].get("meta") or {}
        timestamps = res_list[0].get("timestamp") or []
        closes = (((res_list[0].get("indicators") or {}).get("quote") or [{}])[0].get("close")) or []
        volumes = (((res_list[0].get("indicators") or {}).get("quote") or [{}])[0].get("volume")) or []

        # Pick most recent non-null bar (including pre/post market bars!) or meta regularMarketTime
        last_bar_ts = None
        last_bar_px = None
        last_vol = 0
        for ts_v, px_v, vol_v in zip(reversed(timestamps), reversed(closes), reversed(volumes)):
            if px_v is not None and ts_v is not None:
                last_bar_ts = int(ts_v)
                last_bar_px = float(px_v)
                last_vol = int(vol_v or 0)
                break

        reg_ts = meta.get("regularMarketTime")
        reg_px = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")

        if last_bar_ts and reg_ts and int(last_bar_ts) >= int(reg_ts):
            q_dt = parse_to_utc(last_bar_ts)
            px = last_bar_px
        else:
            q_dt = parse_to_utc(reg_ts)
            px = float(reg_px) if reg_px is not None else last_bar_px

        if q_dt is None or px is None:
            return {
                "symbol": key,
                "yahoo_symbol": yahoo_sym,
                "valid_current_quote": False,
                "rejection_reason": "MISSING_QUOTE_TIMESTAMP_OR_PRICE",
                "retrieved_at_utc": format_utc(retr_dt),
                "market_quote_at_utc": None,
                "market_session": sess["session"],
                "source": "yahoo_v8_chart",
            }

        age_s = (retr_dt - q_dt).total_seconds()
        if age_s < -60.0:
            return {
                "symbol": key,
                "yahoo_symbol": yahoo_sym,
                "valid_current_quote": False,
                "rejection_reason": f"FUTURE_QUOTE_TIMESTAMP({age_s:.1f}s)",
                "retrieved_at_utc": format_utc(retr_dt),
                "market_quote_at_utc": format_utc(q_dt),
                "market_session": sess["session"],
                "source": "yahoo_v8_chart",
            }

        max_active_age = float(self.fresh_cfg.get("active_market_quote_max_age", 1800.0))
        # During closed session, mark explicitly as PRIOR_CLOSE_REFERENCE rather than current active quote!
        is_current = True
        note = "CONTEMPORANEOUS_ACTIVE_QUOTE"
        if sess["is_active"] and age_s > max_active_age:
            is_current = False
            note = f"STALE_DURING_ACTIVE_SESSION(age_s={age_s:.0f})"
        elif not sess["is_active"]:
            note = "MARKET_CLOSED_LAST_SESSION_REFERENCE"

        chg_pct = round(((px - float(prev_close)) / float(prev_close)) * 100.0, 3) if prev_close else None
        return {
            "symbol": key,
            "yahoo_symbol": yahoo_sym,
            "valid_current_quote": is_current,
            "quote_status": note,
            "rejection_reason": None if is_current else note,
            "price": round(px, 4),
            "previous_close": round(float(prev_close), 4) if prev_close else None,
            "change_pct": chg_pct,
            "volume": last_vol,
            "market_quote_at_utc": format_utc(q_dt),
            "retrieved_at_utc": format_utc(retr_dt),
            "quote_age_seconds": round(max(0.0, age_s), 1),
            "market_session": sess["session"],
            "is_active_session": sess["is_active"],
            "source": "yahoo_v8_chart",
        }

    def collect_cross_market_context(
        self,
        client: httpx.Client,
        enable_firecrawl_verification: bool = True,
    ) -> dict[str, Any]:
        """Collect all 12 cross-market instruments via public API + bounded Firecrawl --max-age 0 webpage checks."""
        instruments = (self.cfg.get("sources", {}).get("cross_market", {}) or {}).get("instruments", [])
        retr_dt = utc_now()
        quotes: dict[str, Any] = {}
        firecrawl_checks: dict[str, Any] = {}
        raw_bundle: dict[str, Any] = {"collected_at_utc": format_utc(retr_dt), "yahoo": {}, "firecrawl_tradingview": {}}

        for inst in instruments:
            key = inst["key"]
            try:
                q = self._fetch_yahoo_quote_single(client, key, inst["yahoo_symbol"], inst.get("session_profile", "US_EQUITY"))
                q["label"] = inst["label"]
                quotes[key] = q
                raw_bundle["yahoo"][key] = q
            except Exception as exc:
                quotes[key] = {
                    "symbol": key,
                    "label": inst["label"],
                    "valid_current_quote": False,
                    "rejection_reason": redact_secrets(f"{type(exc).__name__}: {exc}")[:200],
                    "retrieved_at_utc": format_utc(retr_dt),
                    "market_quote_at_utc": None,
                }

        # Bounded Firecrawl TradingView verification (--max-age 0 bypasses 48h server cache!)
        if enable_firecrawl_verification:
            priority_insts = [
                i for i in instruments
                if i.get("firecrawl_priority") and i.get("tradingview_url")
            ][:3]
            max_workers = min(int(self.budgets.get("max_concurrency", 2)), max(1, len(priority_insts)))
            max_age_ms = int(self.fresh_cfg.get("firecrawl_realtime_max_age_ms", 0))

            def _scrape_tv(inst_item: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
                k = inst_item["key"]
                res = self.fc.scrape_url(f"tv_{k.lower()}", inst_item["tradingview_url"], max_age_ms=max_age_ms)
                if not res.get("ok"):
                    return k, {"ok": False, "error": res.get("error")}, {"valid_current_quote": False, "rejection_reason": res.get("error")}
                parsed_tv = parse_and_validate_tradingview_markdown(
                    symbol_key=k,
                    markdown=res["markdown"],
                    retrieved_at_utc=res["retrieved_dt"],
                    firecrawl_metadata=res.get("metadata"),
                    session_profile=inst_item.get("session_profile", "US_EQUITY"),
                    max_active_quote_age_seconds=float(self.fresh_cfg.get("active_market_quote_max_age", 1800.0)),
                )
                parsed_tv["scrape_id"] = res.get("scrape_id")
                parsed_tv["credits_used"] = res.get("credits_used")
                return k, {"scrape_id": res.get("scrape_id"), "metadata": res.get("metadata"), "markdown_head": res["markdown"][:1800]}, parsed_tv

            if priority_insts:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futs = [pool.submit(_scrape_tv, it) for it in priority_insts]
                    for fut in as_completed(futs):
                        k, raw_tv, parsed_tv = fut.result()
                        raw_bundle["firecrawl_tradingview"][k] = raw_tv
                        firecrawl_checks[k] = parsed_tv
                        # Cross-verify price divergence if both Yahoo and Firecrawl TV have fresh quotes!
                        yq = quotes.get(k)
                        if yq and yq.get("valid_current_quote") and parsed_tv.get("valid_current_quote"):
                            y_px = float(yq["price"])
                            tv_px = float(parsed_tv["price"])
                            diff_bps = round(abs(tv_px - y_px) / max(y_px, 1e-9) * 10000.0, 1)
                            yq["firecrawl_cross_verified"] = diff_bps <= 150.0
                            yq["firecrawl_tv_price"] = tv_px
                            yq["firecrawl_tv_quote_at_utc"] = parsed_tv["market_quote_at_utc"]
                            yq["cross_source_divergence_bps"] = diff_bps
                        elif yq and (not yq.get("valid_current_quote")) and parsed_tv.get("valid_current_quote") and not parsed_tv.get("is_delayed_feed"):
                            # Promote verified fresh pre-market Firecrawl quote when Yahoo lacks pre-market tick
                            yq.update(
                                {
                                    "valid_current_quote": True,
                                    "quote_status": "VERIFIED_FIRECRAWL_EXTENDED_QUOTE",
                                    "rejection_reason": None,
                                    "price": parsed_tv["price"],
                                    "market_quote_at_utc": parsed_tv["market_quote_at_utc"],
                                    "quote_age_seconds": parsed_tv["quote_age_seconds"],
                                    "source": "firecrawl_tradingview_verified",
                                }
                            )

        ev_rel = save_raw_evidence("cross_market_context", raw_bundle, retr_dt)
        return {
            "collected_at_utc": format_utc(retr_dt),
            "raw_evidence_path": ev_rel,
            "quotes": quotes,
            "firecrawl_tradingview_checks": firecrawl_checks,
        }
