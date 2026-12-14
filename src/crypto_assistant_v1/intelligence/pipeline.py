"""Phase 2 intelligence pipeline: deduplication, old-vs-new classification, lag-safe macro tables."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, format_utc, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.intelligence.gemini_review import review_intelligence_with_gemini
from crypto_assistant_v1.intelligence.sources import (
    FRED_SERIES_CONFIG,
    RSS_FEEDS_CONFIG,
    YAHOO_SYMBOLS_CONFIG,
    ExternalIntelligenceFetcher,
)
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Source-specific freshness thresholds (in hours) reflecting actual publication cadences:
# - High-frequency crypto media RSS must publish fresh verified articles within 12h (collector <= 2h).
# - Official Fed/BLS/SEC feeds and security hack registries are event-driven (longer item window, collector <= 2h).
# - US daily equities/ETFs account for 3-day holiday weekends (<= 96h from last regular US close).
# - FRED daily H.15 series include next-business-day release lags + weekends (<= 144h).
# - FRED monthly macro releases follow monthly calendar cadence (<= 65 days = 1560h).
SOURCE_FRESHNESS_THRESHOLDS_HOURS: dict[str, dict[str, float]] = {
    "crypto_news_rss": {"breaking_hours": 6.0, "max_item_age_hours": 12.0, "max_fetch_age_hours": 2.0},
    "official_rss": {"breaking_hours": 24.0, "max_item_age_hours": 168.0, "max_fetch_age_hours": 2.0},
    "security_registry": {"breaking_hours": 24.0, "max_item_age_hours": 72.0, "max_fetch_age_hours": 2.0},
    "yahoo_daily": {"max_obs_age_hours": 96.0, "max_fetch_age_hours": 6.0},
    "fred_daily": {"max_obs_age_hours": 144.0, "max_fetch_age_hours": 6.0},
    "fred_monthly": {"max_obs_age_hours": 1560.0, "max_fetch_age_hours": 24.0},
    "report_sentiment": {"max_report_age_hours": 2.0},
}

OFFICIAL_RSS_FEED_IDS: frozenset[str] = frozenset({"fed_monetary", "fed_all", "bls_latest", "sec_press"})
CRYPTO_NEWS_RSS_FEED_IDS: frozenset[str] = frozenset({"coindesk", "cointelegraph", "theblock"})


def _source_threshold_profile(feed_id: str) -> tuple[str, dict[str, float]]:
    if feed_id in CRYPTO_NEWS_RSS_FEED_IDS:
        return "crypto_news_rss", SOURCE_FRESHNESS_THRESHOLDS_HOURS["crypto_news_rss"]
    if feed_id in OFFICIAL_RSS_FEED_IDS:
        return "official_rss", SOURCE_FRESHNESS_THRESHOLDS_HOURS["official_rss"]
    if feed_id == "defillama_hacks":
        return "security_registry", SOURCE_FRESHNESS_THRESHOLDS_HOURS["security_registry"]
    return "crypto_news_rss", SOURCE_FRESHNESS_THRESHOLDS_HOURS["crypto_news_rss"]


def _atomic_write_json_file(path: Path, payload: Any) -> None:
    import os
    import tempfile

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


def normalize_title_fingerprint(title: str) -> str:
    """Canonical alphanumeric fingerprint for cross-source syndicated duplicate detection."""
    cleaned = _NON_ALNUM.sub(" ", title.lower()).strip()
    tokens = [t for t in cleaned.split() if len(t) > 2][:12]
    return " ".join(tokens)


def classify_event_category(base_category: str, title: str, summary: str) -> str:
    """Classify news event into one of the 7 Phase 2 external intelligence domains."""
    txt = f"{title} {summary}".lower()
    if any(k in txt for k in ("fomc", "federal reserve", "powell", "interest rate", "fed funds", "monetary policy")):
        return "fed_policy"
    if any(k in txt for k in ("cpi", "ppi", "nonfarm", "payroll", "unemployment", "inflation", "gdp", "pce")):
        return "macro_releases"
    if any(k in txt for k in ("spot etf", "bitcoin etf", "ethereum etf", "ibit", "fbtc", "etha", "etf inflow", "etf outflow")):
        return "crypto_etf_flows"
    if any(k in txt for k in ("nasdaq", "semiconductor", "nvidia", "sox", "chip", "risk-off", "s&p 500")):
        return "equities_semis_risk"
    if any(k in txt for k in ("treasury yield", "dollar index", "dxy", "10-year yield", "bond yield")):
        return "usd_treasury"
    if any(k in txt for k in ("sec ", "cftc", "regulation", "regulatory", "exchange", "binance", "okx", "coinbase", "license")):
        return "regulatory_exchange"
    if any(k in txt for k in ("hack", "exploit", "security incident", "breach", "drained", "institutional", "microstrategy", "blackrock")):
        return "security_institutional"
    return base_category


def classify_freshness(
    published_at_utc: str | None,
    reference_utc: datetime,
    breaking_hours: float = 6.0,
    recent_hours: float = 48.0,
    feed_id: str | None = None,
) -> tuple[str, float | None, bool]:
    """Distinguish newly published information from old news and guard against future timestamps.

    When `feed_id` is provided, applies source-specific thresholds from `SOURCE_FRESHNESS_THRESHOLDS_HOURS`.
    """
    if feed_id is not None:
        _, prof = _source_threshold_profile(feed_id)
        breaking_hours = float(prof.get("breaking_hours", breaking_hours))
        recent_hours = float(prof.get("max_item_age_hours", recent_hours))
    if not published_at_utc:
        return "UNVERIFIED_TIMESTAMP", None, False
    pub_dt = to_utc(published_at_utc)
    age_hours = (reference_utc - pub_dt).total_seconds() / 3600.0
    if age_hours < -0.5:
        # Reject suspicious future publication timestamps (look-ahead / bad clock guard)
        return "FUTURE_TIMESTAMP_REJECTED", round(age_hours, 2), False
    if age_hours <= breaking_hours:
        return "BREAKING_NEW", round(max(0.0, age_hours), 2), True
    if age_hours <= recent_hours:
        return "RECENT_NEW", round(age_hours, 2), True
    return "STALE_OLD", round(age_hours, 2), True


def deduplicate_and_stamp_events(
    raw_events: list[dict[str, Any]],
    seen_index_path: Path,
    reference_utc: datetime | None = None,
    use_source_specific_thresholds: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deduplicate syndicated news, track immutable first_seen_at_utc, and classify novelty."""
    ref_utc = reference_utc or utc_now()
    ref_iso = format_utc(ref_utc)
    seen_index: dict[str, str] = {}
    if seen_index_path.exists():
        try:
            seen_index = json.loads(seen_index_path.read_text(encoding="utf-8"))
        except Exception:
            seen_index = {}

    deduped: list[dict[str, Any]] = []
    batch_fingerprints: set[str] = set()
    duplicates_removed = 0
    unverified_ts_count = 0

    for item in raw_events:
        title = item.get("title", "").strip()
        if not title:
            continue
        fp = normalize_title_fingerprint(title)
        if fp in batch_fingerprints:
            duplicates_removed += 1
            continue
        batch_fingerprints.add(fp)

        content_hash = hashlib.sha256(
            f"{fp}|{item.get('published_at_utc') or ''}".encode("utf-8")
        ).hexdigest()[:16]
        item_id = f"ev_{content_hash}"

        already_seen_prior_run = item_id in seen_index
        obs_iso = item.get("ingested_at_utc") or ref_iso
        first_seen = seen_index.get(item_id, obs_iso)
        if item_id not in seen_index:
            seen_index[item_id] = obs_iso
            first_seen = seen_index[item_id]

        fid = str(item.get("feed_id", "unknown"))
        prof_name, prof = _source_threshold_profile(fid)
        freshness, age_h, ts_verified = classify_freshness(
            item.get("published_at_utc"),
            ref_utc,
            feed_id=fid if use_source_specific_thresholds else None,
        )
        if not ts_verified:
            unverified_ts_count += 1

        # Look-ahead-safe effective timestamp: never earlier than publication time
        pub_str = item.get("published_at_utc")
        eff_utc = pub_str if ts_verified and pub_str else first_seen

        category = classify_event_category(
            item.get("base_category", "general"), title, item.get("summary", "")
        )
        deduped.append(
            {
                "item_id": item_id,
                "category": category,
                "source": item.get("source", "unknown"),
                "feed_id": fid,
                "source_threshold_profile": prof_name,
                "source_max_item_age_hours": float(prof["max_item_age_hours"]),
                "title": title,
                "summary": item.get("summary", ""),
                "url": item.get("url", ""),
                "published_at_utc": pub_str,
                "observed_at_utc": obs_iso,
                "first_seen_at_utc": first_seen,
                "effective_available_utc": eff_utc,
                "age_hours": age_h,
                "freshness": freshness,
                "timestamp_verified": ts_verified,
                "is_novel_since_last_run": not already_seen_prior_run,
                "title_fingerprint": fp,
            }
        )

    # Sort newest verified first
    deduped.sort(key=lambda x: x.get("published_at_utc") or "", reverse=True)
    seen_index_path.parent.mkdir(parents=True, exist_ok=True)
    seen_index_path.write_text(json.dumps(seen_index, indent=2, sort_keys=True), encoding="utf-8")

    stats = {
        "raw_items": len(raw_events),
        "deduped_items": len(deduped),
        "duplicates_removed": duplicates_removed,
        "unverified_or_future_ts": unverified_ts_count,
        "breaking_new": sum(1 for x in deduped if x["freshness"] == "BREAKING_NEW"),
        "recent_new": sum(1 for x in deduped if x["freshness"] == "RECENT_NEW"),
        "stale_old": sum(1 for x in deduped if x["freshness"] == "STALE_OLD"),
        "source_specific_thresholds_applied": bool(use_source_specific_thresholds),
    }
    return deduped, stats


def evaluate_intelligence_freshness(
    events: list[dict[str, Any]],
    macro_snapshot: dict[str, Any],
    fetch_log: list[dict[str, Any]],
    reference_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute explicit source-specific freshness audit across RSS, security, Yahoo, and FRED feeds."""
    ref = reference_utc or utc_now()
    ref_iso = format_utc(ref)
    per_source: dict[str, dict[str, Any]] = {}

    # 1. Event feeds (RSS + DeFiLlama hacks)
    fetch_by_src: dict[str, dict[str, Any]] = {}
    for row in fetch_log:
        src_key = str(row.get("series_id") or row.get("symbol") or row.get("source") or "unknown")
        fetch_by_src[src_key] = row

    all_feed_ids = [f["id"] for f in RSS_FEEDS_CONFIG] + ["defillama_hacks"]
    fresh_crypto_feeds = 0
    ok_event_feeds = 0
    for fid in all_feed_ids:
        prof_name, prof = _source_threshold_profile(fid)
        f_rec = fetch_by_src.get(fid, {})
        fetch_ok = bool(f_rec.get("ok", False))
        fetched_at = f_rec.get("fetched_at_utc")
        fetch_age_h = round((ref - to_utc(fetched_at)).total_seconds() / 3600.0, 3) if fetched_at else None
        feed_evs = [e for e in events if e.get("feed_id") == fid and e.get("timestamp_verified")]
        latest_pub = max((e["published_at_utc"] for e in feed_evs if e.get("published_at_utc")), default=None)
        latest_age_h = round((ref - to_utc(latest_pub)).total_seconds() / 3600.0, 2) if latest_pub else None
        fresh_cnt = sum(1 for e in feed_evs if e.get("freshness") in ("BREAKING_NEW", "RECENT_NEW"))
        max_item_h = float(prof["max_item_age_hours"])
        max_fetch_h = float(prof["max_fetch_age_hours"])

        if not fetch_ok:
            st = "UNKNOWN"
        elif fetch_age_h is None or fetch_age_h > max_fetch_h:
            st = "STALE"
        elif fid in CRYPTO_NEWS_RSS_FEED_IDS:
            # High-frequency crypto media must have at least one verified article inside threshold
            st = "FRESH" if (latest_age_h is not None and latest_age_h <= max_item_h and fresh_cnt > 0) else "STALE"
        else:
            # Event-driven official / security feeds distinguish recent releases vs quiet periods
            st = "FRESH" if (latest_age_h is not None and latest_age_h <= max_item_h) else "QUIET_NO_RECENT_RELEASE"

        if fetch_ok:
            ok_event_feeds += 1
        if fid in CRYPTO_NEWS_RSS_FEED_IDS and st == "FRESH":
            fresh_crypto_feeds += 1

        per_source[fid] = {
            "profile": prof_name,
            "fetch_ok": fetch_ok,
            "observed_at_utc": fetched_at,
            "fetch_age_hours": fetch_age_h,
            "max_fetch_age_hours": max_fetch_h,
            "latest_published_at_utc": latest_pub,
            "latest_item_age_hours": latest_age_h,
            "max_item_age_hours": max_item_h,
            "verified_items": len(feed_evs),
            "fresh_items": fresh_cnt,
            "status": st,
        }

    # 2. Macro cross-asset & FRED series
    fresh_macro_series = 0
    total_macro_series = len(YAHOO_SYMBOLS_CONFIG) + len(FRED_SERIES_CONFIG)
    for sym in YAHOO_SYMBOLS_CONFIG:
        snap = macro_snapshot.get(sym)
        f_rec = fetch_by_src.get(sym, {})
        prof = SOURCE_FRESHNESS_THRESHOLDS_HOURS["yahoo_daily"]
        eff = snap.get("latest_effective_utc") if snap else None
        obs_age_h = round((ref - to_utc(eff)).total_seconds() / 3600.0, 2) if eff else None
        fetch_ok = bool(f_rec.get("ok", False)) if f_rec else (snap is not None)
        fetch_ts = f_rec.get("fetched_at_utc")
        fetch_age_h = round((ref - to_utc(fetch_ts)).total_seconds() / 3600.0, 2) if fetch_ts else (None if f_rec else 0.0)
        if not snap or obs_age_h is None or not fetch_ok:
            st = "UNKNOWN"
        elif fetch_age_h is not None and obs_age_h <= prof["max_obs_age_hours"] and fetch_age_h <= prof["max_fetch_age_hours"]:
            st = "FRESH"
        else:
            st = "STALE"
        if st == "FRESH":
            fresh_macro_series += 1
        per_source[f"yahoo:{sym}"] = {
            "profile": "yahoo_daily",
            "fetch_ok": fetch_ok,
            "observed_at_utc": fetch_ts or ref_iso,
            "fetch_age_hours": fetch_age_h,
            "max_fetch_age_hours": prof["max_fetch_age_hours"],
            "latest_published_at_utc": eff,
            "latest_item_age_hours": obs_age_h,
            "max_item_age_hours": prof["max_obs_age_hours"],
            "status": st,
        }

    for sid, meta in FRED_SERIES_CONFIG.items():
        snap = macro_snapshot.get(sid)
        f_rec = fetch_by_src.get(sid, {})
        prof_key = "fred_monthly" if meta.get("freq") == "monthly" else "fred_daily"
        prof = SOURCE_FRESHNESS_THRESHOLDS_HOURS[prof_key]
        obs_ts = snap.get("latest_obs_utc") if snap else None
        obs_age_h = round((ref - to_utc(obs_ts)).total_seconds() / 3600.0, 2) if obs_ts else None
        fetch_ok = bool(f_rec.get("ok", False)) if f_rec else (snap is not None)
        fetch_ts = f_rec.get("fetched_at_utc")
        fetch_age_h = round((ref - to_utc(fetch_ts)).total_seconds() / 3600.0, 2) if fetch_ts else (None if f_rec else 0.0)
        if not snap or obs_age_h is None or not fetch_ok:
            st = "UNKNOWN"
        elif fetch_age_h is not None and obs_age_h <= prof["max_obs_age_hours"] and fetch_age_h <= prof["max_fetch_age_hours"]:
            st = "FRESH"
        else:
            st = "STALE"
        if st == "FRESH":
            fresh_macro_series += 1
        per_source[f"fred:{sid}"] = {
            "profile": prof_key,
            "fetch_ok": fetch_ok,
            "observed_at_utc": fetch_ts or ref_iso,
            "fetch_age_hours": fetch_age_h,
            "max_fetch_age_hours": prof["max_fetch_age_hours"],
            "latest_published_at_utc": obs_ts,
            "latest_effective_utc": snap.get("latest_effective_utc") if snap else None,
            "latest_item_age_hours": obs_age_h,
            "max_item_age_hours": prof["max_obs_age_hours"],
            "status": st,
        }

    fresh_events_cnt = sum(
        1 for e in events if e.get("timestamp_verified") and e.get("freshness") in ("BREAKING_NEW", "RECENT_NEW")
    )
    stale_rejected_cnt = sum(
        1 for e in events if (not e.get("timestamp_verified")) or e.get("freshness") == "STALE_OLD"
    )

    if ok_event_feeds == 0 and fresh_macro_series == 0:
        overall = "UNKNOWN"
    elif fresh_crypto_feeds >= 1 and fresh_macro_series >= max(1, total_macro_series // 2):
        overall = "FRESH"
    elif fresh_events_cnt > 0 or fresh_macro_series > 0:
        overall = "DEGRADED_PARTIAL"
    else:
        overall = "STALE"

    return {
        "evaluated_at_utc": ref_iso,
        "evaluated_at_beijing": format_beijing(ref_iso),
        "overall_status": overall,
        "source_thresholds_hours": SOURCE_FRESHNESS_THRESHOLDS_HOURS,
        "fresh_crypto_news_feeds": fresh_crypto_feeds,
        "total_crypto_news_feeds": len(CRYPTO_NEWS_RSS_FEED_IDS),
        "ok_event_feeds": ok_event_feeds,
        "total_event_feeds": len(all_feed_ids),
        "fresh_macro_series": fresh_macro_series,
        "total_macro_series": total_macro_series,
        "valid_fresh_events_count": fresh_events_cnt,
        "stale_or_unverified_events_rejected": stale_rejected_cnt,
        "per_source_freshness": per_source,
    }


def build_lag_safe_macro_panel(
    yahoo_frames: dict[str, pd.DataFrame],
    fred_frames: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct daily lag-safe macro/cross-asset panel indexed strictly by effective_available_utc."""
    snapshot: dict[str, Any] = {}
    series_list: list[pd.DataFrame] = []

    for sym, df in yahoo_frames.items():
        if df.empty or len(df) < 10:
            continue
        col_prefix = sym.replace("^", "").replace("-", "_").replace(".", "_").lower()
        sub = df[["effective_available_utc", "close", "volume"]].copy()
        sub = sub.drop_duplicates(subset=["effective_available_utc"]).sort_values("effective_available_utc")
        sub[f"{col_prefix}_ret_1d"] = sub["close"].pct_change(1)
        sub[f"{col_prefix}_ret_5d"] = sub["close"].pct_change(5)
        sub[f"{col_prefix}_ret_20d"] = sub["close"].pct_change(20)
        sub[f"{col_prefix}_vol_z20"] = (
            (sub["volume"] - sub["volume"].rolling(20).mean())
            / (sub["volume"].rolling(20).std() + 1e-9)
        )
        sub = sub.rename(columns={"close": f"{col_prefix}_close"}).drop(columns=["volume"])
        series_list.append(sub.set_index("effective_available_utc"))

        ret_1d = float(df["close"].pct_change(1).iloc[-1] * 100.0) if len(df) >= 2 else None
        ret_5d = float(df["close"].pct_change(5).iloc[-1] * 100.0) if len(df) >= 6 else None
        snapshot[sym] = {
            "category": YAHOO_SYMBOLS_CONFIG[sym]["category"],
            "label": YAHOO_SYMBOLS_CONFIG[sym]["label"],
            "latest_close": round(float(df["close"].iloc[-1]), 4),
            "latest_effective_utc": df["effective_available_utc"].iloc[-1].isoformat(),
            "ret_1d_pct": round(ret_1d, 3) if ret_1d is not None and np.isfinite(ret_1d) else None,
            "ret_5d_pct": round(ret_5d, 3) if ret_5d is not None and np.isfinite(ret_5d) else None,
            "rows": int(len(df)),
        }

    for sid, df in fred_frames.items():
        if df.empty or len(df) < 3:
            continue
        col = f"fred_{sid.lower()}"
        sub = df[["effective_available_utc", "value"]].copy()
        sub = sub.drop_duplicates(subset=["effective_available_utc"]).sort_values("effective_available_utc")
        sub[f"{col}_chg"] = sub["value"].diff(1)
        sub = sub.rename(columns={"value": col})
        series_list.append(sub.set_index("effective_available_utc"))

        snapshot[sid] = {
            "category": FRED_SERIES_CONFIG[sid]["category"],
            "label": FRED_SERIES_CONFIG[sid]["name"],
            "release_lag_days": FRED_SERIES_CONFIG[sid]["release_lag_days"],
            "latest_value": round(float(df["value"].iloc[-1]), 4),
            "latest_obs_utc": df["observation_utc"].iloc[-1].isoformat(),
            "latest_effective_utc": df["effective_available_utc"].iloc[-1].isoformat(),
            "rows": int(len(df)),
        }

    if not series_list:
        return pd.DataFrame(), snapshot

    panel = pd.concat(series_list, axis=1).sort_index()
    # Strictly forward-fill ONLY known past releases (never backfill future releases!)
    panel = panel.ffill().reset_index().rename(columns={"index": "effective_available_utc"})
    return panel, snapshot


def run_phase2_intelligence(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute complete Phase 2 external market intelligence collection and Gemini review."""
    assert_safety_contract()
    cfg = cfg or load_config()

    intel_dir = assert_workspace_path(cfg.data_dir / "intelligence")
    macro_dir = intel_dir / "macro"
    macro_dir.mkdir(parents=True, exist_ok=True)

    fred_frames: dict[str, pd.DataFrame] = {}
    yahoo_frames: dict[str, pd.DataFrame] = {}
    raw_events: list[dict[str, Any]] = []

    with ExternalIntelligenceFetcher() as fetcher:
        for sid, meta in FRED_SERIES_CONFIG.items():
            df = fetcher.fetch_fred_series(sid, meta)
            if not df.empty:
                df.to_parquet(macro_dir / f"fred_{sid}.parquet", index=False)
                fred_frames[sid] = df

        for sym in YAHOO_SYMBOLS_CONFIG:
            df = fetcher.fetch_yahoo_daily(sym, range_str="2y")
            if not df.empty:
                safe_name = sym.replace("^", "").replace("-", "_").replace(".", "_")
                df.to_parquet(macro_dir / f"yahoo_{safe_name}.parquet", index=False)
                yahoo_frames[sym] = df

        for feed_cfg in RSS_FEEDS_CONFIG:
            raw_events.extend(fetcher.fetch_rss_feed(feed_cfg, max_items=35))

        raw_events.extend(fetcher.fetch_defillama_hacks(recent_limit=35))
        fetch_log = fetcher.fetch_log

    panel_df, macro_snapshot = build_lag_safe_macro_panel(yahoo_frames, fred_frames)
    if not panel_df.empty:
        panel_df.to_parquet(intel_dir / "macro_panel_lag_safe.parquet", index=False)

    events, dedup_stats = deduplicate_and_stamp_events(
        raw_events,
        seen_index_path=intel_dir / "seen_index.json",
        use_source_specific_thresholds=True,
    )

    now_dt = utc_now()
    now_utc = format_utc(now_dt)
    freshness_audit = evaluate_intelligence_freshness(
        events=events,
        macro_snapshot=macro_snapshot,
        fetch_log=fetch_log,
        reference_utc=now_dt,
    )

    gemini_review = review_intelligence_with_gemini(
        events,
        macro_snapshot,
        overall_freshness_status=freshness_audit["overall_status"],
    )

    by_category: dict[str, int] = {}
    for ev in events:
        cat = ev["category"]
        by_category[cat] = by_category.get(cat, 0) + 1

    report = {
        "phase": "PHASE_2_EXTERNAL_INTELLIGENCE",
        "collected_at_utc": now_utc,
        "collected_at_beijing": format_beijing(now_utc),
        "observed_at_utc": now_utc,
        "freshness_status": freshness_audit["overall_status"],
        "intelligence_freshness": freshness_audit,
        "frozen_strategy_contract_unchanged": True,
        "lookahead_protection": {
            "fred_explicit_release_lags": True,
            "fred_daily_h15_next_business_day_2200_utc": True,
            "yahoo_us_close_2130_utc_dxy_2230_utc": True,
            "forward_fill_only_no_backfill": True,
            "future_timestamps_rejected": True,
            "source_specific_freshness_thresholds_enforced": True,
        },
        "macro_panel_rows": int(len(panel_df)),
        "fred_series_loaded": sorted(fred_frames.keys()),
        "yahoo_series_loaded": sorted(yahoo_frames.keys()),
        "macro_snapshot": macro_snapshot,
        "event_stats": dedup_stats,
        "events_by_category": by_category,
        "gemini_review": gemini_review,
        "fetch_log_summary": {
            "total_requests": len(fetch_log),
            "succeeded": sum(1 for x in fetch_log if x.get("ok")),
            "failed": sum(1 for x in fetch_log if not x.get("ok")),
        },
    }

    _atomic_write_json_file(intel_dir / "events_deduped.json", events)
    _atomic_write_json_file(intel_dir / "intelligence_report.json", report)
    _atomic_write_json_file(intel_dir / "freshness_status.json", freshness_audit)
    _atomic_write_json_file(intel_dir / "fetch_audit_log.json", fetch_log)
    return report


def check_local_intelligence_freshness(
    cfg: AppConfig | None = None,
    max_report_age_seconds: float = 7200.0,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fail-closed freshness gate for consumers of intelligence_report.json.

    Never returns stale bullish/bearish labels: explicitly degrades to 'STALE' or 'UNKNOWN'.
    """
    cfg = cfg or load_config()
    now_dt = now_utc or utc_now()
    rep_path = cfg.data_dir / "intelligence" / "intelligence_report.json"
    if not rep_path.is_file():
        return {
            "available": False,
            "intel_status": "UNKNOWN",
            "effective_label_zh": "UNKNOWN",
            "raw_label_zh": None,
            "stale_label_suppressed": False,
            "collected_at_utc": None,
            "report_age_seconds": None,
            "max_report_age_seconds": max_report_age_seconds,
            "reason": "intelligence_report_missing",
        }
    try:
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "available": False,
            "intel_status": "UNKNOWN",
            "effective_label_zh": "UNKNOWN",
            "raw_label_zh": None,
            "stale_label_suppressed": False,
            "collected_at_utc": None,
            "report_age_seconds": None,
            "max_report_age_seconds": max_report_age_seconds,
            "reason": f"intelligence_report_corrupt:{type(exc).__name__}",
        }

    collected_at = rep.get("collected_at_utc")
    rev = rep.get("gemini_review") or {}
    raw_label = str(rev.get("sentiment_label_zh", "UNKNOWN"))
    # Fail closed to UNKNOWN if freshness_status keys are missing
    report_freshness = str(
        rep.get("freshness_status")
        or (rep.get("intelligence_freshness") or {}).get("overall_status")
        or "UNKNOWN"
    )

    if not collected_at:
        return {
            "available": True,
            "intel_status": "UNKNOWN",
            "effective_label_zh": "UNKNOWN",
            "raw_label_zh": raw_label,
            "stale_label_suppressed": raw_label in ("利好", "利空", "中性"),
            "collected_at_utc": None,
            "report_age_seconds": None,
            "max_report_age_seconds": max_report_age_seconds,
            "reason": "missing_collected_at_utc",
        }

    age_sec = round((now_dt - to_utc(str(collected_at))).total_seconds(), 1)
    if age_sec > max_report_age_seconds:
        return {
            "available": True,
            "intel_status": "STALE",
            "effective_label_zh": "STALE",
            "raw_label_zh": raw_label,
            "stale_label_suppressed": raw_label in ("利好", "利空", "中性"),
            "collected_at_utc": str(collected_at),
            "report_age_seconds": age_sec,
            "max_report_age_seconds": max_report_age_seconds,
            "reason": f"report_age_{age_sec}s_exceeds_{max_report_age_seconds}s",
        }
    if age_sec < -300.0:
        return {
            "available": True,
            "intel_status": "UNKNOWN",
            "effective_label_zh": "UNKNOWN",
            "raw_label_zh": raw_label,
            "stale_label_suppressed": raw_label in ("利好", "利空", "中性"),
            "collected_at_utc": str(collected_at),
            "report_age_seconds": age_sec,
            "max_report_age_seconds": max_report_age_seconds,
            "reason": f"future_collected_at_skew_{age_sec}s",
        }
    if report_freshness in ("STALE", "UNKNOWN") or raw_label in ("STALE", "UNKNOWN"):
        eff_st = "UNKNOWN" if ("UNKNOWN" in (report_freshness, raw_label)) else "STALE"
        return {
            "available": True,
            "intel_status": eff_st,
            "effective_label_zh": eff_st,
            "raw_label_zh": raw_label,
            "stale_label_suppressed": raw_label in ("利好", "利空", "中性"),
            "collected_at_utc": str(collected_at),
            "report_age_seconds": age_sec,
            "max_report_age_seconds": max_report_age_seconds,
            "reason": f"upstream_status_{report_freshness}",
        }

    return {
        "available": True,
        "intel_status": report_freshness,
        "effective_label_zh": raw_label if raw_label in ("利好", "中性", "利空") else "UNKNOWN",
        "raw_label_zh": raw_label,
        "stale_label_suppressed": False,
        "collected_at_utc": str(collected_at),
        "report_age_seconds": age_sec,
        "max_report_age_seconds": max_report_age_seconds,
        "fresh_events_evaluated": int(rev.get("fresh_events_evaluated", 0)),
        "stale_events_excluded": int(rev.get("stale_events_excluded", 0)),
        "reason": "OK",
    }
