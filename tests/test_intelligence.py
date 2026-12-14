"""Tests for Phase 2 intelligence deduplication, old-vs-new classification, release lags, and Gemini review guardrails."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from crypto_assistant_v1.intelligence.gemini_review import review_intelligence_with_gemini
from crypto_assistant_v1.intelligence.pipeline import classify_freshness, deduplicate_and_stamp_events
from crypto_assistant_v1.intelligence.sources import FRED_SERIES_CONFIG


def test_fred_monthly_series_enforce_positive_release_lags() -> None:
    """Macro monthly releases must enforce conservative release lag to prevent look-ahead bias."""
    for sid in ("CPIAUCSL", "PPIFIS", "UNRATE", "PAYEMS"):
        assert FRED_SERIES_CONFIG[sid]["release_lag_days"] >= 35


def test_freshness_distinguishes_breaking_recent_stale_and_future() -> None:
    ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    f_brk, _, v1 = classify_freshness("2026-12-13T10:00:00Z", ref)
    f_rec, _, v2 = classify_freshness("2026-12-12T10:00:00Z", ref)
    f_old, _, v3 = classify_freshness("2026-12-01T10:00:00Z", ref)
    f_fut, _, v4 = classify_freshness("2026-12-14T12:00:00Z", ref)
    assert f_brk == "BREAKING_NEW" and v1 is True
    assert f_rec == "RECENT_NEW" and v2 is True
    assert f_old == "STALE_OLD" and v3 is True
    assert f_fut == "FUTURE_TIMESTAMP_REJECTED" and v4 is False


def test_deduplication_and_novelty_tracking(tmp_path: Path) -> None:
    ref = datetime(2026, 12, 13, 12, 0, 0, tzinfo=timezone.utc)
    seen_file = tmp_path / "seen_index.json"
    raw = [
        {
            "feed_id": "coindesk",
            "source": "CoinDesk",
            "base_category": "crypto_news",
            "title": "Bitcoin Spot ETF Sees Major Net Inflow Today",
            "summary": "IBIT leads inflows.",
            "url": "https://a.example/1",
            "published_at_utc": "2026-12-13T10:30:00Z",
            "ingested_at_utc": "2026-12-13T12:00:00Z",
        },
        {
            "feed_id": "theblock",
            "source": "The Block",
            "base_category": "crypto_news",
            "title": "Bitcoin Spot ETF Sees Major Net Inflow Today!",
            "summary": "Syndicated copy.",
            "url": "https://b.example/2",
            "published_at_utc": "2026-12-13T10:35:00Z",
            "ingested_at_utc": "2026-12-13T12:00:00Z",
        },
    ]
    deduped, stats = deduplicate_and_stamp_events(raw, seen_file, reference_utc=ref)
    assert stats["duplicates_removed"] == 1
    assert len(deduped) == 1
    assert deduped[0]["is_novel_since_last_run"] is True
    assert deduped[0]["category"] == "crypto_etf_flows"

    # Second run sees same event as already seen (not novel)
    deduped2, _ = deduplicate_and_stamp_events(raw, seen_file, reference_utc=ref)
    assert deduped2[0]["is_novel_since_last_run"] is False


def test_gemini_evidence_review_guardrails(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    events = [
        {
            "item_id": "ev_001",
            "title": "Major exchange hack drained $50M in hot wallet exploit",
            "summary": "Security incident confirmed.",
            "freshness": "BREAKING_NEW",
            "timestamp_verified": True,
        },
        {
            "item_id": "ev_old",
            "title": "Old SEC ETF approval news from months ago",
            "summary": "Approved.",
            "freshness": "STALE_OLD",
            "timestamp_verified": True,
        },
    ]
    rev = review_intelligence_with_gemini(events, {})
    assert rev["never_invents_prices"] is True
    assert rev["replaces_quant_model"] is False
    assert rev["sentiment_label_zh"] == "利空"
    assert "ev_001" in rev["cited_item_ids"]
    assert "ev_old" not in rev["cited_item_ids"]
