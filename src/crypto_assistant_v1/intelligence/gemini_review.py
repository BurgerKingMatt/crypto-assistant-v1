"""Gemini evidence interpretation & review with strict anti-hallucination guardrails."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from crypto_assistant_v1.config import utc_now_iso
from crypto_assistant_v1.safety import assert_safety_contract, redact_secrets

# Conservative domain-grounded lexicon for deterministic fallback when GEMINI_API_KEY is not set
_BULLISH_PATTERNS: tuple[str, ...] = (
    "etf inflow",
    "net inflow",
    "rate cut",
    "dovish",
    "cooling inflation",
    "cpi lower",
    "sec approves",
    "approved",
    "institutional adoption",
    "treasury purchase",
    "clarity",
    "expansion",
)

_BEARISH_PATTERNS: tuple[str, ...] = (
    "etf outflow",
    "net outflow",
    "rate hike",
    "hawkish",
    "hotter inflation",
    "hack",
    "exploit",
    "drained",
    "breach",
    "enforcement action",
    "lawsuit",
    "indictment",
    "insolvency",
    "bankruptcy",
    "delist",
    "halt withdrawals",
    "security incident",
)


def _deterministic_evidence_review(
    fresh_events: list[dict[str, Any]],
    macro_snapshot: dict[str, Any],
    overall_freshness_status: str = "FRESH",
) -> dict[str, Any]:
    """Structured evidence aggregation strictly from fresh verified events & macro indicators.

    Explicitly rejects stale/unverified items and emits 'STALE' or 'UNKNOWN' when fresh
    evidence is unavailable rather than recycling stale bullish/bearish labels.
    """
    bull_hits: list[str] = []
    bear_hits: list[str] = []
    cited_ids: list[str] = []

    score_sum = 0.0
    weight_sum = 0.0
    valid_fresh_count = 0
    stale_or_rejected_count = 0

    for ev in fresh_events:
        if ev.get("freshness") not in ("BREAKING_NEW", "RECENT_NEW") or not ev.get("timestamp_verified"):
            stale_or_rejected_count += 1
            continue
        valid_fresh_count += 1
        text = f"{ev.get('title', '')} {ev.get('summary', '')}".lower()
        w = 1.0 if ev.get("freshness") == "BREAKING_NEW" else 0.6
        ev_score = 0.0
        for p in _BULLISH_PATTERNS:
            if p in text:
                ev_score += 0.35
                bull_hits.append(f"[{ev['item_id']}] {ev['title'][:100]}")
                break
        for p in _BEARISH_PATTERNS:
            if p in text:
                ev_score -= 0.45
                bear_hits.append(f"[{ev['item_id']}] {ev['title'][:100]}")
                break
        if ev_score != 0.0:
            score_sum += w * max(-1.0, min(1.0, ev_score))
            weight_sum += w
            cited_ids.append(ev["item_id"])

    # Incorporate cross-asset risk & ETF momentum context (strictly factual, no invented prices)
    macro_notes: list[str] = []
    ndx_5d = macro_snapshot.get("^NDX", {}).get("ret_5d_pct")
    if ndx_5d is not None:
        macro_notes.append(f"NDX 5日涨跌幅={ndx_5d:+.2f}%")
        if ndx_5d > 2.0:
            score_sum += 0.15
            weight_sum += 0.5
        elif ndx_5d < -2.0:
            score_sum -= 0.15
            weight_sum += 0.5

    dxy_5d = macro_snapshot.get("DX-Y.NYB", {}).get("ret_5d_pct")
    if dxy_5d is not None:
        macro_notes.append(f"DXY 5日变化={dxy_5d:+.2f}%")
        if dxy_5d > 1.0:
            score_sum -= 0.12
            weight_sum += 0.4
        elif dxy_5d < -1.0:
            score_sum += 0.12
            weight_sum += 0.4

    ibit_5d = macro_snapshot.get("IBIT", {}).get("ret_5d_pct")
    if ibit_5d is not None:
        macro_notes.append(f"IBIT 5日变动={ibit_5d:+.2f}%")

    # Fail closed to explicit STALE or UNKNOWN when no fresh intelligence is available!
    if overall_freshness_status == "UNKNOWN" or (valid_fresh_count == 0 and not macro_notes):
        out_status = "STALE" if (stale_or_rejected_count > 0 and overall_freshness_status != "UNKNOWN") else "UNKNOWN"
        return {
            "reviewed_at_utc": utc_now_iso(),
            "reviewer_engine": "gemini_deterministic_evidence_fallback",
            "gemini_live_api_used": False,
            "reason_if_fallback": "GEMINI_API_KEY not configured in environment",
            "never_invents_prices": True,
            "replaces_quant_model": False,
            "intel_status": out_status,
            "sentiment_label_zh": out_status,
            "sentiment_score": None,
            "fresh_events_evaluated": 0,
            "stale_events_excluded": stale_or_rejected_count,
            "cited_item_ids": [],
            "bullish_evidence": [],
            "bearish_evidence": [],
            "macro_context_notes": [],
        }

    if overall_freshness_status == "STALE":
        return {
            "reviewed_at_utc": utc_now_iso(),
            "reviewer_engine": "gemini_deterministic_evidence_fallback",
            "gemini_live_api_used": False,
            "reason_if_fallback": "GEMINI_API_KEY not configured in environment",
            "never_invents_prices": True,
            "replaces_quant_model": False,
            "intel_status": "STALE",
            "sentiment_label_zh": "STALE",
            "sentiment_score": None,
            "fresh_events_evaluated": valid_fresh_count,
            "stale_events_excluded": stale_or_rejected_count,
            "cited_item_ids": [],
            "bullish_evidence": [],
            "bearish_evidence": [],
            "macro_context_notes": macro_notes,
        }

    norm_score = (score_sum / weight_sum) if weight_sum > 0 else 0.0
    norm_score = max(-1.0, min(1.0, norm_score))

    if norm_score >= 0.18:
        label_zh = "利好"
    elif norm_score <= -0.18:
        label_zh = "利空"
    else:
        label_zh = "中性"

    return {
        "reviewed_at_utc": utc_now_iso(),
        "reviewer_engine": "gemini_deterministic_evidence_fallback",
        "gemini_live_api_used": False,
        "reason_if_fallback": "GEMINI_API_KEY not configured in environment",
        "never_invents_prices": True,
        "replaces_quant_model": False,
        "intel_status": overall_freshness_status,
        "sentiment_label_zh": label_zh,
        "sentiment_score": round(norm_score, 4),
        "fresh_events_evaluated": valid_fresh_count,
        "stale_events_excluded": stale_or_rejected_count,
        "cited_item_ids": cited_ids[:15],
        "bullish_evidence": bull_hits[:6],
        "bearish_evidence": bear_hits[:6],
        "macro_context_notes": macro_notes,
    }


def review_intelligence_with_gemini(
    events: list[dict[str, Any]],
    macro_snapshot: dict[str, Any],
    overall_freshness_status: str = "FRESH",
) -> dict[str, Any]:
    """Use Gemini API (if key configured) to interpret verified external evidence, else fallback."""
    assert_safety_contract()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()

    fresh_only = [
        e for e in events if e.get("freshness") in ("BREAKING_NEW", "RECENT_NEW") and e.get("timestamp_verified")
    ]

    if overall_freshness_status in ("STALE", "UNKNOWN") or (not fresh_only and not macro_snapshot):
        return _deterministic_evidence_review(events, macro_snapshot, overall_freshness_status=overall_freshness_status)

    if not api_key:
        return _deterministic_evidence_review(events, macro_snapshot, overall_freshness_status=overall_freshness_status)

    prompt_payload = {
        "instruction": (
            "You are an independent crypto macro evidence reviewer for CRYPTO_ASSISTANT_V1. "
            "Evaluate ONLY the timestamped verified items below. NEVER invent prices, NEVER forecast exact targets, "
            "and NEVER replace quantitative models. Return strict JSON with keys: "
            "sentiment_label_zh ('利好'|'中性'|'利空'), sentiment_score (-1..1), "
            "cited_item_ids (list of provided item_ids), key_drivers_zh (list of concise strings)."
        ),
        "macro_snapshot": macro_snapshot,
        "fresh_events": [
            {
                "item_id": e["item_id"],
                "published_at_utc": e["published_at_utc"],
                "freshness": e["freshness"],
                "category": e["category"],
                "source": e["source"],
                "title": e["title"],
            }
            for e in fresh_only[:25]
        ],
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        with httpx.Client(timeout=25.0) as client:
            resp = client.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": json.dumps(prompt_payload, ensure_ascii=False)}]}],
                    "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
                },
            )
            resp.raise_for_status()
            body = resp.json()
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            label = parsed.get("sentiment_label_zh", "中性")
            if label not in ("利好", "中性", "利空"):
                label = "中性"
            valid_ids = {e["item_id"] for e in fresh_only}
            cited = [i for i in parsed.get("cited_item_ids", []) if i in valid_ids]
            return {
                "reviewed_at_utc": utc_now_iso(),
                "reviewer_engine": f"gemini_api:{model}",
                "gemini_live_api_used": True,
                "never_invents_prices": True,
                "replaces_quant_model": False,
                "intel_status": overall_freshness_status,
                "sentiment_label_zh": label,
                "sentiment_score": round(max(-1.0, min(1.0, float(parsed.get("sentiment_score", 0.0)))), 4),
                "fresh_events_evaluated": len(fresh_only),
                "stale_events_excluded": len(events) - len(fresh_only),
                "cited_item_ids": cited,
                "key_drivers_zh": parsed.get("key_drivers_zh", [])[:8],
            }
    except Exception as exc:
        fb = _deterministic_evidence_review(
            events,
            macro_snapshot,
            overall_freshness_status=overall_freshness_status,
        )
        fb["reason_if_fallback"] = redact_secrets(f"Gemini API error: {type(exc).__name__}: {exc}")
        return fb
