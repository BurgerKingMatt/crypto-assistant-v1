"""Isolated Firecrawl Market Intelligence cycle runner, cadence scheduler, and crash-safe recovery."""

from __future__ import annotations

import fcntl
import json
import os
import time
import hashlib
from .quality import parse_to_utc
import uuid
from pathlib import Path
from typing import Any

from .analyzer import analyze_events_and_cross_verify
from .collectors import MultiDomainCollector, _build_http_client
from .firecrawl_runner import FirecrawlBudgetAndStateStore, FirecrawlRunner
from .quality import classify_market_session, format_beijing, format_utc, utc_now
from .safety import (
    MODULE_ROOT,
    assert_isolated_write_path,
    assert_safety_contract,
    atomic_write_json,
    load_registry_config,
    redact_secrets,
)
from .shadow_integration import (
    ShadowResearchLedger,
    compare_intelligence_with_models,
    read_crypto_assistant_signals_readonly,
)
from .wechat_notifier import IsolatedIntelWeChatNotifier


def maintain(root,now):
    """Rotate module diagnostics only. Never prune receipts, evidence or ledgers."""
    root=assert_isolated_write_path(root)
    for name in ("firecrawl_intel.out.log","firecrawl_intel.err.log"):
        f=assert_isolated_write_path(root/"logs"/name)
        if f.exists() and f.stat().st_size>=2*1024**2:
            for i in range(3,0,-1):
                old=f.with_name(name+"."+str(i))
                if old.exists():
                    old.replace(f.with_name(name+"."+str(i+1)))
            f.replace(f.with_name(name+".1"))
    for f in (root/"state/tmp_scrapes").glob("fc_*.json"):
        if not f.is_symlink() and f.stat().st_mtime<now-86400:
            assert_isolated_write_path(f).unlink()
    # Evidence is irreplaceable. Stop before its quota instead of evicting records.
    size=sum(f.stat().st_size for f in root.rglob("*") if f.is_file() and not f.is_symlink())
    if size>=1024**3:
        raise RuntimeError("INTEL_STORAGE_ARCHIVE_REQUIRED")
    return size


def refresh_quotes(quotes,now,max_age):
    for q in quotes.values():
        if not q.get("valid_current_quote"):
            continue
        t=parse_to_utc(q.get("market_quote_at_utc"))
        received=parse_to_utc(q.get("retrieved_at_utc"))
        profile=q.get("session_profile")
        if (not t or not received or not profile or not t<=received<=now or (now-t).total_seconds()>max_age
                or not classify_market_session(now,profile)["is_active"]
                or any(classify_market_session(x,profile)["session"]!=q.get("market_session") for x in (t,received,now))):
            q.update(valid_current_quote=False,change_pct=None,rejection_reason="STALE_OR_SESSION_CHANGED")
        else:
            q["quote_age_seconds"]=(now-t).total_seconds()


def _load_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    if ckpt_path.is_file():
        data=json.loads(ckpt_path.read_text(encoding="utf-8"))
        if not isinstance(data.get("cycle_count"),int) or not isinstance(data.get("group_last_run_epoch"),dict):
            raise ValueError("INVALID_SCHEDULER_CHECKPOINT")
        return data
    return {"cycle_count": 0, "group_last_run_epoch": {}, "last_cycle_id": None}


def _render_markdown_summary_zh(report: dict[str, Any]) -> str:
    lines = [
        "# Firecrawl 市场情报隔离模块 — 最新研究摘要",
        "",
        f"- **更新时间**：`{report['generated_at_beijing']}` (`{report['generated_at_utc']}`)",
        f"- **Firecrawl 模式**：`{report['firecrawl_mode']['selected_execution_mode']}` (CLI `v{report['firecrawl_mode']['cli_version']}`)",
        f"- **账本完整性**：`{report['shadow_ledger_integrity']['status']}` (累计记录 `{report['shadow_ledger_integrity']['entries_verified']}` 条)",
        f"- **安全契约**：`PAPER_RESEARCH_ONLY` | `REAL_MONEY=NO` | `PROFITABILITY_NOT_PROVEN`",
        "",
        "## 一、与现有 BTC / ETH / SOL 模型方向对比（只读影子账本）",
        "",
        "| 资产 | 现有模型方向 | 外部情报方向 | 一致性分类 | 潜在市场风险 | 零杠杆影子假设 |",
        "| :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for asset, c in (report.get("shadow_comparison", {}).get("comparisons") or {}).items():
        lines.append(
            f"| `{asset}` | `{c['model_direction']}` | `{c['intelligence_direction']}` | "
            f"`{c['alignment_classification']}` | `{'是' if c['potential_market_risk'] else '否'}` | `{c['zero_leverage_shadow_hypothesis']}` |"
        )
    lines.extend(["", "## 二、跨市场实时/盘前行情快照（严格时间戳与缓存校验）", ""])
    quotes = report.get("cross_market", {}).get("quotes") or {}
    for k, q in quotes.items():
        if q.get("valid_current_quote"):
            chg = f"{q['change_pct']:+.2f}%" if isinstance(q.get("change_pct"), (int, float)) else "N/A"
            lines.append(
                f"- **{k}** (`{q.get('label', k)}`): `{q['price']}` ({chg}) | 报价时间 `{q['market_quote_at_utc']}` | 时段 `{q['market_session']}`"
            )
        else:
            lines.append(f"- **{k}**: 已拒绝/非当期报价 (`{q.get('rejection_reason')}`)")

    lines.extend(["", "## 三、最新通过校验的市场情报事件", ""])
    evs = report.get("analysis", {}).get("events") or []
    if not evs:
        lines.append("- 当前窗口无通过新鲜度与时间戳校验的新增情报。")
    else:
        for e in evs[:12]:
            lines.append(
                f"- **[{e['risk_severity']}｜{e['interpretation_zh']}]** `{e['published_at_utc']}` "
                f"({e['source_name']}) {e['title']}"
            )
    return "\n".join(lines) + "\n"


def run_intelligence_cycle(
    *,
    config_path: Path | None = None,
    force_all_groups: bool = False,
    dry_run_wechat: bool = False,
    controlled_wechat_test: bool = False,
) -> dict[str, Any]:
    """Execute one bounded, lock-serialized Firecrawl intelligence & shadow comparison cycle."""
    cfg = load_registry_config(config_path)
    safety = assert_safety_contract(cfg.get("safety_contract"))

    state_dir = assert_isolated_write_path(MODULE_ROOT / "data" / "state")
    norm_dir = assert_isolated_write_path(MODULE_ROOT / "data" / "normalized")
    state_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    lock_path = state_dir / "runner.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        return {"status": "SKIPPED_CONCURRENT_LOCK_HELD"}

    try:
        now_dt = utc_now()
        now_ep = now_dt.timestamp()
        cycle_id = f"fci_cycle_{now_dt.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

        ckpt_path = state_dir / "scheduler_checkpoint.json"
        ckpt = _load_checkpoint(ckpt_path)
        size=maintain(MODULE_ROOT/"data",now_ep)
        if ckpt["cycle_count"]:
            for name in ("state/intel_state.db","state/firecrawl_wechat_receipts.db","ledger/firecrawl_shadow_research_ledger.db"):
                path=MODULE_ROOT/"data"/name
                if not path.is_file() or path.is_symlink() or path.stat().st_size<100:
                    raise RuntimeError("MISSING_INTELLIGENCE_HISTORY")
        group_last: dict[str, float] = dict(ckpt.get("group_last_run_epoch") or {})

        sched = cfg.get("schedules_seconds", {})
        us_eq_sess = classify_market_session(now_dt, profile="US_EQUITY")
        globex_sess = classify_market_session(now_dt, profile="FUTURES_GLOBEX")
        cross_interval = float(
            sched.get("cross_market_active_session", 300)
            if (us_eq_sess["is_active"] or globex_sess["is_active"])
            else sched.get("cross_market_closed_session", 1800)
        )
        cadence_map = {
            "major_news_and_announcements": float(sched.get("major_news_and_announcements", 300)),
            "economic_calendar": float(sched.get("economic_calendar", 3600)),
            "etf_flows": float(sched.get("etf_flows", 86400)),
        }

        store = FirecrawlBudgetAndStateStore(state_dir / "intel_state.db")
        with store._connect() as db:
            db.execute("DELETE FROM seen_articles WHERE julianday(first_seen_at_utc)<julianday('now','-30 days')")
        fc_runner = FirecrawlRunner(cfg, store)
        fc_mode = fc_runner.detect_execution_mode()
        collector = MultiDomainCollector(cfg, store, fc_runner)

        all_sources = list((cfg.get("sources", {}).get("cryptocurrency") or [])) + list(
            (cfg.get("sources", {}).get("macroeconomic") or [])
        )

        collected_records: list[dict[str, Any]] = []
        rejected_records: list[dict[str, Any]] = []
        source_statuses: list[dict[str, Any]] = []
        groups_executed: set[str] = set()

        # Preserve prior fresh normalized events across fast cycles when hourly/daily groups are on cooldown
        prior_events_path = norm_dir / "events_latest.json"
        retained_prior_events: list[dict[str, Any]] = []
        if prior_events_path.is_file() and not force_all_groups:
            try:
                old_doc = json.loads(prior_events_path.read_text(encoding="utf-8"))
                for ev in old_doc.get("raw_fresh_records") or []:
                    if (now_ep - (ckpt.get("last_run_epoch") or now_ep)) < 3600:
                        ev_copy = dict(ev)
                        ev_copy["is_duplicate"] = True
                        retained_prior_events.append(ev_copy)
            except Exception:
                retained_prior_events = []

        with _build_http_client(cfg) as client:
            for src in all_sources:
                grp = src.get("cadence_group", "major_news_and_announcements")
                grp_due = force_all_groups or ((now_ep - float(group_last.get(grp, 0.0))) >= cadence_map.get(grp, 300.0))
                if not grp_due:
                    source_statuses.append({"source_id": src["id"], "status": "SKIPPED_CADENCE_NOT_DUE", "group": grp})
                    continue
                groups_executed.add(grp)
                res = collector.collect_event_source(src, client, force=force_all_groups)
                source_statuses.append(
                    {
                        "source_id": src["id"],
                        "status": res["status"],
                        "fresh_count": len(res.get("records", [])),
                        "rejected_count": len(res.get("rejected", [])),
                        "error": res.get("error") or res.get("reason"),
                    }
                )
                collected_records.extend(res.get("records", []))
                rejected_records.extend(res.get("rejected", []))

            cross_due = force_all_groups or ((now_ep - float(group_last.get("cross_market", 0.0))) >= cross_interval)
            if cross_due:
                groups_executed.add("cross_market")
                cross_market = collector.collect_cross_market_context(
                    client,
                    enable_firecrawl_verification=(us_eq_sess["is_active"] or force_all_groups),
                )
            elif (norm_dir / "cross_market_quotes_latest.json").is_file():
                cross_market = json.loads((norm_dir / "cross_market_quotes_latest.json").read_text(encoding="utf-8"))
            else:
                cross_market = {"collected_at_utc": format_utc(now_dt), "quotes": {}, "firecrawl_tradingview_checks": {}}

        # Merge newly collected records with retained non-expired records (deduplicating by event_id)
        seen_ids: set[str] = set()
        merged_records: list[dict[str, Any]] = []
        decision=utc_now()
        for r in collected_records + retained_prior_events:
            pub=parse_to_utc(r.get("source_published_at_utc"))
            seen=parse_to_utc(r.get("retrieved_at_utc"))
            if not pub or not seen or not pub<=seen<=decision or not r.get("max_age_s"):
                continue
            r["age_seconds"]=(decision-pub).total_seconds()
            if r["age_seconds"]>r["max_age_s"]:
                continue
            if r["event_id"] not in seen_ids:
                seen_ids.add(r["event_id"])
                merged_records.append(r)

        refresh_quotes(cross_market.get("quotes",{}),decision,min(1800,cfg["freshness_thresholds_seconds"]["active_market_quote_max_age"]))
        atomic_write_json(norm_dir / "cross_market_quotes_latest.json",cross_market)
        max_gemini = int(cfg.get("runtime", {}).get("budgets", {}).get("max_gemini_calls_per_cycle", 2))
        analysis = analyze_events_and_cross_verify(
            merged_records,
            cross_market.get("quotes") or {},
            max_gemini_calls=min(2,max(0,max_gemini)) if ckpt["cycle_count"] else 0,
        )

        # Read-only comparison against existing Crypto Assistant BTC/ETH/SOL signals + immutable shadow ledger append
        ro_signals = read_crypto_assistant_signals_readonly(cfg)
        shadow_comp = compare_intelligence_with_models(analysis, ro_signals)
        shadow_ledger = ShadowResearchLedger()
        prior=shadow_ledger.verify_integrity()
        if prior["status"]!="PASS" or prior["entries_verified"]<ckpt["cycle_count"]:
            raise RuntimeError("SHADOW_HISTORY_INVALID")
        shadow_comp["evidence"]=[{k:e[k] for k in ("event_id","topic","published_at_utc","observed_at_utc","corroborating_sources","raw_evidence_path")} for e in analysis["events"] if e["cross_source_verified"]]
        shadow_comp["gemini_usage"]={k:analysis["gemini_usage"].get(k) for k in ("mode","model","calls_made","usage","billed_cost")}
        ledger_receipt = shadow_ledger.append_comparison(cycle_id, shadow_comp)
        ledger_integrity = shadow_ledger.verify_integrity()

        if ledger_integrity["status"]!="PASS":
            raise RuntimeError("SHADOW_LEDGER_INVALID")
        # Selective WeChat notification for genuinely new, breaking-fresh (<=2h), verified, HIGH/CRITICAL events.
        # On initial bootstrap seed (cycle_count == 0), seed seen_articles without bursting pre-existing feed items.
        is_bootstrap_seed = int(ckpt.get("cycle_count", 0)) == 0
        breaking_max_age = float(cfg.get("freshness_thresholds_seconds", {}).get("wechat_breaking_alert_max_age", 7200.0))
        notifier = IsolatedIntelWeChatNotifier(
            max_daily_alerts=int(cfg.get("runtime", {}).get("budgets", {}).get("max_wechat_alerts_per_day", 12))
        )
        wechat_dispatches: list[dict[str, Any]] = []
        if not is_bootstrap_seed and not controlled_wechat_test:
            for ev in analysis["events"]:
                if (
                    not ev["is_duplicate"]
                    and (ev.get("age_seconds") is not None and float(ev["age_seconds"]) <= breaking_max_age)
                    and ev["cross_source_verified"]
                    and ev["risk_severity"] in ("HIGH", "CRITICAL")
                    and not ev["calendar_schedule_snapshot"]
                ):
                    wx_res = notifier.dispatch_event(ev, dry_run=dry_run_wechat)
                    wechat_dispatches.append({"event_id": ev["event_id"], **wx_res})

        controlled_test_receipt=notifier.dispatch_event({},dry_run=dry_run_wechat,controlled_test=True) if controlled_wechat_test else None

        _, budget_snapshot = store.check_firecrawl_budget(fc_runner.max_per_hour, fc_runner.max_per_day)

        for g in groups_executed:
            group_last[g] = now_ep
        new_ckpt = {
            "cycle_count": int(ckpt.get("cycle_count", 0)) + 1,
            "last_cycle_id": cycle_id,
            "last_run_utc": format_utc(now_dt),
            "last_run_epoch": now_ep,
            "groups_executed_last_cycle": sorted(groups_executed),
            "group_last_run_epoch": group_last,
        }
        atomic_write_json(ckpt_path, new_ckpt)

        atomic_write_json(
            prior_events_path,
            {
                "updated_at_utc": format_utc(now_dt),
                "raw_fresh_records": merged_records[:60],
                "rejected_records_last_cycle": rejected_records[:40],
            },
        )

        end_dt = utc_now()
        report = {
            "status": "OK",
            "cycle_id": cycle_id,
            "generated_at_utc": format_utc(end_dt),
            "generated_at_beijing": format_beijing(end_dt),
            "safety_contract": safety,
            "firecrawl_mode": fc_mode,
            "firecrawl_budget_and_credits": budget_snapshot,
            "us_equity_session": us_eq_sess,
            "futures_globex_session": globex_sess,
            "groups_executed": sorted(groups_executed),
            "source_statuses": source_statuses,
            "fresh_records_collected_this_cycle": len(collected_records),
            "rejected_or_stale_records_this_cycle": len(rejected_records),
            "analysis": analysis,
            "cross_market": cross_market,
            "readonly_crypto_signals": ro_signals,
            "shadow_comparison": shadow_comp,
            "shadow_ledger_append": ledger_receipt,
            "shadow_ledger_integrity": ledger_integrity,
            "wechat_dispatches": wechat_dispatches,
            "controlled_wechat_test_receipt": controlled_test_receipt,
            "checkpoint": new_ckpt,
        }
        atomic_write_json(norm_dir / "latest_intelligence_report.json", report)
        atomic_write_json(
            state_dir / "heartbeat.json",
            {
                "status":"HEALTHY" if not any(x.get("status")=="ERROR" for x in source_statuses)
                    and not any(x.get("status") in ("FAILED","NO_KEY_FALLBACK") for x in wechat_dispatches) else "DEGRADED",
                "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "module_bytes_before":size,
                "cycle_id": cycle_id,
                "updated_at_utc": format_utc(end_dt),
                "pid": os.getpid(),
                "firecrawl_mode": fc_mode["selected_execution_mode"],
                "shadow_ledger_status": ledger_integrity["status"],
                "shadow_ledger_entries": ledger_integrity["entries_verified"],
                "fresh_events": analysis["total_fresh_valid_events"],
                "valid_cross_market_quotes": analysis["cross_market_summary"]["valid_instruments_count"],
            },
        )
        md_path = assert_isolated_write_path(norm_dir / "LATEST_INTELLIGENCE_ZH.md")
        md_path.write_text(_render_markdown_summary_zh(report), encoding="utf-8")
        return report
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
