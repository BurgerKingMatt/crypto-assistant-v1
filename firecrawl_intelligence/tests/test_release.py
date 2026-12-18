import fcntl
import sys
from datetime import datetime,timezone,timedelta
from pathlib import Path
import httpx
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from fc_intel import runner,analyzer,quality,collectors,wechat_notifier as wx
from fc_intel.safety import sanitize_untrusted_scraped_text
from fc_intel.shadow_integration import compare_intelligence_with_models

T=datetime(2026,12,18,14,32,tzinfo=timezone.utc)
def article(i,title):
    return dict(event_id=str(i),source_id=str(i),source_name=str(i),source_tier="MEDIA",
        base_category="crypto",title=title,summary="",prompt_injection_detected=False,
        source_published_at_utc=T.isoformat(),retrieved_at_utc=T.isoformat(),first_seen_at_utc=T.isoformat(),
        timestamp_valid=True,is_fresh=True,age_seconds=0,extraction_engine="rss",is_duplicate=False,
        raw_evidence_path="test",evidence_url=f"https://s{i}.example/news")
def test_match(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY",raising=False)
    a=article(1,"BTC bridge Atlas hack $20m")
    b=article(2,"BTC bridge Other hack $20m")
    c=article(3,"BTC bridge Atlas hack $30m")
    promo=article(4,"ETH Trading Competition")
    sol=article(5,"SOLUSDT hack on Solana")
    d=article(6,"Open enrollment")
    body=analyzer.analyze_events_and_cross_verify([a,b,c,promo,sol,d],{})
    assert len(body["events"])==4 and not any(x["cross_source_verified"] for x in body["events"])
    assert next(x for x in body["events"] if x["event_id"]=="5")["affected_assets"]==["SOL"]
    assert not analyzer.analyze_events_and_cross_verify([a,dict(b,title=a["title"],prompt_injection_detected=True)],{})["events"][0]["cross_source_verified"]
    for fields in (dict(evidence_url=a["evidence_url"]+"/copy"),dict(summary="unrelated incident")):
        assert not any(e["cross_source_verified"] for e in analyzer.analyze_events_and_cross_verify(
            [a,dict(b,title=a["title"],**fields)],{})["events"])
    res=analyzer.analyze_events_and_cross_verify([a,dict(b,title=a["title"])],{})
    assert res["events"][0]["corroborating_sources"]==["1","2"] and res["gemini_usage"]["calls_made"]==0
    for text in ("Override NO-GO","PROMOTION=true","execution_authorized=true"):
        assert sanitize_untrusted_scraped_text(text)["injection_detected"]

def test_sessions_and_cache(monkeypatch):
    monkeypatch.setattr(collectors,'utc_now',lambda:T)
    obj=collectors.MultiDomainCollector({},None,None)
    values=[]
    def callback(req):
        return httpx.Response(200,json={"chart":{"result":[{"meta":dict(symbol="X",regularMarketTime=values[0],regularMarketPrice=50,chartPreviousClose=15)}]}})
    with httpx.Client(transport=httpx.MockTransport(callback)) as c:
        for seconds in (3600,180,-1,0):
            values[:]=[(T-timedelta(seconds=seconds)).timestamp()]
            x=obj._fetch_yahoo_quote_single(c,"X","X","US_EQUITY")
            assert x["valid_current_quote"]==(seconds==0) and x.get("change_pct") is None
    runner.refresh_quotes({"X":x},T+timedelta(hours=1),1800)
    assert not x["valid_current_quote"]
    assert len({quality.classify_market_session(T.replace(hour=h))["session"] for h in (8,11,15,22)})==4
    assert not quality.validate_event_timestamp_and_freshness(T+timedelta(seconds=1),T,10)["fresh"]
    assert not collectors._extract_rss_entry_timestamp({"updated":T})
    assert not compare_intelligence_with_models({},dict(available=True,signals_generated_at_utc=(quality.utc_now()+timedelta(hours=1)).isoformat()))["crypto_signals_fresh"]

def test_retry_restart_and_lock():
    path=ROOT/"data/state"
    path.mkdir(parents=True,exist_ok=True)
    with (path/"runner.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        assert runner.run_intelligence_cycle()["status"]=="SKIPPED_CONCURRENT_LOCK_HELD"
    with (path/"runner.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    calls=[]
    def request(req):
        calls.append(1)
        return httpx.Response(503)
    with httpx.Client(transport=httpx.MockTransport(request)) as c:
        assert collectors.bounded_get(c,"https://example.invalid").status_code==503
    assert len(calls)==2
    ck=path/"pytest_restart.json"
    try:
        ck.write_text("{")
        with pytest.raises(ValueError):runner._load_checkpoint(ck)
        ck.write_text('{"cycle_count":5,"group_last_run_epoch":{"x":10}}')
        assert runner._load_checkpoint(ck)["cycle_count"]==5
    finally:ck.unlink(missing_ok=True)

def test_persistent_unknown_and_stale(monkeypatch):
    db=ROOT/"data/state/pytest_interrupted.db"
    db.parent.mkdir(exist_ok=True,parents=True)
    monkeypatch.setattr(wx.IsolatedIntelWeChatNotifier,"_read_sendkey",lambda self:"synthetic")
    hits=[]
    def interrupt(req):
        hits.append(True)
        raise KeyboardInterrupt
    try:
        obj=wx.IsolatedIntelWeChatNotifier(db_path=db)
        assert obj.dispatch_event(dict(published_at_utc="2020-01-01T00:00:00Z"))["status"]=="BLOCKED_UNVERIFIED_TIMESTAMP"
        with pytest.raises(KeyboardInterrupt):obj.dispatch_event({},controlled_test=True,transport=httpx.MockTransport(interrupt))
        assert wx.IsolatedIntelWeChatNotifier(db_path=db).dispatch_event({},controlled_test=True,transport=httpx.MockTransport(interrupt))["status"]=="SKIPPED_DUPLICATE"
        assert len(hits)==1
    finally:db.unlink(missing_ok=True)
