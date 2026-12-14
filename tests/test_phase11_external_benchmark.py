"""Phase 11 regression tests: upstream verification, benchmark realism, look-ahead invariance,
isolated SHA-256 ledger, ServerChan WeChat quota/dedup/redaction, and Telegram disablement.
"""

from __future__ import annotations

import json
import os
import plistlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest

from crypto_assistant_v1.config import load_config
from crypto_assistant_v1.notifications.telegram import TelegramNotifier, run_phase6_notifications
from crypto_assistant_v1.notifications.wechat_serverchan import (
    ServerChanWeChatNotifier,
    _build_serverchan_endpoint,
    _load_live_prospective_10k_existing,
    format_wechat_profitability_report_zh,
)
from crypto_assistant_v1.phase10.gemini_and_telegram import run_phase10_gemini_and_telegram_check
from crypto_assistant_v1.phase11.benchmark_engine import (
    ExecutionCostProfile,
    calibrate_okx_cost_profile,
    check_lookahead_truncation_invariance,
    run_cross_exchange_funding_arb_standardized,
    run_quattro_donchian_standardized,
    run_single_venue_funding_carry_standardized,
    run_spot_perp_basis_arb_standardized,
    run_tradelab_tsmom_standardized,
)
from crypto_assistant_v1.phase11.prospective_adapters import (
    Phase11ProspectiveLedger,
    evaluate_tradelab_tsmom_live_signal,
)
from crypto_assistant_v1.phase11.upstream_audit import audit_all_upstream_repositories
from crypto_assistant_v1.safety import PROJECT_ROOT, redact_secrets


def _make_synthetic_ohlcv(n: int = 320, freq: str = "4h", drift: float = 0.001, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    rets = rng.normal(drift, 0.012, size=n)
    close = 50_000.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = 50_000.0
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.004, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.004, size=n)))
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 500.0),
            "quote_volume": close * 500.0,
        }
    )


def test_upstream_audit_pins_all_six_repos_and_flags_license_constraints() -> None:
    rep = audit_all_upstream_repositories(write_output=False)
    assert rep["repositories_audited"] == 6
    assert rep["all_pinned"] is True
    assert rep["install_scripts_executed"] is False
    assert rep["credentials_exposed"] is False
    by_id = {r["repo_id"]: r for r in rep["repositories"]}
    assert by_id["NostalgiaForInfinity"]["license_type"] == "GPL-3.0"
    assert by_id["NostalgiaForInfinity"]["safe_to_copy_into_core_src"] is False
    assert by_id["crypto-arbitrage-bot"]["license_type"] == "NO_LICENSE_ALL_RIGHTS_RESERVED"
    assert by_id["crypto-arbitrage-bot"]["safe_to_copy_into_core_src"] is False
    assert by_id["crypto_systematic_research"]["license_type"] == "MIT"
    assert by_id["trade-lab"]["license_type"] == "MIT"
    assert by_id["hummingbot"]["license_type"] == "Apache-2.0"
    assert "Unlicense" in by_id["passivbot"]["license_type"]


def test_lookahead_invariance_and_1x_cost_monotonicity() -> None:
    df_4h = _make_synthetic_ohlcv(n=400, freq="4h", drift=0.0015, seed=11)
    df_1d = _make_synthetic_ohlcv(n=260, freq="1D", drift=0.002, seed=12)

    def _q_sig(d: pd.DataFrame) -> pd.Series:
        dh = d["high"].rolling(20).max().shift(1)
        dl = d["low"].rolling(10).min().shift(1)
        return pd.Series(np.where(d["close"] > dh, 1, np.where(d["close"] < dl, -1, 0)), index=d.index)

    la = check_lookahead_truncation_invariance(_q_sig, df_4h)
    assert la["passed"] is True
    assert la["mismatches"] == 0

    cp1 = ExecutionCostProfile()
    cp3 = cp1.scaled(3.0)
    r1 = run_quattro_donchian_standardized(df_4h, df_1d, None, symbol="BTC", max_leverage=1.0, cost_profile=cp1)
    r3 = run_quattro_donchian_standardized(df_4h, df_1d, None, symbol="BTC", max_leverage=1.0, cost_profile=cp3)
    assert float(r3["equity_df"]["equity"].iloc[-1]) <= float(r1["equity_df"]["equity"].iloc[-1]) + 1e-6


def test_dual_leg_funding_carry_liquidation_risk_at_3x_perp_margin() -> None:
    """Short-perp leg at 3x margin MUST trigger isolated liquidation when price rallies >45%."""
    ts = pd.date_range("2025-01-01", periods=60, freq="1h", tz="UTC")
    prices = np.linspace(100.0, 160.0, 60)  # +60% rally breaches 3x short liquidation (~132.8)
    spot = pd.DataFrame({"timestamp": ts, "open": prices, "high": prices * 1.01, "low": prices * 0.99, "close": prices, "volume": 1000.0})
    perp = spot.copy()
    fund = pd.DataFrame({"timestamp": ts[::8], "funding_rate": np.full(len(ts[::8]), 0.0002)})

    res_1x = run_single_venue_funding_carry_standardized(spot, perp, fund, symbol="BTC", perp_leverage=1.0, continuous_hold=True)
    res_3x = run_single_venue_funding_carry_standardized(spot, perp, fund, symbol="BTC", perp_leverage=3.0, continuous_hold=True)
    assert sum(1 for t in res_1x["trades"] if t.get("liquidated")) == 0
    assert sum(1 for t in res_3x["trades"] if t.get("liquidated")) >= 1


def test_spot_perp_basis_arb_and_tsmom_run_cleanly() -> None:
    ts = pd.date_range("2025-01-01", periods=100, freq="1h", tz="UTC")
    sp_px = np.full(100, 100.0)
    pp_px = sp_px.copy()
    pp_px[10:25] = 100.60  # +60 bps basis spike that converges back to 100.0
    spot = pd.DataFrame({"timestamp": ts, "open": sp_px, "high": sp_px, "low": sp_px, "close": sp_px, "volume": 1000.0})
    perp = pd.DataFrame({"timestamp": ts, "open": pp_px, "high": pp_px, "low": pp_px, "close": pp_px, "volume": 1000.0})
    fund = pd.DataFrame({"timestamp": ts[::8], "funding_rate": np.full(len(ts[::8]), 0.0001)})
    res = run_spot_perp_basis_arb_standardized(spot, perp, fund, symbol="BTC", enter_basis_bps=35.0, exit_basis_bps=5.0)
    assert len(res["trades"]) >= 1

    d_btc = _make_synthetic_ohlcv(n=400, freq="1D", drift=0.002, seed=21)
    d_eth = _make_synthetic_ohlcv(n=400, freq="1D", drift=0.0015, seed=22)
    tl_res = run_tradelab_tsmom_standardized({"BTC": d_btc, "ETH": d_eth}, start_utc="2024-08-01T00:00:00Z", end_utc="2025-03-01T00:00:00Z")
    assert not tl_res["equity_df"].empty


def test_phase11_isolated_sha256_ledger_dedup_and_tamper_detection() -> None:
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase11" / "_pytest_p11_ledger"
    try:
        ledger = Phase11ProspectiveLedger(tmp_dir, read_only=False)
        r1 = ledger.append_event(
            event_id="P11_TEST:SIGNAL:2026-12-14T00:00:00Z",
            strategy_id="P11_TEST",
            upstream_commit="abcdef123456",
            event_type="PROSPECTIVE_SIGNAL_FROZEN",
            bar_close_utc="2026-12-14T00:00:00Z",
            payload={"signal_action": "HOLD_OR_WAIT"},
        )
        r2 = ledger.append_event(
            event_id="P11_TEST:SIGNAL:2026-12-14T00:00:00Z",
            strategy_id="P11_TEST",
            upstream_commit="abcdef123456",
            event_type="PROSPECTIVE_SIGNAL_FROZEN",
            bar_close_utc="2026-12-14T00:00:00Z",
            payload={"signal_action": "HOLD_OR_WAIT"},
        )
        assert r1["status"] == "APPENDED"
        assert r2["status"] == "DUPLICATE_IGNORED"

        # Record a causal prospective settlement and verify full-column hash chain + DB triggers
        s1 = ledger.record_prospective_settlement(
            trade_id="T001",
            strategy_id="P11_TEST",
            upstream_commit="abcdef123456",
            bar_close_utc="2026-12-15T00:00:00Z",
            entry_price=100.0,
            exit_price=105.0,
            notional_usdt=10_000.0,
            gross_pnl_usdt=500.0,
            fees_usdt=10.0,
            slippage_usdt=5.0,
            funding_pnl_usdt=-2.0,
        )
        assert s1["status"] == "APPENDED"
        integ = ledger.verify_integrity()
        assert integ["status"] == "PASS"
        assert integ["immutability_triggers_verified"] is True
        assert integ["events_checked"] == 2

        # DB-level triggers MUST block direct UPDATE and DELETE
        con = sqlite3.connect(str(ledger.db_path))
        with pytest.raises(sqlite3.IntegrityError, match="append-only immutable"):
            con.execute("UPDATE phase11_events SET payload_json = '{\"tampered\": true}' WHERE seq_id = 1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only immutable"):
            con.execute("DELETE FROM phase11_events WHERE seq_id = 1")

        # Even if trigger is dropped externally, missing trigger AND upstream_commit tamper MUST fail integrity
        con.execute("DROP TRIGGER trg_phase11_events_no_update")
        con.commit()
        con.close()
        assert ledger.verify_integrity()["status"] == "FAIL"

        con = sqlite3.connect(str(ledger.db_path))
        con.execute("UPDATE phase11_events SET upstream_commit = 'tampered_sha' WHERE seq_id = 1")
        con.commit()
        con.close()
        tampered = ledger.verify_integrity()
        assert tampered["status"] == "FAIL"
        assert tampered["reason"] == "record_hash_mismatch"
    finally:
        if tmp_dir.exists():
            for f in tmp_dir.rglob("*"):
                if f.is_file():
                    f.unlink()
            tmp_dir.rmdir()


def test_serverchan_wechat_quota_dedup_reservation_and_secret_redaction() -> None:
    tmp_dir = PROJECT_ROOT / "artifacts" / "notifications" / "_pytest_wechat_iso"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fake_key = "SCT999999FakeTestSendKey1234567890"
        key_file = tmp_dir / "fake_serverchan.key"
        key_file.write_text(fake_key + "\n", encoding="utf-8")

        # Secret redaction checks (Turbo + ServerChan3 + safety.redact_secrets)
        assert fake_key not in redact_secrets(f"POST https://sctapi.ftqq.com/{fake_key}.send failed")
        sct3_key = "sctp12345tFakeServerChan3Key98765432"
        assert sct3_key not in redact_secrets(f"POST https://12345.push.ft07.com/send/{sct3_key}.send")
        real_u, red_u = _build_serverchan_endpoint(fake_key)
        assert fake_key in real_u and fake_key not in red_u

        # Verify default paid-tier config removed hardcoded 5/day limit & removed reserved slots, while keeping bounded quota & rate limits!
        cfg = load_config()
        wcfg = (cfg.notifications or {}).get("wechat_serverchan") or {}
        assert int(wcfg.get("daily_quota_limit", 0)) > 5
        assert int(wcfg.get("daily_quota_limit", 0)) <= 1000  # Respects paid Turbo 1,000/day ceiling, NOT unlimited!
        assert int(wcfg.get("reserved_scheduled_report_slots", -1)) == 0
        assert int(wcfg.get("rate_limit_per_minute", 0)) <= 50

        calls: list[str] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            return httpx.Response(200, json={"code": 0, "message": "success", "data": {"pushid": f"p_{len(calls)}", "readkey": "rk"}})

        notifier = ServerChanWeChatNotifier(
            tmp_dir,
            key_file=key_file,
            daily_quota_limit=6,
            rate_limit_per_minute=4,
            min_interval_seconds=0.0,
            max_retries=2,
            retry_backoff_seconds=0.0,
            dry_run=False,
            transport=httpx.MockTransport(_handler),
        )
        # Simulated time: 07:30 CST (23:30 UTC previous day) — BOTH 08:00 & 20:00 upcoming, yet ZERO reserved-slot blocking!
        t_morning = datetime(2026, 12, 13, 23, 30, 0, tzinfo=timezone.utc)
        q0 = notifier.get_quota_status(t_morning)
        assert q0["reserved_for_upcoming_scheduled_reports"] == 0
        assert q0["remaining_for_intraday_events"] == 6

        # 1. Send 4 immediate intraday events -> ALL 4 deliver immediately without reserved-slot delay!
        for k in range(4):
            rec = notifier.send_markdown(f"Signal {k}", "body", category="research_signal", dedup_key=f"sig_{k}", now_utc=t_morning)
            assert rec["delivery_mode"] == "SERVERCHAN_LIVE_API"
            assert rec["delivered"] is True
            assert fake_key not in json.dumps(rec)

        # 2. Duplicate dedup_key MUST be suppressed without calling HTTP or spending quota
        dup = notifier.send_markdown("Signal 0", "body", category="research_signal", dedup_key="sig_0", now_utc=t_morning)
        assert dup["delivery_mode"] == "SKIPPED_DUPLICATE"
        assert len(calls) == 4

        # 3. 5th event in the SAME 60s window MUST hit per-minute rate limit (`SKIPPED_RATE_LIMITED`)!
        rl = notifier.send_markdown("Signal 4", "body", category="research_signal", dedup_key="sig_4", now_utc=t_morning)
        assert rl["delivery_mode"] == "SKIPPED_RATE_LIMITED"
        assert len(calls) == 4

        # 4. Two minutes later, scheduled 08:00 & 20:00 reports consume remaining quota (slots 5 and 6) cleanly!
        t_later = datetime(2026, 12, 13, 23, 32, 0, tzinfo=timezone.utc)
        s1 = notifier.send_markdown("08:00 Report", "body", category="scheduled_daily_report", dedup_key="scheduled_daily_report:2026-12-14:08:00", now_utc=t_later)
        s2 = notifier.send_markdown("20:00 Report", "body", category="scheduled_daily_report", dedup_key="scheduled_daily_report:2026-12-14:20:00", now_utc=t_later)
        assert s1["delivered"] is True and s2["delivered"] is True
        assert len(calls) == 6

        # 5. 7th request MUST still be blocked by bounded daily quota (NOT assuming unlimited capacity!)
        over = notifier.send_markdown("Over Quota", "body", category="critical_system_failure", dedup_key="crit_over", now_utc=t_later)
        assert over["delivery_mode"] == "SKIPPED_QUOTA_EXCEEDED"
        assert len(calls) == 6

        # 6. Verify outbox.jsonl contains ZERO occurrence of fake_key
        outbox_txt = (tmp_dir / "wechat_outbox.jsonl").read_text(encoding="utf-8")
        assert fake_key not in outbox_txt

        # 7. Verify Phase 12B bilingual profitability report separates isolated accounts, overlapping cohorts & historical research
        ttl, md = format_wechat_profitability_report_zh(
            historical_ranking=[{"strategy_id": "P11_TRADELAB_TSMOM_1X", "portfolio_type": "SPOT", "exposure": "1x", "net_pnl_per_10k_usdt": 12000.0, "max_drawdown_pct": 18.0, "profit_factor": 2.1, "selection_status": "HISTORICAL_VALIDATION_PASS"}],
            prospective_existing=[
                {
                    "strategy_id": "V1_12H_SHORT",
                    "settled_trades": 3,
                    "open_positions": 1,
                    "realized_net_pnl_usdt": 15.0,
                    "unrealized_net_pnl_usdt": 12.5,
                    "total_mtm_pnl_usdt": 27.5,
                    "mtm_roi_pct": 0.275,
                    "max_drawdown_pct": 0.5,
                    "status": "PROFITABILITY_NOT_PROVEN",
                },
                {
                    "strategy_id": "V1_SHORT",
                    "settled_trades": 3,
                    "open_positions": 1,
                    "realized_net_pnl_usdt": 15.0,
                    "unrealized_net_pnl_usdt": 12.5,
                    "total_mtm_pnl_usdt": 27.5,
                    "mtm_roi_pct": 0.275,
                    "max_drawdown_pct": 0.5,
                    "status": "PROFITABILITY_NOT_PROVEN",
                },
            ],
            prospective_phase11=[{"strategy_id": "P11_TRADELAB_TSMOM_1X", "upstream_commit": "f7a29deb", "frozen_signals": 1, "settled_trades": 0, "prospective_net_pnl_10k_usdt": 0.0, "status": "PROSPECTIVE_OBSERVING"}],
            quota_status=notifier.get_quota_status(t_later),
            now_utc=t_later,
        )
        assert ttl.startswith("📊 盈利报告 | PROFITABILITY REPORT")
        assert "已实现净盈亏 / Realized P&L" in md
        assert "未实现浮盈亏 / Unrealized P&L" in md
        assert "总盯市盈亏 / Total MTM P&L" in md
        assert "最大回撤 / Max Drawdown" in md
        assert "既有基准模拟盘 / Baseline Paper Strategies" in md
        assert "综合组合参考（含重叠策略，勿与上方相加）" in md
        assert "历史回测参考（非实时模拟）" in md
        assert "模拟研究，盈利尚未验证。\nPaper research, profitability unproven." in md
        assert "|---" not in md
        for raw_leak in ("V1_12H_SHORT", "V1_SHORT", "P11_TRADELAB_TSMOM_1X", "PROFITABILITY_NOT_PROVEN", "REAL_MONEY=NO"):
            assert raw_leak not in md and raw_leak not in ttl
    finally:
        if tmp_dir.exists():
            for f in tmp_dir.rglob("*"):
                if f.is_file():
                    f.unlink()
            tmp_dir.rmdir()


def test_telegram_strictly_disabled_by_default_and_dailysummary_plist_schedule() -> None:
    cfg = load_config()
    assert cfg.notifications.get("telegram_enabled") is False
    tmp_dir = PROJECT_ROOT / "artifacts" / "_pytest_tg_disabled"
    try:
        from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
        cfg_iso = cfg.model_copy(update={"artifacts_dir_override": tmp_dir / "artifacts"})
        ProspectivePaperLedger(cfg_iso.artifacts_dir / "paper", read_only=False)
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123456:fake_token", "TELEGRAM_CHAT_ID": "99999"}, clear=False):
            with patch("httpx.Client.post", side_effect=AssertionError("Telegram HTTP MUST NOT BE CALLED when disabled!")):
                rep = run_phase10_gemini_and_telegram_check(cfg_iso, force_dry_run=False, emit_summary=True, write_output=False)
                assert rep["telegram_notification"]["delivery_mode"] == "TELEGRAM_DISABLED"
                assert rep["telegram_notification"]["delivered"] is False

        # Verify dailysummary plist schedules BOTH 08:00 and 20:00 and stores zero secrets
        plist_path = PROJECT_ROOT / "ops" / "launchd" / "com.cryptoassistant.v1.dailysummary.plist"
        with plist_path.open("rb") as fh:
            pl = plistlib.load(fh)
        cal = pl["StartCalendarInterval"]
        assert isinstance(cal, list) and len(cal) == 2
        hours_mins = {(int(c["Hour"]), int(c["Minute"])) for c in cal}
        assert hours_mins == {(8, 0), (20, 0)}
        assert pl["EnvironmentVariables"].get("CRYPTO_TELEGRAM_DISABLED") == "true"
        assert "SERVERCHAN" not in json.dumps(pl).upper()
    finally:
        if tmp_dir.exists():
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_tradelab_daily_weight_drift_intrabar_liq_and_fail_closed_freshness() -> None:
    """Verify Audit Fixes: daily weight drift turnover > 0, 3x intrabar liq, and fail-closed stale constituent check."""
    d_btc = _make_synthetic_ohlcv(n=420, freq="1D", drift=0.004, seed=31)
    d_eth = _make_synthetic_ohlcv(n=420, freq="1D", drift=-0.001, seed=32)

    res_1x = run_tradelab_tsmom_standardized(
        {"BTC": d_btc, "ETH": d_eth},
        start_utc="2024-08-01T00:00:00Z",
        end_utc="2025-03-01T00:00:00Z",
        leverage=1.0,
    )
    assert res_1x["cumulative_rebalance_turnover"] > 0.05

    # Inject a sharp -45% intrabar wick low on an active long day at 3x leverage -> must trigger liquidation!
    d_btc_crash = d_btc.copy()
    d_eth_crash = d_eth.copy()
    # Ensure strong uptrend up to bar 340 so SMA200 + TSMOM(28,60) are 100% long, then sharp intrabar crash on bar 350
    ts = pd.date_range("2024-01-01", periods=380, freq="1D", tz="UTC")
    px = 100.0 * np.exp(np.linspace(0.0, 0.9, 380))
    low = px * 0.99
    low[350] = px[349] * 0.50  # -50% intrabar low wick breaches 3x long isolated liquidation (~67%)
    d_up = pd.DataFrame({"timestamp": ts, "open": px, "high": px * 1.01, "low": low, "close": px, "volume": 1000.0})
    res_3x = run_tradelab_tsmom_standardized(
        {"BTC": d_up, "ETH": d_up.copy()},
        start_utc="2024-08-15T00:00:00Z",
        end_utc="2025-01-15T00:00:00Z",
        leverage=3.0,
    )
    assert any(t.get("liquidated") for t in res_3x["trades"])
    # Strictly 1 liquidation trade (zero phantom $0 post-bankruptcy re-entry trades!)
    assert sum(1 for t in res_3x["trades"] if t.get("liquidated")) == 1
    assert float(res_3x["equity_df"]["equity"].iloc[-1]) == 0.0

    # Fail-closed live constituent freshness check: ETH missing the latest day MUST raise ValueError
    with pytest.raises(ValueError, match="FAIL_CLOSED_STALE_OR_MISSING_CONSTITUENTS"):
        evaluate_tradelab_tsmom_live_signal(
            {"BTC": d_btc, "ETH": d_eth.iloc[:-1].copy()},
            {"assets": ["BTC", "ETH"], "lookbacks": [28, 60], "sma_period": 200},
            now_utc=datetime(2026, 12, 14, 0, 0, 0, tzinfo=timezone.utc),
        )


def test_1x_short_perp_liquidation_no_windfall_and_cross_exchange_3x_liquidation() -> None:
    """Verify Audit Fixes: 1x short-perp isolated liq on >100% rally without artificial windfall + 3x cross-exch liq."""
    ts = pd.date_range("2025-01-01", periods=80, freq="1h", tz="UTC")
    # +130% rally (100 -> 230) MUST trigger 1x isolated short-perp liquidation (~199) WITHOUT windfall gain
    prices = np.linspace(100.0, 230.0, 80)
    spot = pd.DataFrame({"timestamp": ts, "open": prices, "high": prices * 1.005, "low": prices * 0.995, "close": prices, "volume": 1000.0})
    perp = spot.copy()
    fund = pd.DataFrame({"timestamp": ts[::8], "funding_rate": np.full(len(ts[::8]), 0.0001)})

    res_1x = run_single_venue_funding_carry_standardized(
        spot, perp, fund, symbol="BTC", perp_leverage=1.0, continuous_hold=True
    )
    liq_trades = [t for t in res_1x["trades"] if t.get("liquidated")]
    assert len(liq_trades) >= 1
    # Conservative unwind (min(spot_close, liq_px)) ensures no fake windfall profit on short liquidation
    assert float(res_1x["equity_df"]["equity"].iloc[-1]) <= 10_050.0

    # Cross-exchange 3x funding arb: +55% move MUST trigger isolated liquidation on the short venue leg
    prices_3x = np.linspace(100.0, 155.0, 80)
    pa = pd.DataFrame({"timestamp": ts, "open": prices_3x, "high": prices_3x * 1.01, "low": prices_3x * 0.99, "close": prices_3x, "volume": 1000.0})
    pb = pa.copy()
    fa = pd.DataFrame({"timestamp": ts[::8], "funding_rate": np.full(len(ts[::8]), 0.0006)})
    fb = pd.DataFrame({"timestamp": ts[::8], "funding_rate": np.full(len(ts[::8]), 0.0001)})
    cx_3x = run_cross_exchange_funding_arb_standardized(pa, fa, pb, fb, symbol="BTC", leverage=3.0)
    assert any(t.get("liquidated") for t in cx_3x["trades"])


def test_telegram_fail_closed_default_and_wechat_from_config_dryrun_and_redaction() -> None:
    """Verify Audit Fixes: TelegramNotifier fails closed by default, WeChat from_config honors enabled=false,
    DRY_RUN_OUTBOX never blocks subsequent live sends, live Phase 10B 10k reader works, and URL-path keys redact."""
    tmp_dir = PROJECT_ROOT / "artifacts" / "notifications" / "_pytest_audit_fixes"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        # 1. TelegramNotifier default constructor MUST fail closed (`telegram_enabled=False`)
        with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123:secret", "TELEGRAM_CHAT_ID": "999"}, clear=False):
            tg = TelegramNotifier(tmp_dir)
            assert tg.telegram_enabled is False
            rec_tg = tg.send_text("should not send")
            assert rec_tg["delivery_mode"] == "TELEGRAM_DISABLED"
            assert rec_tg["delivered"] is False

        # 2. Expanded ServerChan secret redaction (hyphens/underscores, uppercase SCTP, URL-path fallback)
        assert "my_custom-key_99" not in redact_secrets("ERR https://sctapi.ftqq.com/my_custom-key_99.send timeout")
        assert "SCTP888tAbc_Def-123456" not in redact_secrets("ERR https://888.push.ft07.com/send/SCTP888tAbc_Def-123456.send")

        # 3. ServerChanWeChatNotifier.from_config honors `enabled: false`
        cfg = load_config()
        cfg_dis = cfg.model_copy(
            update={
                "artifacts_dir_override": tmp_dir,
                "notifications": {
                    **cfg.notifications,
                    "wechat_serverchan": {
                        **(cfg.notifications.get("wechat_serverchan") or {}),
                        "enabled": False,
                    },
                },
            }
        )
        wx_dis = ServerChanWeChatNotifier.from_config(cfg_dis, dry_run=False)
        rec_dis = wx_dis.send_markdown("Disabled Test", "body", category="research_signal", dedup_key="dis_1")
        assert rec_dis["delivery_mode"] == "WECHAT_DISABLED"
        assert rec_dis["delivered"] is False

        # 4. DRY_RUN_OUTBOX MUST NOT suppress a subsequent live send with the same dedup_key!
        fake_key = "SCT777777DryRunThenLiveKey98765432"
        key_file = tmp_dir / "fake2.key"
        key_file.write_text(fake_key, encoding="utf-8")
        live_calls: list[str] = []

        def _live_handler(request: httpx.Request) -> httpx.Response:
            live_calls.append(str(request.url))
            return httpx.Response(200, json={"code": 0, "message": "ok", "data": {"pushid": "live_1"}})

        t_now = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)
        wx_dry = ServerChanWeChatNotifier(tmp_dir / "dedup_test", key_file=key_file, dry_run=True)
        r_dry = wx_dry.send_markdown("Dry", "body", category="scheduled_daily_report", dedup_key="same_key_1", now_utc=t_now)
        assert r_dry["delivery_mode"] == "DRY_RUN_OUTBOX"

        wx_live = ServerChanWeChatNotifier(
            tmp_dir / "dedup_test", key_file=key_file, dry_run=False, transport=httpx.MockTransport(_live_handler)
        )
        r_live = wx_live.send_markdown("Live", "body", category="scheduled_daily_report", dedup_key="same_key_1", now_utc=t_now)
        assert r_live["delivery_mode"] == "SERVERCHAN_LIVE_API"
        assert r_live["delivered"] is True
        assert len(live_calls) == 1

        # 5. Live Phase 10B 10k/1x dashboard reader prefers live JSON when present
        live_rows = _load_live_prospective_10k_existing(cfg)
        if (cfg.artifacts_dir / "phase10b" / "phase10b_dashboard_latest.json").is_file():
            assert live_rows and live_rows[0].get("source") == "live_phase10b_dashboard_10k_1x"

        # 6. Paid membership removes reserved notification slots (0 reserved even with non-zero minute schedules)
        wx_ovf = ServerChanWeChatNotifier(
            tmp_dir / "ovf_test",
            key_file=key_file,
            scheduled_slots_cst=("08:45", "20:45"),
            dry_run=True,
        )
        qs = wx_ovf.get_quota_status(datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc))  # 09:00 CST
        assert qs["reserved_for_upcoming_scheduled_reports"] == 0
        assert qs["remaining_for_intraday_events"] == qs["remaining_total"]
    finally:
        if tmp_dir.exists():
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_wal_readonly_probe_fallback_without_shm_and_live_l2_calibration() -> None:
    """Verify Round-2 F1 Fix: WAL read-only probe fallback succeeds even in non-writable dir without -shm!"""
    tmp_dir = PROJECT_ROOT / "artifacts" / "phase11" / "_pytest_wal_ro_probe"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        rw = Phase11ProspectiveLedger(tmp_dir, read_only=False)
        rw.append_event(
            event_id="WAL_TEST:1",
            strategy_id="P11_WAL_TEST",
            upstream_commit="12345678",
            event_type="PROSPECTIVE_SIGNAL_FROZEN",
            bar_close_utc="2026-12-14T00:00:00Z",
            payload={"ok": True},
        )
        # Cleanly checkpoint & remove -wal/-shm, then make directory read-only (0o555) so mode=ro cannot create -shm!
        con = sqlite3.connect(str(rw.db_path))
        con.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        con.close()
        for suf in ("-wal", "-shm"):
            p = Path(str(rw.db_path) + suf)
            if p.exists():
                p.unlink()
        os.chmod(tmp_dir, 0o555)
        try:
            ro = Phase11ProspectiveLedger(tmp_dir, read_only=True)
            integ = ro.verify_integrity()
            assert integ["status"] == "PASS"
            assert integ["events_checked"] == 1
            assert integ["immutability_triggers_verified"] is True
        finally:
            os.chmod(tmp_dir, 0o755)

        # Also verify calibrate_okx_cost_profile() reads live snapshots cleanly
        _, obs = calibrate_okx_cost_profile()
        if (PROJECT_ROOT / "data" / "phase9" / "microstructure_stream.db").is_file():
            assert obs["snapshots"] > 0
    finally:
        if tmp_dir.exists():
            os.chmod(tmp_dir, 0o755)
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
