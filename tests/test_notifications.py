"""Tests for Phase 6 Chinese Telegram formatting, evidence/risk gates, and safe dry-run outbox."""

from __future__ import annotations

from crypto_assistant_v1.notifications.formatter import format_daily_summary_zh, format_signal_message_zh
from crypto_assistant_v1.notifications.gates import evaluate_notification_gate
from crypto_assistant_v1.notifications.telegram import TelegramNotifier
from crypto_assistant_v1.safety import PROJECT_ROOT


def test_signal_formatter_contains_all_required_zh_fields() -> None:
    pred = {
        "symbol": "BTC",
        "observed_price_okx": 92150.5,
        "direction": "LONG",
        "entry_zone_low": 92058.35,
        "entry_zone_high": 92242.65,
        "invalidation_price": 90900.0,
        "take_profit_price": 94100.0,
        "horizon": "4h",
        "calibrated_prob": 0.582,
        "net_ev_after_costs": 0.0018,
        "external_intel_label_zh": "利空",
        "frozen_at_utc": "2026-12-13T05:00:00Z",
        "calibration_evidence": {"ece": 0.024, "n_samples": 1200},
    }
    msg = format_signal_message_zh(pred)
    for required in (
        "BTC/USDT",
        "当前价格:",
        "方向: LONG",
        "研究入场区间:",
        "失效价格:",
        "止盈观察位:",
        "预测周期: 4h",
        "校准概率:",
        "扣费后EV:",
        "外界消息: 利空",
        "状态: PAPER_RESEARCH_ONLY",
        "非保证胜率",
    ):
        assert required in msg


def test_notification_gate_rejects_unverified_or_failed_oos() -> None:
    pred = {
        "direction": "LONG",
        "data_quality_status": "PASS",
        "calibrated_prob": 0.62,
        "net_ev_after_costs": 0.0025,
        "calibration_evidence": {"ece": 0.025, "n_samples": 400},
    }
    # Fails when OOS backtest gate has not passed
    g_fail = evaluate_notification_gate(pred, oos_backtest_passed=False)
    assert g_fail["gate_passed"] is False
    assert "oos_backtest_profitability_gate_not_passed" in g_fail["rejection_reasons"]

    # Passes only when OOS gate + calibration + EV + DQ all pass
    g_pass = evaluate_notification_gate(pred, oos_backtest_passed=True)
    assert g_pass["gate_passed"] is True

    # Fails if ECE is poor
    pred_bad_cal = {**pred, "calibration_evidence": {"ece": 0.14, "n_samples": 400}}
    assert evaluate_notification_gate(pred_bad_cal, oos_backtest_passed=True)["gate_passed"] is False

    # Regression test (Auditor B Finding #6): NaN MUST NEVER bypass any gate, and FAIL ledger blocks alerts!
    for field_name in ("calibrated_prob", "net_ev_after_costs"):
        pred_nan = {**pred, field_name: float("nan")}
        assert evaluate_notification_gate(pred_nan, oos_backtest_passed=True)["gate_passed"] is False
    pred_nan_ece = {**pred, "calibration_evidence": {"ece": float("nan"), "n_samples": 400}}
    assert evaluate_notification_gate(pred_nan_ece, oos_backtest_passed=True)["gate_passed"] is False
    assert evaluate_notification_gate({**pred, "calibration_evidence": {"ece": False, "n_samples": 400}}, oos_backtest_passed=True)["gate_passed"] is False
    assert evaluate_notification_gate(pred, oos_backtest_passed=True, ledger_integrity_status="FAIL")["gate_passed"] is False


def test_dry_run_outbox_and_daily_summary(monkeypatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    out_dir = PROJECT_ROOT / "artifacts" / "_pytest_tmp_notif"
    try:
        notifier = TelegramNotifier(out_dir, telegram_enabled=True)
        assert notifier.dry_run is True
        summary = format_daily_summary_zh(
            {"total_frozen_predictions": 3, "actionable_predictions": 0, "no_action_predictions": 3, "reconciled_total": 0, "pending_maturity": 3, "prospective_cumulative_pnl_per_10k_usdt": 0.0},
            [],
            "中性",
            "PASS",
        )
        res = notifier.send_text(summary, kind="daily_summary")
        assert res["delivery_mode"] == "DRY_RUN_OUTBOX"
        assert (out_dir / "outbox.jsonl").exists()
    finally:
        if out_dir.exists():
            for p in out_dir.glob("*"):
                p.unlink()
            out_dir.rmdir()
