"""Safe Telegram Bot API dispatcher with per-horizon OOS gating, env-only secrets, and dry-run outbox."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from crypto_assistant_v1.config import AppConfig, load_config, utc_now_iso
from crypto_assistant_v1.intelligence.pipeline import check_local_intelligence_freshness
from crypto_assistant_v1.notifications.formatter import format_daily_summary_zh, format_signal_message_zh
from crypto_assistant_v1.notifications.gates import evaluate_notification_gate
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path, redact_secrets


class TelegramNotifier:
    """Sends Chinese research notifications via Telegram Bot API or writes dry-run outbox safely.

    In Phase 11+, Telegram delivery is disabled in favor of ServerChan WeChat whenever
    `telegram_enabled=False` or `CRYPTO_TELEGRAM_DISABLED=true`.
    """

    def __init__(self, outbox_dir: Path, dry_run: bool = False, telegram_enabled: bool = False) -> None:
        assert_safety_contract()
        self.outbox_dir = assert_workspace_path(outbox_dir)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self.outbox_path = self.outbox_dir / "outbox.jsonl"
        env_disabled = os.environ.get("CRYPTO_TELEGRAM_DISABLED", "").strip().lower() in ("1", "true", "yes")
        self.telegram_enabled = bool(telegram_enabled) and (not env_disabled)
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        self.credentials_configured = bool(self.token and self.chat_id)
        self.explicit_dry_run = bool(dry_run)
        self.dry_run = (not self.telegram_enabled) or self.explicit_dry_run or (not self.credentials_configured)

    def send_text(self, text: str, kind: str = "signal", metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        ts_utc = utc_now_iso()
        if not self.telegram_enabled:
            mode = "TELEGRAM_DISABLED"
        elif self.dry_run:
            mode = "DRY_RUN_OUTBOX"
        else:
            mode = "TELEGRAM_LIVE_API"
        record: dict[str, Any] = {
            "sent_at_utc": ts_utc,
            "kind": kind,
            "delivery_mode": mode,
            "delivered": False,
            "message_text": text,
            "metadata": metadata or {},
        }

        if not self.telegram_enabled:
            record["note"] = "Telegram delivery disabled (migrated to ServerChan WeChat notifications); zero HTTP request sent"
        elif self.dry_run:
            record["note"] = (
                "Explicit dry_run=True; persisted safely to dry-run outbox"
                if self.explicit_dry_run and self.credentials_configured
                else "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not configured; persisted safely to dry-run outbox"
            )
        else:
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(
                        url,
                        json={"chat_id": self.chat_id, "text": text, "disable_web_page_preview": True},
                    )
                    record["http_status"] = resp.status_code
                    record["delivered"] = resp.status_code == 200
                    if resp.status_code != 200:
                        record["error"] = redact_secrets(resp.text[:300])
            except Exception as exc:
                record["error"] = redact_secrets(f"{type(exc).__name__}: {exc}")

        with self.outbox_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def _load_per_horizon_oos_gates(bt_dir: Path) -> dict[str, bool]:
    """Load strict per-horizon combined WF + Untouched Holdout OOS gate status (unbacktested horizons -> False)."""
    bt_report_path = bt_dir / "phase4_backtest_report.json"
    if not bt_report_path.exists():
        return {}
    try:
        bt_rep = json.loads(bt_report_path.read_text(encoding="utf-8"))
        per_h = bt_rep.get("per_horizon_combined_oos_gate", {})
        return {
            str(h): bool(v.get("passed_both_wf_and_untouched_holdout", False))
            for h, v in per_h.items()
        }
    except Exception:
        return {}


def run_phase6_notifications(
    cfg: AppConfig | None = None,
    dry_run: bool = False,
    allow_actionable_alerts: bool = False,
    emit_daily_summary: bool = True,
    write_report: bool = True,
) -> dict[str, Any]:
    """Evaluate Phase 6 per-horizon evidence & integrity gates and dispatch summary/alerts.

    Hard kill-switch: actionable trading alerts are strictly DISABLED unless BOTH
    `allow_actionable_alerts=True` AND `safety["PROFITABILITY_STATUS"] != "PROFITABILITY_NOT_PROVEN"`.
    """
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    actionable_kill_switch_active = (not allow_actionable_alerts) or (
        safety.get("PROFITABILITY_STATUS") == "PROFITABILITY_NOT_PROVEN"
    )

    paper_dir = assert_workspace_path(cfg.artifacts_dir / "paper")
    bt_dir = assert_workspace_path(cfg.artifacts_dir / "backtest")
    notif_dir = assert_workspace_path(cfg.artifacts_dir / "notifications")

    ledger = ProspectivePaperLedger(paper_dir, read_only=not write_report and not emit_daily_summary and actionable_kill_switch_active)
    integrity = ledger.verify_integrity()
    perf = ledger.summarize_prospective_performance()
    per_horizon_gates = _load_per_horizon_oos_gates(bt_dir)

    latest_preds: list[dict[str, Any]] = []
    ann_excl_ids = ledger._load_annotation_excluded_ids()
    cycle_path = paper_dir / "latest_paper_cycle_report.json"
    if cycle_path.exists():
        raw_latest = json.loads(cycle_path.read_text(encoding="utf-8")).get("latest_frozen_predictions", [])
        latest_preds = [
            r
            for r in raw_latest
            if str(r.get("model_version", "")) != "v1_test" and str(r.get("prediction_id", "")) not in ann_excl_ids
        ]
    if not latest_preds:
        live_all = ledger.list_all_predictions(exclude_synthetic_test=True)
        if live_all:
            latest_preds = [json.loads(r["payload_json"]) for r in live_all[-9:]]

    ncfg = cfg.notifications
    tg_enabled = bool(ncfg.get("telegram_enabled", False))
    notifier = TelegramNotifier(notif_dir, dry_run=dry_run, telegram_enabled=tg_enabled)

    gated_decisions: list[dict[str, Any]] = []
    sent_alerts: list[dict[str, Any]] = []
    sample_formatted_messages: list[str] = []

    for pred in latest_preds:
        horizon = str(pred.get("horizon", ""))
        # Strict per-horizon gate: unbacktested horizons (e.g. 15m) ALWAYS evaluate to False
        horizon_oos_passed = bool(per_horizon_gates.get(horizon, False))
        gate = evaluate_notification_gate(
            prediction=pred,
            oos_backtest_passed=horizon_oos_passed,
            min_calibrated_prob=float(ncfg.get("min_calibrated_prob_to_alert", 0.56)),
            min_net_ev=float(ncfg.get("min_net_ev_to_alert", 0.0015)),
            max_allowed_ece=float(ncfg.get("max_allowed_ece", 0.06)),
            require_oos_gate=bool(ncfg.get("require_oos_positive_ev_gate", True)),
            ledger_integrity_status=integrity["status"],
        )
        if actionable_kill_switch_active and gate["actionable_alert_allowed"]:
            gate = dict(gate)
            gate["actionable_alert_allowed"] = False
            gate["gate_passed"] = False
            gate["rejection_reasons"] = list(gate.get("rejection_reasons", [])) + [
                "actionable_trading_signals_disabled_by_safety_kill_switch"
            ]
        msg = format_signal_message_zh(pred)
        if len(sample_formatted_messages) < 3:
            sample_formatted_messages.append(msg)

        gated_decisions.append({"prediction": pred, "gate": gate})
        if (not actionable_kill_switch_active) and gate["actionable_alert_allowed"]:
            sent = notifier.send_text(
                msg,
                kind="actionable_signal",
                metadata={"prediction_id": pred.get("prediction_id"), "symbol": pred.get("symbol"), "horizon": horizon},
            )
            sent_alerts.append(sent)

    intel_fresh = check_local_intelligence_freshness(cfg)
    intel_label = str(intel_fresh["effective_label_zh"])
    daily_text = format_daily_summary_zh(perf, gated_decisions, intel_label, integrity["status"])
    if emit_daily_summary:
        summary_sent = notifier.send_text(daily_text, kind="daily_summary")
    else:
        summary_sent = {
            "delivery_mode": "SUPPRESSED_CONSOLIDATED_SUMMARY_USED",
            "delivered": False,
            "error": None,
        }

    report = {
        "phase": "PHASE_6_TELEGRAM_NOTIFICATIONS",
        "generated_at_utc": utc_now_iso(),
        "telegram_credentials_configured": notifier.credentials_configured,
        "delivery_mode": (
            "TELEGRAM_DISABLED"
            if not notifier.telegram_enabled
            else ("DRY_RUN_OUTBOX" if notifier.dry_run else "TELEGRAM_LIVE_API")
        ),
        "actionable_kill_switch_active": actionable_kill_switch_active,
        "ledger_integrity_status": integrity["status"],
        "per_horizon_oos_gates": per_horizon_gates,
        "oos_backtest_gate_passed": any(per_horizon_gates.values()),
        "signals_evaluated": len(gated_decisions),
        "actionable_alerts_emitted": len(sent_alerts),
        "signals_rejected_by_gate": sum(1 for g in gated_decisions if not g["gate"]["gate_passed"]),
        "sample_formatted_signal_zh": sample_formatted_messages,
        "daily_summary_zh": daily_text,
        "daily_summary_delivery": summary_sent["delivery_mode"],
        "daily_summary_delivered": bool(summary_sent.get("delivered", False)),
        "daily_summary_error": summary_sent.get("error"),
        "rejected_signal_audit": [
            {
                "prediction_id": g["prediction"].get("prediction_id"),
                "symbol": g["prediction"].get("symbol"),
                "horizon": g["prediction"].get("horizon"),
                "direction": g["prediction"].get("direction"),
                "rejection_reasons": g["gate"]["rejection_reasons"],
            }
            for g in gated_decisions
            if not g["gate"]["gate_passed"]
        ],
    }

    if write_report:
        (notif_dir / "phase6_notification_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return report
