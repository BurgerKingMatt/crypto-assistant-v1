"""Tests for Phase 5 immutable append-only prospective paper ledger and tamper detection."""

from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.paper.runner import _reconcile_price_from_1m_window
from crypto_assistant_v1.safety import PROJECT_ROOT


def _sample_pred() -> dict:
    return {
        "frozen_at_utc": "2026-12-13T05:00:00Z",
        "resolve_after_utc": "2026-12-13T05:15:00Z",
        "symbol": "BTC",
        "horizon": "15m",
        "model_version": "test_v1",
        "model_sha256": "abc123",
        "observed_price_okx": 92000.0,
        "verified_price_binance": 92005.0,
        "verified_price_bybit": 91998.0,
        "direction": "LONG",
        "calibrated_prob": 0.58,
        "net_ev_after_costs": 0.0020,
        "entry_zone_low": 91900.0,
        "entry_zone_high": 92100.0,
        "invalidation_price": 91000.0,
        "take_profit_price": 93500.0,
        "external_intel_label_zh": "中性",
        "data_quality_status": "PASS",
    }


def test_ledger_immutability_and_hash_chain() -> None:
    test_dir = PROJECT_ROOT / "artifacts" / "_pytest_tmp_ledger"
    # Clean slate inside workspace
    if test_dir.exists():
        for p in test_dir.glob("*"):
            p.unlink()
    ledger = ProspectivePaperLedger(test_dir)
    try:
        # Backdated live freeze blocked unless allow_backdated=True
        with pytest.raises(ValueError):
            ledger.freeze_prediction(_sample_pred(), allow_backdated=False)

        p1 = ledger.freeze_prediction(_sample_pred(), allow_backdated=True)
        assert ledger.verify_integrity()["status"] == "PASS"

        # Tampering with JSONL payload content without changing line count MUST FAIL verify_integrity()!
        orig_jsonl = ledger.pred_jsonl.read_text(encoding="utf-8")
        ledger.pred_jsonl.write_text(orig_jsonl.replace('"direction": "LONG"', '"direction": "SHORT"'), encoding="utf-8")
        assert ledger.verify_integrity()["status"] == "FAIL"
        ledger.pred_jsonl.write_text(orig_jsonl, encoding="utf-8")
        assert ledger.verify_integrity()["status"] == "PASS"

        # Attempt retroactive UPDATE -> MUST ABORT via SQLite trigger!
        with pytest.raises(sqlite3.IntegrityError):
            with sqlite3.connect(str(ledger.db_path)) as conn:
                conn.execute("UPDATE predictions SET direction = 'SHORT' WHERE prediction_id = ?", (p1["prediction_id"],))

        # Attempt DELETE -> MUST ABORT via SQLite trigger!
        with pytest.raises(sqlite3.IntegrityError):
            with sqlite3.connect(str(ledger.db_path)) as conn:
                conn.execute("DELETE FROM predictions WHERE prediction_id = ?", (p1["prediction_id"],))

        # Premature reconciliation before resolve_after_utc -> MUST raise ValueError!
        with pytest.raises(ValueError):
            ledger.record_outcome(
                {
                    "prediction_id": p1["prediction_id"],
                    "reconciled_at_utc": "2026-12-13T05:05:00Z",
                    "exit_price_okx": 92500.0,
                    "exit_reason": "HORIZON_EXPIRED",
                    "simulated_gross_return": 0.005,
                    "simulated_net_return": 0.0036,
                    "simulated_pnl_usdt_per_10k": 36.0,
                    "directional_correct": 1,
                }
            )

        # Valid reconciliation at maturity -> succeeds & chain passes!
        ledger.record_outcome(
            {
                "prediction_id": p1["prediction_id"],
                "reconciled_at_utc": "2026-12-13T05:16:00Z",
                "exit_price_okx": 92500.0,
                "verified_exit_binance": 92502.0,
                "verified_exit_bybit": 92499.0,
                "cross_exchange_diff_bps": 0.22,
                "exit_reason": "HORIZON_EXPIRED",
                "simulated_gross_return": 0.0054,
                "simulated_net_return": 0.0040,
                "simulated_pnl_usdt_per_10k": 40.0,
                "directional_correct": 1,
            }
        )
        ver = ledger.verify_integrity()
        assert ver["status"] == "PASS"
        assert ver["predictions_count"] == 1
        assert ver["outcomes_count"] == 1
    finally:
        if test_dir.exists():
            for p in test_dir.glob("*"):
                p.unlink()
            test_dir.rmdir()


def test_strict_1m_reconciliation_window_excludes_pre_freeze_and_post_maturity() -> None:
    """Regression test (Auditor B Finding #1): reconciliation MUST NOT scan before frozen_ts or after resolve_ts."""
    ts = pd.date_range("2026-12-13T05:15:00Z", periods=30, freq="1min", tz="UTC")
    df_1m = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * 30,
            "high": [101.0] * 30,
            "low": [99.0] * 30,
            "close": [100.0 + i for i in range(30)],
        }
    )
    # Inject extreme spike BEFORE freeze (05:20) and AFTER maturity (05:40)
    df_1m.loc[df_1m["timestamp"] == pd.Timestamp("2026-12-13T05:20:00Z"), "low"] = 1.0
    df_1m.loc[df_1m["timestamp"] == pd.Timestamp("2026-12-13T05:40:00Z"), "high"] = 999.0

    frozen = pd.Timestamp("2026-12-13T05:23:41Z")
    resolve = pd.Timestamp("2026-12-13T05:38:41Z")
    win, mat_px = _reconcile_price_from_1m_window(df_1m, frozen, resolve, fallback_live_mid=500.0, now_ts=pd.Timestamp("2026-12-13T06:30:00Z"))
    assert not win.empty
    assert win["timestamp"].min() == pd.Timestamp("2026-12-13T05:24:00Z")
    assert win["bar_close_utc"].max() == pd.Timestamp("2026-12-13T05:38:00Z")
    assert float(win["low"].min()) == 99.0
    assert float(win["high"].max()) == 101.0
    # Maturity price comes from the 05:37..05:38 bar close (index 22 -> 122.0), NOT delayed live 500.0!
    assert mat_px == 122.0
