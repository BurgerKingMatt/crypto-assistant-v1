"""macOS LaunchAgent entry point: Isolated scheduled refresh for SOXL and Cybersecurity RWA (CRWD, PANW, OKTA, NET)."""

from __future__ import annotations

import json
import sys

from crypto_assistant_v1.config import format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.phase9.ops_service import _append_ops_event
from crypto_assistant_v1.rwa.cybersecurity import run_scheduled_rwa_refresh
from crypto_assistant_v1.safety import SafetyViolationError, assert_safety_contract, assert_workspace_path, redact_secrets


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    ops_dir = assert_workspace_path(cfg.artifacts_dir / "phase9" / "ops")
    try:
        rep = run_scheduled_rwa_refresh(cfg, refresh_1h_bars=True)
        soxl = (rep.get("separate_soxl_module") or {}).get("soxl_data") or {}
        summary = {
            "status": rep.get("status"),
            "refreshed_at_utc": rep.get("refreshed_at_utc"),
            "refreshed_at_beijing": rep.get("refreshed_at_beijing"),
            "us_session_status": (rep.get("us_exchange_session") or {}).get("session_status"),
            "basis_regime_label": (rep.get("us_exchange_session") or {}).get("basis_regime_label"),
            "instruments_refreshed": rep.get("instruments_refreshed"),
            "soxl_okx_last": (soxl.get("okx_perp_snapshot") or {}).get("last"),
            "soxl_us_close": soxl.get("underlying_regular_close_usd"),
            "soxl_basis_bps": soxl.get("okx_swap_last_vs_us_close_bps"),
            "rwa_intel_status": (rep.get("external_intelligence") or {}).get("status"),
            "strictly_isolated_from_core_btc_eth_sol": True,
            "soxl_profitability_validated": False,
            "errors_count": len(rep.get("errors") or []),
        }
        _append_ops_event(ops_dir, "RWA_SOXL_REFRESH_COMPLETED", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if rep.get("status") == "ERROR_NO_QUOTES":
            sys.exit(1)
    except SafetyViolationError:
        raise
    except Exception as exc:
        now_iso = utc_now_iso()
        err = redact_secrets(f"{type(exc).__name__}: {exc}")
        out = {
            "status": "ERROR_RWA_REFRESH",
            "timestamp_utc": now_iso,
            "timestamp_beijing": format_beijing(now_iso),
            "error": err,
        }
        _append_ops_event(ops_dir, "RWA_SOXL_REFRESH_ERROR", {"error": err})
        print(json.dumps(out, indent=2, ensure_ascii=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
