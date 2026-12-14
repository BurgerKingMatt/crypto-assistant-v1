"""Phase 9 Section 1: Independent reconciliation of the 234-file manifest, ledger, and Phase 4 backtests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.backtest.engine import BacktestConfig, run_portfolio_backtest
from crypto_assistant_v1.backtest.margin import load_okx_mmr_tiers
from crypto_assistant_v1.backtest.metrics import evaluate_backtest_metrics
from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.manifest import sha256_file
from crypto_assistant_v1.models.targets import horizon_to_bars
from crypto_assistant_v1.models.training import _re_gate_for_spot
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def run_evidence_reconciliation(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Verify the existing 234-file SHA-256 manifest, paper ledger, and independently reproduce Phase 4 metrics."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()

    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify existing manifest SHA-256 checksums
    manifest_path = PROJECT_ROOT / "manifests" / "evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_total = int(manifest["summary"]["total_indexed_files"])
    mismatches: list[str] = []
    missing: list[str] = []
    verified_count = 0
    for _, items in manifest["files"].items():
        for it in items:
            fp = PROJECT_ROOT / it["path"]
            if not fp.is_file():
                missing.append(it["path"])
            elif sha256_file(fp) != it["sha256"]:
                mismatches.append(it["path"])
            else:
                verified_count += 1

    # 2. Verify frozen models & prospective ledger untouched
    ledger = ProspectivePaperLedger(cfg.artifacts_dir / "paper")
    ledger_integrity = ledger.verify_integrity()
    ledger_perf = ledger.summarize_prospective_performance()

    # 3. Independently reproduce ALL 15 Walk-Forward OOS Phase 4 strategies from saved wf_oos_signals_*.parquet
    p4 = json.loads((cfg.artifacts_dir / "backtest" / "phase4_backtest_report.json").read_text(encoding="utf-8"))
    mmr_tiers = load_okx_mmr_tiers(cfg.data_dir / "core" / "specs" / "okx_instrument_specs.json")
    perp_params = CostParameters(**p4["cost_assumptions"]["perp"])
    spot_params = CostParameters(**p4["cost_assumptions"]["spot"])
    spot_cm = TransactionCostModel(spot_params)
    min_net_ev = float(cfg.backtest.get("min_net_ev_threshold", 0.0010))

    repro_checks: list[dict[str, Any]] = []
    repro_all_exact = True
    for horizon in ("4h", "12h", "24h"):
        sig_map = {
            sym: pd.read_parquet(cfg.artifacts_dir / "backtest" / f"wf_oos_signals_{sym}_{horizon}.parquet")
            for sym in cfg.core_instruments
        }
        spot_map = {sym: _re_gate_for_spot(df, spot_cm, min_net_ev) for sym, df in sig_map.items()}
        h_bars = horizon_to_bars(horizon, "1h")
        for mtype, lev, allow_s, cparams, smap in (
            ("spot", 1.0, False, spot_params, spot_map),
            ("perp", 1.0, True, perp_params, sig_map),
            ("perp", 2.0, True, perp_params, sig_map),
            ("perp", 3.0, True, perp_params, sig_map),
            ("perp", 5.0, True, perp_params, sig_map),
        ):
            lbl = f"{mtype}_{int(lev)}x"
            ref = p4["walk_forward_oos_by_horizon_and_leverage"][horizon][lbl]
            bt = run_portfolio_backtest(
                smap,
                BacktestConfig(
                    initial_capital_usdt=50_000.0,
                    market_type=mtype,
                    leverage=lev,
                    horizon_bars=h_bars,
                    allow_short=allow_s,
                    cost_params=cparams,
                ),
                mmr_tiers=mmr_tiers,
            )
            m = evaluate_backtest_metrics(
                bt,
                daily_profit_target_usdt=float(cfg.backtest.get("daily_profit_target_usdt", 200.0)),
                bootstrap_iterations=int(cfg.backtest.get("bootstrap_iterations", 2000)),
                bootstrap_block_days=int(cfg.backtest.get("bootstrap_block_days", 5)),
                ruin_dd_threshold=float(cfg.backtest.get("ruin_drawdown_threshold", 0.30)),
            )
            net_diff = abs(float(m["net_profit_usdt"]) - float(ref["net_profit_usdt"]))
            sh_diff = abs(float(m["sharpe_ratio"]) - float(ref["sharpe_ratio"]))
            tr_match = int(m["trade_count"]) == int(ref["trade_count"])
            exact = (net_diff <= 0.02) and (sh_diff <= 0.002) and tr_match
            if not exact:
                repro_all_exact = False
            repro_checks.append(
                {
                    "strategy": f"WF|{horizon}|{lbl}",
                    "reported_net_usdt": ref["net_profit_usdt"],
                    "reproduced_net_usdt": m["net_profit_usdt"],
                    "net_diff_usdt": round(net_diff, 4),
                    "reported_trades": ref["trade_count"],
                    "reproduced_trades": m["trade_count"],
                    "reported_sharpe": ref["sharpe_ratio"],
                    "reproduced_sharpe": m["sharpe_ratio"],
                    "exact_match": exact,
                }
            )

    now_utc = utc_now_iso()
    report = {
        "section": "PHASE_9_SECTION_1_RECONCILIATION",
        "reconciled_at_utc": now_utc,
        "reconciled_at_beijing": format_beijing(now_utc),
        "safety_contract": safety,
        "manifest_verification": {
            "manifest_path": "manifests/evidence_manifest.json",
            "expected_files": manifest_total,
            "verified_exact_sha256": verified_count,
            "missing_files": missing,
            "mismatched_files": mismatches,
            "status": "PASS" if (verified_count == manifest_total and not missing and not mismatches) else "FAIL",
        },
        "frozen_models_and_ledger": {
            "frozen_joblib_models_preserved": len(list((cfg.artifacts_dir / "models").glob("model_*.joblib"))),
            "ledger_integrity": ledger_integrity,
            "prospective_performance": ledger_perf,
        },
        "phase4_wf_reproduction": {
            "strategies_checked": len(repro_checks),
            "all_exact_reproduced": repro_all_exact,
            "details": repro_checks,
        },
    }
    (out_dir / "reconciliation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
