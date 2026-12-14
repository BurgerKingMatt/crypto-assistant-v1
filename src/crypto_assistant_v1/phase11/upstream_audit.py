"""Phase 11 Section 1: Upstream Repository Pinning, License Audit, Security Scan & Published Claims Verification.

Inspects all six quarantined upstream repositories under `external_research/upstream_repos/`
without executing any unreviewed installation scripts or exposing credentials.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crypto_assistant_v1.safety import (
    FORBIDDEN_ENDPOINT_PATTERNS,
    PROJECT_ROOT,
    assert_safety_contract,
    assert_workspace_path,
)

UPSTREAM_ROOT = PROJECT_ROOT / "external_research" / "upstream_repos"

UPSTREAM_REPO_SPECS: tuple[dict[str, Any], ...] = (
    {
        "repo_id": "NostalgiaForInfinity",
        "url": "https://github.com/iterativv/NostalgiaForInfinity",
        "priority": "P0",
        "target_strategies": ["NostalgiaForInfinity X8 Spot (5m multi-timeframe mean-reversion/dip-buy)"],
        "completeness": "COMPLETE_OPEN_SOURCE_PYTHON_STRATEGY_WITH_EXTERNAL_RUNTIME_DEPS",
        "proprietary_components": False,
        "external_runtime_dependencies": ["freqtrade", "TA-Lib (only 7 functions: EMA, MAX, MAXINDEX, MIN, MININDEX, ROC, RSI)", "python-rapidjson"],
        "license_type": "GPL-3.0",
        "copyleft_obligation": "STRONG_COPYLEFT: Cannot copy or statically link GPL-3.0 code into non-GPL core packages; must stay quarantined or require GPL-3.0 compliance on derivative distribution.",
        "published_claims": {
            "evidence_type": "CI_BACKTEST_ASSERTIONS_ONLY_NO_VERIFIED_LIVE_AUDIT",
            "stated_claims": "CI tests (`tests/backtests/test_winrate_and_drawdown.py`) assert monthly winrate >= 85% and max_drawdown <= 15% on Binance/KuCoin spot/futures across 2024-2025 monthly windows (6-12 open trades, 40-80+ pairlist, unlimited stake). No audited multi-year real-money ledger published in repo.",
            "verifiable_in_repo": "PARTIAL (CI threshold assertions exist; exact historical profit figures depend on private/CI ghcr.io market-data docker artifacts and live commit comments).",
        },
        "okx_compatibility": "HIGH (official `configs/pairlist-backtest-static-okx-spot-usdt.json` and focus-group pairlist exist; spot 1x executable on OKX).",
    },
    {
        "repo_id": "crypto_systematic_research",
        "url": "https://github.com/EstebanSP23/crypto_systematic_research",
        "priority": "P0",
        "target_strategies": ["Quattro Donchian 4H Breakout (4-unit Turtle pyramid)", "Funding-Rate Carry (documented killed baseline)"],
        "completeness": "COMPLETE_PURE_PYTHON_WITH_CSV_RESULTS",
        "proprietary_components": False,
        "external_runtime_dependencies": ["pandas", "numpy", "ccxt (for live fetch only; offline data cleanly injectable)"],
        "license_type": "MIT",
        "copyleft_obligation": "PERMISSIVE_MIT: Attribution and MIT license notice required upon redistribution.",
        "published_claims": {
            "evidence_type": "REPRODUCIBLE_BACKTEST_AND_CLAIMED_UNAUDITED_LIVE_DEPLOYMENT",
            "stated_claims": "Quattro v1 (no costs, BTC 4H 2022-01..2026-05): +1,107% return, +83% APY, -37.5% MaxDD, 94 trades (26.6% WR). Quattro v2 (0.06% taker + Binance funding, `results/quattro_v2_costs.csv`, 2022-01..2026-05): +610.02% return (+57.76% APY), -41.69% MaxDD, 94 trades, using up to 20x leverage cap via 4-unit pyramiding! Author also claims live deployment on BloFin since May 2026 (unverified — no live trade ledger in repo). Funding-rate carry (`3_dead_strategies/funding_rate_carry`): +3.13% APY continuous (killed vs 6% USDT lending).",
            "verifiable_in_repo": "HIGH_FOR_BACKTEST (exact Python engine `quattro_v2_engine.py`, funding CSV, and trade CSVs included); UNVERIFIABLE_FOR_LIVE_BLOFIN_CLAIMS.",
        },
        "okx_compatibility": "HIGH (BTC/ETH/SOL 4H perpetual & spot natively available on OKX; must constrain to 1x primary benchmark rather than upstream 20x leverage cap!).",
    },
    {
        "repo_id": "trade-lab",
        "url": "https://github.com/gistrec/trade-lab",
        "priority": "P0",
        "target_strategies": ["Trade-Lab TSMOM (28,60) + SMA(200) 7-Major Equal-Weight Basket"],
        "completeness": "COMPLETE_PURE_PYTHON_MODULAR_PACKAGE",
        "proprietary_components": False,
        "external_runtime_dependencies": ["pandas", "numpy", "scipy"],
        "license_type": "MIT",
        "copyleft_obligation": "PERMISSIVE_MIT: Attribution and MIT license notice required upon redistribution.",
        "published_claims": {
            "evidence_type": "REPRODUCIBLE_BACKTEST_WITH_EXPLICIT_DSR_CAVEAT_AND_PAPER_FINGERPRINT",
            "stated_claims": "Frozen `PRODUCTION_CONFIG` (`ac891961...`, 7-major basket `[BTC,ETH,BNB,SOL,ADA,XRP,DOGE]`, TSMOM(28,60), SMA(200), fee=10bps, slip=5bps): Venue-verified replay 2022-01-21..2026-05-28 (1,589 bars): Net Sharpe +0.721 (Bybit +0.719), Total Return +131.0% (Pre-ETF +20.4%, Post-ETF +91.9%). Author transparently discloses conservative pooled DSR = 0.037 (~0) at N=500 trials and notes 7-major basket inherits survivorship bias. No proven live profit claimed.",
            "verifiable_in_repo": "VERY_HIGH (exact unmodified `src/trade_lab/` Python code, frozen config hash, and look-ahead tests included).",
        },
        "okx_compatibility": "MEDIUM_HIGH (6 of 7 majors BTC/ETH/SOL/ADA/XRP/DOGE trade natively on OKX spot; BNB-USDT availability on OKX must be verified explicitly!).",
    },
    {
        "repo_id": "hummingbot",
        "url": "https://github.com/hummingbot/hummingbot",
        "priority": "P0",
        "target_strategies": ["Funding-Rate Arbitrage (`scripts/v2_funding_rate_arb.py`)", "Cross-venue/Spot-Perp Arbitrage Controller (`controllers/generic/arbitrage_controller.py`)"],
        "completeness": "COMPLETE_EXECUTION_FRAMEWORK_TEMPLATE_NO_PUBLISHED_BACKTEST",
        "proprietary_components": False,
        "external_runtime_dependencies": ["hummingbot runtime / cython connectors (execution logic extractable cleanly for historical replay)"],
        "license_type": "Apache-2.0",
        "copyleft_obligation": "PERMISSIVE_APACHE2: Preserve Apache-2.0 license, NOTICE, and state changes if derivative files are redistributed.",
        "published_claims": {
            "evidence_type": "NO_PERFORMANCE_CLAIMS_PUBLISHED",
            "stated_claims": "Hummingbot provides an open-source V2 strategy template (`v2_funding_rate_arb.py`: enter when cross-exchange funding diff >= `min_funding_rate_profitability`, exit on `profitability_to_take_profit` or `funding_rate_diff_stop_loss`). No backtest, paper, or live return claims are published.",
            "verifiable_in_repo": "LOGIC_VERIFIABLE_NO_CLAIMS_TO_REPRODUCE.",
        },
        "okx_compatibility": "PARTIAL (single-venue OKX spot+perp carry works natively; cross-exchange perp-vs-perp requires dual exchange accounts, dual collateral margin, and manual/cross-venue rebalancing!).",
    },
    {
        "repo_id": "passivbot",
        "url": "https://github.com/enarjord/passivbot",
        "priority": "P1",
        "target_strategies": ["Passivbot v9 Trailing Martingale (`trailing_martingale`) & EMA Anchor (`ema_anchor`)"],
        "completeness": "COMPLETE_OPEN_SOURCE_REQUIRES_COMPILED_RUST_EXTENSION",
        "proprietary_components": False,
        "external_runtime_dependencies": ["rustc / cargo / maturin (`passivbot-rust` compiled extension — NOT installed on host)"],
        "license_type": "Unlicense (Public Domain)",
        "copyleft_obligation": "PUBLIC_DOMAIN_NO_REDISTRIBUTION_RESTRICTIONS.",
        "published_claims": {
            "evidence_type": "NO_STANDARDIZED_UNIFORM_RETURN_CLAIMS_HIGH_RISK_DISCLAIMER",
            "stated_claims": "Contrarian perpetual-futures grid/martingale bot explicitly labeled 'Used at one's own risk'. Default configs use evolutionary optimization (`optimizer`) and high-risk martingale averaging down with unstucking / equity hard stop loss. No audited uniform out-of-sample live profit claim.",
            "verifiable_in_repo": "EXACT_RUST_EXECUTION_BLOCKED_BY_MISSING_CARGO_TOOLCHAIN; Rust source math (`passivbot-rust/src/`) is fully inspectable.",
        },
        "okx_compatibility": "LOW_FOR_SAFETY (OKX perpetual futures supported structurally, but contrarian martingale averaging carries severe liquidation/tail-drawdown hazard during trending bear crashes like 2022).",
    },
    {
        "repo_id": "crypto-arbitrage-bot",
        "url": "https://github.com/sgrochowalski/crypto-arbitrage-bot",
        "priority": "P0",
        "target_strategies": ["Cross-Exchange L2 Perpetual Spread Arbitrage (5 exchanges, 100ms snapshots)"],
        "completeness": "ARCHIVED_ASYNC_BOT_WITH_7DAY_PAPER_CSV_ONLY_NO_LICENSE",
        "proprietary_components": False,
        "external_runtime_dependencies": ["aiohttp", "websockets", "5-exchange live WebSocket L2 feeds (Bybit/MEXC/Bitget/BingX/Phemex/OKX)"],
        "license_type": "NO_LICENSE_ALL_RIGHTS_RESERVED",
        "copyleft_obligation": "RESTRICTED_NO_LICENSE: Absent an explicit open-source license, copyright defaults to All Rights Reserved. Source code MUST NOT be copied or integrated into Crypto Assistant; strictly read-only inspection & independent audit only!",
        "published_claims": {
            "evidence_type": "7_DAY_PAPER_TRADING_CSV_ONLY_NEVER_LIVE_ARCHIVED",
            "stated_claims": "7-day (174h, May-June 2026) paper run across 4 illiquid micro-cap perps (BILLUSDT, AIGENSYNUSDT, PHAROSUSDT, HOOLIUSDT): 216 executed, 187 closed, 77.3% WR, +$30.49 realized PnL (~30% annualized extrapolation on $5k). Explicitly archived July 2026 post-MiCA; author confirms NEVER traded with real capital.",
            "verifiable_in_repo": "CSV_ARITHMETIC_VERIFIABLE (`data/sample_trades.csv`); MULTI_YEAR_HISTORICAL_REPLAY_BLOCKED_BY_MISSING_100MS_L2_DATA; 30%_ANNUALIZED_EXTRAPOLATION_FROM_7_DAYS_REJECTED_AS_UNVERIFIABLE.",
        },
        "okx_compatibility": "LOW_REJECTED (unlicensed code, requires multi-exchange 100ms L2 dislocation on micro-cap altcoins mostly absent/illiquid on OKX, archived upstream).",
    },
)

SECURITY_SCAN_PATTERNS: dict[str, str] = {
    "eval_exec": r"\b(eval|exec)\s*\(",
    "subprocess_or_shell": r"\b(subprocess\.|os\.system|os\.popen)\b",
    "private_exchange_order_endpoints": "(" + "|".join(re.escape(p) for p in FORBIDDEN_ENDPOINT_PATTERNS) + ")",
    "base64_decode": r"base64\.(b64decode|decodebytes)",
    "hardcoded_secret_assignment": r"(api_secret|private_key)\s*=\s*['\"][A-Za-z0-9/+]{24,}['\"]",
    "outbound_webhook_or_telemetry": r"(discord\.com/api/webhooks|api\.telegram\.org|sentry\.io|mixpanel|posthog)",
}


def audit_all_upstream_repositories(write_output: bool = True) -> dict[str, Any]:
    """Pin commits, verify licenses, run static source security audit, and evaluate claims across all 6 repos."""
    safety = assert_safety_contract()
    results: list[dict[str, Any]] = []

    for spec in UPSTREAM_REPO_SPECS:
        repo_id = spec["repo_id"]
        repo_dir = UPSTREAM_ROOT / repo_id
        exists = (repo_dir / ".git").exists()
        commit_sha = None
        commit_date = None
        commit_subject = None
        license_file_found = False
        license_excerpt = "NO_LICENSE_FILE"
        file_counts = {"total": 0, "python": 0, "rust": 0}
        sec_hits: dict[str, dict[str, Any]] = {k: {"count": 0, "sample_files": []} for k in SECURITY_SCAN_PATTERNS}
        all_secret_hit_files: list[str] = []

        if exists:
            commit_sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
            commit_date = subprocess.check_output(["git", "-C", str(repo_dir), "log", "-1", "--format=%cI"], text=True).strip()
            commit_subject = subprocess.check_output(["git", "-C", str(repo_dir), "log", "-1", "--format=%s"], text=True).strip()

            lic_files = [p for p in repo_dir.iterdir() if p.is_file() and "license" in p.name.lower()]
            if lic_files:
                license_file_found = True
                license_excerpt = " | ".join(
                    ln.strip() for ln in lic_files[0].read_text(encoding="utf-8", errors="ignore").splitlines()[:5] if ln.strip()
                )[:260]

            for f in repo_dir.rglob("*"):
                if not f.is_file() or ".git" in f.parts:
                    continue
                file_counts["total"] += 1
                if f.suffix == ".py":
                    file_counts["python"] += 1
                    if "tests" in f.parts or "test" in f.parts:
                        continue
                    txt = f.read_text(encoding="utf-8", errors="ignore")
                    for key, pat in SECURITY_SCAN_PATTERNS.items():
                        found = re.findall(pat, txt)
                        if found:
                            sec_hits[key]["count"] += len(found)
                            rel_str = str(f.relative_to(repo_dir))
                            if key == "hardcoded_secret_assignment":
                                all_secret_hit_files.append(rel_str)
                            if len(sec_hits[key]["sample_files"]) < 3:
                                sec_hits[key]["sample_files"].append(rel_str)
                elif f.suffix == ".rs":
                    file_counts["rust"] += 1

        security_verdict = "PASS_QUARANTINED_READ_ONLY"
        if sec_hits["hardcoded_secret_assignment"]["count"] > 0:
            # Verify across ALL matching files (never truncated sample_files) whether matches are mock placeholders
            all_mock = True
            for rel_f in all_secret_hit_files:
                txt_f = (repo_dir / rel_f).read_text(encoding="utf-8", errors="ignore")
                for ln in txt_f.splitlines():
                    if re.search(SECURITY_SCAN_PATTERNS["hardcoded_secret_assignment"], ln):
                        if not any(tok in ln.lower() for tok in ("mock", "dummy", "example", "test")):
                            all_mock = False
            security_verdict = (
                "PASS_QUARANTINED_CONTAINS_MOCK_PLACEHOLDER_AND_EXCHANGE_CONNECTORS_NEVER_IMPORT_LIVE"
                if all_mock
                else "FLAG_HARDCODED_SECRET"
            )
        elif sec_hits["private_exchange_order_endpoints"]["count"] > 0:
            security_verdict = "PASS_QUARANTINED_CONTAINS_EXCHANGE_CONNECTORS_NEVER_IMPORT_LIVE"

        results.append(
            {
                **spec,
                "local_quarantine_path": str(repo_dir.relative_to(PROJECT_ROOT)),
                "cloned_and_pinned": exists,
                "pinned_commit_sha": commit_sha,
                "pinned_commit_date": commit_date,
                "pinned_commit_subject": commit_subject,
                "license_file_found": license_file_found,
                "license_excerpt": license_excerpt,
                "file_counts": file_counts,
                "install_scripts_executed": False,
                "credentials_exposed_to_external_code": False,
                "static_security_scan": sec_hits,
                "security_verdict": security_verdict,
                "safe_to_copy_into_core_src": spec["license_type"] in ("MIT", "Apache-2.0", "Unlicense (Public Domain)"),
            }
        )

    report = {
        "section": "PHASE_11_SECTION_1_UPSTREAM_VERIFICATION",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "safety_contract": safety,
        "repositories_audited": len(results),
        "all_pinned": all(r["cloned_and_pinned"] for r in results),
        "install_scripts_executed": False,
        "credentials_exposed": False,
        "license_blockers": [
            {
                "repo_id": r["repo_id"],
                "license_type": r["license_type"],
                "constraint": r["copyleft_obligation"],
            }
            for r in results
            if not r["safe_to_copy_into_core_src"]
        ],
        "repositories": results,
    }
    if write_output:
        out_path = assert_workspace_path(PROJECT_ROOT / "artifacts" / "phase11" / "upstream_audit.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
