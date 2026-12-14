# CRYPTO_ASSISTANT_V1 Phase 9 — Independent Operational Reliability, Ledger Integrity, Security & Isolation Audit (Round 1)

- **Auditor Subagent ID**: `e41d9efb-eda2-4d6f-a9ce-276585413236`
- **Completed At (UTC)**: `2026-12-13T06:45:58Z`
- **Overall Round-1 Verdict**: `BLOCKED_REPAIR_REQUIRED`

**Summary**: Cryptographic prospective ledger integrity, V1 frozen artifact preservation, zero secret leakage, zero fabricated Gemini/Telegram calls, zero unvalidated signal dispatch, and workspace/LaunchAgents/sibling-project isolation all **PASS**. However, **4 `[BLOCKING]`** and **4 `[MAJOR]`** real engineering defects were empirically verified in LaunchAgent network/exception resilience, duplicate-bar reconciliation & sleep-gap catch-up, and the prospective microstructure collector (Challengers G & H), plus incomplete safety-contract env vars in the 4 plists and watchdog blind spots.

---

## Audited Dimensions Pass/Fail Matrix

| # | Audited Dimension | Verdict | Evidence Summary |
|---|---|---|---|
| 1 | **Operational Reliability & macOS LaunchAgents** | **FAIL (`[BLOCKING]`)** | `plutil -lint` 4/4 PASS, space-safe `ProgramArguments` XML & symlinked `.venv` resolve `PROJECT_ROOT` cleanly, `08:05` matches host `CST +0800`, `fcntl.flock` avoids unlink-race. **HOWEVER**: clean launchd `env -i` lacks proxy (`ConnectError [Errno 8]`), zero `try/except` around OKX network calls causes unhandled daemon crashes, duplicate-bar branch skips reconciliation despite comment, sleep-gap only logs and >24h gaps orphan pending preds, verifier outage fails OPEN, and Watchdog misses stale microstructure stream & crashes on corrupt JSON (Findings 1, 2, 4, 6). |
| 2 | **Microstructure Collector (Challengers C / G / H)** | **FAIL (`[BLOCKING]`)** | OKX SWAP `sz * ctVal * px` contract-unit math verified correct against OKX v5 docs. **HOWEVER**: Challenger G `imbalance_persistence_streak` resets every invocation, uses `0.15` instead of pre-registered `0.35`, and with LaunchAgent `n_snapshots=3` can mathematically NEVER reach `min_consecutive_snapshots=4`; Challenger H wall detector falsely marks 28 scrolled-off opposite-side walls as `WALL_ABSORBED`, ignores trade `side`, double-counts trades across BID/ASK (15 slices), and flags `$106` dust as walls; `_load_ct_vals()` reads wrong JSON key `"instruments"` (Findings 3A, 3B, 7). |
| 3 | **Prospective Paper Ledger Integrity** | **PASS** | `verify_integrity()` = `PASS` (`0` errors, 27 preds / 6 outcomes / 21 pending, full SQLite+JSONL parity, all 4 immutability triggers active). Exact 64-char SHA-256 prefix match proves all 18 original V1 predictions and 3 original outcomes are 100% unaltered; newly reconciled losing directional call (`out 4`, BTC 15m `directional_correct=0`) preserved honestly. |
| 4 | **V1 Frozen Artifacts Preservation** | **PASS** | All 9 `artifacts/models/model_*.joblib`, all 3 `CRYPTO_ASSISTANT_V1_*.md/json`, `configs/`, `artifacts/backtest/`, `data/core`, `data/intelligence`, `data/rwa_isolated` (228/234 manifest files) match exact V1 SHA-256. Only the 6 expected live append-only paper/notification files changed. |
| 5 | **Safety Contract Enforcement** | **FAIL (`[MAJOR]`)** | `safety.py`, `configs/safety_contract.yaml`, `CRYPTO_PHASE9_VERDICTS.json`, and Chinese reports enforce all 6 invariants, **but** all 4 `.plist` files omit `execution_authorized=false` and `PROFITABILITY_STATUS=PROFITABILITY_NOT_PROVEN` (Finding 5). |
| 6 | **Secrets, Credentials & Non-Fabrication** | **PASS** | 137 workspace text files scanned: 0 leaked secrets, no `.env` present. Zero private exchange endpoints/keys. Gemini honestly reports `FALLBACK_DETERMINISTIC_CREDENTIAL_MISSING`. Telegram honestly reports `DRY_RUN_OUTBOX` with `0` actionable alerts emitted. |
| 7 | **Cross-Project & `~/Library/LaunchAgents` Isolation** | **PASS** | Zero `com.cryptoassistant.*` plists in `~/Library/LaunchAgents`. Zero sibling projects modified. Zero sibling paths referenced. |
| 8 | **Report & Verdicts Accuracy** | **FAIL (`[MAJOR]`)** | Quantitative figures match source JSONs, **however** `CRYPTO_PHASE9_OPERATIONAL_READINESS_ZH.md` L40 overstates sleep-gap catch-up (`并触发补账`), L14-17 reflects incomplete plist env vars, and `reports.py` hardcodes several prose metrics instead of interpolating JSON (Findings 2, 5, 9). |

---

## Numbered Audit Findings

1. **`[BLOCKING]` Unhandled Network / Proxy / Corrupt-State Crashes Under macOS LaunchAgents** (`ops_service.py`, `microstructure_collector.py`, `install_launchagents.sh`).
2. **`[BLOCKING]` Duplicate-Bar Branch Skips Outcome Reconciliation AND Sleep/Restart Gap Catch-Up Is Log-Only (With >24h Orphan Bug)** (`ops_service.py`, `paper/runner.py`).
3. **3A `[BLOCKING]` Challenger G `imbalance_persistence_streak` Resets Every Daemon Run, Uses Wrong Threshold (`0.15` vs `0.35`), and Can Never Reach `4` Under LaunchAgent** (`microstructure_collector.py`, `run_phase9_ops_marketdata.py`).
4. **3B `[BLOCKING]` Challenger H Wall Detector Falsely Marks Scrolled-Off Opposite-Side Walls as `WALL_ABSORBED`, Ignores Trade Side, Double-Counts Trades Across BID/ASK, and Classifies `$100` Dust as Walls** (`microstructure_collector.py`).
5. **`[MAJOR]` Cross-Exchange Discrepancy Gate Fails OPEN When Both Binance and Bybit Are Unreachable** (`ops_service.py`).
6. **`[MAJOR]` All 4 macOS LaunchAgent Plists Omit `execution_authorized=false` and `PROFITABILITY_STATUS=PROFITABILITY_NOT_PROVEN`** (`ops/launchd/*.plist`, `reports.py`, `test_phase9_research_and_ops.py`).
7. **`[MAJOR]` Watchdog Blind to Dead Microstructure Collector, Always Exits 0, and Unhandled Corrupt State** (`ops_service.py`, `run_phase9_ops_watchdog.py`).
8. **`[MAJOR]` `_load_ct_vals()` Parses Non-Existent `"instruments"` Key and Silently Ignores `okx_instrument_specs.json`** (`microstructure_collector.py`).
9. **`[MINOR]` Daily Summary Hides Live Telegram HTTP Failures & Operational Integration Tests Missing** (`ops_service.py`, `telegram.py`, `test_phase9_research_and_ops.py`).
10. **`[MINOR]` Script, Concurrency, Timestamp, and Report-Template Hardening** (`install_launchagents.sh`, `microstructure_collector.py`, `ops_service.py`, `reports.py`).
