# Phase 10 Round-2 Independent Operational Acceptance, LaunchAgent Deployment, Concurrency, Ledger Integrity, Security & Isolation Re-Audit Report

- **Auditor Subagent ID**: `512cd8d6-0b9c-4330-ab61-d4d0864828df`
- **Completed At (UTC)**: `2026-12-13T08:23:39Z`
- **Audit Mode**: Fresh-Context, Read-Only, Adversarial Re-Audit
- **Round-2 Verdict**: **`BLOCKED_REPAIR_REQUIRED`**
- **Open Defect Count**: **`0 [BLOCKING]`**, **`2 [MAJOR]`**, **`1 [MINOR]`**
- **Round-1 Finding Dispositions**: `4 CLOSED_VERIFIED`, `2 STILL_OPEN` (surgical residual `[MAJOR]` gaps — zero `[BLOCKING]` defects remain)

---

## Summary

- **Verified Live Healthy**: `4/4` repo + `4/4` installed LaunchAgents pass `plutil -lint` with all 6 safety env vars and 0 secrets / 0 `@` proxy credentials; `84/84` non-Crypto LaunchAgents unchanged; `93/93` `data/core/` and `9/9` frozen `.joblib` models exact SHA-256 match; both live SQLite ledgers (`paper_ledger.db` 63/15, `prospective_cohorts.db` 432/32/27) passed independent all-column + JSONL audit (`errors=[]`); WAL bytes `(2, 2)` verified on both DBs; live overlap `watchdog` vs `marketdata` returned `DEFERRED_MARKETDATA_ACTIVE` cleanly with `0 B` stderr across all 4 logs; `dailysummary` appended exactly `1` line (`line 13`) to `outbox.jsonl` and `run_phase10_collect_acceptance.py` appended `0` lines; `phase4_backtest_report.json` authentic.
- **Dispositions**:
  - Finding 1 (`[BLOCKING]` Concurrency, per-symbol watermarks, atomic state, bar-tag IDs): **`CLOSED_VERIFIED`**
  - Finding 2 (`[BLOCKING]` -> downgraded to **`[MAJOR]` `STILL_OPEN`**): Residual threshold mismatch (`last_gap > 120.0` at `prospective_cohorts.py:1055` vs `max_gap = 60.0` for `15m` at `:1126`) can deadlock `15m` slots after >60m sleep when missing only final bar (`last_gap=61..119s`); missing `allow_live_network_catchup=True` unit test.
  - Finding 3 (`[MAJOR]` SQLite short commits, WAL, `busy_timeout=30000`, `marketdata.lock` deferral): **`CLOSED_VERIFIED`**
  - Finding 4 (`[MAJOR]` Single consolidated summary, hard actionable kill-switch, API error surfacing): **`CLOSED_VERIFIED`**
  - Finding 5 (`[MAJOR]` **`STILL_OPEN`**): `ProspectiveCohortLedger.verify_integrity()` omits all 21 numeric/PnL/prob/accuracy/`cluster_day_utc` columns from SQLite column<->payload verification, plus orphan `trade.forecast_id`, strict `record_kind` check, and `json.JSONDecodeError` handling.
  - Finding 6 (`[MINOR]` Dynamic reports, isolated Phase 10 tests, `.out.log` rotation, `@` proxy guard): **`CLOSED_VERIFIED`**
  - **NEW-1 (`[MINOR]`)**: `_fetch_okx_historical_1m_window()` (`paper/runner.py:123-136`) omits OKX `r[7]` (`vol_quote`), causing `prospective_cohorts.py:1071` fallback `close * volume` without swap `ctVal` (100x BTC / 10x ETH `vol_quote` inflation on catch-up bars).
