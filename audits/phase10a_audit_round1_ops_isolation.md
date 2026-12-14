# CRYPTO_ASSISTANT_V1 Phase 10A — Independent Fresh-Context Audit (Round 1: Ops, Timing, Isolation & Security)

- **Auditor Subagent Conversation ID**: `b8136872-ae4a-47f9-9cbf-dcf8ef897202`
- **Completed At UTC**: `2026-12-14T02:28:56Z`
- **Overall Verdict**: **NEEDS_REPAIR_BLOCKING**

## Summary
Baseline isolation hygiene passed: 9/9 frozen `.joblib` models and 53/53 non-Crypto LaunchAgents match `pre_phase10a_baseline.json` byte-for-byte, 0 secrets appear in any plist or log, all 6 Crypto LaunchAgents embed all 6 mandatory safety env vars, Cohort G's preregistered 180s / 4-snapshot contract was not relaxed, and all three immutable ledgers pass cryptographic SHA-256 chain & JSONL parity checks with `seq 1..9` preserved verbatim.

Substantiated issues requiring repair: **1 `[BLOCKING]`**, **4 `[MAJOR]`**, **6 `[MINOR]`**, and **3 `[NOTE]`**.

## Findings

### [BLOCKING]
1. **Unreconciled `v1_test` Rows (`seq 641`, `seq 642`) Leak Through `list_unreconciled_matured()` Into `paper/runner.py`** (`src/crypto_assistant_v1/paper/ledger.py:320-332`, `src/crypto_assistant_v1/paper/runner.py:189-193, 215-225`): Because `list_unreconciled_matured()` does not exclude `v1_test`, `seq 641` (and `seq 642` after `17:00Z`) permanently pins `required_1m_bars` at `1440` and triggers infinite paginated `/history-candles` catch-up calls after 24h.

### [MAJOR]
2. **Unfiltered `ledger.list_all_predictions()` Fallback Leaks `v1_test` Rows Into `telegram.py` & `gemini_and_telegram.py`** (`ledger.py:334-340`, `telegram.py:113-128`, `gemini_and_telegram.py:153-174`, `runner.py:604,608`).
3. **Live Causal Timing Race in Cohort G Sync + Pre-Reconciliation `now_dt`** (`microstructure_extended.py:937-970`, `prospective_cohorts.py:973-988, 1345-1380`, `run_phase9_ops_paper.py:29-35`): Reconciling before capturing `now_dt` and lacking `snapshot_ts_utc <= now_iso` / `ingested_at_utc <= now_iso` caused live `02:21:16Z` negative ages (`-1.0s/-2.0s`) and cross-symbol bar skew (`BTC:02:00Z` vs `ETH/SOL:02:15Z`).
4. **`marketdata.lock` Contention Asymmetry Starves Full 300s `marketdata` Cycles** (`microstructure_extended.py:352-359, 917, 972-1006`): Sync burst holding `marketdata.lock` starved `marketdata` at `02:05:36Z` (`SKIPPED_LOCK_HELD`, creating a 14m 22s gap), while full `marketdata` runtime (98–108s) exceeds sync burst's 45s wait timeout.
5. **Tautological Duplicate-Deduplication Test & Coverage Blind Spots** (`tests/test_phase10a_reliability_and_reporting.py:302-326, 393-440, 533-582, 734-755`): `_seed_orderbook_rows` manually checked `SELECT 1`, masking missing DB `UNIQUE` index; missing tests for `v1_test` leak paths, real lock contention, negative-age race, non-empty dynamic reporting, and non-loopback proxy guard.

### [MINOR]
6. Missing SQLite `UNIQUE(symbol, exchange_ts_ms)` index on `orderbook_snapshots` & missing pairwise `<= 60_000 ms` continuity check in `_check_cohort_g_orderbook_freshness`.
7. `cohort_g_sync_telemetry.jsonl` misreports total burst wall time (`36.58s`) as `lock_wait_seconds`.
8. `scripts/install_launchagents.sh:28-39` fails to reject non-loopback proxy hosts despite its own comment.
9. `dynamic_reporting.py:443` maps `annotated_total` (`16`) to `annotated_legacy_records`, and live readers hardcode `model_version != 'v1_test'` rather than also consulting `HistoricalCorrectionAnnotationLedger`.
10. Minor forensic sub-classification inconsistency in `ops_reconciliation.py` (line 4 `06:56:01Z` classified as `SYNTHETIC_FAULT_INJECTION_TEST` instead of `SYNTHETIC_UNIT_TEST`, plus `STALE_DATA_REJECTED` when `first_live_cycle_ts is None`).
11. `tests/test_rwa_isolation.py` omits `phase9/`, `phase10/`, and `phase10a/` quant modules.

### [NOTE]
1. Pre-patch `02:05:42Z` `reference_utc` error already resolved on live `02:21:16Z` run (`dynamic_performance_refresh.status == "OK"`).
2. Add defense-in-depth value secret regex check in `ops_reconciliation.py`.
3. Pre-existing `test_phase9_research_and_ops.py:370-391` temporarily writes to live `artifacts/phase9/ops/` during pytest.
