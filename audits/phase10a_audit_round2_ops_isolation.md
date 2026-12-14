# CRYPTO_ASSISTANT_V1 Phase 10A — Independent Fresh-Context Audit (Round 2 Verification: Ops, Cohort G Timing, Isolation & Security)

- **Auditor Subagent Conversation ID**: `4aff8124-ff2d-4e66-a6e4-3b9947d8fe44`
- **Completed At UTC**: `2026-12-14T02:54:05Z`
- **Overall Verdict**: **NEEDS_REPAIR_BLOCKING** (`0 [BLOCKING]`, `2 [MAJOR]` new regressions from Round-1 repair pass, `5 [MINOR]`)

## Round-1 Finding Disposition Summary
- **R1 #1 (`[BLOCKING]`)**: **VERIFIED_FIXED** — `list_unreconciled_matured()` & `runner.py` exclude `seq 641`/`642` & annotation-excluded IDs; live `02:43:46Z` reconciled live rows while skipping `seq 641`.
- **R1 #2 (`[MAJOR]`)**: **VERIFIED_FIXED** — `telegram.py`, `gemini_and_telegram.py`, `runner.py` preserve non-`v1_test` forecasts; `0` `v1_test` occurrences across all notification/cycle reports.
- **R1 #3 (`[MAJOR]`)**: **PARTIALLY_FIXED** — Core causal timing race FIXED & live-verified at `02:51:59Z` (`BTC 02:45:00Z READY age=4.2s`, `ETH 02:45:00Z READY age=3.2s`, zero negative ages); blocked by New `[MAJOR]` #1 (unimported `redact_secrets` in `pre_freeze_hook` `except` handler at `prospective_cohorts.py:1376`).
- **R1 #4 (`[MAJOR]`)**: **VERIFIED_FIXED** — Split `marketdata.lock` vs `marketdata_orderbook.lock`; live proof at `02:51:09Z` showed `paper` acquired `marketdata_orderbook.lock` with `lock_wait_seconds=0.0` while `marketdata` held `marketdata.lock` (`0` `SKIPPED_LOCK_HELD`).
- **R1 #5 (`[MAJOR]`)**: **PARTIALLY_FIXED** — `_seed_orderbook_rows` dedup tautology fixed; blocked by New `[MAJOR]` #2 (tautological proxy-guard test & incomplete lock-split test at `tests/test_phase10a_reliability_and_reporting.py:1198-1220`).
- **R1 #6, #7, #8, #9, #10, #11 (`[MINOR]`)**: All **VERIFIED_FIXED**.

## Newly Discovered Issues
### [MAJOR]
1. **Unimported `redact_secrets` in `src/crypto_assistant_v1/phase10/prospective_cohorts.py:33, 1376`** -> guaranteed `NameError` if `pre_freeze_hook` raises.
2. **Tautological proxy-guard test & incomplete lock-split test (`tests/test_phase10a_reliability_and_reporting.py:1198-1220`)**.

### [MINOR]
1. Raise `_bounded_orderbook_lock` `timeout_seconds` from `45.0` to `75.0` (`microstructure_extended.py:460`).
2. Check `ledger._load_annotation_excluded_ids()` in cached cycle report filter (`telegram.py:117`, `runner.py:608`).
3. Add causal `<= now_iso_bound` upper bounds to secondary microstructure queries (`prospective_cohorts.py:808,813,818,864,1000`).
4. Update `lock_wait_sec` after `time.sleep(1.0)` on `ALREADY_FRESH_AFTER_LOCK_WAIT` (`microstructure_extended.py:1076,1098-1102`).
5. Validate proxy env vars before `cp` in `scripts/install_launchagents.sh:26-39`.

## External Environment Note
Between `02:35:39Z` and `02:47Z`, 14 `com.bettingassistant.*` / `com.football.*` plists were removed from `~/Library/LaunchAgents` by an unrelated external user/session action; all 39 remaining non-Crypto plists and all 9/9 frozen `.joblib` models match `pre_phase10a_baseline.json` byte-for-byte, and zero Crypto code/scripts reference or touch non-Crypto LaunchAgents.
