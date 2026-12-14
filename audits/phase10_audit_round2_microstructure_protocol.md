# Phase 10 Microstructure Data, Pre-Registered Prospective Cohorts (A–H), and Statistical Protocol — Independent Adversarial Re-Audit Report (Round 2)

- **Auditor Subagent ID**: `a0f9ae61-a6e8-4770-b11a-247ac07f5ada`
- **Completed At (UTC)**: `2026-12-13T08:23:30Z`
- **Audit Mode**: Fresh-context read-only source inspection, independent Python/SciPy recomputation, binary SQLite header audit, and live immutable-RO SQLite verification (`data/phase9/microstructure_stream.db`, `artifacts/phase10/prospective_cohorts.db`, `artifacts/paper/paper_ledger.db`)
- **Round-1 Defect Closure Summary**: `14 / 14` Round-1 findings **`CLOSED_VERIFIED`** (`4/4 [BLOCKING]`, `8/8 [MAJOR]`, `2/2 [MINOR]`; `0 STILL_OPEN`, `0 REGRESSION`)
- **Newly Discovered Defects**: `0 [BLOCKING]`, `0 [MAJOR]`, `3 [MINOR]` (non-blocking polish advisories)
- **Final Round-2 Verdict**: **`SUPPORTS_CLOSURE`**

---

## 1. Item-by-Item Round-1 Finding Disposition Matrix

| # | Severity | Round-1 Finding | Round-2 Disposition | Key Code & Live Verification Evidence |
|---:|---|---|---|---|
| 1 | `[BLOCKING]` | Exact multivariate-normal O'Brien-Fleming boundaries & per-cohort Bonferroni FWER (`<= 0.05` / `<= 0.00625`) | **`CLOSED_VERIFIED`** | `prospective_validation.py:60-106, 201-306`; `prospective_validation_report.json:47-107` |
| 2 | `[BLOCKING]` | Real 8h perpetual funding cashflow settlement (`net = gross - cost + funding`) | **`CLOSED_VERIFIED`** | `prospective_cohorts.py:984-996, 1085-1115, 1234-1241`; `costs.py:74-90`; live `cohort_outcomes` |
| 3 | `[BLOCKING]` | v4 50-level `WALL_CREATED` scroll-in fix & detector-version stratification | **`CLOSED_VERIFIED`** | `microstructure_extended.py:58, 177-244, 478-493`; `microstructure_quality_report.json:6, 28-52`; live `liquidity_wall_events` |
| 4 | `[BLOCKING]` | Primary-horizon-only headline trade evaluation (`1x` on `30,000 USDT`, zero 6-horizon pooling) + full per-horizon breakdown | **`CLOSED_VERIFIED`** | `prospective_validation.py:309-371, 527-579`; `prospective_validation_report.json:278-1308` |
| 5 | `[MAJOR]` | Cohort D strictly causal `rolling(72, min_periods=24)` z-score (zero leakage) | **`CLOSED_VERIFIED`** | `prospective_cohorts.py:110, 852-883`; live `cohort_forecasts` exact bar `t-1` invariance |
| 6 | `[MAJOR]` | Barrier-consistent `expected_net_return` anchored on `SL/(SL+TP)` first-passage probability | **`CLOSED_VERIFIED`** | `prospective_cohorts.py:198-223, 1386-1393`; live post-fix `cohort_simulated_trades` seq 19–32 |
| 7 | `[MAJOR]` | `RUBIK_SETTLEMENT_BUFFER_MS` (120s) + authoritative SQLite-backed causal 24-bar CVD | **`CLOSED_VERIFIED`** | `microstructure_extended.py:59, 277-326, 639-709`; live DB `0/36` post-fix CVD drift |
| 8 | `[MAJOR]` | `compute_liquidity_deterioration()` `1e-4` epsilon fix & live BTC `spread_widening_ratio` | **`CLOSED_VERIFIED`** | `microstructure_extended.py:247-274`; live BTC recent rows `spread_widening_ratio = 1.0` |
| 9 | `[MAJOR]` | Nullable `directional_correct = NULL` for `NEUTRAL` & `DATA_WARMUP_INSUFFICIENT` exclusion | **`CLOSED_VERIFIED`** | `prospective_cohorts.py:338-363, 525, 1148-1153`; `prospective_validation.py:493-525`; live `cohort_outcomes` |
| 10 | `[MAJOR]` | 90% contiguous 1m path check (`60s` 15m tolerance) + linked forecast `p_up_forecast` propagation | **`CLOSED_VERIFIED`** | `prospective_cohorts.py:654-659, 1116-1133, 1185, 1244-1245`; live `cohort_outcomes` & unit tests |
| 11 | `[MAJOR]` | Short per-batch SQLite commits, WAL + `busy_timeout=30000`, `marketdata.lock` in maintenance, per-symbol watermarks | **`CLOSED_VERIFIED`** | `microstructure_extended.py:70-80, 372-813, 1015-1023`; `prospective_cohorts.py:277-284, 738-742, 1329-1427`; binary DB headers |
| 12 | `[MAJOR]` | V1 `maturity_price_okx` scoring, active bootstrap/BH-FDR/DSR, forecast Brier cluster series, dynamic verdicts, aligned 30/45/60 floors | **`CLOSED_VERIFIED`** | `prospective_validation.py:237-257, 345-352, 412-435, 502-507, 584-619`; live `paper_ledger.db` |
| 13 | `[MINOR]` | `k_eff` clamp, Student-t quantile for `5 <= n < 30`, Lo (2002) `1 + 0.5*sr_daily^2` Sharpe factor | **`CLOSED_VERIFIED`** | `prospective_validation.py:128-129, 180-185, 215-223, 298` |
| 14 | `[MINOR]` | Per-feed `ingested_at_utc`, `incremental_vacuum`, Cohort H SQL notional floor, `:.4f` OBF Z, gross+net V1 PnL, intact prereg SHA-256 | **`CLOSED_VERIFIED`** | `microstructure_extended.py:775, 1056`; `prospective_cohorts.py:952-964`; `reports.py:268-281`; `prospective_cohorts_preregistration.json` |

---

## 2. Detailed Independent Verification Evidence (Findings 1–14)

- **Finding 1 (OBF Exact Multivariate Normal)**: Independently recomputed `C_fam = 1.709606` (Z = `[2.9611, 2.0938, 1.7096]`, exact joint Type-I error = `0.05000000 <= 0.05`) and `C_coh = 2.519105` (Z = `[4.3632, 3.0853, 2.5191]`, exact joint Type-I error = `0.00624997 <= 0.00625`, union-bound 8-cohort FWER = `0.04999978 <= 0.05`).
- **Finding 2 (Real 8h Funding Cashflows)**: Verified `TransactionCostModel.funding_cashflow_usdt` sign convention, live `cohort_outcomes.funding_pnl_usdt` column and `<= 0.0001 USDT` accounting parity across settled rows, and unit test verification of `08:00 UTC` crossing (`-10.0 USDT`) vs early SL exit (`0.0 USDT`).
- **Finding 3 (v4 50-Level Wall Detector)**: Verified `v4_lifecycle_50lvl_exact` live in `data/phase9/microstructure_stream.db` (`289` rows at report + `96` newly arriving live rows, `0` duplicate entries) and transparent stratification across `v2`, `v3`, and `v4` in `microstructure_quality_report.json` and `CRYPTO_PHASE10_MICROSTRUCTURE_RESEARCH_ZH.md`.
- **Finding 4 (Primary-Horizon 1x Non-Pooled Cohort Evaluation)**: Verified all 8 cohorts evaluate headline trades strictly on `primary_horizon` (`overlapping_horizons_pooled=False`, `allocated_portfolio_equity_usdt=30000.0`, `max_concurrent_leverage=1.0`), with all 6 horizons broken down individually under `per_horizon_trade_breakdown`.
- **Finding 5 (Cohort D Causal 72h Rolling Z-Score)**: Verified exact bar `t-1` invariance across consecutive live `07:45Z -> 08:00Z` frozen forecasts for BTC (`-2.319`), ETH (`-0.1`), and SOL (`-0.767`).
- **Finding 6 (Barrier-Consistent EV)**: Verified `SL/(SL+TP)` anchor gives exact `-rt_cost` (`-0.0014`) at `p_dir = 0.50` and realistic horizon-aware EVs across live post-fix `cohort_simulated_trades` (`seq 19–32`).
- **Finding 7 (Settlement Buffer & Authoritative SQLite CVD)**: Verified `0 / 36` post-fix CVD mismatches (`err = 0.0`) and `0 / 36` settlement buffer violations (`min_lag = 186.0s >= 120s`).
- **Finding 8 (Tight BTC Spread Ratio)**: Verified post-fix BTC `liquidity_deterioration_snapshots` shifted from `0.412` to exact `1.0` (`0.0206 / 0.0206`).
- **Finding 9 (Nullable `directional_correct` & Warmup Exclusion)**: Verified `21/21` live `NEUTRAL`/`WARMUP` forecast outcomes store `NULL`, Cohort C `DATA_WARMUP_INSUFFICIENT` rows excluded cleanly from `brier_score_ready_only` / `log_loss_ready_only` / `directional_accuracy_pct`.
- **Finding 10 (90% 1m Path Continuity & Linked Forecast `p_up`)**: Verified `60s` 15m tolerance, `>=90%` bar coverage, and exact linked forecast `p_up` Brier/log-loss parity on live settled trade outcomes & tests.
- **Finding 11 (Concurrency, WAL & Per-Symbol Watermarks)**: Verified SQLite binary header WAL bytes `(2, 2)` on both DBs, short per-batch commits, `marketdata.lock` deferral, and per-symbol watermarks in `cohort_cycle_state.json`.
- **Finding 12 (V1 Maturity Price, Active Stats & Dynamic Verdicts)**: Verified V1 maturity-price Brier (`0.24410`) & LogLoss (`0.68134`), active bootstrap/BH-FDR/DSR execution, forecast Brier cluster series, dynamic verdicts, and aligned `30/45/60` checkpoint floors.
- **Finding 13 (Small-Sample & Lo 2002 Polish)**: Verified `k_eff` clamp, Student-t (`df=n-1` for `n<30`), and Lo (2002) factor (`n_eff_days_sr15=1838`, `sr10=4129`).
- **Finding 14 (Metadata, Maintenance & Report Polish)**: Verified per-feed `ingested_at_utc`, Cohort H SQL notional floor, `:.4f` OBF Z formatting, V1 gross+net PnL, intact preregistration SHA-256 `d552fa79105af48f95a3c9a9712fb7e02250a807d10384a52332905167c66509` across all `432` live forecasts, and 100% SQLite<->JSONL hash/payload parity across all 3 cohort tables.

---

## 3. Newly Discovered Non-Blocking Advisories (`0 [BLOCKING]`, `0 [MAJOR]`, `3 [MINOR]`)

1. **`[MINOR]` `PRAGMA incremental_vacuum(200)` on `auto_vacuum = 0` DB & Unconditional Report Phrasing** (`microstructure_extended.py:1056`, `reports.py:191`): Existing DB has `auto_vacuum = 0` so `incremental_vacuum` is a no-op until a one-time `VACUUM` enables incremental mode (SQLite freelist reuse still bounds disk growth).
2. **`[MINOR]` BH-FDR Family Size `m` When Only a Subset of Cohorts Have `>= 5` Daily Clusters** (`prospective_validation.py:538-539, 584-589`): Early subset adjustment uses `m = k` instead of padding missing cohorts with `p = 1.0`; non-blocking because `passed_all_gates` simultaneously enforces Bonferroni-OBF (`alpha/8`) and `DSR(n_trials=8) >= 0.95`.
3. **`[MINOR]` Catch-Up Gap Trigger Tolerance (`120.0s`) vs `15m` Lookup Tolerance (`60.0s`)** (`prospective_cohorts.py:1055` vs `1126`): A `15m` item with a 61–120s final-bar gap safely defers by one 5m poll cycle with zero deadlock or bad data.

---

## 4. Final Round-2 Verdict

- **Open `[BLOCKING]` Defects**: `0`
- **Open `[MAJOR]` Defects**: `0`
- **Round-2 Verdict**: **`SUPPORTS_CLOSURE`**
