# CRYPTO_ASSISTANT_V1 Phase 10A — Independent Fresh-Context Audit (Round 1: Quant, Freshness, RWA & Reporting)

- **Auditor Subagent Conversation ID**: `2efe47c9-e933-428e-a839-003a0f8e4cb4`
- **Completed At UTC**: `2026-12-14T02:28:21Z`
- **Overall Verdict**: **NEEDS_REPAIR_BLOCKING**

## Summary
Phase 10A delivers strong architectural progress: live intelligence freshness gating genuinely blocks stale `利好`/`利空` reuse in production (confirmed on live cycles `02:02–02:05Z` recording `"STALE"` before the `02:08:50Z` refresh), `macro_panel_lag_safe.parquet` retains 100% schema compatibility with `features/engineering.py`, the v2 probability contract & SHA-256 annotation chain preserve `seq 1..9` verbatim (`ProspectivePaperLedger.verify_integrity() == PASS`, `HistoricalCorrectionAnnotationLedger.verify_integrity() == PASS`), strict V1/Phase 10 separation and governance guards (`v1_short_strategy_promoted=False`, `cohort_h_disabled=False`) hold against raw SQLite ledgers, and `_brownian_joint_cdf_exact` achieves `~3e-14` accuracy on the preregistered `[1/3, 2/3, 1.0]` OBF schedule.

However, the audit uncovered **1 `[BLOCKING]` live mathematical defect** (actively corrupting live MTM max drawdown in both `v1_capital_constrained_accounting.json` and `dynamic_performance_report.json`), **3 `[MAJOR]` defects**, **5 `[MINOR]` defects**, and **3 `[NOTE]` items**.

## Findings

### [BLOCKING]
#### B1. Phantom End-of-Grid MTM Cliff Corrupting Live `mtm_max_drawdown_usdt` / `mtm_max_drawdown_pct` and Mean Exposure
- **File & Lines**: `src/crypto_assistant_v1/phase10a/portfolio_accounting.py`: L110–111, L169, L199–203, L212–215
- **Observed Evidence**: For unsettled (pending) trades, `_infer_exact_exit_timestamp()` returns `(as_of_ts, False)`. `_simulate_mtm_portfolio_metrics()` sets `end_min = max(as_of_ts.floor("min"), max(t["actual_exit_ts"].ceil("min") for t in trades))` and `ex_ns = t["actual_exit_ts"].ceil("min").value`. Because `open_mask = (grid_ns >= f_ns) & (grid_ns < ex_ns)` uses strict `<` and L213 only adds `closed_mask` when `is_settled` is True, every pending trade drops to 0 positions and 0.0 PnL on the final grid tick `grid[-1]`. Live reproduction on `artifacts/phase10a/v1_capital_constrained_accounting.json` (`02:22:50Z`): reported `mtm_max_drawdown_usdt = 6,003.95` (`1.341%`) at `idx=1186/1186` vs true `4,889.15` (`1.092%`) at `idx=1185` (+22.8% overstatement); also understates `mean_concurrent_exposure_usdt` by `$370.68`.
- **Required Fix**: Set `end_min` using `as_of_ts.floor("min")` plus only settled exits; for unsettled trades use `open_mask = (grid_ns >= f_ns)` without `< ex_ns` cutoff; add unit test asserting `mtm_pnl_curve[-1] == total_mtm_now` and `open_cnt_total[-1] == pending_trades`.

### [MAJOR]
#### M1. RWA External Intelligence Report Contradicts Its Own Fresh Counts, Retains Wrong Crypto Threshold Labels, and Emits `STALE_OLD` / Unverified Events Under `latest_verified_events`
- **File & Lines**: `src/crypto_assistant_v1/rwa/cybersecurity.py`: L751–766, L825–830; `artifacts/rwa/rwa_live_refresh_report.json`: L666–981
- **Required Fix**: Stamp RWA-specific `source_threshold_profile` (`rwa_official_rss` / `rwa_cyber_news_rss`) and `source_max_item_age_hours` (`168.0` / `48.0`), recompute `rwa_dedup_stats` after applying RWA thresholds, and change L829 to `"latest_verified_events": fresh_rwa_evs[:15]`.

#### M2. Live RWA Basis Snapshot Mislabels T-1 Daily Close as `CONTEMPORANEOUS_REGULAR_SESSION` / `EXTENDED_HOURS_REFERENCE` During Active US Sessions
- **File & Lines**: `src/crypto_assistant_v1/rwa/cybersecurity.py`: L674, L687–705 (`sources.py:290–295`)
- **Required Fix**: Either fetch live Yahoo chart `meta` intraday/extended quote with timestamp or explicitly tag `live_basis_reference_type = "PRIOR_REGULAR_CLOSE_T_MINUS_1"` and set `basis_regime_label = "LIVE_OKX_VS_PRIOR_CLOSE_NON_CONTEMPORANEOUS"` whenever US session is open/extended without a contemporaneous live quote.

#### M3. `portfolio_accounting.py` Hardcodes 10k Notional for Realized `net_pnl_usdt` While Scaling All Other Components by `notional_per_trade`
- **File & Lines**: `src/crypto_assistant_v1/phase10a/portfolio_accounting.py`: L372 vs L373–375, L394
- **Required Fix**: Scale realized `net_pnl` proportionally by `notional_per_trade / 10_000.0`.

### [MINOR]
- **m1**: US Market Calendar overlap (`2027-12-24` in both `US_EARLY_CLOSE_DATES` and `US_MARKET_HOLIDAYS`), missing `2024-07-03` early close, and holiday-unaware `next_bday` projection in `rwa/cybersecurity.py` (L27–57, L104–138, L309–312).
- **m2**: Fail-closed hardening gaps in `pipeline.py` (L590 default `"UNKNOWN"`, L298–348 enforce `max_fetch_age_hours`, unify `stale_label_suppressed` checks), `gemini_review.py` (L250–266 forward `overall_freshness_status` and include `intel_status`), `gemini_and_telegram.py` (L149 override stale label), `paper/ledger.py` (L181 default `"UNKNOWN"`).
- **m3**: Pre-entry bar alignment (`floor("min")` -> causal `ceil("min")`), replace leading `.bfill()` look-ahead with `entry_px` fallback, and detect/cap SL/TP hits on unsettled trades in `portfolio_accounting.py` (L110–111, L180, L198).
- **m4**: `dynamic_reporting.py` L443 `"annotated_legacy_records"` reports total annotations (`16`) instead of separating `9` legacy records and `7` synthetic test exclusions.
- **m5**: `notifications/telegram.py` L117–118 fallback path does not exclude `model_version == 'v1_test'`.

### [NOTE]
- **N1**: `_brownian_joint_cdf_exact` verified to `3e-14` accuracy on `[1/3, 2/3, 1.0]`; add `dt > 0` validation & adaptive `n_quad` for tiny increments.
- **N2**: Phase 10 cohort `max_drawdown_pct` uses daily-summed realized PnL.
- **N3**: `last_24h` window filters by `frozen_at_utc >= cutoff_24h`; clarify label as `last_24h_frozen_cohort`.
