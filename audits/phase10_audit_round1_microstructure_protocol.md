# Phase 10 Microstructure Data, Pre-Registered Prospective Cohorts (A–H), and Statistical Protocol — Independent Adversarial Audit Report (Round 1)

- **Auditor Subagent ID**: `eb7245b4-78d9-4db2-ab3c-7c477aa6669c`
- **Completed At (UTC)**: `2026-12-13T07:48:55Z`
- **Overall Round-1 Verdict**: `BLOCKED_REPAIR_REQUIRED`
- **Defect Summary**: `4 [BLOCKING]`, `8 [MAJOR]`, `2 [MINOR]`

## Numbered Findings

1. **`[BLOCKING]` O'Brien-Fleming Group-Sequential Boundaries & Per-Cohort Bonferroni Allocation Violate Pre-Registered Family-Wise Type-I Error (`alpha = 0.05`)** (`prospective_validation.py:165-188`).
2. **`[BLOCKING]` Perpetual Futures 8h Funding Cashflows Hardcoded to `0.0` in Simulated Trade Reconciliation** (`prospective_cohorts.py:932-1003`).
3. **`[BLOCKING]` `WALL_CREATED` False Positives from Truncating `prev_map` to Top-20 Levels (32.7% Contaminated in Live DB)** (`microstructure_extended.py:175-225, 417-431`).
4. **`[BLOCKING]` Pooled Overlapping Horizons & Multi-Asset PnL Summing Creates Phantom 6x–18x Leverage in Cohort PnL, Drawdown, and Newey-West CI** (`prospective_validation.py:326-353`).
5. **`[MAJOR]` Cohort D Spot/Perp CVD Divergence Z-Score Uses Unbounded Whole-Table Mean/Std (Non-Causal on Bar `t-1` & Non-Stationary Drift)** (`prospective_cohorts.py:733-738`).
6. **`[MAJOR]` `expected_net_return` Formula Conflates Directional `p_up` with Asymmetric Barrier Hit Probability `P(TP before SL)`** (`prospective_cohorts.py:1089-1090`).
7. **`[MAJOR]` `taker_flow_and_cvd.rolling_24_cvd` Diverges from Stored `taker_delta` Across Incremental Refreshes** (`microstructure_extended.py:543-600`).
8. **`[MAJOR]` `compute_liquidity_deterioration` `0.05 bps` Floor Crushes BTC `spread_widening_ratio` by 2.43x** (`microstructure_extended.py:237-239`).
9. **`[MAJOR]` `NEUTRAL` & `DATA_WARMUP_INSUFFICIENT` Forecasts Scored as `LONG` Calls in `directional_correct`** (`prospective_cohorts.py:901-903`, `prospective_validation.py:319`).
10. **`[MAJOR]` `_reconcile_cohort_outcomes` Lacks 1m Path Continuity Check & Hardcodes `p = 0.56/0.44` for All Trade Outcomes** (`prospective_cohorts.py:880-894, 977`).
11. **`[MAJOR]` Unsynchronized SQLite Write Lock Across 60+ Network Calls, Unlocked Maintenance, & BTC-Only Cohort Bar-State Tracking** (`microstructure_extended.py:462-708, 876-928`, `prospective_cohorts.py:1008-1120`).
12. **`[MAJOR]` Latent V1 Brier/Log-Loss Target Mismatch (`exit_price_okx` vs `maturity_price_okx`) & Unused Statistical Controls** (`prospective_validation.py:26-30, 185, 195, 260, 273, 314, 361, 385`).
13. **`[MINOR]` Small-Sample / Edge-Case Polish in Statistical Helpers** (`k_eff` clamp, Student-t quantile for `n<30`, Lo 2002 `sqrt(1+0.5*sr^2)`).
14. **`[MINOR]` Metadata, Maintenance & Report Formatting Polish** (per-feed `ingested_at_utc`, `incremental_vacuum`, Cohort H SQL notional floor, `:.4f` Z formatting, gross+net V1 trade label).
