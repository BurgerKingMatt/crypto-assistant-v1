# Independent Gemini Auditor A Report (Round 1) — Quantitative & Data Integrity Audit
**Auditor Subagent Conversation ID:** `f40c2f52-fe00-4b02-8805-148aafed7ccc` (Fresh-Context Read-Only Auditor)
**Timestamp (UTC):** `2026-12-13T05:33:58Z`
**Scope:** Dimensions 1–7 (Data provenance, Timestamp integrity, Look-ahead leakage, Probability calibration, Transaction-cost realism, Liquidation calculations, Backtest reproducibility)

## Executive Verdicts by Dimension

| # | Audit Dimension | Verdict | Highest Finding |
|---|---|---|---|
| **1** | Data provenance | `PASS_WITH_FINDINGS` | `MAJOR` (#6), `MINOR` (#13, #18) |
| **2** | Timestamp integrity | `FAIL_BLOCKING` | `BLOCKING` (#1), `MAJOR` (#7, #8) |
| **3** | Look-ahead leakage | `FAIL_BLOCKING` | `BLOCKING` (#1), `MAJOR` (#8, #9) |
| **4** | Probability calibration | `PASS_WITH_FINDINGS` | `MAJOR` (#3, #4, #5) |
| **5** | Transaction-cost realism | `PASS_WITH_FINDINGS` | `MAJOR` (#6, #10) |
| **6** | Liquidation calculations | `FAIL_BLOCKING` | `BLOCKING` (#2) |
| **7** | Backtest reproducibility | `PASS_WITH_FINDINGS` | `MAJOR` (#11, #12) |

## Substantiated Findings Summary (Round 1)

1. **[BLOCKING] [Dims 2, 3]** `features/engineering.py:331-360` & `models/training.py:379-389`: `basis_1h` and `oi_1h` (bar-open stamped with end-of-hour values) merged onto `15m` bars via `timestamp` instead of `bar_close_utc`, causing 15–45 min future leakage in ALL `15m` models (`SOL 15m` OOS AUC inflated from `0.4982` causal to `0.5802` leaked). Missed by `tests/test_leakage_and_models.py` (tested `1h` OHLCV only).
2. **[BLOCKING] [Dim 6]** `backtest/margin.py:26-65` & `backtest/engine.py:162-165`: `load_okx_mmr_tiers()` converts OKX contract `maxSz` using hardcoded stale prices (`$80k/$3k/$150` vs actual `$48k/$1.47k/$57.8`), misassigning MMR tiers on 39.3% (145/369) of `$500k 5x` trades and 5 of 7 `20x` liquidations; discards per-tier `imr` and `maxLever`.
3. **[MAJOR] [Dim 4]** `models/families.py:293-295, 409-410`: `p_touch_upper` and `p_touch_lower` are uncalibrated (OOS ECE up to `0.1245`, BSS down to `-0.1847`).
4. **[MAJOR] [Dim 4]** `models/calibration.py:100-104` & `models/families.py:343-378`: Unconstrained Platt scaling learns negative slope (`-0.2177`) in `model_ETH_4h.joblib` (inverting probabilities); EV calculation ignores calibrated probabilities causing sign conflicts in live records.
5. **[MAJOR] [Dim 4]** `models/families.py:380-405` & `paper/runner.py:286-291`: `NO_ACTION` sets `decision_net_ev = max(long, short)` while keeping `decision_calibrated_prob = P(UP)` and LONG TP/SL brackets.
6. **[MAJOR] [Dims 1, 5]** `data/ingestion.py` & `features/engineering.py:327`: OKX funding history truncated at 95d (~287 records), zeroing funding across 51.5% of WF OOS days (`2026-05-30`..`2026-09-08`); OI/perp-taker 60d, spot-taker 30d.
7. **[MAJOR] [Dim 2]** `data/okx_client.py:328-469`: Rubik OI and taker-volume endpoints retain ongoing unconfirmed partial bars.
8. **[MAJOR] [Dims 2, 3]** `intelligence/sources.py:25-26, 152, 279`: FRED daily H.15 (`DGS10`/`DGS2`) Friday observations stamped Saturday 13:30 UTC (~55h early vs next-business-day release); `DX-Y.NYB` 21:00 UTC is 1h early in EST winter.
9. **[MAJOR] [Dims 3, 4]** `models/families.py:322-332`: Zero purge gap between `meta_idx` and `cal_idx` inside validation split, plus silent in-sample fallback when `< 25` rows remain.
10. **[MAJOR] [Dim 5]** `models/training.py:343, 593-604` & `backtest/costs.py`: Fixed `14.06 bps` perp cost estimate reused to gate Spot 1x (actual ~25 bps) and high-capital Perp (actual 17–40+ bps).
11. **[MAJOR] [Dim 7]** `models/training.py:141-168, 455-465, 663`: Walk-Forward Folds 3–5 overlap 100% with the "Untouched 25% Holdout" (`2026-09-16`..`2026-12-12`) while selecting `primary_evaluated_horizon = 24h` on WF Sharpe.
12. **[MAJOR] [Dim 7]** `backtest/metrics.py:119-121`: Sortino ratio averages squared downside returns only over negative days (`N_neg`) instead of all `N` days (`min(r, 0)^2`), distorting Sortino by 1.5x–2.2x.
13. **[MINOR] [Dim 1]** `data/quality.py:128-133`: OKX SWAP orderbook notional depth omits `ctVal` (`0.01 BTC`, `0.1 ETH`), overstating depth 100x/10x.
14. **[MINOR] [Dims 3, 5]** `backtest/engine.py:85-86`: Full-OOS `median_rv` used for volatility spread/slippage scaling instead of causal trailing/expanding median.
15. **[MINOR] [Dim 2]** `data/quality.py:51`, `features/engineering.py:287-302`, `intelligence/pipeline.py:111`: Future-bar check allows +1 bar slack; 5m taker merged onto 15m drops 2/3 of flow; `pipeline.py:111` dead Beijing fallback.
16. **[MINOR] [Dims 3, 7]** `models/training.py`: Dead `embargo` variable, ignored YAML walk-forward params, inaccurate live-model docstring.
17. **[MINOR] [Dim 7]** `backtest/metrics.py:169-179`: `avg_daily_return_bps` simple-return mismatch vs compounded `daily_return_bps_ci95`.
18. **[MINOR] [Dims 1, 5]** `intelligence/sources.py:129` operator precedence bug; `backtest/engine.py:129` contract volume fallback missing `ctVal`.
19. **[INFO] [Dim 6]** `10x` stress test triggers 0 liquidations because 8% SL cap < 9.55% liquidation distance (documented transparently).
