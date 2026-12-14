# CRYPTO_ASSISTANT_V1 Phase 9 — Independent Adversarial Quantitative & Statistical Audit (Round 1)

- **Auditor Subagent ID**: `17fa8038-d6da-4a9c-9b2c-0e62ff329a7f`
- **Completed At (UTC)**: `2026-12-13T06:48:44Z`
- **Overall Round-1 Verdict**: `BLOCKED_REPAIR_REQUIRED`
- **Defect Summary**: `3 [BLOCKING]`, `3 [MAJOR]`, `3 [MINOR]`

**Epistemic Bottom Line**: Zero fabricated historical data was detected, pre-registration sealing and OOT/Dev non-overlap passed completely, and **no defect undermines the top-level conclusion `PROFITABILITY_NOT_PROVEN`**. However, three genuine blocking quantitative/accounting/timing bugs must be repaired and downstream JSON/Markdown artifacts regenerated before Round-2 closure.

---

## Audited Dimension Pass / Fail Table

| Audited Dimension | Verdict | Evidence & Key Notes |
|---|---|---|
| **1. Data Provenance, Zero Fabrication & Pre-Registration** | **PASS** | C/G/H strictly blocked historically; `preregistration_sha256` exact match (`5c5f7440...c236a`), sealed `06:23:03Z` strictly before OOT fetch `06:26:20Z`; OOT 2025H2 has **0 overlap** with Dev; 234/234 manifest SHA-256s & 15/15 Phase 4 WF backtests reproduced to `0.00 USDT`. |
| **2. Attribution Accounting (`attribution.py`)** | **PASS** | Closed-trade identity holds within `<= 0.01 USDT` across all 30 strategies; `phase4_net_parity_diff_usdt == 0.0` across all 30. |
| **3. Look-Ahead Leakage & Signal Fidelity** | **FAIL (`[BLOCKING]`)** | `CHAL_M` fires on pre-event bar at `0.0 min` lag for 19/26 exact `:00:00` Fed releases with dead `post_event_bar_delay` (#3); `execution_exits.py` impossible gap-through SL fills outside `[low, high]` and 1h-ahead `close` funding notional (#1); `CHAL_I` tracks rolling post-breakout peak instead of broken Donchian level (#4). |
| **4. Accounting & Cost Realism** | **FAIL (`[BLOCKING]`)** | `challengers.py:690` reports `gross_pnl_usdt: 0.0` across all 23 strategies due to wrong dict key (`gross_pnl_raw_usdt`) (#2); `execution_exits.py` manufactures `+$3,356.49` phantom profit in `PARTIAL_TP_50PCT_AT_1ATR_PLUS_BE` and `+$1,881.88` in `TRAILING_STOP_1.5x_ATR_H24` (#1). |
| **5. Statistical Validity** | **PARTIAL FAIL (`[MAJOR]`)** | Core BH-FDR, Bonferroni, DSR algebra, WRC centering, and paired Brier tests are exact; fails on DSR `V_SR` mixing heterogeneous `T=31..366d` + omitting `CHAL_B`, and missing pre-registered OOT PF/MDD & Dev WRC gates in code (#6). |
| **6. External Intelligence Validation** | **PASS** *(1 `[MINOR]`)* | Purged expanding folds zero overlap; minor key typo leaves `prior_phase2_ingestion_utc: null` and `defillama_hacks` midnight-only dates unflagged (#8). |
| **7. Report-to-JSON Parity** | **FAIL (`[MAJOR]`)** | Machine-rendered table cells match JSON 100%; fails on hardcoded Section 5 prose contradicting tables (`42%–51%` vs `46.2%–54.8%`; blames `WEEKEND`/`HIGH_VOL`/`RANGING`) and undisclosed open-position MTM residuals (#5). |

---

## Numbered Findings

1. **`[BLOCKING]` `execution_exits.py` Phantom-Profit Simulation Defects**: impossible gap-through SL fills outside `[low, high]`, skipped partial-TP on full-TP bars, bypassed horizon exits, 1h-ahead `close` funding notional, and omitted `1.5x` SL slippage multiplier.
2. **`[BLOCKING]` `challengers.py:690` `gross_pnl_usdt` Silently Hard-Zeroed (`0.0`)**: reads `"gross_pnl_usdt"` instead of `"gross_pnl_raw_usdt"` emitted by `engine.py:334`.
3. **`[BLOCKING]` `challengers.py` `CHAL_M` Pre-Event Firing on Exact `:00:00` Fed Releases & Dead `post_event_bar_delay`**: `(dt_sec >= 0.0) & (dt_sec < 3600.0)` triggers on pre-event bar at `dt_sec == 0.0` for 19/26 exact-hour Fed releases.
4. **`[MAJOR]` `challengers.py:351-354` `CHAL_I` Uses Post-Breakout Rolling High (`prior_hi.shift(1)`) Instead of Broken Donchian Level** (`prior_hi.where(brk_up).ffill().shift(1)`).
5. **`[MAJOR]` `reports.py:127-129` Hardcoded Loss Attribution Prose Contradicts Empirical Tables & Omits Open-Position MTM Residual**.
6. **`[MAJOR]` `challengers.py` DSR Trial-Variance (`V_SR`) Distortion from Heterogeneous Sample Lengths & Omitted Pre-Registered Promotion Gates** (OOT PF/MDD + Dev WRC).
7. **`[MINOR]` `execution_exits.py` Misleading `TIME_EXIT_ONLY_*` Labels (hidden `3.0x ATR` SL), Vacuous `5BPS` EV Point, & `STRESS_VOL` Cutoff Mismatch (`0.80` vs `0.92`)**.
8. **`[MINOR]` `intel_validation.py` `prior_phase2_ingestion_utc` Wrong Key (`collected_at_utc`) & Unflagged Date-Only `defillama_hacks` Timestamps**.
9. **`[MINOR]` `challengers.py` Bootstrap Docstring (Circular Block Bootstrap) & Finite-Sample Continuity Correction `(1 + count) / (n_boot + 1)`**.
