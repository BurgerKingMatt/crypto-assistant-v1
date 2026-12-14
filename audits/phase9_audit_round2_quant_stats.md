# CRYPTO_ASSISTANT_V1 Phase 9 — Independent Quantitative & Statistical Re-Audit Report (Round 2)

- **Re-Auditor Subagent ID**: `8d74b83b-dd26-4bf2-94c2-fc0847427953`
- **Completed At (UTC)**: `2026-12-13T07:03:25Z`
- **Overall Round-2 Verdict**: `SUPPORTS_CLOSURE`
- **Open Blocking Defects**: `0` (`0 [BLOCKING]`, `0 [MAJOR]`, `0 [MINOR]`)
- **Round-1 Defect Resolution**: `9 / 9 CLOSED_VERIFIED` (`3/3 [BLOCKING]`, `3/3 [MAJOR]`, `3/3 [MINOR]`)

---

## Round-1 Findings Verification Table (#1–#9)

| # | Severity | Scope | Round-2 Status | Direct Code, Artifact & Adversarial Test Evidence |
|---|---|---|---|---|
| **1** | `[BLOCKING]` | `execution_exits.py` gap-through fills, sequential partial TP, funding mark, SL slippage & fees | **`CLOSED_VERIFIED`** | `out_of_bar_range_fills == 0` across 38/38 policies; gap-through fills strictly inside `[low, high]`; sequential partial TP + full TP/horizon; bar-`open` 8h funding mark; `1.5x` SL slippage & taker fee on executed notional. |
| **2** | `[BLOCKING]` | `challengers.py` `gross_pnl_usdt` hard-zeroed & accounting reconciliation | **`CLOSED_VERIFIED`** | `0/22` active strategies zeroed; `|(gross - costs) - closed_net| <= 0.08 USDT` across all 20 zero-MTM strategies; closed-trade bridge holds within `<= 0.075 USDT` across all 3 open-MTM strategies. |
| **3** | `[BLOCKING]` | `challengers.py` `CHAL_M` exact `:00:00` Fed causality & `post_event_bar_delay` | **`CLOSED_VERIFIED`** | `allow_exact_matches=False`, `(dt_sec > 0.0) & (dt_sec <= 3600.0)`, `post_event_bar_delay` active; `0` pre-event violations across 26 Fed RSS events; all 18 `CHAL_M` trades lag publication strictly (`>= 60m` for all `:00:00` events). |
| **4** | `[MAJOR]` | `challengers.py` `CHAL_I` true broken Donchian level | **`CLOSED_VERIFIED`** | `prior_hi.where(brk_up).ffill().shift(1)` reproduced exactly: Dev `365` trades, `net=+2,718.19`, `sharpe=+0.431`; OOT `214` trades, `net=-2,556.37`, `sharpe=-0.584`. |
| **5** | `[MAJOR]` | `reports.py` / `CRYPTO_PHASE9_LOSS_ATTRIBUTION_ZH.md` prose & MTM disclosure | **`CLOSED_VERIFIED`** | 100% dynamic data-driven Section 5 prose (`46.15%–54.75%`, actual worst/best slices); explicit `未平仓浮盈 (USDT)` column reconciling all 19/30 MTM residuals. |
| **6** | `[MAJOR]` | `challengers.py` homogeneous DSR `V_SR` & pre-registered promotion gates | **`CLOSED_VERIFIED`** | Homogeneous full-6 Dev (`V_SR=0.003548`, `N=6`) & OOT (`V_SR=0.001308`, `N=6`) separated from limited-history theoretical `1/(T-1)`; all 17 DSR values match to `1e-6`; all pre-registered OOT PF/MDD & Dev WRC gates enforced. |
| **7** | `[MINOR]` | `execution_exits.py` true `TIME_EXIT_ONLY`, vacuous `5BPS`, `STRESS_VOL P92` | **`CLOSED_VERIFIED`** | `stop_mode="none"` (`sl_hits == 0`, `tp_hits == 0` on 8/8 policies); vacuous `5BPS` removed; `STRESS_VOL P92` (`>= 0.92`) matches V1 `engineering.py`. |
| **8** | `[MINOR]` | `intel_validation.py` `prior_phase2_ingestion_utc` & `defillama_hacks` | **`CLOSED_VERIFIED`** | `prior_phase2_ingestion_utc = "2026-12-13T04:53:21Z"`; `defillama_hacks` flagged `DATE_ONLY_NON_INTRADAY` with explicit warning. |
| **9** | `[MINOR]` | `challengers.py` circular block bootstrap docstring & Phipson-Smyth `(1+c)/(B+1)` | **`CLOSED_VERIFIED`** | Verified exact `/ 2001` denominators across all 17 challenger p-values, WRC Dev (`0.807096`), WRC OOT (`1.0`), and all 9 paired Brier p-values. |

- **Report-to-JSON Parity**: 100.0% byte-for-byte parity verified between `reports.py` output and on-disk Chinese Markdown deliverables.
- **Newly Discovered Defects**: None (`0` blocking, `0` major, `0` minor).
- **Closure Recommendation**: **`SUPPORTS_CLOSURE`**.
