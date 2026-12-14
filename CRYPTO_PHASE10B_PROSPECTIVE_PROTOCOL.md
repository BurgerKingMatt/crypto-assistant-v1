# CRYPTO_ASSISTANT_V1 Phase 10B — Preregistered Capital-Constrained Prospective Validation Protocol

- **Protocol Version**: `CRYPTO_ASSISTANT_V1_PHASE10B_CAPITAL_CONSTRAINED_PREREG_V1`
- **Sealed At (UTC)**: `2026-12-14T03:36:59Z`
- **Sealed At (Beijing)**: `2026-12-14 11:36:59 CST (UTC+8)`
- **Canonical Protocol SHA-256**: `2eac0ba9e07d95e748daa265e703508e89a7cb171b09f41556313e35b3077113`
- **Preregistration Artifact**: [phase10b_preregistration.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/phase10b/phase10b_preregistration.json)
- **Mandatory Safety Contract**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`

---

## 1. Epistemic Boundary: Historical Replay vs. Strictly Prospective Live Paper Execution

To eliminate any ambiguity between post-hoc portfolio simulation on already-frozen signals and true forward-only paper portfolio execution, this protocol seals an immutable timestamp boundary at **`2026-12-14T03:36:59Z`**:

1. **`HISTORICAL_REPLAY_OF_PROSPECTIVE_SIGNALS`** (`frozen_at_utc < 2026-12-14T03:36:59Z`):
   - Underlying signals were genuinely frozen prospectively pre-outcome by the frozen V1 models and Phase 10 cohorts (`2026-12-13T05:23:41Z` onward), then deterministically replayed through Phase 10B's newly defined 10k/30k/100k portfolio sizing and L2 order-book execution model without retrospective tuning or signal selection.
2. **`STRICTLY_PROSPECTIVE_LIVE_PAPER`** (`frozen_at_utc >= 2026-12-14T03:36:59Z`):
   - Signals frozen and deterministically admitted/rejected live by the scheduled `com.cryptoassistant.v1.paper` LaunchAgent AFTER protocol seal, recorded into the isolated append-only, trigger-protected, SHA-256 hash-chained SQLite ledger `artifacts/phase10b/capital_constrained_portfolios.db` (starting with 100% unencumbered allocated capital at seal time).

Both execution modes are reported **separately** in all Phase 10B performance and cost audit artifacts.

---

## 2. Preregistered Capital-Constrained Paper Portfolios

Every strategy is evaluated in strictly isolated paper portfolio instances across **3 capital tiers** (`10,000`, `30,000`, `100,000` USDT):

### A. Primary Validation Baseline (`1x` Exposure)
| Portfolio ID | Initial Capital (USDT) | Leverage | Max Concurrent Slots (1/Symbol) | Max Slot Margin (USDT) | Max Gross Exposure (USDT) | Validation Role |
|---|---:|---:|---:|---:|---:|---|
| `PORTFOLIO_10K_1X` | `10,000` | `1.0x` | `3` (BTC/ETH/SOL) | `3,333.33` | `10,000` | **PRIMARY_VALIDATION_BASELINE_1X** |
| `PORTFOLIO_30K_1X` | `30,000` | `1.0x` | `3` (BTC/ETH/SOL) | `10,000.00` | `30,000` | **PRIMARY_VALIDATION_BASELINE_1X** (Headline 3-asset reference) |
| `PORTFOLIO_100K_1X` | `100,000` | `1.0x` | `3` (BTC/ETH/SOL) | `33,333.33` | `100,000` | **PRIMARY_VALIDATION_BASELINE_1X** (Liquidity/slippage scale test) |

### B. Separately Preregistered Hypothetical Leveraged Research Scenarios (`2x` & `3x`)
| Portfolio ID | Initial Capital (USDT) | Leverage | Max Slot Notional (USDT) | Max Gross Exposure (USDT) | Validation Role |
|---|---:|---:|---:|---:|---|
| `PORTFOLIO_10K_2X` / `30K_2X` / `100K_2X` | `10k` / `30k` / `100k` | `2.0x` | `6.67k` / `20k` / `66.67k` | `20k` / `60k` / `200k` | **PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO** |
| `PORTFOLIO_10K_3X` / `30K_3X` / `100K_3X` | `10k` / `30k` / `100k` | `3.0x` | `10k` / `30k` / `100k` | `30k` / `90k` / `300k` | **PREREGISTERED_HYPOTHETICAL_LEVERAGED_RESEARCH_SCENARIO** |

- Leveraged scenarios are **never** treated as the primary profitability validation baseline.
- Exact OKX contract-denominated position margin tiers (`okx_instrument_specs.json` -> `ctVal`, `imr`, `mmr`, `maxLever`) and dynamic funding-adjusted isolated liquidation prices are enforced on every bar.

---

## 3. Deterministic Admission, Anti-Overlap, Anti-Leakage & Capital Rules

1. **No Overlapping Same-Instrument Positions**: At most **1 open position per symbol** (`BTC`, `ETH`, `SOL`) per isolated portfolio. Any arriving signal on a symbol with an open position is deterministically logged and rejected (`REJECTED_OVERLAPPING_SAME_INSTRUMENT`).
2. **No Capital Over-Allocation**:
   - Causal free margin at admission timestamp `t`: `free_margin = max(0, cash_equity - locked_margin + min(0, causal_open_unrealized_pnl))` (never pyramiding on unrealized gains; unrealized losses reduce available margin).
   - Slot margin allocation: `allocated_margin = min(initial_capital / 3, max(0, cash_equity) / 3, free_margin)`.
   - Minimum executable notional: `100.0 USDT` (else `REJECTED_INSUFFICIENT_FREE_MARGIN`).
3. **Deterministic Tie-Breaking (Zero Retrospective Selection)**:
   - Signals are processed strictly in ascending `(frozen_at_utc, strategy_priority, horizon_priority, signal_id)` order, where `strategy_priority` follows fixed catalog order (`V1`, then Cohorts `A..H` alphabetically) — NEVER sorted by historical or realized performance.
4. **Zero Future Information Leakage**:
   - Order-book matching strictly enforces `snapshot_ts_utc <= as_of_ts`.
   - Minute-by-minute MTM equity uses strictly causal `ffill` over 1m swap bars with `bar_close >= entry_causal_bar_ts` (zero `.bfill()`, zero end-of-grid MTM drop on pending positions).
   - Intrabar exit ordering is strictly conservative: **`LIQUIDATION` -> `STOP_LOSS` -> `TAKE_PROFIT` -> `HORIZON_EXPIRED`**.

---

## 4. Observable-Evidence-First Execution & Cost Model

1. **Exchange Trading Fees**: OKX USDT-SWAP conservative taker fee (`0.05%` entry + `0.05%` exit = `10 bps` round-trip; liquidation clearance fee `0.05%`).
2. **Bid-Ask Spread & L2 Order-Book Slippage**:
   - Walks actual observable OKX top-20 L2 depth snapshots (`microstructure_stream.db:orderbook_snapshots.top20_levels_json`, denominated in USDT notional) to compute exact half-spread and multi-level VWAP fill price.
   - Entry liquidity cap: max `50%` sweep of visible top-20 depth. Fill ratio in `[25%, 100%)` executes as **`PARTIAL_FILL`**; `< 25%` or spread `> 25 bps` rejects as **`UNFILLED`** (`REJECTED_UNFILLED_LIQUIDITY_OR_SPREAD`).
   - Stop-loss and liquidation exits apply a `1.5x` adverse spread/book-walk stress multiplier.
3. **Execution Latency (`5.0s`)**:
   - Post-execution L2 order-book matching is anchored strictly at `>= event_ts + 5.0s` inside `[event_ts + 5.0s, min(event_ts + 20.0s, as_of_ts)]` (so sub-latency `< 5s` snapshots and long-horizon `> 20s` drift are never misattributed to 5-second execution latency).
   - If no post-execution tick exists, missing latency evidence is explicitly flagged (`MISSING_POST_SIGNAL_LATENCY_TICK` / `MISSING_POST_EXIT_LATENCY_TICK`) and charged a strictly causal volatility-scaled latency cost (`max(0.75 bps, 0.25 * causal_sigma_1m_bps * sqrt(5/60))`, computed solely from bars closed `<= min(event_ts, as_of_ts)`).
4. **Realized 8h Perpetual Funding**:
   - Combines `data/core/derivatives/*_funding_8h_combined.parquet` with live pre-settlement OKX snapshots (`next_funding_time_ms == settlement_boundary_ms + 8h`), marked to causal 1m boundary notional (`qty_base * mark_px_at_boundary`).
   - Any crossed 8h boundary (`00:00`, `08:00`, `16:00 UTC`) without an observed rate is explicitly flagged (`MISSING_FUNDING_RATE_AT_*`) and penalized conservatively (`-1.0 bp` adverse) — NEVER silently zero.
5. **Exact Algebraic Cost Identity & Zero Live Replay Drift**: Every settled trade satisfies `gross_ref_pnl - fees - spread - slippage - latency + funding + isolated_cap_adj === net_pnl` to floating-point precision via direct `qty_base * ref_px / 10000` attribution (immune to cancellation/sign-flip). Live strictly-prospective cycles anchor to immutable committed rows in `portfolio_admissions` (`locked_admissions`) and enforce referential `ADMITTED_*` validation on every settlement so live admissions and settlements never drift across cycles.

---

## 5. Statistical Credibility, Promotion Prohibitions & Isolation Rules

1. **Engineering PASS != Profitability PASS**: Clean operational and reporting verification NEVER implies proven profitability.
2. **Sample Adequacy & Multiple-Testing Gates**:
   - Effective independent sample size `N_eff` is computed strictly on **independent non-overlapping executable trades** clustered by UTC day and discounted by empirical cross-asset correlation VIF (`BTC`/`ETH`/`SOL`) and Bartlett serial correlation.
   - Minimum statistical decision floors: `N_eff >= 30` (provisional early diagnostic), `N_eff >= 45` (`12h`/`24h` strategies), `N_eff >= 60` (`15m`/`1h`/`4h` strategies), plus positive Newey-West HAC 95% CI lower bound (`> 0`), block-bootstrap `p < 0.05`, and exact 30d/60d/90d O'Brien-Fleming group-sequential boundary crossing.
   - Any strategy below these floors MUST be labeled **`PROFITABILITY_NOT_PROVEN`** / **`INSUFFICIENT_SAMPLE_NOT_STATISTICALLY_CREDIBLE`**.
3. **Baseline Protection**: All 9 frozen V1 `.joblib` models, Cohort G's `180s / 4-snapshot` rule, Cohort H's active status, original `paper_ledger.db` & `prospective_cohorts.db` rows, and `v1_test` / `TEST_CONTAMINATION_EXCLUSION` filters remain permanently preserved.
4. **SOXL & Cybersecurity RWA Isolation**: Evaluated strictly inside `src/crypto_assistant_v1/rwa/`, zero imports or references anywhere in `src/crypto_assistant_v1/phase10b/`, prior-close (`T-1`) weekend/overnight premiums are NEVER presented as contemporaneous executable basis, and `soxl_profitability_validated = false`.
