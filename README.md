# CRYPTO_ASSISTANT_V1

Independent cryptocurrency quantitative research system investigating whether a sustainable average daily net profit target of **200 USDT** is achievable under explicit capital, exposure, drawdown, and transaction-cost assumptions.

## Mandatory Safety Contract

```text
REAL_MONEY=NO
AUTO_TRADING=NO
EXECUTION_AUTHORIZED=false
execution_authorized=false
PROMOTION=false
PROFITABILITY_NOT_PROVEN
```

## Quick Start (Sandboxed Local Verification)

```bash
source .venv/bin/activate
pytest
python scripts/build_manifest.py
```

## Operational Pipeline Scripts

- `scripts/run_phase1_ingest.py` — Collect & validate public market data from OKX (primary), Binance, and Bybit.
- `scripts/run_phase2_intel.py` — Collect, deduplicate, lag-align, and review timestamped macro/crypto intelligence.
- `scripts/run_phase3_4_research.py` — Train 8 independent model families, calibrate probabilities, run purged walk-forward backtests, and evaluate the 200 USDT/day hypothesis.
- `scripts/run_phase5_paper_cycle.py` — Freeze prospective paper predictions and reconcile matured outcomes against independently verified prices.
- `scripts/run_phase6_notify.py` — Evaluate evidence/risk gates and emit concise Chinese Telegram notifications & daily summaries (dry-run outbox unless credentials are supplied in `.env`).
- `scripts/run_phase7_rwa.py` — Run strictly isolated OKX instrument verification and underlying equity/weekend-basis research for CRWD, PANW, OKTA, NET, and separately SOXL.
- `scripts/build_manifest.py` — Build SHA-256 `manifests/evidence_manifest.json`.
