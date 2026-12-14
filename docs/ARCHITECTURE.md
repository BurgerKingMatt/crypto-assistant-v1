# CRYPTO_ASSISTANT_V1 Architecture

## 1. Strict Isolation & Mandatory Safety Contract

`CRYPTO_ASSISTANT_V1` resides exclusively inside:
`/Users/mattli/Library/Mobile Documents/com~apple~CloudDocs/Assistant-Projects/Crypto`

It shares **zero** source code, databases, virtual environments, models, credentials, or artifacts with A-share Original, V1, V2, C7, Football, or Basketball projects.

Immutable runtime invariants enforced in `src/crypto_assistant_v1/safety.py`:
- `REAL_MONEY = "NO"`
- `AUTO_TRADING = "NO"`
- `EXECUTION_AUTHORIZED = False` (`execution_authorized = False`)
- `PROMOTION = False`
- `PROFITABILITY_STATUS = "PROFITABILITY_NOT_PROVEN"`
- Public market-data endpoints only; private order/account/withdrawal URL patterns raise `SafetyViolationError`.

## 2. Layered System Pipeline

```
Phase 1: Market Data (OKX primary + Binance/Bybit verification)
   └── data/core/ (OHLCV 1m..1d, orderbook snapshots, taker vol, CVD, OI, funding, mark/index/basis, liquidations, IV/HV, specs/tiers)
        │
Phase 2: External Intelligence (Timestamped, deduplicated, lag-adjusted)
   └── data/intelligence/ (Fed/Macro/FRED, NDX/SOX/DXY/Yields, BTC/ETH ETF flows, Reg/Hacks RSS + Gemini structured review)
        │
Phase 3: Quantitative Modelling (Strictly causal features + 8 independent families)
   └── artifacts/models/ (15m/1h/4h/8h/12h/24h targets, direction/return/barrier-touch/TP-before-SL/MFE/MAE, OOF calibration)
        │
Phase 4: Purged Walk-Forward Backtest & 200 USDT/Day Hypothesis Research
   └── artifacts/backtest/ (Maker/taker fees, 8h funding, spread, slippage, delay, OKX tiered MM & liquidation, 1x..5x + stress tests, bootstrap CI)
        │
Phase 5: Live Prospective Paper Research Ledger
   └── artifacts/paper/ (Hash-chained append-only SQLite + JSONL, frozen pre-outcome records, multi-exchange outcome reconciliation)
        │
Phase 6: Evidence-Gated Chinese Telegram Notifications
   └── artifacts/notifications/ (Actionable gate + daily summary + redacted dry-run outbox)

[ISOLATED MODULE] Phase 7: Cybersecurity RWA & SOXL Research
   └── data/rwa/ + artifacts/rwa/ (Live OKX instrument verification for CRWD/PANW/OKTA/NET/SOXL, underlying equities, weekend basis risk — NEVER mixed with core training)

Phase 8: Independent Fresh-Context Gemini Audits & Evidence-Based Repair
   └── audits/ + manifests/evidence_manifest.json
```

## 3. Timezone Standard

- All internal storage, timestamps, feature alignment, backtesting, funding accruals, and prospective ledger records operate strictly in **UTC** (`ISO-8601 Z` / `datetime64[ns, UTC]`).
- All Chinese reports, Telegram notifications, and human summaries additionally render **Beijing Time (`Asia/Shanghai`, UTC+8)**.
