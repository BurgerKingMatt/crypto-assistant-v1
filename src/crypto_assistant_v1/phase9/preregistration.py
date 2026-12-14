"""Phase 9 Section 4: Strict Pre-Registration of Challenger Hypotheses (A–N), Baselines, and Gates.

This module MUST be executed and frozen BEFORE fetching or inspecting any unseen chronological
out-of-time (OOT) dataset. It commits exact strategy definitions, blocked historical statuses,
parameter grids, multiple-testing corrections, and rejection criteria with a SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path

CHALLENGER_REGISTRY: list[dict[str, Any]] = [
    {
        "id": "A",
        "code": "CHAL_A_SHORT_SQUEEZE_CONT",
        "name": "Short Squeeze Detection and Continuation",
        "name_zh": "空头挤压识别与延续",
        "historical_status": "TESTABLE_LIMITED_HISTORY_DEV_ONLY",
        "data_coverage_note": "Actual OKX 1h OI + perp taker volume spans 60d (2026-10-14..2026-12-13) only; unseen 2025H2 lacks historical OKX OI/taker feeds -> BLOCKED_ON_OOT_2025H2, enrolled for prospective stream.",
        "economic_hypothesis": "Negative funding combined with rising price, rising taker buy ratio, and contracting/stressed short OI triggers forced buy-to-cover continuation over 4h–12h.",
        "required_feeds": ["perp_ohlcv_1h", "funding_8h", "oi_1h", "perp_taker_1h"],
        "frozen_params": {
            "funding_z_max": -0.75,
            "ret_4h_min_atr": 0.65,
            "taker_buy_ratio_min": 0.54,
            "oi_change_4h_max": -0.004,
            "horizon_bars": 8,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 2.5,
        },
        "stability_grid": [
            {"funding_z_max": -0.55, "ret_4h_min_atr": 0.50, "taker_buy_ratio_min": 0.52},
            {"funding_z_max": -1.00, "ret_4h_min_atr": 0.80, "taker_buy_ratio_min": 0.56},
            {"horizon_bars": 4},
            {"horizon_bars": 12},
        ],
    },
    {
        "id": "B",
        "code": "CHAL_B_SHORT_SQUEEZE_EXHAUST",
        "name": "Short Squeeze Exhaustion and Reversal",
        "name_zh": "空头挤压衰竭与反转",
        "historical_status": "TESTABLE_LIMITED_HISTORY_DEV_ONLY",
        "data_coverage_note": "Actual OKX 1h OI + perp taker spans 60d (2026-10-14..2026-12-13) only; BLOCKED_ON_OOT_2025H2.",
        "economic_hypothesis": "After a sharp short-covering spike (high 12h ATR stretch + significant OI washout), once 1h taker buying fades (<0.48) and candle shows upper-wick rejection, price mean-reverts lower.",
        "required_feeds": ["perp_ohlcv_1h", "oi_1h", "perp_taker_1h"],
        "frozen_params": {
            "ret_12h_min_atr": 2.2,
            "oi_change_12h_max": -0.015,
            "taker_buy_ratio_max": 0.48,
            "upper_wick_ratio_min": 0.30,
            "horizon_bars": 12,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 2.2,
        },
        "stability_grid": [
            {"ret_12h_min_atr": 1.8, "oi_change_12h_max": -0.010},
            {"ret_12h_min_atr": 2.6, "oi_change_12h_max": -0.020},
            {"horizon_bars": 8},
            {"horizon_bars": 16},
        ],
    },
    {
        "id": "C",
        "code": "CHAL_C_LONG_LIQ_CASCADE_EXHAUST",
        "name": "Long Liquidation Cascade Exhaustion",
        "name_zh": "多头强平瀑布衰竭反转",
        "historical_status": "BLOCKED_HISTORICAL_REQUIRES_PROSPECTIVE_COLLECTION",
        "data_coverage_note": "OKX public liquidation-orders API returns only recent windows (BTC 4.8h, ETH 12.0h, SOL 23.0h). Historical liquidation history cannot be backfilled without fabrication -> STRICTLY BLOCKED historically; prospective SQLite collector implemented.",
        "economic_hypothesis": "Extreme clustered forced long liquidations followed by sharp drop in liquidation velocity and reclaiming of cascade low create temporary post-liquidation bounce.",
        "required_feeds": ["liquidations_stream", "perp_ohlcv_1m_1h", "orderbook_stream"],
        "frozen_params": {
            "liq_notional_z_min": 3.0,
            "liq_decay_ratio_max": 0.35,
            "horizon_bars": 4,
        },
        "stability_grid": [],
    },
    {
        "id": "D",
        "code": "CHAL_D_SPOT_PERP_CVD_DIV",
        "name": "Spot/Perpetual CVD Divergence",
        "name_zh": "现货/永续累积成交量差(CVD)背离",
        "historical_status": "TESTABLE_LIMITED_HISTORY_DEV_ONLY",
        "data_coverage_note": "Actual OKX spot_taker_1h spans only 30d (2026-11-13..2026-12-13); BLOCKED_ON_OOT_2025H2 due to unavailable historical OKX spot taker feed.",
        "economic_hypothesis": "When spot aggressive net buying diverges positively from leveraged perp aggressive selling over 12h (spot accumulation absorbing perp shorts), price tends to follow spot; inverse for spot distribution vs perp FOMO.",
        "required_feeds": ["perp_ohlcv_1h", "spot_taker_1h", "perp_taker_1h"],
        "frozen_params": {
            "cvd_window_bars": 12,
            "div_z_threshold": 1.25,
            "horizon_bars": 12,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 2.2,
        },
        "stability_grid": [
            {"cvd_window_bars": 8, "div_z_threshold": 1.0},
            {"cvd_window_bars": 16, "div_z_threshold": 1.5},
            {"horizon_bars": 8},
            {"horizon_bars": 24},
        ],
    },
    {
        "id": "E",
        "code": "CHAL_E_PRICE_OI_DIVERGENCE",
        "name": "Price and Open Interest Divergence",
        "name_zh": "价格与持仓量(OI)背离",
        "historical_status": "TESTABLE_LIMITED_HISTORY_DEV_ONLY",
        "data_coverage_note": "Actual OKX confirmed oi_1h spans 60d (2026-10-14..2026-12-13); BLOCKED_ON_OOT_2025H2.",
        "economic_hypothesis": "Price new 24h extreme accompanied by expanding OI confirms fresh directional positioning (continuation), whereas extreme move with shrinking OI reflects fragile covering (fade).",
        "required_feeds": ["perp_ohlcv_1h", "oi_1h"],
        "frozen_params": {
            "ret_window_bars": 24,
            "ret_atr_min": 1.2,
            "oi_expand_min": 0.015,
            "oi_shrink_max": -0.015,
            "horizon_bars": 12,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 2.5,
        },
        "stability_grid": [
            {"ret_atr_min": 0.9, "oi_expand_min": 0.010, "oi_shrink_max": -0.010},
            {"ret_atr_min": 1.5, "oi_expand_min": 0.022, "oi_shrink_max": -0.022},
            {"horizon_bars": 8},
            {"horizon_bars": 24},
        ],
    },
    {
        "id": "F",
        "code": "CHAL_F_FUNDING_BASIS_DISLOC",
        "name": "Funding and Basis Dislocation",
        "name_zh": "资金费率与基差错位",
        "historical_status": "TESTABLE_FULL_DEV_AND_UNSEEN_OOT",
        "data_coverage_note": "Full 365d Dev (OKX swap/spot + combined 8h funding) AND genuinely unseen 183d OOT 2025H2 (OKX swap/spot + official Binance public 8h funding).",
        "economic_hypothesis": "Extreme crowded positioning reflected simultaneously in funding z-score and perp-spot basis z-score creates asymmetric carry/crowding unwind edge when momentum decelerates.",
        "required_feeds": ["perp_ohlcv_1h", "spot_ohlcv_1h", "funding_8h"],
        "frozen_params": {
            "z_window_bars": 168,
            "funding_z_thresh": 1.75,
            "basis_z_thresh": 1.25,
            "horizon_bars": 24,
            "sl_atr_mult": 2.0,
            "tp_atr_mult": 3.0,
        },
        "stability_grid": [
            {"funding_z_thresh": 1.4, "basis_z_thresh": 1.0},
            {"funding_z_thresh": 2.1, "basis_z_thresh": 1.5},
            {"z_window_bars": 120},
            {"horizon_bars": 12},
            {"horizon_bars": 48},
        ],
    },
    {
        "id": "G",
        "code": "CHAL_G_OB_IMBALANCE_PERSIST",
        "name": "Order Book Imbalance Persistence",
        "name_zh": "盘口深度失衡持续性",
        "historical_status": "BLOCKED_HISTORICAL_REQUIRES_PROSPECTIVE_COLLECTION",
        "data_coverage_note": "Historical L2 order book snapshots cannot be retrieved from OKX public REST API. Zero fabrication policy -> STRICTLY BLOCKED historically; prospective L2 collector implemented.",
        "economic_hypothesis": "Sustained top-10 notional bid/ask imbalance persisting across consecutive snapshots without rapid price exhaustion predicts short-horizon micro-drift.",
        "required_feeds": ["orderbook_l2_stream"],
        "frozen_params": {
            "imbalance_thresh": 0.35,
            "min_consecutive_snapshots": 4,
            "horizon_minutes": 15,
        },
        "stability_grid": [],
    },
    {
        "id": "H",
        "code": "CHAL_H_LIQ_WALL_ABSORB_CANCEL",
        "name": "Liquidity Wall Absorption and Cancellation",
        "name_zh": "流动性挂单墙吸收与撤单检测",
        "historical_status": "BLOCKED_HISTORICAL_REQUIRES_PROSPECTIVE_COLLECTION",
        "data_coverage_note": "Requires sequential high-frequency L2 book snapshots paired with executed trade volume to distinguish genuine wall absorption from spoofing/cancellation. Unavailable historically -> STRICTLY BLOCKED historically; prospective detector implemented.",
        "economic_hypothesis": "Genuine absorption of a resting liquidity wall (wall shrinks while matched trade volume equals/exceeds wall delta) signals breakout continuation; pure cancellation without matching volume signals trap/reversal.",
        "required_feeds": ["orderbook_l2_stream", "recent_trades_stream"],
        "frozen_params": {
            "wall_notional_multiple_of_median": 5.0,
            "absorption_trade_ratio_min": 0.65,
            "cancel_trade_ratio_max": 0.15,
        },
        "stability_grid": [],
    },
    {
        "id": "I",
        "code": "CHAL_I_BREAKOUT_RETEST",
        "name": "Breakout and Confirmed Retest",
        "name_zh": "突破与回踩确认",
        "historical_status": "TESTABLE_FULL_DEV_AND_UNSEEN_OOT",
        "data_coverage_note": "Full 365d Dev + genuinely unseen 183d OOT 2025H2 on OKX 1h swap OHLCV.",
        "economic_hypothesis": "A confirmed breakout beyond a 48h Donchian level followed within 2–8 bars by a low-damage pullback to the broken level that holds on close avoids initial fakeouts and captures trend continuation.",
        "required_feeds": ["perp_ohlcv_1h"],
        "frozen_params": {
            "donchian_window": 48,
            "retest_lookback_bars": 6,
            "retest_tolerance_atr": 0.35,
            "vol_confirm_mult": 1.10,
            "horizon_bars": 24,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 3.0,
        },
        "stability_grid": [
            {"donchian_window": 36, "retest_tolerance_atr": 0.25},
            {"donchian_window": 72, "retest_tolerance_atr": 0.45},
            {"vol_confirm_mult": 0.90},
            {"horizon_bars": 12},
            {"horizon_bars": 48},
        ],
    },
    {
        "id": "J",
        "code": "CHAL_J_FAILED_BREAKOUT_REJECT",
        "name": "Failed Breakout and Resistance Rejection",
        "name_zh": "假突破与阻力位拒绝",
        "historical_status": "TESTABLE_FULL_DEV_AND_UNSEEN_OOT",
        "data_coverage_note": "Full 365d Dev + genuinely unseen 183d OOT 2025H2 on OKX 1h swap OHLCV.",
        "economic_hypothesis": "Intraday sweep beyond 48h prior high/low that closes back inside the range with prominent rejection wick traps breakout chasers and triggers stop-run reversal.",
        "required_feeds": ["perp_ohlcv_1h"],
        "frozen_params": {
            "range_window": 48,
            "min_wick_fraction": 0.35,
            "min_sweep_atr": 0.15,
            "horizon_bars": 12,
            "sl_atr_mult": 1.25,
            "tp_atr_mult": 2.25,
        },
        "stability_grid": [
            {"range_window": 36, "min_wick_fraction": 0.28},
            {"range_window": 72, "min_wick_fraction": 0.42},
            {"min_sweep_atr": 0.08},
            {"horizon_bars": 8},
            {"horizon_bars": 24},
        ],
    },
    {
        "id": "K",
        "code": "CHAL_K_VWAP_MEAN_REVERSION",
        "name": "Rolling VWAP Mean Reversion (Range-Conditioned)",
        "name_zh": "滚动VWAP均值回归（震荡状态过滤）",
        "historical_status": "TESTABLE_FULL_DEV_AND_UNSEEN_OOT",
        "data_coverage_note": "Full 365d Dev + genuinely unseen 183d OOT 2025H2 on OKX 1h swap OHLCV.",
        "economic_hypothesis": "In non-trending / non-stress regimes, extreme deviations (>2.0 std) from 48h rolling volume-weighted average price revert toward VWAP once 1h momentum turns back.",
        "required_feeds": ["perp_ohlcv_1h"],
        "frozen_params": {
            "vwap_window": 48,
            "z_entry": 2.0,
            "max_trend_strength": 1.2,
            "horizon_bars": 12,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 2.0,
        },
        "stability_grid": [
            {"vwap_window": 36, "z_entry": 1.7},
            {"vwap_window": 72, "z_entry": 2.3},
            {"max_trend_strength": 0.9},
            {"horizon_bars": 8},
            {"horizon_bars": 24},
        ],
    },
    {
        "id": "L",
        "code": "CHAL_L_WEEKEND_LIQ_VOL_REGIME",
        "name": "Weekend Liquidity and Volatility Regime Strategy",
        "name_zh": "周末低流动性与波动率状态策略",
        "historical_status": "TESTABLE_FULL_DEV_AND_UNSEEN_OOT",
        "data_coverage_note": "Full 365d Dev + genuinely unseen 183d OOT 2025H2 on OKX 1h swap OHLCV.",
        "economic_hypothesis": "During Sat/Sun UTC (thin TradFi/ETF liquidity, lower volume), overextended weekend moves fade when volume is below weekday median, while weekday institutional open trends persist.",
        "required_feeds": ["perp_ohlcv_1h"],
        "frozen_params": {
            "weekend_z_entry": 1.75,
            "vol_ratio_max": 0.95,
            "horizon_bars": 12,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 2.0,
        },
        "stability_grid": [
            {"weekend_z_entry": 1.4, "vol_ratio_max": 1.1},
            {"weekend_z_entry": 2.1, "vol_ratio_max": 0.8},
            {"horizon_bars": 8},
            {"horizon_bars": 18},
        ],
    },
    {
        "id": "M",
        "code": "CHAL_M_MACRO_EVENT_REACTION",
        "name": "Timestamped Macroeconomic Event Reactions",
        "name_zh": "精确时间戳宏观事件反应策略",
        "historical_status": "TESTABLE_LIMITED_HISTORY_DEV_ONLY",
        "data_coverage_note": "Tested strictly on 26 official Federal Reserve RSS press releases (2026-07-09..2026-12-11) with verified UTC publication timestamps. Historical minute-level CPI/NFP release calendars are NOT present in FRED CSVs -> NOT fabricated; prospective macro calendar collector required.",
        "economic_hypothesis": "In the first confirmed 1h bar strictly AFTER an official Federal Reserve publication timestamp, post-announcement directional impulse (|1h ret| > 0.8*ATR) exhibits short-term drift or overreaction reversal over 4h–8h.",
        "required_feeds": ["perp_ohlcv_1h", "events_deduped_fed_rss"],
        "frozen_params": {
            "post_event_bar_delay": 1,
            "impulse_atr_min": 0.75,
            "mode": "continuation",
            "horizon_bars": 8,
            "sl_atr_mult": 1.5,
            "tp_atr_mult": 2.5,
        },
        "stability_grid": [
            {"impulse_atr_min": 0.50, "mode": "continuation"},
            {"impulse_atr_min": 1.00, "mode": "continuation"},
            {"impulse_atr_min": 0.75, "mode": "fade"},
            {"horizon_bars": 4},
            {"horizon_bars": 12},
        ],
    },
    {
        "id": "N",
        "code": "CHAL_N_MTF_REGIME_ENSEMBLE",
        "name": "Multi-Timeframe Regime-Conditioned Ensemble",
        "name_zh": "多周期状态条件化集成策略",
        "historical_status": "TESTABLE_FULL_DEV_AND_UNSEEN_OOT",
        "data_coverage_note": "Full 365d Dev + genuinely unseen 183d OOT 2025H2 (1h bars aggregated causally into 4h & 1d regime indicators + funding/basis).",
        "economic_hypothesis": "Combines causal 1d trend filter + 4h volatility regime filter + low-turnover multi-signal consensus (F, I, J, K) while strictly abstaining (NO_ACTION) during STRESS_VOL regimes and low-conviction bars to suppress turnover drag.",
        "required_feeds": ["perp_ohlcv_1h", "spot_ohlcv_1h", "funding_8h"],
        "frozen_params": {
            "stress_vol_pct_cap": 0.80,
            "min_consensus_score": 1.5,
            "cooldown_bars": 12,
            "horizon_bars": 24,
            "sl_atr_mult": 1.75,
            "tp_atr_mult": 3.0,
        },
        "stability_grid": [
            {"stress_vol_pct_cap": 0.70, "min_consensus_score": 1.2},
            {"stress_vol_pct_cap": 0.85, "min_consensus_score": 1.8},
            {"cooldown_bars": 6},
            {"cooldown_bars": 24},
            {"horizon_bars": 48},
        ],
    },
]

BASELINES_SPEC: list[dict[str, str]] = [
    {
        "code": "BL1_BUY_AND_HOLD_EW",
        "name": "Equal-Weight Spot Buy and Hold (BTC/ETH/SOL)",
        "description": "Long-only 1x spot allocated 1/3 each to BTC/ETH/SOL at period open, held to close, after realistic spot taker fee & spread.",
    },
    {
        "code": "BL2_CASH_NO_ACTION",
        "name": "Cash / NO_ACTION",
        "description": "100% USDT cash benchmark (0.0 net return, 0.0 drawdown, 0 trades).",
    },
    {
        "code": "BL3_SIMPLE_MOMENTUM",
        "name": "Simple Dual-Horizon Momentum (24h/72h)",
        "description": "1x perp LONG when 24h & 72h returns > +0.5*ATR, SHORT when < -0.5*ATR, 24h hold with standard cost model.",
    },
    {
        "code": "BL4_SIMPLE_MEAN_REVERSION",
        "name": "Simple 24h Mean Reversion",
        "description": "1x perp SHORT when 24h return z-score > +1.75, LONG when < -1.75, 12h hold with standard cost model.",
    },
    {
        "code": "BL5_MARKET_IMPLIED_NAIVE_DRIFT",
        "name": "Market-Implied Funding-Carry & Vol-Scaled Drift Baseline",
        "description": "Naive baseline combining sign of annualized 8h funding carry (contrarian when |funding| > 1.5 bps/8h) and inverse-vol drift scaling at 1x perp.",
    },
]


def create_preregistration_artifact(cfg: AppConfig | None = None, overwrite: bool = False) -> dict[str, Any]:
    """Create and SHA-256 seal the Phase 9 pre-registered hypothesis plan BEFORE touching unseen data."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    out_dir = assert_workspace_path(cfg.artifacts_dir / "phase9")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "preregistered_hypotheses.json"

    if target.exists() and not overwrite:
        return json.loads(target.read_text(encoding="utf-8"))

    now_utc = utc_now_iso()
    core_payload = {
        "protocol_version": "CRYPTO_ASSISTANT_V1_PHASE9_PREREG_V1",
        "preregistered_at_utc": now_utc,
        "preregistered_at_beijing": format_beijing(now_utc),
        "safety_contract": safety,
        "data_discipline": {
            "development_dataset": {
                "window_utc": "2025-12-13T00:00:00Z .. 2026-12-13T03:00:00Z",
                "classification": "DEVELOPMENT_DATA_ONLY",
                "note": "ALL previously inspected V1 data, INCLUDING the previously opened 25% Phase 4 holdout (2026-09-13..2026-12-13), is permanently demoted to development/diagnostic status and NEVER treated as untouched out-of-sample validation.",
            },
            "unseen_historical_oot_dataset": {
                "window_utc": "2025-06-13T00:00:00Z .. 2025-12-12T23:00:00Z",
                "classification": "UNSEEN_PRE_PERIOD_OOT_2025H2",
                "strict_non_overlap_rule": "max(oot_timestamp) < 2025-12-13T00:00:00Z",
                "epistemic_limitation": "Chronologically unseen prior regime (2025 H2) fetched strictly AFTER this pre-registration file is sealed. Serves as a one-shot out-of-time generalization test, NOT a substitute for future prospective forward validation.",
            },
            "prospective_forward_dataset": {
                "storage": ["artifacts/paper/paper_ledger.db", "data/phase9/microstructure_stream.db"],
                "classification": "PROSPECTIVE_FORWARD_VALIDATION",
                "minimum_outcomes_before_promotion_review": 30,
            },
        },
        "multiple_testing_controls": {
            "family_alpha": 0.05,
            "bonferroni_rule": "p_value <= 0.05 / N_tested",
            "benjamini_hochberg_fdr_q": 0.05,
            "deflated_sharpe_ratio_min": 0.95,
            "whites_reality_check_bootstrap_iterations": 2000,
            "whites_reality_check_block_days": 5,
            "whites_reality_check_p_max": 0.05,
        },
        "promotion_and_rejection_gates": {
            "require_positive_net_profit_at_1_0x_cost": True,
            "require_positive_net_profit_at_1_5x_cost": True,
            "min_annualized_sharpe": 1.0,
            "min_profit_factor": 1.20,
            "max_drawdown_cap": 0.15,
            "min_trade_count_oot": 15,
            "require_bh_fdr_pass": True,
            "require_dsr_pass": True,
            "require_wrc_pass": True,
            "require_parameter_stability_positive_ratio": 0.70,
            "require_unseen_oot_and_prospective_confirmation": True,
            "default_verdict_if_any_gate_fails": "REJECTED_PROFITABILITY_NOT_PROVEN",
        },
        "challengers": CHALLENGER_REGISTRY,
        "baselines": BASELINES_SPEC,
        "summary_counts": {
            "total_challengers": len(CHALLENGER_REGISTRY),
            "blocked_historical_prospective_only": sum(
                1 for c in CHALLENGER_REGISTRY if c["historical_status"] == "BLOCKED_HISTORICAL_REQUIRES_PROSPECTIVE_COLLECTION"
            ),
            "testable_limited_history_dev_only": sum(
                1 for c in CHALLENGER_REGISTRY if c["historical_status"] == "TESTABLE_LIMITED_HISTORY_DEV_ONLY"
            ),
            "testable_full_dev_and_unseen_oot": sum(
                1 for c in CHALLENGER_REGISTRY if c["historical_status"] == "TESTABLE_FULL_DEV_AND_UNSEEN_OOT"
            ),
            "baselines": len(BASELINES_SPEC),
        },
    }
    canonical = json.dumps(core_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    core_payload["preregistration_sha256"] = hashlib.sha256(canonical).hexdigest()

    target.write_text(json.dumps(core_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return core_payload
