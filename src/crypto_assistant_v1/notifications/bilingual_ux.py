"""Shared bilingual (Simplified Chinese + English) WeChat notification renderer for ordinary end users.

Presentation layer ONLY — zero changes to prediction logic, thresholds, frozen models,
paper ledgers, portfolio accounting, or market regime logic.

Enforces:
- Clear action-first emoji + bilingual titles for every notification category.
- Exact signal field ordering, mobile-friendly short lines (no wide Markdown tables).
- Explicit distinction between new entry, existing position, closure, expired/invalidated,
  and price outside reference entry range.
- Human-readable bilingual translations for market regimes, strategies, horizons, risk levels,
  and exit reasons — zero raw internal IDs, raw JSON, database metadata, repeated safety flags,
  or unnecessary UTC timestamps in user-facing messages (preserved in internal audit receipts).
- Instrument-appropriate price precision, comma separators, explicit +/- P&L signs, and zero
  fabrication of unavailable probabilities or prices.
- Non-double-counting daily profitability reports separating isolated 10,000 USDT accounts
  from overlapping aggregate cohorts and historical research benchmarks.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

CST_TZ = ZoneInfo("Asia/Shanghai")

BILINGUAL_DISCLAIMER = "模拟研究，盈利尚未验证。\nPaper research, profitability unproven."

ACTION_TITLES: dict[str, str] = {
    "LONG": "🟢 做多信号 | LONG",
    "SHORT": "🔴 做空信号 | SHORT",
    "CLOSE": "🟡 平仓信号 | CLOSE",
    "NO_ACTION": "⚪ 暂时观望 | NO ACTION",
    "TAKE_PROFIT": "🎯 止盈触发 | TAKE PROFIT",
    "STOP_LOSS": "🛑 止损触发 | STOP LOSS",
    "MARKET_RISK": "⚠️ 市场风险 | MARKET RISK",
    "PROFITABILITY_REPORT": "📊 盈利报告 | PROFITABILITY REPORT",
    "SYSTEM_ALERT": "🚨 系统故障 | SYSTEM ALERT",
}

SYSTEM_RECOVERY_TITLE = "✅ 系统恢复 | SYSTEM RECOVERY"
LEVERAGED_REPORT_TITLE = "⚡ 杠杆研究日报 | LEVERAGED RESEARCH REPORT"

ACTION_INLINE: dict[str, str] = {
    "LONG": "🟢 做多 / LONG",
    "SHORT": "🔴 做空 / SHORT",
    "CLOSE": "🟡 平仓 / CLOSE",
    "NO_ACTION": "⚪ 暂时观望 / NO ACTION",
}

LIFECYCLE_ACTION_TITLES: dict[str, str] = {
    "OPEN_LONG": "🟢 开多信号 | OPEN LONG",
    "OPEN_SHORT": "🔴 开空信号 | OPEN SHORT",
    "HOLD_LONG": "🔵 持多跟踪 | HOLD LONG",
    "HOLD_SHORT": "🟣 持空跟踪 | HOLD SHORT",
    "REDUCE_LONG": "📉 减多风控 | REDUCE LONG",
    "REDUCE_SHORT": "📉 减空风控 | REDUCE SHORT",
    "CLOSE_LONG": "🟡 平多信号 | CLOSE LONG",
    "CLOSE_SHORT": "🟠 平空信号 | CLOSE SHORT",
    "TAKE_PROFIT": "🎯 止盈触发 | TAKE PROFIT",
    "STOP_LOSS": "🛑 止损触发 | STOP LOSS",
    "EXPIRED": "⏱️ 到期平仓 | EXPIRED",
    "INVALIDATED": "🚫 信号失效 | INVALIDATED",
    "NO_ACTION": "⚪ 暂时观望 | NO ACTION",
}

LIFECYCLE_ACTION_INLINE: dict[str, str] = {
    "OPEN_LONG": "🟢 开多 / OPEN LONG",
    "OPEN_SHORT": "🔴 开空 / OPEN SHORT",
    "HOLD_LONG": "🔵 持多跟踪 / HOLD LONG",
    "HOLD_SHORT": "🟣 持空跟踪 / HOLD SHORT",
    "REDUCE_LONG": "📉 减多 / REDUCE LONG",
    "REDUCE_SHORT": "📉 减空 / REDUCE SHORT",
    "CLOSE_LONG": "🟡 平多 / CLOSE LONG",
    "CLOSE_SHORT": "🟠 平空 / CLOSE SHORT",
    "TAKE_PROFIT": "🎯 止盈平仓 / TAKE PROFIT",
    "STOP_LOSS": "🛑 止损平仓 / STOP LOSS",
    "EXPIRED": "⏱️ 到期平仓 / EXPIRED",
    "INVALIDATED": "🚫 已失效 / INVALIDATED",
    "NO_ACTION": "⚪ 暂时观望 / NO ACTION",
}

SEVERITY_LABELS: dict[str, str] = {
    "CRITICAL": "🚨 严重告警 / CRITICAL",
    "HIGH": "🔔 重要交易事件 / HIGH",
    "MEDIUM": "📋 常规汇总事件 / MEDIUM",
    "INFO": "ℹ️ 状态跟踪信息 / INFO",
}

CHANNEL_LABELS: dict[str, str] = {
    "PRIMARY_UNIFIED_RECOMMENDATION": "📌 主推荐信号 / Primary Unified Recommendation",
    "INDEPENDENT_STRATEGY_EVENT": "🧪 独立策略模拟事件（非主推荐平仓） / Independent Strategy Event (Not Primary Rec)",
}

MARKET_REGIME_LABELS: dict[str, str] = {
    "BULL_TREND": "牛市趋势 / Bull Trend",
    "BEAR_TREND": "熊市趋势 / Bear Trend",
    "SIDEWAYS": "震荡市场 / Sideways",
    "HIGH_VOLATILITY": "高波动 / High Volatility",
    "UNKNOWN": "未知 / Unknown",
}

RISK_LEVEL_LABELS: dict[str, str] = {
    "LOW": "低风险 / Low",
    "MEDIUM": "中等风险 / Medium",
    "HIGH": "高风险 / High",
    "EXTREME": "极高风险 / Extreme",
}

HORIZON_LABELS: dict[str, str] = {
    "15m": "15分钟 / 15m",
    "1h": "1小时 / 1h",
    "4h": "4小时 / 4h",
    "8h": "8小时 / 8h",
    "12h": "12小时 / 12h",
    "24h": "24小时 / 24h",
    "1d": "1天 / 1d",
}

STRATEGY_READABLE_NAMES: dict[str, str] = {
    "V1_12H_SHORT": "12小时做空模型 / 12h Short Model",
    "V1_SHORT": "综合做空模型 / Combined Short Model",
    "V1_LONG": "综合做多模型 / Combined Long Model",
    "V1_4H_LONG": "4小时做多模型 / 4h Long Model",
    "V1_4H_SHORT": "4小时做空模型 / 4h Short Model",
    "V1_4H_MODEL": "4小时趋势模型 / 4h Trend Model",
    "V1_12H_MODEL": "12小时趋势模型 / 12h Trend Model",
    "V1_15M_MODEL": "15分钟短线模型 / 15m Short-Term Model",
    "COHORT_A_SHORT_SQUEEZE_CONT": "空头挤压延续策略 / Short Squeeze Continuation",
    "COHORT_B_SHORT_SQUEEZE_EXHAUST": "空头挤压反转策略 / Short Squeeze Reversal",
    "COHORT_C_LONG_LIQ_CASCADE_EXHAUST": "多头强平反转策略 / Long Liquidation Reversal",
    "COHORT_D_SPOT_PERP_DIVERGENCE": "期现流量背离策略 / Spot-Perp Flow Divergence",
    "COHORT_E_BREAKOUT_RETEST": "突破回踩确认策略 / Breakout Retest",
    "COHORT_F_RESISTANCE_REJECTION": "关键位受阻反转策略 / Key Level Rejection",
    "COHORT_G_PERSISTENT_OB_IMBALANCE": "盘口深度失衡策略 / Order-Book Imbalance",
    "COHORT_H_LIQ_WALL_ABSORB_CANCEL": "挂单墙异动策略 / Liquidity Wall Activity",
    "PHASE10_ALL_COHORTS": "盘口微结构综合组合 / Combined Microstructure Portfolio",
    "P12_UNIFIED_REGIME_GATE": "市场状态风控门控 / Market Regime Risk Gate",
    "P12_REGIME_BULL_QUATTRO_MULTI_1X": "牛市多币种通道趋势 / Bull Multi-Asset Trend",
    "P12_REGIME_BEAR_DONCHIAN_SHORT_1X": "熊市做空突破策略 / Bear Short Breakdown",
    "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X": "避熊降波多币种动量 / Bear-Avoidance Momentum",
    "P12_ADAPTIVE_NESTED_WF_STAT_1X": "统计自适应多状态组合 / Adaptive Regime Portfolio",
    "P12_UNCOND_TRADELAB_TSMOM_1X": "多币种时间序列动量 / Multi-Asset Momentum",
    "P12_UNCOND_QUATTRO_MULTI_1X": "多币种4小时通道趋势 / Multi-Asset 4h Trend",
    "P11_TRADELAB_TSMOM_1X": "外部多币种动量研究 / External Momentum Research",
    "P11_QUATTRO_DONCHIAN_BTC_1X": "比特币4小时通道研究 / BTC 4h Trend Research",
    "P11_QUATTRO_DONCHIAN_MULTI_1X": "多币种4小时通道研究 / Multi-Asset 4h Trend Research",
    "P11_FUNDING_RATE_ARB_1X": "资金费率套利研究 / Funding-Rate Carry Research",
    "P11_SPOT_PERP_BASIS_ARB_1X": "期现基差套利研究 / Spot-Perp Basis Research",
    "P11_NFI_X8_SPOT_1X": "现货多因子波段研究 / Spot Multi-Factor Research",
    "P11_PASSIVBOT_GRID_1X": "网格逆势研究 / Grid Reversion Research",
    "P13B_H_VOL_BREAKOUT_BOTH_4H": "波动率压缩双向突破 / Vol Compression Breakout (L/S)",
    "P13B_PORT_RISK_PARITY_1X": "全状态风险平价多空组合（7子策略） / Risk-Parity Long-Short Portfolio (7-Sleeve)",
    "P13B_PORT_VOL_TARGET_1X": "波动率目标多空组合（7子策略） / Vol-Target Long-Short Portfolio (7-Sleeve)",
    "P13B_PORT_REGIME_DEPENDENT_1X": "市场状态自适应多空组合（7子策略） / Regime-Adaptive Portfolio (7-Sleeve)",
    "P13B_PORT_DRAWDOWN_CONTROLLED_1X": "回撤控制自适应多空组合（7子策略） / Drawdown-Controlled Portfolio (7-Sleeve)",
    "P13B_PORT_EQUAL_WEIGHT_1X": "等权全状态多空组合（7子策略） / Equal-Weight Portfolio (7-Sleeve)",
    "P13B_PORT_CONSERVATIVE_ENSEMBLE_1X": "嵌套前向保守多空集成 / Nested-WF Conservative Ensemble",
}

SIGNAL_ORIGIN_LABELS: dict[str, str] = {
    "EXISTING_BASELINE": "🏛️ 既有基准模型 / Existing Baseline Model",
    "HISTORICAL_PROFITABLE_CANDIDATE": "📈 历史盈利研究候选 / Historically Profitable Research Candidate",
    "NEW_PHASE13B_CHALLENGER": "🧪 新增全状态挑战策略 / Newly Developed All-Regime Challenger",
}


def resolve_signal_origin(signal_origin: str | None, strategy_id: str | None) -> str:
    raw = str(signal_origin or "").strip().upper()
    if raw in SIGNAL_ORIGIN_LABELS:
        return SIGNAL_ORIGIN_LABELS[raw]
    sid = str(strategy_id or "").strip().upper()
    if sid.startswith("P13B_"):
        return SIGNAL_ORIGIN_LABELS["NEW_PHASE13B_CHALLENGER"]
    if sid in (
        "P12_UNCOND_TRADELAB_TSMOM_1X",
        "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X",
        "P12_UNCOND_QUATTRO_MULTI_1X",
        "P12_REGIME_BULL_QUATTRO_MULTI_1X",
        "P12_ADAPTIVE_NESTED_WF_STAT_1X",
    ):
        return SIGNAL_ORIGIN_LABELS["HISTORICAL_PROFITABLE_CANDIDATE"]
    return SIGNAL_ORIGIN_LABELS["EXISTING_BASELINE"]

OVERLAPPING_AGGREGATE_STRATEGIES: dict[str, str] = {
    "V1_SHORT": "与12小时做空模型存在持仓重叠，请勿重复相加 / Overlaps with 12h Short Model — do not sum",
    "PHASE10_ALL_COHORTS": "汇总多项盘口微结构策略，与单项账户重叠，请勿相加 / Aggregates microstructure strategies — do not sum",
}

EXIT_REASON_LABELS: dict[str, str] = {
    "STOP_LOSS": "触及参考止损 / Stop Loss Hit",
    "STOP_LOSS_HIT": "触及参考止损 / Stop Loss Hit",
    "HARD_STOP": "触发硬止损 / Hard Stop Hit",
    "HARD_STOP_OPEN_GAP": "跳空触发硬止损 / Open-Gap Hard Stop Hit",
    "HARD_STOP_SAME_BAR": "同周期触发硬止损 / Same-Bar Hard Stop Hit",
    "TAKE_PROFIT": "触及参考止盈 / Take Profit Hit",
    "TAKE_PROFIT_TARGET": "触及参考止盈 / Take Profit Hit",
    "TARGET_HIT": "达到目标止盈 / Profit Target Reached",
    "HORIZON_EXPIRED": "预测周期到期平仓 / Prediction Horizon Expired",
    "REGIME_EXIT": "市场状态切换平仓 / Market Regime Exit",
    "DONCHIAN_EXIT": "跌破10周期通道下轨平仓 / Donchian Trailing Exit",
    "TSMOM_FLAT": "动量转弱全仓离场 / Momentum Filter Exit to Cash",
    "ANNUAL_WF_RESELECTION_REQUIRED_FAIL_CLOSED": "年度重选窗口保护平仓 / Annual Re-Selection Guard Exit",
    "ANNUAL_WF_FAIL_CLOSED": "年度重选窗口保护平仓 / Annual Re-Selection Guard Exit",
    "TIME_EXIT": "持仓时间到期平仓 / Time-Stop Exit",
    "REGIME_OR_REBALANCE_EXIT": "市场状态或再平衡平仓 / Regime or Rebalance Exit",
    "LIQUIDATION": "模拟强平触发 / Paper Margin Liquidation",
}

INSTRUMENT_DISPLAY_LABELS: dict[str, tuple[str, str]] = {
    "7-ASSET-SPOT-BASKET": ("七币种现货组合", "七币种现货组合（BTC/ETH/BNB/SOL/ADA/XRP/DOGE） / 7-Asset Spot Basket"),
    "BASKET_7": ("七币种现货组合", "七币种现货组合（BTC/ETH/BNB/SOL/ADA/XRP/DOGE） / 7-Asset Spot Basket"),
}


def format_instrument_title(instrument: str | None) -> str:
    raw = str(instrument or "N/A").strip()
    if raw.upper() in INSTRUMENT_DISPLAY_LABELS:
        return INSTRUMENT_DISPLAY_LABELS[raw.upper()][0]
    return raw


def format_instrument_body(instrument: str | None, exchange: str = "OKX") -> str:
    raw = str(instrument or "N/A").strip()
    if raw.upper() in INSTRUMENT_DISPLAY_LABELS:
        return f"{INSTRUMENT_DISPLAY_LABELS[raw.upper()][1]}（{exchange}）"
    return f"`{raw}`（{exchange}）"

CLOSE_REASON_LABELS: dict[str, str] = {
    "high_volatility_regime_risk_off_close_open_long": "高波动环境风控，建议了结既有模拟多头 / High-volatility risk control on open long",
    "market_regime_unknown_fail_closed": "市场状态不明确，暂停开仓观望 / Market regime unclear — staying flat",
    "high_volatility_regime_risk_off_cash": "高波动环境暂无高胜算机会，保持观望 / High volatility with no edge — staying flat",
    "no_active_positive_ev_or_breakout_signal": "当前暂无具备正向净收益优势的信号 / No positive-expectancy setup right now",
}


def _to_cst(dt_val: datetime | str | None, fallback_utc: datetime | None = None) -> datetime:
    if isinstance(dt_val, datetime):
        dt = dt_val
    elif isinstance(dt_val, str) and dt_val.strip():
        raw = dt_val.strip()
        # Handle already-formatted CST strings like "2026-12-15 05:00:40 CST (UTC+8)"
        m = re.match(r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?)\s*CST", raw)
        if m:
            txt = m.group(1).replace("T", " ")
            fmt = "%Y-%m-%d %H:%M:%S" if len(txt) == 19 else "%Y-%m-%d %H:%M"
            return datetime.strptime(txt, fmt).replace(tzinfo=CST_TZ)
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            dt = fallback_utc or datetime.now(timezone.utc)
    else:
        dt = fallback_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(CST_TZ)


def format_cst_time(dt_val: datetime | str | None, *, include_year: bool = False, fallback_utc: datetime | None = None) -> str:
    """Format timestamp cleanly in UTC+8 (CST) with zero raw UTC strings."""
    cst = _to_cst(dt_val, fallback_utc=fallback_utc)
    fmt = "%Y-%m-%d %H:%M" if include_year else "%m-%d %H:%M"
    return f"{cst.strftime(fmt)} (UTC+8)"


def translate_regime(regime: str | None) -> str:
    key = str(regime or "UNKNOWN").strip().upper()
    return MARKET_REGIME_LABELS.get(key, MARKET_REGIME_LABELS["UNKNOWN"])


def translate_risk_level(risk: str | None) -> str:
    key = str(risk or "HIGH").strip().upper()
    return RISK_LEVEL_LABELS.get(key, RISK_LEVEL_LABELS["HIGH"])


def translate_horizon(horizon: str | None) -> str:
    if not horizon:
        return "暂不适用 / N/A"
    raw = str(horizon).strip().lower()
    return HORIZON_LABELS.get(raw, str(horizon))


def translate_strategy_name(strategy_id: str | None) -> str:
    if not strategy_id:
        return "量化研究模型 / Quantitative Research Model"
    raw = str(strategy_id).strip()
    if raw in STRATEGY_READABLE_NAMES:
        return STRATEGY_READABLE_NAMES[raw]
    upper = raw.upper()
    if upper in STRATEGY_READABLE_NAMES:
        return STRATEGY_READABLE_NAMES[upper]
    # Clean fallback: never leak raw UPPER_SNAKE_CASE internal IDs
    if "TRADELAB" in upper or "TSMOM" in upper:
        return "多币种动量模型 / Multi-Asset Momentum Model"
    if "QUATTRO" in upper or "DONCHIAN" in upper:
        return "通道突破趋势模型 / Channel Breakout Model"
    if "BASIS" in upper:
        return "期现基差研究策略 / Spot-Perp Basis Research"
    if "FUNDING" in upper:
        return "资金费率研究策略 / Funding-Rate Research"
    if "SHORT" in upper:
        return "做空研究模型 / Short Research Model"
    if "LONG" in upper:
        return "做多研究模型 / Long Research Model"
    if "REGIME" in upper or "GATE" in upper:
        return "市场状态风控门控 / Market Regime Risk Gate"
    return "量化研究模型 / Quantitative Research Model"


def translate_exit_reason(exit_reason: str | None) -> str:
    raw = str(exit_reason or "").strip().upper()
    if raw in EXIT_REASON_LABELS:
        return EXIT_REASON_LABELS[raw]
    if any(tok in raw for tok in ("STOP_LOSS", "HARD_STOP", "INVALIDAT")):
        return EXIT_REASON_LABELS["STOP_LOSS"]
    if any(tok in raw for tok in ("TAKE_PROFIT", "TARGET")):
        return EXIT_REASON_LABELS["TAKE_PROFIT"]
    if "LIQUIDAT" in raw:
        return EXIT_REASON_LABELS["LIQUIDATION"]
    if "HORIZON" in raw or "EXPIRED" in raw:
        return EXIT_REASON_LABELS["HORIZON_EXPIRED"]
    return "模拟持仓平仓结算 / Paper Position Closed"


def format_price(price: float | int | None, instrument: str | None = None) -> str:
    """Instrument-appropriate price precision with comma separators for large values."""
    if price is None:
        return "暂不适用 / N/A"
    val = float(price)
    if val != val:  # NaN guard
        return "暂不适用 / N/A"
    sym = str(instrument or "").upper().split("-")[0]
    if sym in ("BTC", "ETH") or abs(val) >= 100.0:
        return f"${val:,.2f}"
    if abs(val) >= 1.0:
        return f"${val:,.3f}"
    return f"${val:,.4f}"


def format_entry_range(entry_ref: Any, instrument: str | None = None) -> str:
    if entry_ref is None:
        return "暂不适用 / N/A"
    if isinstance(entry_ref, (list, tuple)) and len(entry_ref) >= 2:
        lo, hi = sorted((float(entry_ref[0]), float(entry_ref[1])))
        return f"{format_price(lo, instrument)} – {format_price(hi, instrument)}"
    try:
        return format_price(float(entry_ref), instrument)
    except (TypeError, ValueError):
        return "暂不适用 / N/A"


def format_pnl_usdt(val: float | int | None) -> str:
    if val is None:
        return "暂不适用 / N/A"
    v = float(val)
    if v != v:
        return "暂不适用 / N/A"
    if abs(v) < 0.005:
        return "$0.00"
    sign = "+" if v > 0 else "-"
    return f"{sign}${abs(v):,.2f}"


def format_pct(val: float | int | None, *, already_percent: bool = True, decimals: int = 2, signed: bool = True) -> str:
    if val is None:
        return "暂不适用 / N/A"
    v = float(val)
    if v != v:
        return "暂不适用 / N/A"
    pct = v if already_percent else v * 100.0
    if signed:
        if abs(pct) < 10 ** (-(decimals + 1)):
            return f"{0.0:.{decimals}f}%"
        return f"{pct:+.{decimals}f}%"
    return f"{pct:.{decimals}f}%"


def evaluate_price_vs_entry_range(
    observed_price: float | None,
    entry_ref: Any,
    instrument: str | None = None,
) -> tuple[bool, str | None]:
    """Return (is_outside, bilingual_note) when observed price falls outside reference entry range."""
    if observed_price is None or entry_ref is None:
        return False, None
    obs = float(observed_price)
    if isinstance(entry_ref, (list, tuple)) and len(entry_ref) >= 2:
        lo, hi = sorted((float(entry_ref[0]), float(entry_ref[1])))
        if obs < lo:
            diff = lo - obs
            return (
                True,
                f"⚠️ 当前价格低于参考入场区间（偏离 -{format_price(diff, instrument)}） / Price below reference entry range",
            )
        if obs > hi:
            diff = obs - hi
            return (
                True,
                f"⚠️ 当前价格高于参考入场区间（偏离 +{format_price(diff, instrument)}） / Price above reference entry range",
            )
        return False, None
    try:
        ref = float(entry_ref)
    except (TypeError, ValueError):
        return False, None
    if ref > 0 and abs(obs - ref) / ref > 0.002:
        direction_zh = "高于" if obs > ref else "低于"
        direction_en = "above" if obs > ref else "below"
        return (
            True,
            f"⚠️ 当前价格{direction_zh}参考入场价 / Price {direction_en} reference entry price",
        )
    return False, None


def determine_signal_status(
    sig: dict[str, Any],
    *,
    open_positions: list[dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Explicitly classify signal lifecycle status:
    - EXPIRED_OR_INVALIDATED
    - POSITION_CLOSURE
    - EXISTING_POSITION
    - POSITION_REVERSAL
    - NEW_ENTRY
    - NO_ACTION
    """
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    act = str(sig.get("action", "NO_ACTION")).upper()
    ev_type = str(sig.get("event_type", "")).upper()

    # Explicit bilingual status override FIRST (e.g., Phase 13A risk-control partial reduction or scale-up)
    if sig.get("custom_status_code") and sig.get("custom_status_text"):
        return str(sig["custom_status_code"]), str(sig["custom_status_text"])

    # Check explicit lifecycle actions BEFORE expiration-timestamp check so genuine EXPIRED / STOP_LOSS /
    # TAKE_PROFIT / CLOSE_LONG / CLOSE_SHORT / REDUCE_* / INVALIDATED transitions are NEVER mislabeled!
    if act in ("REDUCE_LONG", "REDUCE_SHORT"):
        side_zh = "多头" if act == "REDUCE_LONG" else "空头"
        side_en = "Long" if act == "REDUCE_LONG" else "Short"
        return "POSITION_REDUCED", f"📉 既有{side_zh}按风控减仓（剩余仓位保留原止损止盈） / Partial {side_en} Risk Reduction"
    if act == "INVALIDATED":
        return "INVALIDATED", "🚫 信号已明确失效，取消跟踪 / Recommendation Explicitly Invalidated"
    if act in ("CLOSE", "CLOSE_LONG", "CLOSE_SHORT", "TAKE_PROFIT", "STOP_LOSS", "EXPIRED"):
        rsn_key = str(sig.get("conflict_reason") or (sig.get("evidence_and_validation_status") or {}).get("reason") or "")
        side_desc = "多头" if act == "CLOSE_LONG" else ("空头" if act == "CLOSE_SHORT" else "模拟持仓")
        extra = CLOSE_REASON_LABELS.get(rsn_key, "明确平仓指令 / Explicit position closure")
        if act == "TAKE_PROFIT":
            return "POSITION_CLOSURE", "🎯 触发参考止盈平仓 / Take Profit Triggered"
        if act == "STOP_LOSS":
            return "POSITION_CLOSURE", "🛑 触发参考止损平仓 / Stop Loss Triggered"
        if act == "EXPIRED":
            return "POSITION_CLOSURE", "⏱️ 预测周期到期平仓 / Horizon Expired Closure"
        return "POSITION_CLOSURE", f"🟡 既有{side_desc}平仓（{extra}）"

    # Check explicit expiration / invalidation on non-closure signals
    is_expired = bool(sig.get("expired") or sig.get("invalidated"))
    exp_raw = sig.get("signal_expiration_utc")
    if (not is_expired) and exp_raw:
        try:
            exp_dt = datetime.fromisoformat(str(exp_raw).replace("Z", "+00:00"))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=timezone.utc)
            if dt_utc >= exp_dt:
                is_expired = True
        except ValueError:
            pass
    if is_expired:
        return "EXPIRED_OR_INVALIDATED", "⛔ 信号已过期或失效，切勿追单 / Expired or Invalidated Signal"

    if act in ("HOLD_LONG", "HOLD_SHORT"):
        side_zh = "多头" if act == "HOLD_LONG" else "空头"
        side_en = "Long" if act == "HOLD_LONG" else "Short"
        return "EXISTING_POSITION", f"📌 持有既有主推荐{side_zh}（保留原止损止盈与到期时间，非新入场） / Holding Active Primary {side_en} (Not a New Entry)"

    if act == "NO_ACTION":
        if sig.get("conflict_detected"):
            return "NO_ACTION", "⚪ 多策略方向冲突，暂不操作 / Conflicting signals — staying flat"
        rsn_key = str(sig.get("conflict_reason") or (sig.get("evidence_and_validation_status") or {}).get("reason") or "")
        extra = CLOSE_REASON_LABELS.get(rsn_key, "暂无明确优势信号，保持观望 / No clear edge — staying flat")
        return "NO_ACTION", f"⚪ 暂时观望（{extra}）"

    # Explicit Primary Unified OPEN_LONG/OPEN_SHORT has already passed the Single-Owner Incumbent Lock;
    # NEVER allow unrelated standalone Phase 10B baseline `open_positions` to mislabel it as Existing Position!
    is_primary_new_open = act in ("OPEN_LONG", "OPEN_SHORT") and (
        str(sig.get("channel") or "").upper() == "PRIMARY_UNIFIED_RECOMMENDATION" or bool(sig.get("recommendation_id"))
    )
    if is_primary_new_open:
        if ev_type == "POSITION_REVERSAL":
            return "POSITION_REVERSAL", "🔄 方向反转新信号 / Position Reversal Signal"
        return "NEW_ENTRY", "🆕 新开仓研究信号 / New Entry Signal"

    # Check if an existing open paper position already exists on the same instrument & same side!
    inst = str(sig.get("instrument", ""))
    norm_side = "LONG" if act in ("LONG", "OPEN_LONG") else ("SHORT" if act in ("SHORT", "OPEN_SHORT") else act)
    matching_open: list[dict[str, Any]] = []
    if open_positions:
        for op in open_positions:
            if str(op.get("instrument", "")) == inst and str(op.get("side", "")).upper() == norm_side:
                matching_open.append(op)
    elif sig.get("has_existing_same_side_position"):
        matching_open.append({"entry_fill_price": sig.get("existing_position_entry_price")})

    if matching_open:
        ent_open = matching_open[0].get("entry_fill_price")
        if ent_open is not None:
            ent_txt = format_price(float(ent_open), inst)
            return (
                "EXISTING_POSITION",
                f"📌 已有同向模拟持仓（原建仓价 {ent_txt}，非新入场机会） / Existing Position (Opened {ent_txt}, Not a New Entry)",
            )
        return (
            "EXISTING_POSITION",
            "📌 已有同向模拟持仓（非新入场机会） / Existing Position (Not a New Entry)",
        )

    if ev_type == "POSITION_REVERSAL":
        return "POSITION_REVERSAL", "🔄 方向反转新信号 / Position Reversal Signal"

    return "NEW_ENTRY", "🆕 新开仓研究信号 / New Entry Signal"


def render_bilingual_signal_notification(
    signals: list[dict[str, Any]],
    *,
    open_positions: list[dict[str, Any]] | None = None,
    observed_at_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Render concise, mobile-friendly bilingual WeChat signal notification(s) following exact Phase 12B order."""
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    if not signals:
        title = ACTION_TITLES["NO_ACTION"]
        body = f"**⚪ 暂时观望 / NO ACTION**\n\n当前暂无有效研究信号 / No active research signals.\n\n---\n{BILINGUAL_DISCLAIMER}"
        return title, body

    # Precompute lifecycle status so titles also distinguish existing positions & expired signals
    statuses = [determine_signal_status(s, open_positions=open_positions, now_utc=dt_utc) for s in signals]

    def _title_status_suffix(code: str) -> str:
        if code == "EXISTING_POSITION":
            return "（持仓中）"
        if code == "EXPIRED_OR_INVALIDATED":
            return "（已过期）"
        if code == "POSITION_REVERSAL":
            return "（反转）"
        if code == "EXPOSURE_REDUCTION":
            return "（风控减仓）"
        if code == "EXPOSURE_SCALE_UP":
            return "（加仓）"
        return ""

    # Build clean action-first title using explicit Phase 13BC lifecycle action titles (zero ambiguous generic CLOSE!)
    def _title_for(a: str) -> str:
        return LIFECYCLE_ACTION_TITLES.get(a, ACTION_TITLES.get(a, ACTION_TITLES["NO_ACTION"]))

    def _inline_for(a: str) -> str:
        return LIFECYCLE_ACTION_INLINE.get(a, ACTION_INLINE.get(a, ACTION_INLINE["NO_ACTION"]))

    actions = [str(s.get("action", "NO_ACTION")).upper() for s in signals]
    unique_actions = list(dict.fromkeys(actions))
    if len(signals) == 1:
        s0 = signals[0]
        act0 = actions[0]
        prefix = _title_for(act0)
        inst0 = format_instrument_title(s0.get("instrument", ""))
        title = f"{prefix} · {inst0}{_title_status_suffix(statuses[0][0])}"[:96]
    elif len(unique_actions) == 1:
        prefix = _title_for(unique_actions[0])
        syms = " / ".join(
            f"{format_instrument_title(s.get('instrument', ''))}{_title_status_suffix(st[0])}"
            for s, st in zip(signals[:4], statuses[:4])
        )
        title = f"{prefix} · {syms}"[:96]
    else:
        lead_order = (
            "OPEN_LONG", "OPEN_SHORT", "LONG", "SHORT",
            "STOP_LOSS", "TAKE_PROFIT", "REDUCE_LONG", "REDUCE_SHORT",
            "CLOSE_LONG", "CLOSE_SHORT", "EXPIRED", "INVALIDATED", "CLOSE",
            "HOLD_LONG", "HOLD_SHORT", "NO_ACTION",
        )
        lead_act = next((a for a in lead_order if a in unique_actions), actions[0])
        prefix = _title_for(lead_act)
        parts = []
        a_short_map = {
            "OPEN_LONG": "开多", "OPEN_SHORT": "开空", "HOLD_LONG": "持多", "HOLD_SHORT": "持空",
            "REDUCE_LONG": "减多", "REDUCE_SHORT": "减空",
            "CLOSE_LONG": "平多", "CLOSE_SHORT": "平空", "STOP_LOSS": "止损", "TAKE_PROFIT": "止盈",
            "EXPIRED": "到期", "INVALIDATED": "失效", "LONG": "多", "SHORT": "空", "CLOSE": "平仓", "NO_ACTION": "观望",
        }
        for s, st in zip(signals[:4], statuses[:4]):
            sym = format_instrument_title(s.get("instrument", ""))
            a_zh = a_short_map.get(str(s.get("action", "")).upper(), "")
            parts.append(f"{sym}{a_zh}{_title_status_suffix(st[0])}")
        title = f"{prefix} · {' / '.join(parts)}"[:96]

    blocks: list[str] = []
    for idx, (s, (status_code, status_txt)) in enumerate(zip(signals, statuses), 1):
        inst = str(s.get("instrument", "N/A"))
        exch = str(s.get("exchange", "OKX"))
        act = str(s.get("action", "NO_ACTION")).upper()
        obs_px = s.get("observed_price")
        obs_raw = observed_at_utc or s.get("signal_timestamp_utc")
        obs_time_str = format_cst_time(obs_raw, fallback_utc=dt_utc) if obs_raw else format_cst_time(dt_utc)
        entry_ref = s.get("entry_reference")
        tp_val = s.get("take_profit")
        sl_val = s.get("stop_loss")
        prob_val = s.get("calibrated_directional_probability")
        ev_val = s.get("expected_net_return_after_costs")
        horizon_txt = translate_horizon(s.get("prediction_horizon"))
        exp_raw = s.get("signal_expiration_utc") or s.get("signal_expiration_beijing")
        exp_txt = format_cst_time(exp_raw, fallback_utc=dt_utc) if exp_raw else "暂不适用 / N/A"
        risk_txt = translate_risk_level(s.get("risk_level"))
        regime_txt = translate_regime(s.get("market_regime"))
        strat_txt = translate_strategy_name(s.get("strategy_id"))
        rec_id_val = s.get("recommendation_id")
        ch_raw = str(s.get("channel") or "").upper()
        sev_raw = str(s.get("notification_severity") or "").upper()

        outside_entry, outside_note = evaluate_price_vs_entry_range(
            float(obs_px) if obs_px is not None else None,
            entry_ref if act in ("LONG", "SHORT", "OPEN_LONG", "OPEN_SHORT", "HOLD_LONG", "HOLD_SHORT") else None,
            inst,
        )

        # Strict Phase 12B Requirement #3 field order + Phase 13BC Rec ID & Channel separation!
        lines: list[str] = []
        if len(signals) > 1:
            lines.append(f"### 信号 {idx} / Signal {idx}")
        lines.append(f"- **标的 / Instrument**：{format_instrument_body(inst, exch)}")
        lines.append(f"- **操作 / Action**：{_inline_for(act)}")
        if rec_id_val:
            lines.append(f"- **推荐编号 / Rec ID**：`{rec_id_val}`")
        if ch_raw in CHANNEL_LABELS:
            lines.append(f"- **消息频道 / Channel**：{CHANNEL_LABELS[ch_raw]}")
        if sev_raw in SEVERITY_LABELS:
            lines.append(f"- **通知级别 / Severity**：{SEVERITY_LABELS[sev_raw]}")
        lines.append(f"- **状态 / Status**：{status_txt}")
        obs_px_txt = f"{format_price(obs_px, inst)}（{obs_time_str}）" if obs_px is not None else f"暂不适用 / N/A（{obs_time_str}）"
        lines.append(f"- **当前价格 / Observed Price**：{obs_px_txt}")
        lines.append(f"- **参考入场 / Entry Range**：{format_entry_range(entry_ref, inst)}")
        if outside_entry and outside_note and status_code not in ("POSITION_CLOSURE", "NO_ACTION", "EXPIRED_OR_INVALIDATED"):
            lines.append(f"  - {outside_note}")
        lines.append(f"- **参考止盈 / Take Profit**：{format_price(tp_val, inst)}")
        lines.append(f"- **参考止损 / Stop Loss**：{format_price(sl_val, inst)}")
        # Only display probability and expected net return when genuinely available (never invent!)
        if prob_val is not None:
            dir_zh = "看涨" if act in ("LONG", "OPEN_LONG", "HOLD_LONG") else ("看跌" if act in ("SHORT", "OPEN_SHORT", "HOLD_SHORT") else "方向")
            dir_en = "Up" if act in ("LONG", "OPEN_LONG", "HOLD_LONG") else ("Down" if act in ("SHORT", "OPEN_SHORT", "HOLD_SHORT") else "Dir")
            lines.append(f"- **方向概率 / Probability**：{dir_zh} {float(prob_val) * 100:.1f}% / {dir_en} {float(prob_val) * 100:.1f}%")
        tp_prob_val = s.get("probability_tp_before_sl")
        if tp_prob_val is not None:
            lines.append(f"- **先触止盈概率 / TP-before-SL Prob**：{float(tp_prob_val) * 100:.1f}%")
        if ev_val is not None:
            lines.append(f"- **预期净收益 / Expected Return**：{format_pct(float(ev_val), already_percent=False, decimals=2)}")
        lines.append(f"- **预测周期 / Horizon**：{horizon_txt}")
        lines.append(f"- **有效期至 / Expires**：{exp_txt}")
        lines.append(f"- **风险等级 / Risk Level**：{risk_txt}")
        lines.append(f"- **市场环境 / Market Regime**：{regime_txt}")
        lines.append(f"- **信号来源 / Signal Origin**：{resolve_signal_origin(s.get('signal_origin'), s.get('strategy_id'))}")
        lines.append(f"- **参考策略 / Strategy**：{strat_txt}")
        blocks.append("\n".join(lines))

    body = "\n\n---\n\n".join(blocks) + f"\n\n---\n{BILINGUAL_DISCLAIMER}"
    return title, body


def render_bilingual_settlement_notification(
    settlements: list[dict[str, Any]],
    *,
    now_utc: datetime | None = None,
) -> tuple[str, str, str]:
    """Render concise bilingual STOP LOSS / TAKE PROFIT / CLOSE settlement notification.
    Returns (category, title, markdown_body).
    """
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    def _ev_kind(s_item: dict[str, Any]) -> str:
        raw = str(s_item.get("exit_reason") or "").upper()
        side_u = str(s_item.get("side") or "").upper()
        if any(tok in raw for tok in ("STOP_LOSS", "HARD_STOP", "INVALIDAT", "LIQUIDAT")):
            return "STOP_LOSS"
        if any(tok in raw for tok in ("TAKE_PROFIT", "TARGET_HIT", "TARGET_PROFIT", "PROFIT_TARGET")):
            return "TAKE_PROFIT"
        if "HORIZON_EXPIRED" in raw or raw == "EXPIRED":
            return "EXPIRED"
        if side_u == "LONG":
            return "CLOSE_LONG"
        if side_u == "SHORT":
            return "CLOSE_SHORT"
        return "CLOSE_LONG"

    kinds = [_ev_kind(s) for s in settlements]
    if "STOP_LOSS" in kinds:
        category = "stop_loss"
        prefix = LIFECYCLE_ACTION_TITLES["STOP_LOSS"]
    elif "TAKE_PROFIT" in kinds:
        category = "take_profit"
        prefix = LIFECYCLE_ACTION_TITLES["TAKE_PROFIT"]
    elif all(k == "EXPIRED" for k in kinds):
        category = "position_settlement"
        prefix = LIFECYCLE_ACTION_TITLES["EXPIRED"]
    elif "CLOSE_SHORT" in kinds and "CLOSE_LONG" not in kinds:
        category = "position_settlement"
        prefix = LIFECYCLE_ACTION_TITLES["CLOSE_SHORT"]
    else:
        category = "position_settlement"
        prefix = LIFECYCLE_ACTION_TITLES["CLOSE_LONG"]

    if len(settlements) == 1:
        s0 = settlements[0]
        inst0 = format_instrument_title(s0.get("instrument") or f"{s0.get('symbol', 'N/A')}-USDT")
        pnl0 = format_pnl_usdt(s0.get("net_pnl_usdt"))
        title = f"{prefix} · {inst0} ({pnl0})"[:96]
    else:
        syms = " / ".join(sorted({format_instrument_title(s.get("instrument") or s.get("symbol") or "").split("-")[0] for s in settlements})[:4])
        title = f"{prefix} · {syms} ({len(settlements)}笔)"[:96]

    blocks: list[str] = []
    for idx, s in enumerate(settlements, 1):
        inst = str(s.get("instrument") or f"{s.get('symbol', 'N/A')}-USDT")
        side_raw = str(s.get("side", "")).upper()
        side_txt = "平多 / CLOSE LONG" if side_raw == "LONG" else ("平空 / CLOSE SHORT" if side_raw == "SHORT" else "持仓平仓 / Position Closed")
        ent_txt = format_price(s.get("entry_fill_price"), inst) if isinstance(s.get("entry_fill_price"), (int, float)) else "暂不适用 / N/A"
        exit_px_val = s.get("exit_price")
        pnl_txt = format_pnl_usdt(s.get("net_pnl_usdt"))
        fric_val = s.get("total_friction_usdt")
        fric_txt = f"${float(fric_val):,.2f}" if isinstance(fric_val, (int, float)) else "暂不适用 / N/A"
        exit_time_txt = format_cst_time(s.get("actual_exit_utc"), fallback_utc=dt_utc)
        rec_id_val = s.get("recommendation_id")
        ch_raw = str(s.get("channel") or ("PRIMARY_UNIFIED_RECOMMENDATION" if rec_id_val else "INDEPENDENT_STRATEGY_EVENT")).upper()

        lines: list[str] = []
        if len(settlements) > 1:
            lines.append(f"### 结算 {idx} / Settlement {idx}")
        lines.extend(
            [
                f"- **标的 / Instrument**：{format_instrument_body(inst, 'OKX')}",
                f"- **平仓动作 / Close Action**：{side_txt}",
            ]
        )
        if rec_id_val:
            lines.append(f"- **推荐编号 / Rec ID**：`{rec_id_val}`")
        if ch_raw in CHANNEL_LABELS:
            lines.append(f"- **消息频道 / Channel**：{CHANNEL_LABELS[ch_raw]}")
        lines.extend(
            [
                f"- **触发类型 / Trigger**：{translate_exit_reason(s.get('exit_reason'))}",
                f"- **参考建仓价 / Entry Price**：{ent_txt}",
            ]
        )
        if isinstance(exit_px_val, (int, float)):
            lines.append(f"- **参考平仓价 / Exit Price**：{format_price(exit_px_val, inst)}")
        lines.extend(
            [
                f"- **净盈亏 / Net P&L**：**{pnl_txt} USDT**（交易成本 / Fees: {fric_txt}）",
                f"- **预测周期 / Horizon**：{translate_horizon(s.get('horizon'))}",
                f"- **结算时间 / Closed At**：{exit_time_txt}",
                f"- **信号来源 / Signal Origin**：{resolve_signal_origin(s.get('signal_origin'), s.get('strategy_id'))}",
                f"- **参考策略 / Strategy**：{translate_strategy_name(s.get('strategy_id'))}",
            ]
        )
        blocks.append("\n".join(lines))

    body = "\n\n---\n\n".join(blocks) + f"\n\n---\n{BILINGUAL_DISCLAIMER}"
    return category, title, body


def render_bilingual_market_risk_alert(
    *,
    primary_regime: str,
    statistical_regime: str | None = None,
    btc_rv20_ann_pct: float | None = None,
    btc_rv20_pct_rank: float | None = None,
    observed_at_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Render concise bilingual ⚠️ 市场风险 | MARKET RISK alert (zero raw debug metrics)."""
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)

    reg_label = translate_regime(primary_regime)
    title = f"{ACTION_TITLES['MARKET_RISK']} · {reg_label.split(' / ')[0]}"[:96]
    time_txt = format_cst_time(observed_at_utc, fallback_utc=dt_utc)
    lines = [
        f"- **市场环境 / Market Regime**：{reg_label}",
        f"- **观测时间 / Observed At**：{time_txt}",
        f"- **风险等级 / Risk Level**：{translate_risk_level('EXTREME' if str(primary_regime).upper() == 'UNKNOWN' else 'HIGH')}",
    ]
    if statistical_regime:
        lines.append(f"- **辅助状态确认 / Secondary Check**：{translate_regime(statistical_regime)}")
    if btc_rv20_ann_pct is not None:
        vol_line = f"- **比特币20日波动率 / BTC 20d Volatility**：{float(btc_rv20_ann_pct):.1f}%"
        if btc_rv20_pct_rank is not None:
            vol_line += f"（历史分位 {float(btc_rv20_pct_rank) * 100:.0f}% / {float(btc_rv20_pct_rank) * 100:.0f}th pct）"
        lines.append(vol_line)
    if str(primary_regime).upper() == "UNKNOWN":
        lines.append("- **风控提示 / Guidance**：市场状态不明确，系统已暂停新开仓信号 / Regime unclear — new entries paused.")
    else:
        lines.append("- **风控提示 / Guidance**：当前市场波动剧烈，已收紧风控门槛并限制追涨 / Elevated volatility — tighter risk filters active.")
    body = "\n".join(lines) + f"\n\n---\n{BILINGUAL_DISCLAIMER}"
    return title, body


def render_bilingual_system_alert(
    *,
    summary_zh: str,
    summary_en: str,
    affected_areas_bilingual: list[str],
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Render concise bilingual 🚨 系统故障 | SYSTEM ALERT (zero raw DB/traceback dumps)."""
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    title = f"{ACTION_TITLES['SYSTEM_ALERT']} · {summary_zh}"[:96]
    lines = [
        f"- **告警摘要 / Alert Summary**：{summary_zh} / {summary_en}",
        f"- **检测时间 / Detected At**：{format_cst_time(dt_utc, include_year=True)}",
        "- **影响范围 / Affected Areas**：",
    ]
    for item in affected_areas_bilingual[:6]:
        lines.append(f"  - {item}")
    lines.append("- **保护机制 / Safeguard**：模拟研究模式自动保持静默保护，无任何实盘资金风险 / Paper-only mode protected; zero live funds at risk.")
    body = "\n".join(lines) + f"\n\n---\n{BILINGUAL_DISCLAIMER}"
    return title, body


def render_bilingual_system_recovery(
    *,
    summary_zh: str,
    summary_en: str,
    resolved_areas_bilingual: list[str],
    incident_started_at_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Render concise bilingual ✅ 系统恢复 | SYSTEM RECOVERY notification."""
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    title = f"{SYSTEM_RECOVERY_TITLE} · {summary_zh}"[:96]
    lines = [
        f"- **恢复摘要 / Recovery Summary**：{summary_zh} / {summary_en}",
        f"- **恢复时间 / Recovered At**：{format_cst_time(dt_utc, include_year=True)}",
    ]
    if incident_started_at_utc:
        lines.append(f"- **原告警时间 / Incident Started**：{format_cst_time(incident_started_at_utc, include_year=True)}")
    if resolved_areas_bilingual:
        lines.append("- **已恢复项 / Resolved Checks**：")
        for item in resolved_areas_bilingual[:6]:
            lines.append(f"  - {item}")
    lines.append("- **当前状态 / Status**：全部不可变账本与实时服务已连续确认恢复正常 / All immutable ledgers & live services confirmed healthy.")
    body = "\n".join(lines) + f"\n\n---\n{BILINGUAL_DISCLAIMER}"
    return title, body


def render_bilingual_profitability_report(
    *,
    prospective_strategies: list[dict[str, Any]],
    phase13a_strategies: list[dict[str, Any]] | None = None,
    phase13b_strategies: list[dict[str, Any]] | None = None,
    phase13bc_7sleeve_strategies: list[dict[str, Any]] | None = None,
    wechat_rec_summary: dict[str, Any] | None = None,
    digest_items: list[dict[str, Any]] | None = None,
    historical_ranking: list[dict[str, Any]] | None = None,
    live_regime_and_signals: dict[str, Any] | None = None,
    system_health: dict[str, Any] | None = None,
    report_slot_label: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Render mobile-friendly bilingual 📊 盈利报告 | PROFITABILITY REPORT.

    Strictly distinguishes realized P&L, unrealized P&L, total MTM P&L, net return %,
    open positions, settled trades, max drawdown, and readable bilingual strategy names.
    Explicitly separates isolated baseline strategies, historically profitable Phase 12
    live paper candidates (5 isolated $10k accounts), overlapping aggregate cohorts, and
    historical backtest references. NEVER double-counts or combines capital accounts.
    """
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    cst = dt_utc.astimezone(CST_TZ)
    slot_txt = f" · {report_slot_label}" if report_slot_label else f" · {cst.strftime('%m-%d %H:%M')}"
    title = f"{ACTION_TITLES['PROFITABILITY_REPORT']}{slot_txt}"[:96]

    lines: list[str] = [
        f"**更新时间 / Updated**：{format_cst_time(dt_utc, include_year=True)}",
        "**核算口径 / Account Basis**：每个策略均为独立 **$10,000 USDT（1倍杠杆）** 模拟账户，绝不合并为单一总资金 / Each strategy is an isolated $10,000 USDT (1x) paper account — never combined.",
        "",
    ]

    # Split baseline strategies into isolated individual strategies vs overlapping aggregate cohorts (NO double-counting!)
    isolated_active: list[dict[str, Any]] = []
    isolated_idle_count = 0
    overlapping_aggs: list[dict[str, Any]] = []

    for row in prospective_strategies:
        sid = str(row.get("strategy_id", ""))
        settled = int(row.get("settled_trades", 0) or 0)
        open_pos = int(row.get("open_positions", 0) or 0)
        if sid in OVERLAPPING_AGGREGATE_STRATEGIES:
            if settled > 0 or open_pos > 0:
                overlapping_aggs.append(row)
        else:
            if settled > 0 or open_pos > 0:
                isolated_active.append(row)
            else:
                isolated_idle_count += 1

    def _render_strategy_card(
        row: dict[str, Any],
        *,
        overlap_note: str | None = None,
        show_live_signal_state: bool = False,
    ) -> list[str]:
        sid = str(row.get("strategy_id", ""))
        name = translate_strategy_name(sid)
        real_pnl = float(row.get("realized_net_pnl_usdt", row.get("net_pnl_10k_usdt", 0.0)) or 0.0)
        unreal_pnl = float(row.get("unrealized_net_pnl_usdt", 0.0) or 0.0)
        total_mtm = float(row.get("total_mtm_pnl_usdt", real_pnl + unreal_pnl) or 0.0)
        net_ret_pct = float(row.get("mtm_roi_pct", (total_mtm / 10000.0) * 100.0) or 0.0)
        open_cnt = int(row.get("open_positions", 0) or 0)
        settled_cnt = int(row.get("settled_trades", 0) or 0)
        mdd_pct = float(row.get("max_drawdown_pct", 0.0) or 0.0)
        tf_raw = str(row.get("native_timeframe", "")).lower()
        tf_lbl = {"1d": "日线 / 1D", "4h": "4小时 / 4H"}.get(tf_raw)

        hdr = f"**{name}**" + (f"（{tf_lbl}）" if tf_lbl else "")
        card = [hdr]
        if show_live_signal_state:
            if row.get("fail_closed_reason"):
                st_lbl = "⚠️ 保护暂停待复核 / Paused (Guard Active)"
            elif open_cnt > 0:
                st_lbl = f"🟢 实时模拟持仓中（{open_cnt}笔） / Live Paper Invested ({open_cnt})"
            else:
                st_lbl = "⚪ 实时追踪中（当前空仓观望） / Live Tracking (Cash Flat)"
            card.append(f"- 实时状态 / Live Status：{st_lbl}")
        sample_prog = row.get("prospective_sample_progress")
        card.extend(
            [
                f"- 已实现净盈亏 / Realized P&L：{format_pnl_usdt(real_pnl)}",
                f"- 未实现浮盈亏 / Unrealized P&L：{format_pnl_usdt(unreal_pnl)}",
                f"- 总盯市盈亏 / Total MTM P&L：**{format_pnl_usdt(total_mtm)}**（{format_pct(net_ret_pct)}）",
                f"- 持仓与结算 / Positions & Trades：在途 {open_cnt} 笔 / Open {open_cnt} · 已结算 {settled_cnt} 笔 / Settled {settled_cnt}"
                + (f"（前瞻样本进度 / Sample：{sample_prog}）" if sample_prog else ""),
                f"- 最大回撤 / Max Drawdown：{format_pct(mdd_pct, signed=False)}",
            ]
        )
        if overlap_note:
            card.append(f"- ⚠️ 口径提示 / Note：{overlap_note}")
        card.append("")
        return card

    sec_num = 1
    if live_regime_and_signals:
        reg_lbl = translate_regime(live_regime_and_signals.get("primary_regime"))
        lines.append(f"### {sec_num}. 当前市场状态与在途主推荐 / Market Regime & Active Primary Recommendations")
        lines.append(f"- **市场环境 / Market Regime**：{reg_lbl}")
        for s in (live_regime_and_signals.get("signals") or []):
            inst = str(s.get("instrument", ""))
            act = str(s.get("action", "NO_ACTION")).upper()
            obs = format_price(s.get("observed_price"), inst)
            act_disp = LIFECYCLE_ACTION_INLINE.get(act, ACTION_INLINE.get(act, ACTION_INLINE["NO_ACTION"]))
            rec_tag = f" · `{s['recommendation_id']}`" if s.get("recommendation_id") else ""
            lines.append(f"- `{inst}`：{act_disp} · 现价 / Price {obs}{rec_tag}")
        lines.append("")
        lines.append("---")
        sec_num += 1

    if isinstance(wechat_rec_summary, dict) and wechat_rec_summary.get("available"):
        wr_real = float(wechat_rec_summary.get("realized_net_pnl_usdt", 0.0) or 0.0)
        wr_unr = float(wechat_rec_summary.get("unrealized_mtm_pnl_usdt", 0.0) or 0.0)
        wr_tot = float(wechat_rec_summary.get("total_mtm_pnl_usdt", wr_real + wr_unr) or 0.0)
        wr_roi = float(wechat_rec_summary.get("mtm_roi_pct", 0.0) or 0.0)
        wr_dd = float(wechat_rec_summary.get("max_drawdown_pct", 0.0) or 0.0)
        wr_act = int(wechat_rec_summary.get("active_recommendations", 0) or 0)
        wr_set = int(wechat_rec_summary.get("settled_recommendations", 0) or 0)
        wr_prog = str(wechat_rec_summary.get("prospective_sample_progress", f"{wr_set}/30"))
        lines.extend(
            [
                f"### {sec_num}. 微信统一主推荐专属实战账本 / Unified WeChat Recommendation Track Record",
                "- **口径说明 / Scope**：仅统计实际推送的统一主推荐（绝不以独立策略收益替代） / Actual published unified recommendations only — never substituted by standalone strategies.",
                f"- 已实现净盈亏 / Realized P&L：{format_pnl_usdt(wr_real)}",
                f"- 未实现浮盈亏 / Unrealized P&L：{format_pnl_usdt(wr_unr)}",
                f"- 总盯市盈亏 / Total MTM P&L：**{format_pnl_usdt(wr_tot)}**（{format_pct(wr_roi)}）",
                f"- 在途与已结算 / Active & Settled：在途 {wr_act} 笔 / Active {wr_act} · 已结算 {wr_set} 笔 / Settled {wr_set}（独立样本 / Sample：{wr_prog}）",
                f"- 最大回撤 / Max Drawdown：{format_pct(wr_dd, signed=False)}",
                "",
                "---",
            ]
        )
        sec_num += 1

    # Concise Independent Strategy Performance Ranking (isolated $10k/1x accounts — never summed)
    rank_pool = [
        *isolated_active,
        *(phase13b_strategies or []),
        *(phase13a_strategies or []),
        *(phase13bc_7sleeve_strategies or []),
    ]
    if rank_pool:
        ranked = sorted(
            rank_pool,
            key=lambda r: (
                -float(r.get("total_mtm_pnl_usdt", float(r.get("realized_net_pnl_usdt", 0.0) or 0.0) + float(r.get("unrealized_net_pnl_usdt", 0.0) or 0.0)) or 0.0),
                -int(r.get("settled_trades", 0) or 0),
                str(r.get("strategy_id", "")),
            ),
        )
        lines.append(f"### {sec_num}. 独立策略模拟表现排行（各自独立 $10,000 / 1x） / Independent Strategy Ranking")
        for r_idx, rr in enumerate(ranked[:8], 1):
            nm = translate_strategy_name(str(rr.get("strategy_id", "")))
            tot_p = float(rr.get("total_mtm_pnl_usdt", float(rr.get("realized_net_pnl_usdt", 0.0) or 0.0) + float(rr.get("unrealized_net_pnl_usdt", 0.0) or 0.0)) or 0.0)
            st_n = int(rr.get("settled_trades", 0) or 0)
            op_n = int(rr.get("open_positions", 0) or 0)
            lines.append(f"- #{r_idx} {nm}：**{format_pnl_usdt(tot_p)}**（已结算 {st_n} / 在途 {op_n}）")
        lines.append("")
        lines.append("---")
        sec_num += 1

    lines.append(f"### {sec_num}. 既有基准模拟盘 / Baseline Paper Strategies")
    lines.append("")
    if isolated_active:
        for row in isolated_active:
            lines.extend(_render_strategy_card(row))
    else:
        lines.append("- 当前暂无已成交或持仓记录 / No settled trades or open positions yet.")
        lines.append("")
    if isolated_idle_count > 0:
        lines.append(f"- 另有 {isolated_idle_count} 个基准观察策略暂无成交与持仓（均为 $0.00） / {isolated_idle_count} other baseline strategies have no trades yet.")
        lines.append("")

    if phase13a_strategies:
        sec_num += 1
        lines.append("---")
        lines.append(f"### {sec_num}. 历史盈利候选实时模拟盘（独立账户，前瞻尚未验证） / Historically Profitable Candidates (Live Paper — Unproven)")
        lines.append("")
        for row in phase13a_strategies:
            lines.extend(_render_strategy_card(row, show_live_signal_state=True))

    if phase13b_strategies:
        sec_num += 1
        lines.append("---")
        lines.append(f"### {sec_num}. 新增全状态多空挑战策略实时模拟盘（独立账户，前瞻尚未验证） / Newly Developed All-Regime Challengers (Live Paper — Unproven)")
        lines.append("")
        for row in phase13b_strategies:
            lines.extend(_render_strategy_card(row, show_live_signal_state=True))

    if phase13bc_7sleeve_strategies:
        sec_num += 1
        lines.append("---")
        lines.append(f"### {sec_num}. 7子策略14币永续多空组合实时模拟盘（5个独立账户，零代理） / 7-Sleeve 14-Perp Adaptive Portfolios (5 Isolated Accounts)")
        lines.append("")
        for row in phase13bc_7sleeve_strategies:
            lines.extend(_render_strategy_card(row, show_live_signal_state=True))

    if overlapping_aggs:
        sec_num += 1
        lines.append("---")
        lines.append(f"### {sec_num}. 综合组合参考（含重叠策略，勿与上方相加） / Combined Cohorts (Overlapping — Do Not Sum)")
        lines.append("")
        for row in overlapping_aggs:
            sid = str(row.get("strategy_id", ""))
            lines.extend(_render_strategy_card(row, overlap_note=OVERLAPPING_AGGREGATE_STRATEGIES.get(sid)))

    if digest_items:
        sec_num += 1
        lines.append("---")
        lines.append(f"### {sec_num}. 常规观察汇总（MEDIUM / INFO 归并，避免盘中刷屏） / Grouped Routine Observations")
        for it in digest_items[:8]:
            lines.append(f"- [{it.get('severity', 'MEDIUM')}] {it.get('summary_zh', '')} / {it.get('summary_en', '')}")
        lines.append("")

    if historical_ranking:
        top_hist = [
            r for r in historical_ranking
            if r.get("net_pnl_per_10k_usdt", r.get("full_net_pnl_10k_usdt")) is not None
        ][:3]
        if top_hist:
            sec_num += 1
            lines.append("---")
            lines.append(f"### {sec_num}. 历史回测参考（非实时模拟） / Historical Research (Backtest Only)")
            for r in top_hist:
                nm = translate_strategy_name(str(r.get("strategy_id", "")))
                pnl_h = float(r.get("net_pnl_per_10k_usdt", r.get("full_net_pnl_10k_usdt", 0.0)))
                mdd_h = float(r.get("max_drawdown_pct", r.get("full_max_drawdown_pct", 0.0)))
                lines.append(f"- {nm}：{format_pnl_usdt(pnl_h)}（回撤 / DD {format_pct(mdd_h, signed=False)}）")
            lines.append("")

    if system_health:
        sec_num += 1
        l_ok = system_health.get("ledgers_passed", 0)
        l_tot = system_health.get("ledgers_total", 10)
        frz = system_health.get("parameter_freeze_status", "UNKNOWN")
        p14 = system_health.get("perp_14_coverage", "UNKNOWN")
        h_lbl = "✅ 正常 / Healthy" if system_health.get("all_healthy") else "⚠️ 需关注 / Attention"
        lines.append("---")
        lines.append(f"### {sec_num}. 系统健康状态 / System Health")
        lines.append(f"- **综合状态 / Overall**：{h_lbl}")
        lines.append(f"- **不可变账本校验 / Ledgers**：{l_ok}/{l_tot} PASS")
        lines.append(f"- **参数与选择策略冻结守卫 / Freeze Guard**：{frz} · 14币永续覆盖 / 14-Perp: {p14}")
        lines.append("")

    lines.append("---")
    lines.append(BILINGUAL_DISCLAIMER)
    return title, "\n".join(lines)


def render_bilingual_phase14_leveraged_daily_summary(
    *,
    phase14_live_status: dict[str, Any] | None,
    historical_summary: dict[str, Any] | None = None,
    report_slot_label: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Render separate bilingual ⚡ 杠杆研究日报 | LEVERAGED RESEARCH REPORT (Phase 14 Addendum Req #14).

    Strictly separate from the 1x profitability daily report. Clearly displays:
    - Exchange leverage (e.g. 10x Isolated vs 1x Control)
    - Allocated margin (USDT & % of equity, plus target cap)
    - Effective portfolio exposure (gross notional / equity)
    - Estimated OKX mark-price liquidation price & distance % for every open position (or explicit flat note)
    - Net performance (realized, unrealized, total MTM P&L, ROI %, max drawdown, liquidation count)
    - Concise backtest benchmark & $200/day feasibility reality check (clearly separated from live paper)
    Zero raw internal IDs, JSON dumps, or secrets.
    """
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    cst = dt_utc.astimezone(CST_TZ)
    slot_txt = f" · {report_slot_label}" if report_slot_label else f" · {cst.strftime('%m-%d %H:%M')}"
    title = f"{LEVERAGED_REPORT_TITLE}{slot_txt}"[:96]

    lines: list[str] = [
        f"**更新时间 / Updated**：{format_cst_time(dt_utc, include_year=True)}",
        "**隔离声明 / Isolation**：独立永续杠杆模拟研究账户（每个组合独立 **$10,000 USDT**），与现有 1x 模拟盘完全隔离 / Isolated perpetual leveraged research accounts ($10,000 USDT each), strictly separated from 1x live paper portfolios.",
        "",
    ]

    portfolios = list((phase14_live_status or {}).get("portfolios") or [])
    if not portfolios:
        lines.append("### 1. 实时 10x 逐仓模拟账户 / Live 10x Isolated Paper Accounts")
        lines.append("- 当前暂无已激活的 10x 杠杆模拟账户状态 / No active 10x leveraged paper portfolio status available yet.")
        lines.append("")
    else:
        lines.append("### 1. 实时 10x 逐仓模拟账户（前瞻追踪中） / Live 10x Isolated Paper Accounts")
        lines.append("")
        marks = (phase14_live_status or {}).get("live_mark_prices") or {}
        if marks:
            mark_parts = [f"{k} {format_price(v, f'{k}-USDT')}" for k, v in sorted(marks.items())]
            lines.append(f"- **OKX 实时标记价格 / Live OKX Mark Prices**：{' · '.join(mark_parts)}")
            lines.append("")

        for p in portfolios:
            name_zh = str(p.get("display_name_zh") or "永续杠杆模拟组合")
            name_en = str(p.get("display_name_en") or "Leveraged Paper Portfolio")
            lev = float(p.get("exchange_leverage_x", 1.0) or 1.0)
            mode_raw = str(p.get("margin_mode", "ISOLATED")).upper()
            mode_txt = "逐仓 / Isolated" if mode_raw == "ISOLATED" else "全仓 / Cross"
            tgt_m_pct = float(p.get("target_margin_allocation_pct", 0.0) or 0.0)
            alloc_m_usd = float(p.get("allocated_margin_usdt", 0.0) or 0.0)
            alloc_m_pct = float(p.get("allocated_margin_pct", 0.0) or 0.0)
            eff_exp = float(p.get("effective_exposure_x", 0.0) or 0.0)
            max_eff = float(p.get("max_effective_exposure_x", 1.0) or 1.0)
            real_p = float(p.get("realized_net_pnl_usdt", 0.0) or 0.0)
            unr_p = float(p.get("unrealized_net_pnl_usdt", 0.0) or 0.0)
            tot_p = float(p.get("total_mtm_pnl_usdt", 0.0) or 0.0)
            roi_p = float(p.get("total_net_return_pct", 0.0) or 0.0)
            mdd_p = float(p.get("max_drawdown_pct", 0.0) or 0.0)
            liqs = int(p.get("liquidation_count", 0) or 0)
            open_cnt = int(p.get("open_positions_count", 0) or 0)
            set_cnt = int(p.get("settled_trades", 0) or 0)
            open_details = list(p.get("open_positions_detail") or [])

            lines.append(f"**{name_zh} / {name_en}**")
            lines.append(f"- **交易所杠杆 / Exchange Leverage**：{lev:.0f}x（{mode_txt}）")
            lines.append(
                f"- **分配保证金 / Allocated Margin**：${alloc_m_usd:,.2f} USDT（占比 {alloc_m_pct:.1f}%，上限 {tgt_m_pct:.0f}%）"
            )
            lines.append(
                f"- **有效组合敞口 / Effective Exposure**：{eff_exp:.2f}x（目标上限 {max_eff:.1f}x）"
            )
            if open_details:
                for pos in open_details:
                    sym = str(pos.get("symbol", "BTC"))
                    inst = str(pos.get("instrument") or f"{sym}-USDT-SWAP")
                    side_u = str(pos.get("side", "LONG")).upper()
                    side_bi = "多 / LONG" if side_u == "LONG" else "空 / SHORT"
                    mpx_txt = format_price(pos.get("mark_price"), inst)
                    liq_txt = format_price(pos.get("estimated_liquidation_price"), inst)
                    liq_dist = float(pos.get("distance_to_liquidation_pct", 0.0) or 0.0)
                    sl_txt = format_price(pos.get("stop_loss"), inst)
                    pos_unr = format_pnl_usdt(pos.get("unrealized_net_pnl_usdt"))
                    lines.append(
                        f"- **持仓强平监控 / Position & Est. Liq**：`{sym}` {side_bi} · 标记价 {mpx_txt} · 止损 {sl_txt} · **预估强平价 {liq_txt}**（距强平 {liq_dist:.2f}%）· 浮盈 {pos_unr}"
                    )
            else:
                if lev >= 9.5:
                    liq_flat_zh = f"当前空仓无强平风险（开仓后按OKX标记价与档位实时计算，{lev:.0f}x逐仓理论缓冲约 9.56%）"
                    liq_flat_en = f"Flat — no active liq price ({lev:.0f}x isolated ~9.56% theoretical buffer)"
                else:
                    liq_flat_zh = "当前空仓无强平风险（1x逐仓多头无强平风险，空头理论缓冲约 99.1%）"
                    liq_flat_en = "Flat — no active liq price (1x isolated: no long liq / ~99.1% short buffer)"
                lines.append(f"- **预估强平价 / Est. Liquidation Price**：{liq_flat_zh} / {liq_flat_en}")
            lines.append(
                f"- **净盈亏表现 / Net Performance**：已实现 {format_pnl_usdt(real_p)} · 未实现 {format_pnl_usdt(unr_p)} · **总盯市 {format_pnl_usdt(tot_p)}**（{format_pct(roi_p)}）"
            )
            lines.append(
                f"- **风险与成交 / Risk & Trades**：最大回撤 {format_pct(mdd_p, signed=False)} · 强平 {liqs} 次 / Liqs {liqs} · 在途 {open_cnt} / 已结算 {set_cnt}"
            )
            lines.append("")

    # Concise Historical Benchmark & $200/day Honesty Summary (strictly backtest-only!)
    lines.append("---")
    lines.append("### 2. 历史研究基线与日均 $200 现实评估（回测参考，非实时证明） / Historical Benchmark & $200/Day Reality Check")
    if isinstance(historical_summary, dict) and historical_summary:
        q_cagr = historical_summary.get("primary_10x_10pct_cagr_pct", 9.91)
        q_mdd = historical_summary.get("primary_10x_10pct_max_dd_pct", 16.49)
        q_oos = historical_summary.get("primary_10x_10pct_oos_pnl_usdt", 597.73)
        req_cap = historical_summary.get("implied_capital_for_200day_usdt", 736_630.0)
        lines.append(
            f"- **10x逐仓·10%保证金（1.0x有效敞口）**：5年回测年化 {format_pct(float(q_cagr))} · 回撤 {float(q_mdd):.2f}% · 强平 0 次 · 样本外 {format_pnl_usdt(float(q_oos))} / $10k"
        )
        lines.append(
            "- **高危配置已否决 / Rejected High-Risk Setups**：10x/20%–100%保证金（高回撤超标）、全部 20x 杠杆（强平频发/爆仓）及全仓跨币种模式均已拒绝"
        )
        lines.append(
            f"- **日均 $200 USDT 可行性 / $200/Day Feasibility**：安全 10x/10% 口径按首年年化反推需约 **${float(req_cap):,.0f} USDT** 本金；$1k–$10k 账户无法在不承受极高爆仓概率下稳定达成 / Requires ~${float(req_cap):,.0f} USDT (Year-1 CAGR basis) at safe exposure; infeasible on $1k–$10k without extreme ruin risk."
        )
    else:
        lines.append(
            "- **10x逐仓·10%保证金（1.0x有效敞口）**：5年回测年化 +9.91% · 最大回撤 16.49% · 强平 0 次（20x与高保证金高危方案已全部否决）"
        )
        lines.append(
            "- **日均 $200 USDT 可行性 / $200/Day Feasibility**：安全风险口径按首年年化反推需约 $736,000 USDT 本金，$10k 以下小资金不可强行加杠杆追求该目标"
        )

    integ = (phase14_live_status or {}).get("ledger_integrity") or {}
    if integ:
        lines.append("")
        lines.append(
            f"- **独立账本状态 / Phase 14 Ledger**：{integ.get('status', 'UNKNOWN')}（事件 {integ.get('events_checked', 0)} 条，与既有 10 套账本严格隔离）"
        )

    lines.append("")
    lines.append("---")
    lines.append(BILINGUAL_DISCLAIMER)
    return title, "\n".join(lines)


def render_bilingual_phase14b_research_signal(
    *,
    portfolio_label_zh: str,
    portfolio_label_en: str,
    instrument: str,
    action: str,
    observed_price: float | None,
    entry_range: list[float] | None,
    stop_loss_text_zh: str,
    stop_loss_text_en: str,
    exit_rule_zh: str,
    exit_rule_en: str,
    signal_expiration_utc: datetime | str | None,
    exchange_leverage_x: float,
    allocated_margin_usdt: float | None,
    allocated_margin_pct: float,
    portfolio_margin_cap_pct: float | None = None,
    effective_exposure_x: float,
    estimated_liq_price: float | None,
    liq_note_zh: str | None = None,
    liq_note_en: str | None = None,
    observed_at_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Phase 14C Requirement #9 — Separate bilingual Phase 14B research signal channel renderer.

    Strictly separate from the primary unified recommendation channel; explicitly displays all 10 required fields:
    Instrument, LONG/SHORT/NO_ACTION, Entry range, Stop loss, Take profit / exit rule, Signal expiration,
    Exchange leverage, Allocated margin, Effective exposure, and Estimated liquidation price.
    """
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    act_u = str(action or "NO_ACTION").upper()
    if act_u in ("OPEN_LONG", "LONG"):
        act_hdr = "🟢 做多研究信号 | LONG"
        act_disp = "LONG（做多 / 10x 逐仓研究）"
    elif act_u in ("OPEN_SHORT", "SHORT"):
        act_hdr = "🔴 做空研究信号 | SHORT"
        act_disp = "SHORT（做空 / 10x 逐仓研究）"
    elif "STOP" in act_u or "LIQ" in act_u:
        act_hdr = "🛑 止损/强平事件 | STOP / RISK EXIT"
        act_disp = f"{act_u}（平仓退出 / Risk Exit）"
    elif "CLOSE" in act_u or "EXIT" in act_u or "MAX_HOLD" in act_u:
        act_hdr = "🟡 平仓研究信号 | CLOSE"
        act_disp = f"{act_u}（退出平仓 / Exit）"
    else:
        act_hdr = "⚪ 暂时观望 | NO_ACTION"
        act_disp = "NO_ACTION（当前空仓观望 / No Active Entry）"

    title = f"🧪 独立研究频道 · {act_hdr} · {instrument}"[:96]
    obs_px_txt = format_price(observed_price, instrument) if observed_price is not None else "待确认 / N/A"
    obs_time_txt = format_cst_time(observed_at_utc, fallback_utc=dt_utc, include_year=True)
    exp_txt = format_cst_time(signal_expiration_utc, fallback_utc=dt_utc, include_year=True)

    if isinstance(entry_range, (list, tuple)) and len(entry_range) == 2:
        er_txt = f"{format_price(entry_range[0], instrument)} – {format_price(entry_range[1], instrument)}（顺价更优可成交，逆向追价上限 25 bps / favorable fills allowed, max 25 bps adverse chase）"
    else:
        er_txt = "无入场（当前观望）/ N/A (NO_ACTION — no entry order)"

    if allocated_margin_usdt is not None and allocated_margin_usdt > 0:
        cap_s = f"；组合上限 {portfolio_margin_cap_pct:.1f}%" if portfolio_margin_cap_pct is not None else ""
        cap_en = f", {portfolio_margin_cap_pct:.1f}% portfolio cap" if portfolio_margin_cap_pct is not None else ""
        marg_txt = f"${allocated_margin_usdt:,.2f} USDT（单仓占权益 {allocated_margin_pct:.1f}%{cap_s} / {allocated_margin_pct:.1f}% of equity{cap_en}）"
    else:
        cap_val = portfolio_margin_cap_pct if portfolio_margin_cap_pct is not None else allocated_margin_pct
        marg_txt = f"$0.00 USDT（当前空仓；组合开仓上限 {cap_val:.1f}% 权益 / Flat; max {cap_val:.1f}% equity cap）"

    if estimated_liq_price is not None and estimated_liq_price > 0:
        liq_txt = f"**{format_price(estimated_liq_price, instrument)}**（按 OKX 逐仓维持保证金档位实时测算）"
    else:
        liq_txt = f"{liq_note_zh or '当前空仓无强平价（10x 逐仓开仓后理论强平距约 9.1%，盘中 4.5% 硬止损前置保护）'} / {liq_note_en or 'Flat — no active liq price (~9.1% 10x isolated distance; 4.5% hard stop active)'}"

    lines = [
        "**频道隔离提示 / Channel Isolation**：🧪 独立 10x 模拟研究频道（与主统一推荐频道严格物理隔离，不混算收益） / Separate 10x Paper Research Channel (strictly isolated from Primary Recommendation Channel).",
        f"**模拟组合 / Portfolio**：{portfolio_label_zh} / {portfolio_label_en}",
        "",
        f"- **标的 / Instrument**：{format_instrument_body(instrument, 'OKX')} 永续 / Perpetual",
        f"- **研究方向 / Action**：**{act_disp}**",
        f"- **当前参考价 / Observed Price**：{obs_px_txt}（{obs_time_txt}）",
        f"- **参考入场区间 / Entry Range**：{er_txt}",
        f"- **止损规则 / Stop Loss**：{stop_loss_text_zh} / {stop_loss_text_en}",
        f"- **止盈与退出规则 / Take Profit or Exit Rule**：{exit_rule_zh} / {exit_rule_en}",
        f"- **信号有效期 / Signal Expiration**：{exp_txt}",
        f"- **交易所杠杆 / Exchange Leverage**：{exchange_leverage_x:.0f}x 逐仓 / {exchange_leverage_x:.0f}x Isolated",
        f"- **保证金分配 / Allocated Margin**：{marg_txt}",
        f"- **有效敞口 / Effective Exposure**：{effective_exposure_x:.2f}x",
        f"- **预估强平价 / Est. Liquidation Price**：{liq_txt}",
        "",
        "---",
        BILINGUAL_DISCLAIMER,
    ]
    return title, "\n".join(lines)


def render_bilingual_phase14c_prospective_daily_report(
    *,
    phase14c_live_status: dict[str, Any] | None,
    report_slot_label: str | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str]:
    """Phase 14C Requirement #10 — Separate bilingual daily prospective profitability & execution validation report."""
    dt_utc = now_utc or datetime.now(timezone.utc)
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    cst = dt_utc.astimezone(CST_TZ)
    slot_txt = f" · {report_slot_label}" if report_slot_label else f" · {cst.strftime('%m-%d %H:%M')}"
    title = f"🔬 前瞻验证日报 | PROSPECTIVE VALIDATION REPORT{slot_txt}"[:96]

    st = phase14c_live_status or {}
    ports = st.get("portfolios_benchmark_attribution") or []
    cps = {c.get("portfolio_id"): c for c in (st.get("checkpoints_evaluation") or [])}
    pit = st.get("okx_pit_evidence_store") or {}
    integ = st.get("ledger_integrity") or {}

    lines = [
        f"**更新时间 / Updated**：{format_cst_time(dt_utc, include_year=True)}",
        "**独立频道说明 / Separate Channel**：Phase 14B/14C 严格前瞻执行与基准归因日报（仅统计真实前瞻成交，绝不计入停机回溯重建） / Strictly prospective forward fills only — zero downtime reconstructions.",
        f"**系统与数据健康 / System & Native OKX PIT**：预注册时间戳 `{st.get('preregistration_timestamp_audit_status', 'UNKNOWN')}` · 验证账本 `{integ.get('status', 'UNKNOWN')}` · 原生OKX实盘取证 `{pit.get('status', 'UNKNOWN')}`",
        "",
    ]

    if not ports:
        lines.append("- 暂无已激活的前瞻验证组合数据 / No active prospective validation portfolios found.")
    else:
        for p in ports:
            pid = str(p.get("portfolio_id", ""))
            pf = p.get("performance") or {}
            bm = p.get("isolated_matched_benchmarks") or {}
            at = p.get("attribution") or {}
            cp_info = cps.get(pid) or {}
            lbl = "10x逐仓·20%保证金 OI+费率突破v2" if "20PCT" in pid else "10x逐仓·10%保证金 OI+费率突破v2"
            wr = pf.get("win_rate_pct")
            wr_txt = f"{float(wr):.1f}%" if wr is not None else "样本不足 (0笔) / N/A (0 settled)"
            elapsed_d = float(cp_info.get("elapsed_days_wallclock") or 0.0)
            cp_tags = " · ".join(
                f"{c['target_days']}d:{'待满窗' if 'INSUFFICIENT' in str(c['status']) else c['status']}"
                for c in (cp_info.get("checkpoints") or [])
            )
            lines.extend([
                f"### {lbl}（{float(p.get('exchange_leverage_x', 10.0)):.0f}x 逐仓 / {float(p.get('margin_allocation_pct', 0.0)):.0f}% 保证金）",
                f"- **已实现 / 未实现 / 总盯市净利**：{format_pnl_usdt(pf.get('realized_net_pnl_usdt'))} / {format_pnl_usdt(pf.get('unrealized_mtm_pnl_usdt'))} / **{format_pnl_usdt(pf.get('total_mtm_pnl_usdt'))}**（{format_pct(float(pf.get('total_mtm_roi_pct') or 0.0))}）",
                f"- **胜率与回撤 / Win Rate & Drawdown**：胜率 {wr_txt} · 最大回撤 {float(pf.get('max_drawdown_pct') or 0.0):.2f}%",
                f"- **成本与强平 / Fees, Slippage, Funding & Liqs**：手续费 ${float(pf.get('fees_usdt') or 0.0):.2f} · 滑点 ${float(pf.get('slippage_usdt') or 0.0):.2f} · 资金费率 {format_pnl_usdt(pf.get('funding_pnl_usdt'))} · 强平 **{int(pf.get('liquidation_count') or 0)} 次**",
                f"- **基准对比与归因 / Benchmarks & Alpha**：匹配Beta {format_pnl_usdt(at.get('matched_market_beta_usdt'))} · 净择时Alpha {format_pnl_usdt(at.get('net_timing_alpha_usdt'))} · 同窗EW3(1x) {format_pnl_usdt(bm.get('ew3_1x_passive_long_pnl_usdt'))} · BTC(1x) {format_pnl_usdt(bm.get('btc_1x_passive_long_pnl_usdt'))}",
                f"- **累计前瞻样本 / Forward Sample**：已运行 {elapsed_d:.2f} 天 · 已评 {int(p.get('eligible_4h_bars_evaluated') or 0)} 根4H柱 · 已结算 {int(pf.get('settled_trades') or 0)} 笔 · 在途 {int(pf.get('open_positions_count') or 0)} 笔 · 漏单 {int(p.get('missed_signals_count') or 0)} 笔",
                f"- **检查点进度 / Checkpoints (7/30/60/90d)**：{cp_tags or '均待满窗 / INSUFFICIENT_OBSERVATION_WINDOW'}",
                "",
            ])

    lines.extend(["---", BILINGUAL_DISCLAIMER])
    return title, "\n".join(lines)
