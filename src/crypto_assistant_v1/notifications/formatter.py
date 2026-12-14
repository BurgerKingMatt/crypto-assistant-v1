"""Concise Chinese Telegram notification and daily research summary formatters."""

from __future__ import annotations

from typing import Any

from crypto_assistant_v1.config import format_beijing, utc_now_iso
from crypto_assistant_v1.phase10a.probability_contract import normalize_v1_prediction_record
from crypto_assistant_v1.safety import ALLOWED_OPERATION_MODE


def _fmt_px(px: float) -> str:
    if px >= 1000:
        return f"{px:,.2f}"
    if px >= 10:
        return f"{px:,.3f}"
    return f"{px:,.4f}"


def format_signal_message_zh(prediction: dict[str, Any]) -> str:
    """Format concise Chinese signal notification with explicit v2 probability contract.

    Never labels calibrated_prob as p_up, never reuses stale intel labels as neutral/directional,
    and never presents model confidence as verified win rate without calibration disclosure.
    """
    sym = str(prediction["symbol"])
    pair = f"{sym}/USDT" if "/" not in sym else sym
    px = float(prediction["observed_price_okx"])
    direction = str(prediction["direction"])
    e_lo = float(prediction["entry_zone_low"])
    e_hi = float(prediction["entry_zone_high"])
    inval = float(prediction["invalidation_price"])
    tp = float(prediction["take_profit_price"])
    horizon = str(prediction["horizon"])
    ev = float(prediction["net_ev_after_costs"])
    intel_zh = str(prediction.get("external_intel_label_zh", "UNKNOWN"))
    if intel_zh not in ("利好", "中性", "利空", "STALE", "UNKNOWN"):
        intel_zh = "UNKNOWN"

    norm = normalize_v1_prediction_record(prediction)
    p_up = float(norm["p_up"])
    p_down = float(norm["p_down"])
    prob_dir = str(norm["probability_implied_direction"])
    best_side = str(norm["best_ev_side"])
    best_side_prob = float(norm["best_side_probability"])

    cal = prediction.get("calibration_evidence") or {}
    ece = cal.get("ece")
    n_cal = cal.get("n_samples")
    if direction == "LONG":
        side_lbl = "看涨(LONG, best_side_prob)"
    elif direction == "SHORT":
        side_lbl = "看跌(SHORT, best_side_prob)"
    else:
        side_lbl = f"最高EV侧({best_side},观望, best_side_prob)"

    cal_note = (
        f"{side_lbl} {best_side_prob * 100:.1f}% (历史OOS校准ECE={ece:.3f}, n={n_cal}; 非保证胜率)"
        if ece is not None and n_cal
        else f"{side_lbl} {best_side_prob * 100:.1f}% (未获独立校准背书，非实盘胜率)"
    )

    if direction == "NO_ACTION":
        entry_str = "观望（无研究入场区间）"
        inval_str = "不适用"
        tp_str = "不适用"
    else:
        entry_str = f"{_fmt_px(e_lo)} - {_fmt_px(e_hi)} USDT"
        inval_str = f"{_fmt_px(inval)} USDT"
        tp_str = f"{_fmt_px(tp)} USDT"

    ts_bj = prediction.get("frozen_at_beijing") or format_beijing(prediction.get("frozen_at_utc") or utc_now_iso())

    lines = [
        pair,
        f"当前价格: {_fmt_px(px)} USDT",
        f"方向: {direction}",
        f"研究入场区间: {entry_str}",
        f"失效价格: {inval_str}",
        f"止盈观察位: {tp_str}",
        f"预测周期: {horizon}",
        f"概率拆分: p_up={p_up * 100:.1f}% | p_down={p_down * 100:.1f}% | 概率偏向={prob_dir} | 最高EV侧={best_side}({best_side_prob * 100:.1f}%)",
        f"校准概率: {cal_note}",
        f"扣费后EV: {ev * 100:+.2f}% ({ev * 10000:+.1f} bps)",
        f"外界消息: {intel_zh}",
        f"状态: {ALLOWED_OPERATION_MODE}",
        f"时间: {ts_bj}",
    ]
    return "\n".join(lines)


def format_daily_summary_zh(
    prospective_perf: dict[str, Any],
    gated_decisions: list[dict[str, Any]],
    intel_label_zh: str,
    ledger_integrity_status: str,
) -> str:
    """Format concise Chinese daily research summary with paper performance and rejected signals."""
    now_bj = format_beijing(utc_now_iso())
    passed_cnt = sum(1 for g in gated_decisions if g["gate"]["gate_passed"])
    rejected = [g for g in gated_decisions if not g["gate"]["gate_passed"]]

    win_rate_str = (
        f"{prospective_perf['prospective_actionable_win_rate_pct']:.1f}%"
        if prospective_perf.get("prospective_actionable_win_rate_pct") is not None
        else "样本不足（尚无已结算前瞻交易）"
    )
    dir_acc_str = (
        f"{prospective_perf['prospective_directional_accuracy_pct']:.1f}%"
        if prospective_perf.get("prospective_directional_accuracy_pct") is not None
        else "待到期结算"
    )

    lines = [
        "【CRYPTO_ASSISTANT_V1 每日模拟研究汇总】",
        f"统计时间: {now_bj}",
        f"系统状态: {ALLOWED_OPERATION_MODE} | REAL_MONEY=NO | PROFITABILITY_NOT_PROVEN",
        f"账本完整性: {ledger_integrity_status} | 外界消息综合研判: {intel_label_zh}",
        "--- 前瞻模拟账本表现（严格独立于历史回测）---",
        f"累计冻结预测: {prospective_perf.get('total_frozen_predictions', 0)} 条 (可操作信号 {prospective_perf.get('actionable_predictions', 0)} / 观望 {prospective_perf.get('no_action_predictions', 0)})",
        f"已到期核验: {prospective_perf.get('reconciled_total', 0)} 条 | 待核验: {prospective_perf.get('pending_maturity', 0)} 条",
        f"前瞻方向准确率: {dir_acc_str} | 前瞻可操作胜率: {win_rate_str}",
        f"前瞻信号级累计净收益(含重叠信号, 每1万U名义, 非1x组合收益): {prospective_perf.get('prospective_cumulative_pnl_per_10k_usdt', 0.0):+.2f} USDT",
        f"--- 本轮通知闸门统计 (通过 {passed_cnt} / 拦截 {len(rejected)}) ---",
    ]
    for item in rejected[:8]:
        pred = item["prediction"]
        rsn = ", ".join(item["gate"]["rejection_reasons"][:3])
        lines.append(
            f"- 拦截 {pred['symbol']}/USDT ({pred['horizon']}, {pred['direction']}, EV={pred['net_ev_after_costs']*10000:+.1f}bps): {rsn}"
        )
    if len(rejected) > 8:
        lines.append(f"... 其余 {len(rejected) - 8} 条已记录至拦截日志")
    return "\n".join(lines)


def format_phase10_research_notification_zh(record: dict[str, Any]) -> str:
    """Format concise Phase 10 Chinese paper-only research notification with all 9 required fields.

    Actionable trading execution remains strictly disabled; evidence status is always disclosed.
    """
    sym = str(record.get("symbol", "BTC"))
    pair = f"{sym}/USDT" if "/" not in sym else sym
    px = float(record.get("observed_price", record.get("entry_price", 0.0)))
    bias = str(record.get("market_bias", record.get("side", "NEUTRAL")))
    bias_zh = {
        "LONG": "偏多 (LONG / 仅研究观察)",
        "SHORT": "偏空 (SHORT / 仅研究观察)",
        "NEUTRAL": "中性观望 (NEUTRAL)",
    }.get(bias, f"{bias} (仅研究观察)")

    if bias in ("LONG", "SHORT") and record.get("invalidation_price") and record.get("target_price"):
        e_lo = float(record.get("entry_zone_low", px * 0.999))
        e_hi = float(record.get("entry_zone_high", px * 1.001))
        entry_str = f"{_fmt_px(e_lo)} - {_fmt_px(e_hi)} USDT"
        inval_str = f"{_fmt_px(float(record['invalidation_price']))} USDT"
        target_str = f"{_fmt_px(float(record['target_price']))} USDT"
    else:
        entry_str = "观望（不设研究入场区间）"
        inval_str = "不适用"
        target_str = "不适用"

    exp_net = float(record.get("expected_net_return", 0.0))
    raw_intel_zh = str(record.get("external_intel_label_zh", "UNKNOWN"))
    intel_zh = raw_intel_zh if raw_intel_zh in ("利好", "中性", "利空", "STALE", "UNKNOWN") else "UNKNOWN"
    ev_status = str(
        record.get(
            "evidence_status",
            "PROFITABILITY_NOT_PROVEN | PAPER_RESEARCH_ONLY | 可操作交易信号已禁用",
        )
    )
    horizon = str(record.get("horizon", "15m"))
    cohort = str(record.get("cohort_id", "V1_PAPER"))
    ts_bj = format_beijing(record.get("frozen_at_utc") or utc_now_iso())

    lines = [
        f"【CRYPTO_ASSISTANT_V1 研究观察 | {cohort} ({horizon})】",
        f"标的 (Instrument): {pair}",
        f"观测价格 (Observed price): {_fmt_px(px)} USDT",
        f"市场倾向 (Market bias): {bias_zh}",
        f"研究入场区间 (Research entry): {entry_str}",
        f"失效价格 (Invalidation): {inval_str}",
        f"目标观察位 (Target): {target_str}",
        f"扣费后预期净收益 (Expected net return): {exp_net * 100:+.2f}% ({exp_net * 10000:+.1f} bps)",
        f"外界市场情报 (External intelligence): {intel_zh}",
        f"证据状态 (Evidence status): {ev_status}",
        f"北京时间: {ts_bj}",
    ]
    return "\n".join(lines)


def format_phase10b_concise_research_notification(record: dict[str, Any]) -> str:
    """Format concise Phase 10B user-facing research signal notification (Section 7 contract).

    Explicitly includes the exact 7 concise fields and clearly distinguishes research signals
    from authorized trade recommendations. NEVER labels calibrated_prob as p_up.
    """
    sym = str(record.get("symbol", "BTC"))
    pair = f"{sym}/USDT" if "/" not in sym else sym
    px = float(record.get("observed_price", record.get("observed_price_okx", 0.0)))
    horizon = str(record.get("horizon", "12h"))
    exp_net = float(record.get("expected_net_return", record.get("net_ev_after_costs", 0.0)))

    # Use v2 probability contract whenever V1 fields are present so calibrated_prob is NEVER mislabeled as p_up
    if "observed_price_okx" in record and "direction" in record:
        norm = normalize_v1_prediction_record(record)
        direction = str(norm["actionable_decision"])
        p_up = float(norm["p_up"])
        p_down = float(norm["p_down"])
        best_side = str(norm["best_ev_side"])
        best_prob = float(norm["best_side_probability"])
        prob_str = f"P({best_side})={best_prob * 100:.1f}% [p_up={p_up * 100:.1f}%, p_down={p_down * 100:.1f}%]"
    else:
        direction = str(record.get("research_direction", record.get("market_bias", record.get("direction", "NO_ACTION"))))
        if "p_up" in record or "p_up_forecast" in record:
            p_up = float(record.get("p_up", record.get("p_up_forecast", 0.5)))
            p_down = 1.0 - p_up
            if direction == "SHORT":
                prob_str = f"P(SHORT)={p_down * 100:.1f}% [p_up={p_up * 100:.1f}%, p_down={p_down * 100:.1f}%]"
            elif direction == "LONG":
                prob_str = f"P(LONG)={p_up * 100:.1f}% [p_up={p_up * 100:.1f}%, p_down={p_down * 100:.1f}%]"
            else:
                prob_str = f"p_up={p_up * 100:.1f}%, p_down={p_down * 100:.1f}%"
        else:
            cal_p = record.get("calibrated_prob")
            prob_str = f"P(best_side)={float(cal_p) * 100:.1f}% (not p_up)" if cal_p is not None else "N/A"

    dir_label = {
        "LONG": "LONG (Research observation only — NOT an authorized trade recommendation)",
        "SHORT": "SHORT (Research observation only — NOT an authorized trade recommendation)",
        "NO_ACTION": "NO_ACTION (Research observation only)",
        "NEUTRAL": "NEUTRAL (Research observation only)",
    }.get(direction, f"{direction} (Research observation only)")

    val_status = str(
        record.get(
            "validation_status",
            f"PROFITABILITY_NOT_PROVEN | {ALLOWED_OPERATION_MODE} | REAL_MONEY=NO | EXECUTION_AUTHORIZED=false",
        )
    )

    lines = [
        "[RESEARCH SIGNAL ONLY — NOT AN AUTHORIZED TRADE RECOMMENDATION]",
        f"Instrument: {pair}",
        f"Research direction: {dir_label}",
        f"Observed price: {_fmt_px(px)} USDT",
        f"Prediction horizon: {horizon}",
        f"Calibrated probability: {prob_str}",
        f"Expected net return: {exp_net * 100:+.2f}% ({exp_net * 10000:+.1f} bps)",
        f"Validation status: {val_status}",
    ]
    return "\n".join(lines)
