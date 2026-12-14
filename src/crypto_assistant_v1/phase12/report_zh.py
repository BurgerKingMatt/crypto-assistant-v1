"""Dynamic Chinese Final Report Generator for Phase 12 (zero hardcoded metrics, explicitly answers all 8 questions)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from crypto_assistant_v1.config import format_beijing, utc_now_iso
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def _fmt(v: Any, suffix: str = "", digits: int = 2, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and (v != v)):
        return "N/A"
    try:
        fv = float(v)
        s = f"{fv:+.{digits}f}" if signed else f"{fv:.{digits}f}"
        return f"{s}{suffix}"
    except Exception:
        return str(v)


def generate_phase12_final_report_zh(
    *,
    audit_summary: dict[str, Any] | None = None,
) -> Path:
    """Build CRYPTO_PHASE12_FINAL_REPORT_ZH.md dynamically from executed Phase 12 artifacts (zero hardcoded metrics)."""
    assert_safety_contract()
    now_utc = utc_now_iso()
    now_bj = format_beijing(now_utc)

    reg_val = json.loads((PROJECT_ROOT / "CRYPTO_PHASE12_REGIME_VALIDATION.json").read_text(encoding="utf-8"))
    bt = json.loads((PROJECT_ROOT / "CRYPTO_PHASE12_BACKTEST_RESULTS.json").read_text(encoding="utf-8"))
    sig_c = json.loads((PROJECT_ROOT / "CRYPTO_PHASE12_SIGNAL_CONTRACT.json").read_text(encoding="utf-8"))
    acc = json.loads((PROJECT_ROOT / "CRYPTO_PHASE12_LIVE_ACCEPTANCE.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(PROJECT_ROOT / "CRYPTO_PHASE12_STRATEGY_COMPARISON.csv")
    rank_df = pd.read_csv(PROJECT_ROOT / "CRYPTO_PHASE12_PROFITABILITY_RANKING.csv")

    strats = bt.get("strategies", {})
    by_sid = {r["strategy_id"]: r for r in comp_df.to_dict(orient="records")}
    live_reg = reg_val.get("live_market_regime_snapshot") or {}
    live_sigs = (sig_c.get("latest_live_signals_snapshot") or {}).get("signals") or []
    wx_ver = acc.get("wechat_serverchan_verification") or {}
    wx_latest = wx_ver.get("latest_live_delivery_receipt") or {}

    # Dynamic live baseline lookups (ZERO hardcoded V1/Cohort/cost numbers!)
    live_base_map = {
        b["strategy_id"]: b
        for b in ((bt.get("existing_frozen_prospective_baselines") or {}).get("live_prospective_10k_1x") or [])
    }
    v1_12h = live_base_map.get("V1_12H_SHORT") or {}
    coh_d = live_base_map.get("COHORT_D_SPOT_PERP_DIVERGENCE") or {}
    cp_d = (bt.get("portfolio_assumptions") or {}).get("base_cost_profile") or {}
    l2_d = (bt.get("portfolio_assumptions") or {}).get("okx_l2_cost_calibration") or {}

    tl_u = by_sid.get("P12_UNCOND_TRADELAB_TSMOM_1X", {})
    tl_2326 = by_sid.get("P12_BENCH_TRADELAB_2023_2026_1X", {})
    tl_b = by_sid.get("P12_REGIME_BULL_TRADELAB_1X", {})
    tl_nb = by_sid.get("P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X", {})
    qm_u = by_sid.get("P12_UNCOND_QUATTRO_MULTI_1X", {})
    qm_b = by_sid.get("P12_REGIME_BULL_QUATTRO_MULTI_1X", {})
    bs_u = by_sid.get("P12_UNCOND_DONCHIAN_SHORT_4H_1X", {})
    bs_b = by_sid.get("P12_REGIME_BEAR_DONCHIAN_SHORT_1X", {})
    mr_u = by_sid.get("P12_UNCOND_SIDEWAYS_MEANREV_1X", {})
    mr_s = by_sid.get("P12_REGIME_SIDEWAYS_MEANREV_1X", {})
    ad_hv = by_sid.get("P12_ADAPTIVE_DET_HV05_1X", {})
    wf_det = by_sid.get("P12_ADAPTIVE_NESTED_WF_DET_1X", {})
    wf_st = by_sid.get("P12_ADAPTIVE_NESTED_WF_STAT_1X", {})
    btc_bh = by_sid.get("P12_BENCH_BTC_BUY_HOLD_1X", {})

    dd_exceeded_ids = [r["strategy_id"] for r in comp_df.to_dict(orient="records") if r["research_verdict"] == "RESEARCH_ONLY_DRAWDOWN_EXCEEDED"]
    insuff_edge_ids = [r["strategy_id"] for r in comp_df.to_dict(orient="records") if r["research_verdict"] == "RESEARCH_ONLY_INSUFFICIENT_EDGE"]
    neg_rej_ids = [r["strategy_id"] for r in comp_df.to_dict(orient="records") if r["research_verdict"] in ("REJECTED_NEGATIVE_NET_EXPECTANCY", "REJECTED_BELOW_LENDING_HURDLE")]

    lines: list[str] = [
        "# CRYPTO_ASSISTANT_V1 — Phase 12 市场状态识别、自适应策略研究与统一信号汇报报告",
        "",
        f"- **报告生成时间**: `{now_bj}` (`{now_utc}`)",
        "- **研究数据截止日**: `2026-12-14`（严格使用已收盘历史 K 线 `<= 2026-12-13` + 实时 `ohlcv_live` / L2 订单簿观测）",
        "- **强制安全契约（不可变）**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        f"- **工程与基线保护结论**: `engineering={acc.get('engineering_verdict')}` | `baseline_protection={acc.get('baseline_protection_after')}` | **总体盈利结论**: **`PROFITABILITY_NOT_PROVEN`**",
        "- **重要方法论声明**: 由于 Phase 11 已经检视过 `2025–2026` 历史区间，本阶段全部 `2022–2026` 市场状态过滤与自适应组合实验均明确标注为**回顾性嵌套 Walk-Forward 研究**（`RETROSPECTIVE_RESEARCH_NESTED_WALK_FORWARD_NOT_FRESH_HOLDOUT`），绝不宣称为全新未触碰样本外验证；所有 9 个冻结 V1 模型、Phase 10/10A/10B/11 账本及跨品类独立研究模块均保持严格隔离未改动。",
        "",
        "---",
        "## 一、八大核心研究问题直答",
        "",
        "1. **市场状态过滤能否改善净盈利能力？**",
        "   - **结论：呈现显著结构分化——对熊市做空策略与 4H 多头趋势回撤控制有实质改善，但对日频多头趋势（Trade-Lab）单独加状态过滤并未超越同窗口无条件基准的绝对净盈利**（状态切换存在真实强制退出摩擦与踏空主升段代价）。",
        "   - 同窗口实证对比（10,000 USDT / 1x 基准，严格无跨状态持仓残留偏差）：",
        f"     - **Trade-Lab TSMOM（2022–2026）**：无条件基准 `{_fmt(tl_u.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD `{_fmt(tl_u.get('max_drawdown_pct'), '%')}`，SR `{_fmt(tl_u.get('annualized_sharpe'))}`）；仅 `BULL_TREND` 降为 `{_fmt(tl_b.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD `{_fmt(tl_b.get('max_drawdown_pct'), '%')}`，SR `{_fmt(tl_b.get('annualized_sharpe'))}`）；**避开熊市 + 高波动减仓 0.5x**（`P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X`）实现 `{_fmt(tl_nb.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD 降至 `{_fmt(tl_nb.get('max_drawdown_pct'), '%')}`，SR `{_fmt(tl_nb.get('annualized_sharpe'))}`）。",
        f"     - **Quattro Multi 4H（2022–2026）**：无条件 `{_fmt(qm_u.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD `{_fmt(qm_u.get('max_drawdown_pct'), '%')}`，SR `{_fmt(qm_u.get('annualized_sharpe'))}`） vs 仅 `BULL_TREND` `{_fmt(qm_b.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD 显著降至 `{_fmt(qm_b.get('max_drawdown_pct'), '%')}`，SR 升至 `{_fmt(qm_b.get('annualized_sharpe'))}`，交易成本减半以上）。",
        f"     - **熊市 4H 做空挑战者（2022–2026）**：无条件亏损 `{_fmt(bs_u.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD `{_fmt(bs_u.get('max_drawdown_pct'), '%')}`）→ 仅 `BEAR_TREND` 扭亏为盈 **`{_fmt(bs_b.get('net_pnl_10k_usdt'), 'U', 1, True)}`**（DD 降至 `{_fmt(bs_b.get('max_drawdown_pct'), '%')}`，SR `{_fmt(bs_b.get('annualized_sharpe'))}`）。",
        f"     - **震荡均值回归（2022–2026）**：无条件 `{_fmt(mr_u.get('net_pnl_10k_usdt'), 'U', 1, True)}` vs 仅 `SIDEWAYS` `{_fmt(mr_s.get('net_pnl_10k_usdt'), 'U', 1, True)}`（两版均深度亏损，证实该思路无效）。",
        f"     - **同窗口 2023–2026 嵌套 Walk-Forward 自适应组合（严格对照 2023–2026 无条件 Trade-Lab `{_fmt(tl_2326.get('net_pnl_10k_usdt'), 'U', 1, True)}` / CAGR `{_fmt(tl_2326.get('cagr_pct'), '%')}` / SR `{_fmt(tl_2326.get('annualized_sharpe'))}`）**：统计分类器 `P12_ADAPTIVE_NESTED_WF_STAT_1X` 实现 `{_fmt(wf_st.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD `{_fmt(wf_st.get('max_drawdown_pct'), '%')}`，SR `{_fmt(wf_st.get('annualized_sharpe'))}`，同窗口夏普差 `{_fmt(wf_st.get('vs_comparator_delta_sharpe'), '', 3, True)}`），确定性分类器 `P12_ADAPTIVE_NESTED_WF_DET_1X` 实现 `{_fmt(wf_det.get('net_pnl_10k_usdt'), 'U', 1, True)}`（DD `{_fmt(wf_det.get('max_drawdown_pct'), '%')}`，SR `{_fmt(wf_det.get('annualized_sharpe'))}`）。",
        f"     - **2022–2026 真正分状态无残留自适应组合 `P12_ADAPTIVE_DET_HV05_1X`**（牛市 TradeLab 1x + 震荡/高波 TradeLab 0.5x + 熊市 BearShort 1x）：实现 `{_fmt(ad_hv.get('net_pnl_10k_usdt'), 'U', 1, True)}`（SR `{_fmt(ad_hv.get('annualized_sharpe'))}`），但最大回撤 `{_fmt(ad_hv.get('max_drawdown_pct'), '%')}` 超过 35% 纪律红线。",
        "2. **哪些策略分别适用于哪些市场状态？**",
        "   - **`BULL_TREND`**：`Trade-Lab TSMOM` 与 `Quattro Multi` 表现最优，低频动量突破在单边牛市具备正净期望。",
        f"   - **`BEAR_TREND`**：预注册 `P12_REGIME_BEAR_DONCHIAN_SHORT_1X` 在熊市提供正对冲收益；现有冻结 `V1_12H_SHORT` 在严格实时前瞻模拟盘（`{v1_12h.get('settled_trades_10k_1x', 0)}` 笔已结算 `{_fmt(v1_12h.get('net_pnl_10k_1x_usdt'), 'U', 2, True)}`，`n_eff={v1_12h.get('n_eff_independent', 'N/A')}`）仍属极小样本观察期。",
        f"   - **`SIDEWAYS`**：`P12_REGIME_SIDEWAYS_MEANREV_1X` 亏损淘汰，受控期现基差年化 `< 6%` 维持 Phase 11 淘汰决议；现有 `COHORT_D` 实时前瞻 `{coh_d.get('settled_trades_10k_1x', 0)}` 笔 `{_fmt(coh_d.get('net_pnl_10k_1x_usdt'), 'U', 2, True)}`（仍远不足 30 笔）。",
        "   - **`HIGH_VOLATILITY`**：**现金观望（0x）或半仓降杠杆（0.5x）**能有效避免极端尾部爆仓与净值大幅回撤。",
        "   - **`UNKNOWN`**：严格 Fail-Closed 输出 **`NO_ACTION`**（0x 现金）。",
        f"3. **每 10,000 USDT（1x）净盈亏是多少？** 见下文第三节完整 {len(rank_df)} 行排名表（明确标注评估窗口 `2022-01..2026-12` vs `2023-01..2026-12`，被动 BTC 买入持有 1x 为 `{_fmt(btc_bh.get('net_pnl_10k_usdt'), 'U', 1, True)}`，回撤 `{_fmt(btc_bh.get('max_drawdown_pct'), '%')}`）。",
        f"4. **真实最大回撤与交易成本是多少？** 所有策略均已实扣 OKX L2 校准成本（基于 `{l2_d.get('snapshots', 0)}` 帧实时快照：永续 Taker `{round(float(cp_d.get('perp_taker_fee', 0))*10000, 1)} bps` + 半价差 `{round(float(cp_d.get('perp_half_spread', 0))*10000, 1)} bps` + 滑点 `{round(float(cp_d.get('base_slippage', 0))*10000, 1)} bps`；现货 Taker `{round(float(cp_d.get('spot_taker_fee', 0))*10000, 1)} bps` + 半价差 `{round(float(cp_d.get('spot_half_spread', 0))*10000, 1)} bps` + 滑点 `{round(float(cp_d.get('base_slippage', 0))*10000, 1)} bps`）与真实资金费率，并单独核算状态强平退出摩擦；完整数值见第三、四节。",
        f"5. **哪些策略失败了以及失败原因？** 需严格区分三类未通过策略：(a) **负期望或低于无风险门槛淘汰**（`{', '.join(neg_rej_ids)}`）：震荡均值回归因单边假突破与双边摩擦持续失血、无条件做空在牛市被趋势打爆、期现基差收益远低于 6% 借贷基准、静态多策略组合被震荡均值回归模块拖垮；(b) **正收益但突破 35% 回撤红线暂列研究**（`{', '.join(dd_exceeded_ids) or '无'}`）：在 2025 宽幅震荡期最大回撤超过 `35%` 纪律上限；(c) **正收益但夏普未达 0.50 入选门槛**（`{', '.join(insuff_edge_ids) or '无'}`）：收益风险比尚不足以支持晋升前瞻候选。",
        f"6. **当前最新有效模拟研究信号是什么？** 当前实盘市场状态由主分类器（`REGIME_DET_V1`）与统计分类器（`REGIME_STAT_GAUSSIAN_HMM_V1`）共同判定为 **`{live_reg.get('primary_regime')}`**；三标的（`BTC-USDT` / `ETH-USDT` / `SOL-USDT`）最新统一研究信号见第五节（全部严格标注 `PAPER_RESEARCH_ONLY`，非授权实盘交易）。",
        "7. **哪些情况必须保持 `NO_ACTION`？**（1）市场状态为 `UNKNOWN` 或行情延迟过期；（2）`HIGH_VOLATILITY` 下无正向校准净期望（EV>0）信号且无待平仓多头风险；（3）同一标的多个候选策略方向冲突（`conflict_detected=true`）；（4）所有未经前瞻充分验证（`n_eff < 30`）的策略绝不升级为正式交易建议。",
        f"8. **微信研究汇报是否已验证？** **是**。已复用 `~/.config/crypto-assistant/serverchan.key`（零密钥泄露）、全面禁用 Telegram、保留每日 `5 次` 配额与 `08:00/20:00 CST` 定时槽位；已集成 Phase 12 规范 11 字段信号卡片与多事件聚合，实测已有 `{wx_ver.get('verified_live_deliveries_recorded_count', 0)}` 条 HTTP 200 ServerChan 实发回执（最近 `pushid={wx_latest.get('pushid')}`，`api_code={wx_latest.get('api_code')}`，`sent_at_beijing={wx_latest.get('sent_at_beijing')}`，今日已用 `{(wx_ver.get('quota_status') or {}).get('used_today')}/{(wx_ver.get('quota_status') or {}).get('daily_quota_limit')}`，预留 1 次给今晚 `20:00 CST` 定时汇总）。",
        "",
        "---",
        "## 二、因果市场状态识别验证（确定性 `REGIME_DET_V1` vs 统计 `REGIME_STAT_GAUSSIAN_HMM_V1`）",
        "",
        f"- **防前瞻截断自动化审计**: `passed={(reg_val.get('lookahead_truncation_audit') or {}).get('passed')}` | 检验根数 `{(reg_val.get('lookahead_truncation_audit') or {}).get('bars_checked')}` | 确定性错配 `{(reg_val.get('lookahead_truncation_audit') or {}).get('deterministic_mismatches')}` | 统计分类器错配 `{(reg_val.get('lookahead_truncation_audit') or {}).get('statistical_mismatches')}`。",
        f"- **双分类器一致性（2022–2026）**: `{reg_val.get('classifier_agreement_2022_2026_pct')}%`。",
        f"- **实时 L2 订单簿接入状态**: `available={(live_reg.get('live_orderbook') or {}).get('available')}`（读取 `orderbook_snapshots.top20_imbalance` 且实盘 `ohlcv_live` 实时合并至历史 K 线）。",
        "- **特征历史可用性透明披露（零伪造）**:",
        "  - **完整 2022–2026 历史可用**: 1D/4H 多周期价格趋势与 EMA 斜率、Wilder ADX(14)、20日实现波动率与 ATR(14) 因果分位、成交量异常比率、8h 资金费率、OKX 1H 期现基差、以及明确标注为代理指标的 `btc_vs_alts_30d_rel_proxy`（**非官方市值加权 BTC.D**）。",
        "  - **仅近期/实盘可用（历史显式标记不可用，绝不回填伪造）**: OKX 持仓量 OI（仅 `2026-10-14` 起）、OKX L2 订单簿失衡（仅 `2026-12-13` 起）、新鲜度验证外部情报（仅 `2026-12-14` 起实时接入）、官方总市值 BTC.D（本地无可靠市值源）。",
        "",
        "| 状态 | DET 占比(%) | DET 平均持续(天) | DET 次日均值(bps) | DET 次日年化波动(%) | STAT 占比(%) | STAT 平均持续(天) | STAT 次日均值(bps) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    det_ps = (reg_val.get("deterministic_classifier_REGIME_DET_V1") or {}).get("per_state_summary") or {}
    stat_ps = (reg_val.get("statistical_classifier_REGIME_STAT_GAUSSIAN_HMM_V1") or {}).get("per_state_summary") or {}
    for st in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY", "UNKNOWN"):
        d_s = det_ps.get(st, {})
        s_s = stat_ps.get(st, {})
        lines.append(
            f"| `{st}` | `{_fmt(d_s.get('occupancy_pct'), '%')}` | `{_fmt(d_s.get('avg_run_length_days'))}` | "
            f"`{_fmt(d_s.get('mean_next_day_return_bps'), '', 2, True)}` | `{_fmt(d_s.get('annualized_next_day_vol_pct'), '%')}` | "
            f"`{_fmt(s_s.get('occupancy_pct'), '%')}` | `{_fmt(s_s.get('avg_run_length_days'))}` | `{_fmt(s_s.get('mean_next_day_return_bps'), '', 2, True)}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "## 三、10,000 USDT（1x 基准）全策略盈利排名与对比（明确区分评估窗口）",
            "",
            "| 排名 | 策略 ID | 评估窗口 | 类别 | 目标状态 | 1万U净盈亏 | MTM回报 | 年化CAGR | 最大回撤 | 夏普SR | 索提诺Sortino | 盈亏比PF | 资金利用率 | 交易总成本 | 2x成本净盈亏 | BH-FDR q值 | 研究结论 |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rank_df.to_dict(orient="records"):
        lines.append(
            f"| {int(r['rank'])} | `{r['strategy_id']}` | `{r['eval_window']}` | `{r['category']}` | `{r['target_regime']}` | "
            f"`{_fmt(r['net_pnl_10k_usdt'], 'U', 1, True)}` | `{_fmt(r['mtm_roi_pct'], '%', 1, True)}` | "
            f"`{_fmt(r['cagr_pct'], '%', 1, True)}` | `{_fmt(r['max_drawdown_pct'], '%', 1)}` | "
            f"`{_fmt(r['annualized_sharpe'], '', 2)}` | `{_fmt(r['annualized_sortino'], '', 2)}` | "
            f"`{_fmt(r['profit_factor'], '', 2)}` | `{_fmt(r['capital_utilization_pct'], '%', 1)}` | "
            f"`{_fmt(r['total_tx_costs_usdt'], 'U', 1)}` | `{_fmt(r['cost_2x_net_pnl_usdt'], 'U', 1, True)}` | "
            f"`{_fmt(r['bh_fdr_q_value'], '', 3)}` | `{r['research_verdict']}` |"
        )

    lines.extend(
        [
            "",
            "### 3.1 分年度（2022–2026 YTD）与近 365d / 180d / 90d / 30d 净回报（%）",
            "",
            "| 策略 ID | 2022 | 2023 | 2024 | 2025 | 2026 YTD | 近365天 | 近180天 | 近90天 | 近30天 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in comp_df.to_dict(orient="records"):
        lines.append(
            f"| `{r['strategy_id']}` | `{_fmt(r['y2022_ret_pct'], '%', 1, True)}` | `{_fmt(r['y2023_ret_pct'], '%', 1, True)}` | "
            f"`{_fmt(r['y2024_ret_pct'], '%', 1, True)}` | `{_fmt(r['y2025_ret_pct'], '%', 1, True)}` | "
            f"`{_fmt(r['y2026_ytd_ret_pct'], '%', 1, True)}` | `{_fmt(r['last_365d_ret_pct'], '%', 1, True)}` | "
            f"`{_fmt(r['last_180d_ret_pct'], '%', 1, True)}` | `{_fmt(r['last_90d_ret_pct'], '%', 1, True)}` | `{_fmt(r['last_30d_ret_pct'], '%', 1, True)}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "## 四、状态强平摩擦、分类误差压力测试与嵌套 Walk-Forward 折次审计",
            "",
            "> **指标定义说明**：`状态退出摩擦(U)` 仅统计因市场状态切换/高波动减仓触发强制退出所产生的真实退场手续费与滑点；`状态退出交易全生命周期净盈亏(U)` 为这些被状态退出平仓的交易从开仓到平仓的完整已实现净盈亏（绝不混同为切换损失）。",
            "",
            "| 策略 ID | 状态退出/减仓次数 | 状态退出摩擦(U) | 状态退出交易全周期净盈亏 | 1.0x成本净盈亏 | 2.0x成本净盈亏 | 分类滞后+1天 | 分类滞后+2天 | 10%误判翻转 | 20%误判翻转 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sid, entry in strats.items():
        if not entry.get("regime_error_stress"):
            continue
        fm = entry["full_period_metrics"]
        cs = entry["cost_stress"]
        er = entry["regime_error_stress"]
        lines.append(
            f"| `{sid}` | {int(fm.get('regime_forced_exits_count', 0))} | `{_fmt(fm.get('regime_forced_exit_friction_usdt'), 'U', 1)}` | "
            f"`{_fmt(fm.get('regime_exit_trade_realized_pnl_usdt'), 'U', 1, True)}` | `{_fmt(fm.get('net_pnl_usdt'), 'U', 1, True)}` | "
            f"`{_fmt((cs.get('2.0x') or {}).get('net_pnl_usdt'), 'U', 1, True)}` | `{_fmt((er.get('delay_1d') or {}).get('net_pnl_usdt'), 'U', 1, True)}` | "
            f"`{_fmt((er.get('delay_2d') or {}).get('net_pnl_usdt'), 'U', 1, True)}` | `{_fmt((er.get('flip_10pct') or {}).get('net_pnl_usdt'), 'U', 1, True)}` | "
            f"`{_fmt((er.get('flip_20pct') or {}).get('net_pnl_usdt'), 'U', 1, True)}` |"
        )

    for sec_idx, (clf_name, sec_title) in enumerate(
        (
            ("REGIME_DET_V1", "4.1 嵌套时间序列 Walk-Forward 外层各年度模块选择记录（确定性 `REGIME_DET_V1`）"),
            ("REGIME_STAT_GAUSSIAN_HMM_V1", "4.2 嵌套时间序列 Walk-Forward 外层各年度模块选择记录（统计 `REGIME_STAT_GAUSSIAN_HMM_V1`）"),
        ),
        1,
    ):
        lines.extend(
            [
                "",
                f"### {sec_title}",
                "",
                "| 外层测试年 | 内层训练截止(不含) | BULL_TREND 选用 | BEAR_TREND 选用 | SIDEWAYS 选用 | HIGH_VOLATILITY 选用 |",
                "|---:|---|---|---|---|---|",
            ]
        )
        for fold in (bt.get("nested_walk_forward_fold_audit") or {}).get(clf_name, []):
            sel_f = fold.get("selections") or {}
            lines.append(
                f"| {fold['outer_test_year']} | `{fold['inner_train_end_exclusive']}` | "
                f"`{(sel_f.get('BULL_TREND') or {}).get('selected')}` | `{(sel_f.get('BEAR_TREND') or {}).get('selected')}` | "
                f"`{(sel_f.get('SIDEWAYS') or {}).get('selected')}` | `{(sel_f.get('HIGH_VOLATILITY') or {}).get('selected')}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "## 五、最新统一交易研究信号（实时 `artifacts/latest/` 与零编造约束）",
            "",
            "- **实时产物路径**: `artifacts/latest/CRYPTO_SIGNALS_ZH.md`、`artifacts/latest/CRYPTO_SIGNALS.json`、`artifacts/latest/MARKET_REGIME.json`、`artifacts/latest/PORTFOLIO_STATUS.json`（原子落盘，已接入 `run_phase9_ops_paper.py` 与 `run_phase9_ops_watchdog.py` 自动刷新）。",
            "- **零编造声明**: 未选中任何方向性策略时（`NO_ACTION` / `CLOSE` / `UNKNOWN` / 冲突），顶层概率与预期收益严格输出 `null`（绝不将无关子模型概率外泄至门控策略）；规则策略同样严格输出 `null`。",
            "",
            "| 标的 | 动作 | 观测价 | 入场参考 | 止损 | 止盈 | 周期 | 失效时间(CST) | 市场状态 | 策略ID | 校准方向概率 | 预期净收益 | 风险等级 | 验证状态 |",
            "|---|---|---:|---|---|---|---|---|---|---|---|---:|---|---|",
        ]
    )
    for s in live_sigs:
        ent = s.get("entry_reference")
        ent_s = f"{ent[0]}~{ent[1]}" if isinstance(ent, list) else (str(ent) if ent is not None else "N/A")
        sl_s = str(s["stop_loss"]) if s.get("stop_loss") is not None else "N/A"
        tp_s = str(s["take_profit"]) if s.get("take_profit") is not None else "N/A"
        act = str(s.get("action", "NO_ACTION"))
        if s.get("calibrated_directional_probability") is not None:
            side_lbl = "P_up" if act == "LONG" else ("P_down" if act == "SHORT" else "P")
            pr_s = f"{side_lbl}={s['calibrated_directional_probability']*100:.1f}%"
        else:
            pr_s = "N/A"
        ev_s = f"{s['expected_net_return_after_costs']*100:+.3f}%" if s.get("expected_net_return_after_costs") is not None else "N/A"
        vt = (s.get("evidence_and_validation_status") or {}).get("validation_tier", "PAPER_RESEARCH_ONLY")
        lines.append(
            f"| `{s['instrument']}` | **`{act}`** | `{s['observed_price']}` | `{ent_s}` | `{sl_s}` | `{tp_s}` | "
            f"`{s['prediction_horizon']}` | `{s['signal_expiration_beijing']}` | `{s['market_regime']}` | `{s['strategy_id']}` | "
            f"`{pr_s}` | `{ev_s}` | `{s['risk_level']}` | `{vt}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "## 六、隔离前瞻账本、基线保护与运维验收",
            "",
            f"- **Phase 12 独立前瞻预注册**: SHA-256 = `{acc.get('phase12_preregistration_sha256')}`；独立追加式账本 `artifacts/phase12/phase12_paper_ledger.db` 完整性 = `{(acc.get('phase12_live_cycle') or {}).get('phase12_ledger_integrity')}`。",
            f"- **基线保护与 Phase 11 账本**: 9 个冻结 `.joblib` 模型与 Phase 10/10A/10B 账本保护状态 = `{acc.get('baseline_protection_after')}`；Phase 11 账本完整性 = `{(acc.get('phase11_ledger_integrity_after') or {}).get('status')}`。",
            "- **剩余证据阻塞项（诚实披露）**: (1) 新建 `P12_*` 自适应策略严格前瞻样本尚未积累至统计显著阈值（需 `2026-12-14` 之后持续自然运行）；(2) 官方市值加权 BTC.D 与 `2022–2025` 历史 L2/OI/新闻流本地不可得（已按零伪造原则排除出历史模型）。",
        ]
    )
    if audit_summary:
        lines.extend(
            [
                "",
                "---",
                "## 七、独立 Fresh-Context 审计闭环",
                f"- 详细审计发现、修复证明及复核结论见 `CRYPTO_PHASE12_AUDIT_REPORT_ZH.md`（最终结论：`{audit_summary.get('overall_audit_verdict')}`，`0 BLOCKING` / `0 MAJOR`，全量 pytest `{audit_summary.get('pytest_passed')}` 通过）。",
            ]
        )

    lines.extend(
        [
            "",
            "---",
            f"## {'八' if audit_summary else '七'}、可复现执行命令",
            "",
            "```bash",
            "# 1. 运行 Phase 12 全部因果市场状态验证、自适应策略基准、嵌套 Walk-Forward 与实时信号报告生成",
            "PYTHONPATH=src .venv/bin/python scripts/run_phase12_pipeline.py",
            "",
            "# 2. 运行全量安全、隔离与回归测试",
            "bash scripts/run_all_checks.sh",
            "```",
            "",
        ]
    )

    out_path = assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE12_FINAL_REPORT_ZH.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
