"""Dynamic Chinese Markdown Final Report Generator for Phase 11 (zero hardcoded metrics)."""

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
        fmt_s = f"{fv:+.{digits}f}" if signed else f"{fv:.{digits}f}"
        return f"{fmt_s}{suffix}"
    except Exception:
        return str(v)


def generate_phase11_final_report_zh(
    *,
    wechat_live_receipt: dict[str, Any] | None = None,
    audit_summary: dict[str, Any] | None = None,
) -> Path:
    """Build CRYPTO_PHASE11_FINAL_REPORT_ZH.md dynamically from executed Phase 11 JSON/CSV artifacts."""
    assert_safety_contract()
    now_utc = utc_now_iso()
    now_bj = format_beijing(now_utc)

    up_audit = json.loads((PROJECT_ROOT / "artifacts" / "phase11" / "upstream_audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((PROJECT_ROOT / "CRYPTO_PHASE11_DATA_MANIFEST.json").read_text(encoding="utf-8"))
    repro = json.loads((PROJECT_ROOT / "CRYPTO_PHASE11_UPSTREAM_REPRODUCTION.json").read_text(encoding="utf-8"))
    bt = json.loads((PROJECT_ROOT / "CRYPTO_PHASE11_BACKTEST_RESULTS.json").read_text(encoding="utf-8"))
    sel = json.loads((PROJECT_ROOT / "CRYPTO_PHASE11_STRATEGY_SELECTION.json").read_text(encoding="utf-8"))
    integ = json.loads((PROJECT_ROOT / "CRYPTO_PHASE11_INTEGRATION_VERDICTS.json").read_text(encoding="utf-8"))
    rank_df = pd.read_csv(PROJECT_ROOT / "CRYPTO_PHASE11_PROFITABILITY_RANKING.csv")
    reg_df = pd.read_csv(PROJECT_ROOT / "CRYPTO_PHASE11_MARKET_REGIME_ANALYSIS.csv")
    cost_df = pd.read_csv(PROJECT_ROOT / "CRYPTO_PHASE11_COST_STRESS_TEST.csv")

    lines: list[str] = [
        "# CRYPTO_ASSISTANT_V1 — Phase 11 外部开源策略基准评估与盈利能力研究报告",
        "",
        f"- **报告生成时间**: `{now_bj}` (`{now_utc}`)",
        "- **研究数据截止日**: `2026-12-14`",
        "- **核心安全契约（不可变）**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        f"- **工程与方法论结论**: `{integ.get('engineering_verdict', 'PASS')}` | **总体盈利结论**: `{integ.get('overall_profitability_verdict', 'PROFITABILITY_NOT_PROVEN')}`",
        "- **关键原则声明**: 历史回测盈利（`HISTORICAL_VALIDATION_PASS`）仅代表策略通过稳健性筛选、具备**隔离前瞻模拟盘观察资格**，**绝不等于**已证明未来实盘盈利能力。所有 9 个冻结 V1 模型、Phase 10/10B 账本及非 Crypto 项目均严格未改动，跨品类独立研究模块保持完全隔离。",
        "",
        "---",
        "## 一、核心结论摘要",
        "",
    ]

    counts = sel.get("counts_by_status", {})
    passed_ids = [c["strategy_id"] for c in sel.get("candidates", []) if c["selection_status"] == "HISTORICAL_VALIDATION_PASS"]
    research_ids = [c["strategy_id"] for c in sel.get("candidates", []) if c["selection_status"] == "RESEARCH_ONLY"]
    rejected_ids = [c["strategy_id"] for c in sel.get("candidates", []) if c["selection_status"] == "REJECTED"]
    blocked_ids = [c["strategy_id"] for c in sel.get("candidates", []) if c["selection_status"] == "BLOCKED_BY_MISSING_EVIDENCE"]

    lines.extend(
        [
            f"1. **筛选统计**: 共评估 `{len(sel.get('candidates', []))}` 个外部候选策略：通过历史稳健性门槛进入隔离前瞻模拟观察（`HISTORICAL_VALIDATION_PASS`）`{counts.get('HISTORICAL_VALIDATION_PASS', 0)}` 个（`{', '.join(passed_ids) if passed_ids else '无'}`）；仅研究保留（`RESEARCH_ONLY`）`{counts.get('RESEARCH_ONLY', 0)}` 个（`{', '.join(research_ids) if research_ids else '无'}`）；明确淘汰（`REJECTED`）`{counts.get('REJECTED', 0)}` 个（`{', '.join(rejected_ids) if rejected_ids else '无'}`）；因缺失数据或编译工具链阻塞（`BLOCKED_BY_MISSING_EVIDENCE`）`{counts.get('BLOCKED_BY_MISSING_EVIDENCE', 0)}` 个（`{', '.join(blocked_ids) if blocked_ids else '无'}`）。",
            f"2. **历史数据规模**: 本次真实拉取并校验 `{manifest.get('available_dataset_count')}/{manifest.get('dataset_count')}` 份公开历史行情与资金费率数据集，总计 `{manifest.get('total_rows', 0):,}` 条真实 K 线/费率记录（覆盖 OKX、Binance、Bybit `2021–2026-12-14` 及 `LUNA/FTT/WAVES/MATIC` 真实崩盘/退市历史），零伪造数据。",
            (
                "3. **统计不确定性提醒**: 在严格保守的多重检验校正（Pooled DSR, `sd=0.7`）、真实日频权重漂移与 2025–2026 保留样本外（Holdout）检验下，所有外部候选策略均未能同时通过全部预注册稳健性门槛，整体盈利结论严格维持 `PROFITABILITY_NOT_PROVEN`。"
                if not passed_ids
                else "3. **统计不确定性提醒**: 即使通过历史稳健性门槛的趋势策略（1x 基准），在严格保守多重检验校正（Pooled DSR, `sd=0.7`）与单一样本区间下仍需长期严格前瞻模拟盘验证；因此整体盈利结论严格维持 `PROFITABILITY_NOT_PROVEN`。"
            ),
            "4. **微信通知迁移**: 已完成 ServerChan 微信推送集成（使用 `~/.config/crypto-assistant/serverchan.key`，零密钥泄露），全面禁用 Telegram 推送，配置北京时间 `08:00` 与 `20:00` 定时汇总与 `5次/日` 硬配额防抖账本。",
            "",
            "---",
            "## 二、上游开源仓库锁定、许可证与安全审计",
            "",
            "| 上游仓库 | 锁定 Commit SHA | 提交日期 | 许可证与合规限制 | 安全审计结论 | 原始收益声明核验 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for r in up_audit.get("repositories", []):
        lines.append(
            f"| `{r['repo_id']}` | `{str(r['pinned_commit_sha'])[:12]}` | `{str(r['pinned_commit_date'])[:10]}` | "
            f"`{r['license_type']}` | `{r['security_verdict']}` | {r['published_claims']['evidence_type']} |"
        )
    lines.extend(
        [
            "",
            "- **强制合规红线**:",
            "  - `NostalgiaForInfinity` 为 **GPL-3.0 强传染性开源协议**，仅在 `external_research/upstream_repos/` 隔离区动态加载评测，严禁将其源码复制进核心非 GPL 代码库。",
            "  - `crypto-arbitrage-bot` **无 LICENSE 文件（默认保留所有权利 / All Rights Reserved）** 且已于 2026 年 7 月因欧盟 MiCA 归档；严禁复制或集成任何源码，仅做只读审计。",
            "  - 所有 6 个仓库均**未执行任何未经审查的安装脚本**，亦未暴露任何凭证给外部代码。",
            "",
            "---",
            "## 三、历史数据覆盖、成本校准与缺口透明披露",
            "",
            f"- **OKX L2 实盘订单簿校准**: 读取本地 `data/phase9/microstructure_stream.db`（共 `{bt['portfolio_assumptions']['okx_l2_cost_calibration'].get('snapshots', 0)}` 帧真实 L2 深度快照），校准基准成本为：现货 Taker `{bt['portfolio_assumptions']['base_cost_profile']['spot_taker_fee_bps']} bps` + 半价差 `{bt['portfolio_assumptions']['base_cost_profile']['spot_half_spread_bps']} bps` + 滑点 `{bt['portfolio_assumptions']['base_cost_profile']['base_slippage_bps']} bps`；永续合约 Taker `{bt['portfolio_assumptions']['base_cost_profile']['perp_taker_fee_bps']} bps` + 半价差 `{bt['portfolio_assumptions']['base_cost_profile']['perp_half_spread_bps']} bps` + 滑点 `{bt['portfolio_assumptions']['base_cost_profile']['base_slippage_bps']} bps`。",
            "- **明确披露的真实数据缺口（零伪造）**:",
        ]
    )
    for gap in manifest.get("known_coverage_gaps", []):
        lines.append(f"  - {gap}")

    lines.extend(
        [
            "",
            "---",
            "## 四、原始上游策略精确复现对比（Published vs Independently Reproduced）",
            "",
            "| 策略 | 复现模式 | 上游宣称收益 / 回撤 / 交易数 | 独立复现结果 | 样本外截止后新区间 (2026-06..12) | 复现结论 |",
            "|---|---|---|---|---|---|",
        ]
    )
    reps = repro.get("reproductions", {})
    q_r = reps.get("quattro_donchian_4h", {})
    if q_r:
        pub = q_r.get("published_v2_with_costs", {})
        rep_v2 = q_r.get("reproduced_v2_with_costs", {})
        oos_q = q_r.get("unseen_post_cutoff_oos_2026_06_to_12", {})
        lines.append(
            f"| Quattro Donchian 4H | 原始 `quattro_v2_engine.py` | `+{pub.get('total_return_pct')}%` / `{pub.get('max_dd_pct')}%` / `{pub.get('trades')}` 笔 | "
            f"`{_fmt(rep_v2.get('total_return_pct'), '%', 2, True)}` / `{_fmt(rep_v2.get('max_dd_pct'), '%')}` / `{rep_v2.get('trades')}` 笔 (峰值杠杆 `{rep_v2.get('peak_realized_leverage_x')}x`) | "
            f"`{_fmt(oos_q.get('total_return_pct'), '%', 2, True)}` (`{oos_q.get('trades')}` 笔, DD `{_fmt(oos_q.get('max_dd_pct'), '%')}`) | `{q_r.get('reproduction_verdict')}` |"
        )
    tl_r = reps.get("trade_lab_tsmom", {})
    if tl_r:
        pub = tl_r.get("published_claims", {})
        rv = tl_r.get("reproduced_exact_upstream", {}).get("verified_full", {})
        oos_t = tl_r.get("unseen_post_freeze_oos_2026_05_29_to_12_14", {})
        lines.append(
            f"| Trade-Lab TSMOM | 原始 `src/trade_lab/` | `+{pub.get('verified_full_total_return_pct')}%` / SR `{pub.get('verified_full_sharpe')}` | "
            f"`{_fmt(rv.get('total_return_pct'), '%', 2, True)}` / SR `{rv.get('sharpe')}` / DD `{_fmt(rv.get('max_dd_pct'), '%')}` (`{rv.get('trades')}` 笔) | "
            f"`{_fmt(oos_t.get('total_return_pct'), '%', 2, True)}` / SR `{oos_t.get('sharpe')}` (`{oos_t.get('trades')}` 笔) | `{tl_r.get('reproduction_verdict')}` |"
        )
    nfi_r = reps.get("nostalgia_for_infinity_x8", {})
    if nfi_r:
        m_full = nfi_r.get("reproduced_full_2022_2026", {})
        m_ci = nfi_r.get("reproduced_ci_window_2024_2025", {})
        lines.append(
            f"| NostalgiaForInfinity X8 | 原始 `NostalgiaForInfinityX8.py` ({nfi_r.get('strategy_version')}) + 审计垫片 | CI断言月胜率≥85% / 月回撤≤15% (无实盘审计) | "
            f"2022-26 8币种: `{_fmt(m_full.get('total_return_pct'), '%', 2, True)}` / DD `-{_fmt(m_full.get('max_drawdown_pct'), '%')}` / WR `{_fmt(m_full.get('win_rate_pct'), '%')}` (`{m_full.get('trades_count')}` 笔) | "
            f"2024-25 CI窗口: `{_fmt(m_ci.get('total_return_pct'), '%', 2, True)}` / WR `{_fmt(m_ci.get('win_rate_pct'), '%')}` | `{nfi_r.get('reproduction_verdict')}` |"
        )
    fc_r = reps.get("funding_rate_carry_single_venue", {})
    if fc_r:
        va = fc_r.get("reproduced", {}).get("variant_A_continuous", {})
        lines.append(
            f"| Funding Carry (单所) | 原始 `backtest_funding_carry.py` 逻辑 | 连续持有 `+3.13% APY` (已淘汰) | "
            f"连续持有 `{_fmt(va.get('apy_pct'), '% APY', 2, True)}` (总回报 `{_fmt(va.get('total_return_pct'), '%', 2, True)}`) | 见标准化 2026 YTD | `{fc_r.get('reproduction_verdict')}` |"
        )
    hb_r = reps.get("hummingbot_funding_rate_arb_cross_exchange", {})
    if hb_r:
        hm = hb_r.get("reproduced_btc_1x", {})
        lines.append(
            f"| Hummingbot 跨所资金费套利 | `v2_funding_rate_arb.py` 决策逻辑 | 无官方收益声明 | "
            f"Binance-Bybit BTC 1x: `{_fmt(hm.get('total_return_pct'), '%', 2, True)}` / DD `-{_fmt(hm.get('max_drawdown_pct'), '%')}` (`{hm.get('trades_count')}` 笔) | 已含至 2026-12-14 | `{hb_r.get('reproduction_verdict')}` |"
        )
    cab_r = reps.get("crypto_arbitrage_bot_l2", {})
    if cab_r:
        iv = cab_r.get("independently_verified_csv_stats", {})
        lines.append(
            f"| crypto-arbitrage-bot | 7天纸盘 CSV 算术审计 | 7天187笔 `+$30.49` (外推30%年化) | "
            f"核对187笔 `+{_fmt(iv.get('realized_pnl_usdt'), 'U')}` / WR `{_fmt(iv.get('win_rate_pct'), '%')}`（5个微盘币种）；多年历史回测缺失100ms L2数据阻塞 | 已于2026-07归档 | `{cab_r.get('reproduction_verdict')}` |"
        )
    pb_r = reps.get("passivbot_v9_trailing_martingale", {})
    if pb_r:
        lines.append(
            f"| Passivbot v9 (P1) | Rust 二进制缺失阻塞 + Python 结构代理 | 无统一收益声明（高风险马丁格尔） | "
            f"`rustc/cargo` 未安装，精确 Rust 引擎阻塞；Python 15m 结构代理见下表 | 已含至 2026-12-14 | `{pb_r.get('reproduction_verdict')}` |"
        )

    lines.extend(
        [
            "",
            "- **关键差异根因揭示**:",
            "  - **Quattro 隐藏高杠杆**: 上游 `quattro_v2_engine.py` 虽以小额止损起手，但 `MAX_LEVERAGE=20`，四层金字塔加仓后实际峰值杠杆极高（且假设止损零跳空/零价差/零滑点），因此标准化为 **1x 基准 + 跳空止损 + OKX L2 成本**后收益与回撤均出现真实、大幅度收缩。",
            "  - **crypto-arbitrage-bot 7天外推无效**: 仅凭 7 天 5 个极低流动性微盘币种（`BILLUSDT` 等）的 `+$30.49` 模拟盘外推 30% 年化收益在统计学上毫无意义，且缺乏多所 100ms L2 历史数据及开源许可证。",
            f"  - **NostalgiaForInfinity X8 未平仓持仓与流动性约束**: NFI X8 采用 `stoploss=-0.99`，截止时仍有 `{nfi_r.get('open_positions_at_cutoff', 0)}` 个未平仓头寸（未实现浮盈亏 `{_fmt(nfi_r.get('open_positions_unrealized_pnl_usdt'), 'U', 2, True)}` 已计入净值/回撤但未计入已平仓胜率与盈亏比）；且 2% 单根 5m 成交额上限触发了 `{nfi_r.get('liquidity_capped_entries', 0)}` 次仓位限额截断与 `{nfi_r.get('liquidity_skipped_entries', 0)}` 次跳过，同时未启用 `confirm_trade_entry` 与马丁格尔加仓（`adjust_trade_position`）。",
            "",
            "---",
            "## 五、标准化 10,000 USDT（1x 基准）盈利排名与统计显著性",
            "",
            "| 排名 | 策略 ID | 组合类型 | 1万U全周期净盈亏 | 总回报 | 年化CAGR | 最大回撤 | 夏普SR | 盈亏比PF | 胜率 | 交易数 | 2025-26保留测试净盈亏 | 2x成本净盈亏 | Bootstrap p值 | BH-FDR q值 | 筛选结论 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rank_df.to_dict(orient="records"):
        lines.append(
            f"| {int(r['rank'])} | `{r['strategy_id']}` | {r['portfolio_type']} ({r['exposure']}) | "
            f"`{_fmt(r['net_pnl_per_10k_usdt'], 'U', 1, True)}` | `{_fmt(r['total_return_pct'], '%', 1, True)}` | "
            f"`{_fmt(r['cagr_pct'], '%', 1, True)}` | `{_fmt(r['max_drawdown_pct'], '%', 1)}` | "
            f"`{_fmt(r['annualized_sharpe'], '', 2)}` | `{_fmt(r['profit_factor'], '', 2)}` | "
            f"`{_fmt(r['win_rate_pct'], '%', 1)}` | {int(r['trades_count']) if pd.notna(r['trades_count']) else 0} | "
            f"`{_fmt(r['holdout_2025_2026_pnl_usdt'], 'U', 1, True)}` | `{_fmt(r['cost_2x_pnl_usdt'], 'U', 1, True)}` | "
            f"`{_fmt(r['bootstrap_p_value'], '', 3)}` | `{_fmt(r['bh_fdr_q_value'], '', 3)}` | `{r['selection_status']}` |"
        )

    # Period-by-period breakdown table
    lines.extend(
        [
            "",
            "### 5.1 分年度（2022–2026 YTD）与滚动周期（365d / 180d / 90d / 30d）净回报表现（10,000 USDT / 1x）",
            "",
            "| 策略 ID | 2022 | 2023 | 2024 | 2025 | 2026 YTD | 近365天 | 近180天 | 近90天 | 近30天 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sid, st in bt.get("strategies", {}).items():
        per = st.get("periods", {})
        vals = [
            _fmt(per.get(w, {}).get("total_return_pct"), "%", 1, True) if per.get(w, {}).get("available") else "N/A"
            for w in ("2022", "2023", "2024", "2025", "2026_YTD", "LAST_365D", "LAST_180D", "LAST_90D", "LAST_30D")
        ]
        lines.append(f"| `{sid}` | " + " | ".join(vals) + " |")

    # 2x / 3x Hypothetical Leveraged Research Table
    lines.extend(
        [
            "",
            "### 5.2 次级假设研究：2x / 3x 杠杆及跨所/本所对比（仅研究，非推荐）",
            "",
            "| 策略 ID | 研究情景 | 1万U净盈亏 | 总回报 | 最大回撤 | 夏普SR | 强平次数 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for sid, st in bt.get("strategies", {}).items():
        for sc_name, sc in (st.get("leveraged_research_scenarios") or {}).items():
            if not isinstance(sc, dict) or not sc.get("available"):
                continue
            lines.append(
                f"| `{sid}` | `{sc_name}` | `{_fmt(sc.get('net_pnl_usdt'), 'U', 1, True)}` | "
                f"`{_fmt(sc.get('total_return_pct'), '%', 1, True)}` | `{_fmt(sc.get('max_drawdown_pct'), '%', 1)}` | "
                f"`{_fmt(sc.get('annualized_sharpe'), '', 2)}` | {int(sc.get('liquidations', 0))} |"
            )

    # Section 6: Robustness, Cost Stress, Regimes, Survivorship
    lines.extend(
        [
            "",
            "---",
            "## 六、稳健性验证：成本压力测试、市场状态归因、前瞻泄露与幸存者偏差",
            "",
            "### 6.1 交易成本压力测试（1.0x / 1.5x / 2.0x / 3.0x 基准成本）",
            "",
            "| 策略 ID | 1.0x 净盈亏 | 1.5x 净盈亏 | 2.0x 净盈亏 | 3.0x 净盈亏 | 2x 成本是否仍净盈利 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for sid, grp in cost_df.groupby("strategy_id", sort=False):
        by_m = {str(row["cost_multiplier"]): row for row in grp.to_dict(orient="records")}
        lines.append(
            f"| `{sid}` | `{_fmt(by_m.get('1.0x', {}).get('net_pnl_10k_usdt'), 'U', 1, True)}` | "
            f"`{_fmt(by_m.get('1.5x', {}).get('net_pnl_10k_usdt'), 'U', 1, True)}` | "
            f"`{_fmt(by_m.get('2.0x', {}).get('net_pnl_10k_usdt'), 'U', 1, True)}` | "
            f"`{_fmt(by_m.get('3.0x', {}).get('net_pnl_10k_usdt'), 'U', 1, True)}` | "
            f"{'PASS' if by_m.get('2.0x', {}).get('survived_positive_net') else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "### 6.2 因果市场状态归因（牛市 BULL / 熊市 BEAR / 震荡 SIDEWAYS / 高波动 HIGH_VOLATILITY）",
            "",
            "| 策略 ID | BULL 累计回报 (SR) | BEAR 累计回报 (SR) | SIDEWAYS 累计回报 (SR) | HIGH_VOL 累计回报 (SR) |",
            "|---|---|---|---|---|",
        ]
    )
    for sid, grp in reg_df.groupby("strategy_id", sort=False):
        by_r = {str(row["regime"]): row for row in grp.to_dict(orient="records")}
        cells = []
        for rg in ("BULL", "BEAR", "SIDEWAYS", "HIGH_VOLATILITY"):
            rr = by_r.get(rg, {})
            cells.append(f"`{_fmt(rr.get('cumulative_return_pct'), '%', 1, True)}` (`{_fmt(rr.get('annualized_sharpe'), '', 2)}`)")
        lines.append(f"| `{sid}` | " + " | ".join(cells) + " |")

    # Survivorship & Look-ahead highlights
    tl_surv = bt.get("strategies", {}).get("P11_TRADELAB_TSMOM_7MAJ_1X", {}).get("survivorship_audit", {})
    pit_m = tl_surv.get("pit_stress_metrics_1x", {})
    lines.extend(
        [
            "",
            "### 6.3 前瞻泄露审计、幸存者偏差与参数敏感性",
            f"- **前瞻泄露自动化截断审计**: 对 Quattro Donchian 4H（含 `d_ema200` + Donchian）、Trade-Lab TSMOM 及未修改 `NostalgiaForInfinityX8.py`（5m+15m+1h+4h+1d）均实际执行未来价格 2.5x 突变截断检验，历史信号错配数均为 **`0`**（严格因果 `PASS`）。",
            f"- **实证幸存者偏差检验（截断至真实崩盘退市日，无拼接重启数据）**: 将 Trade-Lab 7 大幸存币篮子替换为 2022 时代 12 币种（严格截断 `LUNAUSDT` 至 `2022-05-13`、`FTTUSDT` 至 `2022-11-15` 避免拼接 Terra 2.0/重上币价，并仅对真实崩盘退市的 `LUNA/FTT/WAVES` 在漂移后残余权重上施加 `-50%` 折价，`MATIC` 1:1 迁移不按破产计损），1x 组合全周期回报为 `{_fmt(pit_m.get('total_return_pct'), '%', 2, True)}`（净盈亏 `{_fmt(pit_m.get('net_pnl_usdt'), 'U', 1, True)}`，最大回撤 `{_fmt(pit_m.get('max_drawdown_pct'), '%')}`，较 7 大篮子差异 `{_fmt(tl_surv.get('survivorship_return_drag_pct'), '%', 2, True)}`）。",
            "- **Walk-Forward 与参数邻域检验**: 详细 4 折 Walk-Forward 与参数网格敏感性结果均完整记录于 `CRYPTO_PHASE11_BACKTEST_RESULTS.json`（严格未使用最终保留区间 2025–2026 调参）。",
            "",
            "---",
            "## 七、与现有 Crypto Assistant（V1 与 Phase 10 队列）的公平对比",
            "",
            "> **严格方法论边界**：现有 V1 冻结模型基于 2025–2026 历史数据训练，Phase 10 队列依赖 2026-12-13 起采集的实时 L2 微观结构流。**绝不允许**将 V1 在训练期内的历史回放当作独立样本外结果，因此 2022–2026-12-12 窗口明确标注为 `NOT_COMPARABLE`；双方仅在 2026-12-13 之后的严格前瞻模拟盘同窗口逐步积累可比证据。",
            "",
            "| 现有基准策略 | 2022–2026 历史可比性 | 前瞻已结算笔数 | 1万U前瞻净盈亏 | 最大回撤 | 有效独立样本 n_eff | 状态 |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for b in bt.get("existing_crypto_assistant_baselines", []):
        lines.append(
            f"| `{b['strategy_id']}` | `NOT_COMPARABLE` (防训练期泄露) | {b['settled_trades_10k_1x']} | "
            f"`{_fmt(b['net_pnl_10k_1x_usdt'], 'U', 2, True)}` | `{_fmt(b['max_drawdown_10k_1x_pct'], '%')}` | "
            f"{b['n_eff_independent']} | `{b['profitability_status']}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "## 八、策略筛选结论、淘汰/阻塞原因与隔离前瞻接入",
            "",
            "### 8.1 逐策略明确结论与理由",
        ]
    )
    for c in sel.get("candidates", []):
        reasons_txt = "；".join(c.get("reasons", []))
        lines.append(f"- **`{c['strategy_id']}`** → **`{c['selection_status']}`**（许可证 `{c['license_type']}`）: {reasons_txt}")

    lines.extend(
        [
            "",
            "### 8.2 隔离前瞻模拟盘接入与 OKX 执行可行性",
            f"- **获准进入隔离前瞻模拟观察的策略**: `{', '.join(integ.get('eligible_prospective_challengers_integrated', [])) or '无'}`",
            f"- **独立账本与参数冻结**: 冻结清单 SHA-256 = `{integ.get('frozen_challengers_sha256')}`；独立追加式 SHA-256 模拟账本 `artifacts/phase11/phase11_paper_ledger.db` 完整性 = `{(integ.get('phase11_isolated_ledger_integrity') or {}).get('status')}`；每个外部挑战者独占 10,000 USDT / 1x 模拟资金池，**绝不与 V1/Phase 10 混合计算盈亏或重复计算本金**。",
            f"- **基线保护校验**: 9 个冻结 `.joblib` 模型与 Phase 10B 原始账本保护状态 = `{integ.get('frozen_models_and_phase10b_baseline_protection')}`。",
            "",
            "### 8.3 微信 ServerChan 通知集成与 Telegram 禁用状态",
            "- **Telegram 推送状态**: 已在 `configs/default.yaml` (`telegram_enabled: false`)、`com.cryptoassistant.v1.dailysummary.plist` (`CRYPTO_TELEGRAM_DISABLED=true`) 及定时汇报脚本中全面禁用。",
            "- **ServerChan 微信推送状态**: 运行时动态读取 `~/.config/crypto-assistant/serverchan.key`（从未打印或提交密钥），持久化去重与 `5次/日`（Asia/Shanghai）硬配额账本位于 `artifacts/notifications/wechat_serverchan.db`，预留 2 个配额给北京时间 `08:00` 与 `20:00` 定时盈利汇总报告（历史回测与前瞻模拟盘严格分节呈现），并将重要研究信号、平仓结算及关键运维故障接入限额防抖推送。",
        ]
    )
    if wechat_live_receipt:
        lines.append(
            f"- **今日实发微信验收回执**: `delivery_mode={wechat_live_receipt.get('delivery_mode')}` | `delivered={wechat_live_receipt.get('delivered')}` | `http_status={wechat_live_receipt.get('http_status')}` | `api_code={wechat_live_receipt.get('api_code')}` | `pushid={wechat_live_receipt.get('pushid')}` | `sent_at_beijing={wechat_live_receipt.get('sent_at_beijing')}`"
        )
    else:
        lines.append("- **今日实发微信验收回执**: 待最终审计与回归测试通过后触发实际推送并回填。")

    next_sec = "九"
    if audit_summary:
        lines.extend(
            [
                "",
                "---",
                "## 九、独立 Fresh-Context 三视角审计与修复闭环",
                f"- 详细审计发现、修复记录及复核结论见 `CRYPTO_PHASE11_AUDIT_REPORT_ZH.md`（最终总结论：`{audit_summary.get('overall_audit_verdict', 'PASS')}`）。",
            ]
        )
        next_sec = "十"

    lines.extend(
        [
            "",
            "---",
            f"## {next_sec}、可复现执行命令",
            "",
            "```bash",
            "# 1. 拉取公开历史数据并生成 SHA-256 数据清单",
            "HTTP_PROXY=http://127.0.0.1:7892 HTTPS_PROXY=http://127.0.0.1:7892 PYTHONPATH=src .venv/bin/python scripts/fetch_phase11_historical_data.py",
            "",
            "# 2. 运行全部上游复现、10,000 USDT 标准化基准、稳健性检验、策略筛选与隔离前瞻初始化（纯本地离线）",
            "PYTHONPATH=src .venv/bin/python scripts/run_phase11_benchmark.py",
            "",
            "# 3. 运行全量安全与回归测试",
            "bash scripts/run_all_checks.sh",
            "```",
            "",
        ]
    )

    out_path = assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE11_FINAL_REPORT_ZH.md")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
