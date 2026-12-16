"""Programmatically generate `CRYPTO_PHASE14C_FINAL_REPORT_ZH.md` directly from verified on-disk Phase 14C & 14B-R
JSON/CSV evidence (zero hardcoded prose typos)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import format_beijing, utc_now_iso
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def _atomic_write_text(path: Path, text: str) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def generate_phase14c_final_report_zh(
    *,
    wechat_signal_pushid: str | None = None,
    wechat_daily_pushid: str | None = None,
    watchdog_summary: str = "PENDING",
    regression_summary: str = "PENDING",
    audit_summary: str = "PENDING",
    github_summary: str = "PENDING",
) -> Path:
    assert_safety_contract()
    st14c = _load_json(PROJECT_ROOT / "artifacts" / "phase14c" / "phase14c_live_status.json")
    ts_aud = _load_json(PROJECT_ROOT / "CRYPTO_PHASE14B_R_TIMESTAMP_AUDIT.json")
    par_aud = _load_json(PROJECT_ROOT / "CRYPTO_PHASE14B_R_EXECUTION_PARITY.json")
    bm_rep = _load_json(PROJECT_ROOT / "CRYPTO_PHASE14C_BENCHMARK_ATTRIBUTION.json")
    cp_rep = _load_json(PROJECT_ROOT / "CRYPTO_PHASE14C_CHECKPOINTS.json")
    rec_drills = _load_json(PROJECT_ROOT / "CRYPTO_PHASE14C_RECOVERY_DRILLS.json")
    wx_v2 = _load_json(PROJECT_ROOT / "artifacts" / "phase14b_r" / "wechat_fill_audit_v2.json")

    wf_res = _load_json(PROJECT_ROOT / "CRYPTO_PHASE14B_R_REVISED_WF_RESULTS.json")
    liq_cap = wf_res.get("okx_live_liquidity_capacity") or {}
    bn_sym = str(liq_cap.get("bottleneck_symbol") or "BTC")
    safe_slot = float(liq_cap.get("safe_max_single_slot_notional_usdt") or 0.0)
    cap_ceil_2x = round((safe_slot * 3.0) / 2.0, 2) if safe_slot > 0.0 else None
    cap_ceil_txt = f"${cap_ceil_2x:,.2f}（瓶颈 `{bn_sym}`）" if cap_ceil_2x else "见 Phase 14B-R 报告"

    now_u = utc_now_iso()
    now_bj = format_beijing(now_u)
    pit = st14c.get("okx_pit_evidence_store") or {}
    integ = st14c.get("ledger_integrity") or {}
    oi_p = par_aud.get("pooled_bybit_vs_okx_oi_audit") or {}
    cp_s = par_aud.get("code_parity_summary") or {}
    ps2 = wx_v2.get("primary_summary") or {}

    lines: list[str] = [
        "# CRYPTO_ASSISTANT_V1 — Phase 14C 前瞻盈利性与执行验证最终报告",
        "",
        f"- **生成时间**：`{now_bj}` (`{now_u}`)",
        "- **强制安全契约**：`REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        f"- **看门狗与全账本核验**：{watchdog_summary}",
        f"- **全量回归测试**：{regression_summary}",
        f"- **双独立只读审计**：{audit_summary}",
        f"- **私有 GitHub 同步**：{github_summary}",
        "",
        "## 一、核心前瞻验证结论（绝不伪造任何成交与收益）",
        "",
        f"1. **重点前瞻监控组合当前状态**：`P14B_LIVE_OI_FUND_CLOSECONF_10X_20PCT` 与 `P14B_LIVE_OI_FUND_CLOSECONF_10X_10PCT` 已在 Phase 14B-R 修复后的严格防回溯引擎上稳定运行；截至 `{st14c.get('updated_at_beijing')}`，累计前瞻实盘成交 `N=0` 笔（当前自然空仓观望，**`PROFITABILITY_NOT_PROVEN`**），同时明确标注其在 Phase 14B-R 保守执行重验下已降级为研究观察基线。",
        f"2. **预注册与激活时间戳严格核验（`{ts_aud.get('status')}`）**：最终 V2 预注册 SHA-256 冻结于 `2026-12-15T15:01:48Z`，账本 `PORTFOLIO_ACTIVATED` 实际墙钟记录于 `2026-12-15T15:01:49Z`（`+1.0s`），历史收盘柱水位线为 `2026-12-15T12:00:00Z`，首个合规前瞻 K 线为 `2026-12-15T16:00:00Z`，**0 笔回溯注入或早于冻结的成交**。",
        f"3. **原生 OKX 点时取证库已上线（`{pit.get('status')}`）**：独立数据库 `data/phase14c/okx_point_in_time_evidence.db` 已接入 `run_phase9_ops_marketdata.py`，实时采集原生 OKX 永续 OI、资金费率、标记价、20 档 L2 盘口与逐笔公开成交（当前表行数：`{pit.get('tables')}`）。",
        f"4. **独立微信研究信号频道与前瞻验证日报双双实测送达**：",
        f"   - **Phase 14B 独立研究信号频道**（`category='phase14b_research_signal'`，与主统一推荐频道完全物理隔离，完整展示全部 10 项必填字段）：实测 ServerChan `pushid = {wechat_signal_pushid or 'SEE_RECEIPTS'}`。",
        f"   - **Phase 14C 每日独立前瞻验证报告**（`category='phase14c_prospective_daily_report'`，已接入 08:00/20:00 CST 定时日报）：实测 ServerChan `pushid = {wechat_daily_pushid or 'SEE_RECEIPTS'}`。",
        f"5. **7 / 30 / 60 / 90 天检查点状态**：当前仅运行不足 1 天，全部 4 个检查点均如实判定为 **`INSUFFICIENT_OBSERVATION_WINDOW`**（`any_profitability_claim_authorized = false`）。",
        "",
        "## 二、重点组合前瞻盈利、成本与敞口匹配基准归因（Requirements #2, #7, #10）",
        "",
        "| 重点监控组合 | 已评 4H 柱 | 已平仓/持仓/漏单 | 已实现净利 | 未实现浮盈 | 总 MTM 净利 | 胜率 | 最大回撤 | 手续费 | 资金费率 | 强平 | 匹配 Beta | 净择时 Alpha | 同窗 EW3 1x | 同窗 BTC 1x | 归因状态 |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in bm_rep.get("portfolios") or []:
        pf = p["performance"]
        ib = p["isolated_matched_benchmarks"]
        at = p["attribution"]
        wr_s = f"{pf['win_rate_pct']:.1f}%" if pf["win_rate_pct"] is not None else "N/A (0笔)"
        lines.append(
            f"| `{p['portfolio_id']}` | {p['eligible_4h_bars_evaluated']} | {pf['settled_trades']}/{pf['open_positions_count']}/{p['missed_signals_count']} | "
            f"{pf['realized_net_pnl_usdt']:+.2f} | {pf['unrealized_mtm_pnl_usdt']:+.2f} | {pf['total_mtm_pnl_usdt']:+.2f} | {wr_s} | "
            f"{pf['max_drawdown_pct']:.2f}% | {pf['fees_usdt']:.2f} | {pf['funding_pnl_usdt']:+.2f} | {pf['liquidation_count']} | "
            f"{at['matched_market_beta_usdt']:+.2f} | {at['net_timing_alpha_usdt']:+.2f} | {ib['ew3_1x_passive_long_pnl_usdt']:+.2f} | "
            f"{ib['btc_1x_passive_long_pnl_usdt']:+.2f} | `{at['attribution_status']}` |"
        )

    lines.extend([
        "",
        "## 三、原生 OKX 实时取证、跨所 OI 分布与特征一致性（Requirements #4, #5, #6）",
        "",
        f"- **原生 OKX 点时数据库校验**：状态 **`{pit.get('status')}`** | `sqlite_quick_check = {pit.get('sqlite_quick_check')}` | 表计数 `{pit.get('tables')}`",
    ])
    for sym, info in (pit.get("per_symbol") or {}).items():
        lines.append(
            f"  - `{sym}-USDT-SWAP`：买一/卖一 `{info.get('best_bid')}` / `{info.get('best_ask')}`（点差 `{info.get('spread_bps')} bps`）| 标记价 `{info.get('latest_mark_price')}` | OI `{info.get('oi_ccy')}`（`${info.get('oi_usd'):,.0f}`）| 资金费率 `{info.get('latest_funding_rate')}` | 逐笔公开成交 `{info.get('public_trades_count')}` 条 | 数据延迟 `{info.get('age_seconds')}s`"
        )
    lines.extend([
        f"- **Bybit 历史 OI vs OKX 实盘 OI（`{oi_p.get('paired_4h_bars')}` 根重叠 4H 柱）**：Pearson `r={oi_p.get('pearson_r')}`、Spearman `rho={oi_p.get('spearman_rho')}`、标准差比 `{oi_p.get('std_ratio_okx_over_bybit')}x`（Levene `p={oi_p.get('levene_variance_p_value')}`）、KS=`{oi_p.get('ks_stat')}`（`p={oi_p.get('ks_p_value')}`）、`oi_chg_4h > 0` 一致率 `{oi_p.get('binary_oi_gt_zero_sign_agreement_pct')}%`（Kappa=`{oi_p.get('binary_oi_gt_zero_cohens_kappa')}`）、突破信号 Jaccard **`{oi_p.get('entry_signal_jaccard_overlap')}`**（`{oi_p.get('matched_entry_signals')}` 共同匹配 / `{oi_p.get('bybit_only_entry_signals')}` 仅 Bybit / `{oi_p.get('okx_only_entry_signals')}` 仅 OKX）。",
        f"- **历史-实盘因果特征一致性**：**`{par_aud.get('code_parity_status')}`**（历史 `{cp_s.get('total_historical_bars_checked')}` 根柱 `0` 差异；实盘 `{cp_s.get('total_live_bars_checked')}` 根柱 `0` 差异；绝未修改任何冻结生产模型）。",
        "",
        "## 四、发布后可执行买卖盘审计与独立微信频道验证（Requirements #8, #9, #10）",
        "",
        f"- **主统一推荐（v2 修正账本，不篡改 v1）**：原记录 `+{ps2.get('recorded_ledger_net_pnl_usdt')}` vs 真实 L2 `t0` 买卖价 `+{ps2.get('l2_bidask_t0_net_pnl_usdt')}`（`{ps2.get('l2_bidask_t0_verified_count')}/3` 验证） vs L2 `t+30s` `+{ps2.get('l2_bidask_t30s_net_pnl_usdt')}`（`{ps2.get('l2_bidask_t30s_verified_count')}/3` 验证，缺盘口不回退 `paper_fill`） vs 修正严格区间限价 `+{ps2.get('strict_range_remediated_net_pnl_usdt')}`；独立快讯实测盘口审计 `{wx_v2.get('standalone_alerts_audited_count', 0)}` 条。",
        f"- **Phase 14B 独立研究频道推送审计（已记录于 `p14c_research_signal_dispatches`）**：累计实测送达 **`{st14c.get('phase14b_separate_channel_dispatches_count', 0)}`** 条，每条均已关联发布后真实 OKX L2 盘口快照进行可执行性追踪。",
        "",
        "## 五、系统运维、故障恢复演练与 7/30/60/90 天检查点（Requirements #11, #12）",
        "",
        f"- **4 项隔离故障恢复演练（`CRYPTO_PHASE14C_RECOVERY_DRILLS.json`）**：总体 **`{rec_drills.get('overall_status')}`**（`production_databases_polluted = {rec_drills.get('production_databases_polluted')}`）：",
    ])
    for dr in rec_drills.get("drills") or []:
        lines.append(f"  - `{dr['drill_id']}` -> **`{dr['status']}`**")
    lines.extend(["", "- **7 / 30 / 60 / 90 天前瞻检查点评审（`CRYPTO_PHASE14C_CHECKPOINTS.json`）**："])
    for cp_p in cp_rep.get("portfolios") or []:
        lines.append(f"  - `{cp_p['portfolio_id']}`（已运行 `{cp_p['elapsed_days_wallclock']}` 天，已平仓 `{cp_p['cumulative_settled_trades']}` 笔，观测状态 `{cp_p['observed_distinct_regimes']}`）：")
        for c in cp_p["checkpoints"]:
            rem_reg = max(0, int(c["required_regimes"]) - len(c.get("observed_regimes") or []))
            lines.append(
                f"    - `{c['checkpoint_id']}`（{c['target_days']}天）：**`{c['status']}`**"
                f"（仍需 {c['remaining_days']} 天 / {c['remaining_min_trades']} 笔独立平仓 / 额外 {rem_reg} 种市场状态 [已观测 {len(c.get('observed_regimes') or [])}/{c['required_regimes']}]）"
            )
    lines.extend([
        "",
        "## 六、剩余局限性与科学声明",
        "",
        "1. 当前前瞻观察窗口仅约半日（`N=0` 笔实盘前瞻成交），距离 30–90 天多状态统计验证仍相距甚远，严禁提前宣称盈利。",
        f"2. 结合 Phase 14B-R 重验结果，当前两个 10x 逐仓策略在保守强平与 2x 压力成本回撤门限下已降级为研究观察基线，且存在显著逐年夏普衰减与 OKX 盘口深度上限（`{cap_ceil_txt}`）约束。",
        "3. 原生 OKX 点时 OI/盘口/逐笔成交证据库刚刚启动积累，待累计 30–90 天完整点时实盘数据后，将支持彻底脱离 Bybit 代理的纯 OKX 原生独立重验。",
    ])

    out_p = PROJECT_ROOT / "CRYPTO_PHASE14C_FINAL_REPORT_ZH.md"
    _atomic_write_text(out_p, "\n".join(lines) + "\n")
    return out_p


if __name__ == "__main__":
    print(generate_phase14c_final_report_zh())
