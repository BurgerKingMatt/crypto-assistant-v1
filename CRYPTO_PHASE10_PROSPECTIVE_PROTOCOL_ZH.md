# CRYPTO_ASSISTANT_V1 Phase 10 独立预注册前瞻队列（A–H）与盈利统计验证协议

> **报告生成时间（北京时间）**: `2026-12-13 16:33:32 CST (UTC+8)` | **UTC审计时间**: `2026-12-13T08:33:32Z`  
> **强制安全契约**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN`  
> **运行与隔离声明**: 严格 `PAPER_RESEARCH_ONLY` 纸面研究部署，零实盘下单、零私有交易凭据、零触碰 A 股 / 足球 / 篮球服务与工作区。

## 1. 严格科研边界与独立预注册承诺

- **预注册协议版本**: `CRYPTO_ASSISTANT_V1_PHASE10_COHORTS_PREREG_V1`
- **预注册锁定时间**: `2026-12-13 15:34:57 CST (UTC+8)`（UTC: `2026-12-13T07:34:57Z`），SHA-256 摘要：`d552fa79105af48f95a3c9a9712fb7e02250a807d10384a52332905167c66509`（保持原始预注册文件原状未覆盖，确保已冻结记录 100% 哈希一致）。
- **五大铁律**:
  1. **严禁主观评论伪装为量化信号**（`subjective_commentary_is_never_a_trading_signal=true`）：A–H 全部队列仅由冻结的确定性微观结构/量价规则触发，绝不将主观 Claude 或 Gemini 文字研判重新解读为已验证交易信号。
  2. **记录全部合格信号与失败信号**：每个调度周期均全量冻结 8 队列 × 3 标的 × 6 周期（`15m, 1h, 4h, 8h, 12h, 24h`）= 144 条预测记录，并记录全部触发的模拟成交与亏损单，绝不事后挑选成功案例。
  3. **严格分离预测（Forecasts）与模拟交易（Simulated Trades）**：独立不可变账本 `artifacts/phase10/prospective_cohorts.db`（6 个防改删触发器 + SQLite/JSONL 全字段及孤儿/早结算一致性校验，当前状态 **`PASS`**）分表记录全量预测与非重叠模拟成交。
  4. **绝不把重叠周期或高相关标的当作独立样本**：每个队列的主口径交易收益、最大回撤（基于 1x 组合配资 `30,000 USDT` = 3 币种 × `10,000 USDT`）、Newey-West HAC 区间、块自助法 p 值、BH-FDR q 值与 DSR **严格仅在各自预注册主周期 (`primary_horizon`) 上计算，绝不跨 6 个重叠周期叠加制造虚高杠杆**；其余 5 个周期在 `per_horizon_trade_breakdown` 中各自独立列示。
  5. **严禁仅凭日历天数或原始样本数宣称盈利**：未达到预注册 $N_{\text{eff}}$ 门槛与多重检验控制前，强制输出 `PROFITABILITY_NOT_PROVEN`。

## 2. 8 项独立预注册前瞻研究队列（Cohorts A–H）冻结规则与实时状态

执行与结算规则：1x 永续合约、`10,000 USDT` 单币种名义 / `30,000 USDT` 组合权益、OKX 5 bps/边吃单费、波动率缩放半价差 1.5 bps + 平方根冲击滑点、止损 1.5x 滑点乘数、严格先止损后止盈（`CONSERVATIVE_SL_BEFORE_TP`）、**按 OKX 真实 8 小时资金费率时间戳（00/08/16 UTC）计提永续持仓资金费现金流**、要求 1m 路径连续覆盖率 `>= 90%` 且同 `(cohort, symbol, horizon)` 禁止重叠持仓。

| 队列 | 名称 | 方向 | 主周期 (全评6周期) | 止损 / 止盈 (ATR倍) | 累计冻结预测 | 合格信号预测 | 主周期冻结交易 (全6周期) | 主周期已结算 | 有效聚类 $N_{\text{eff}}$ / 门槛 | 当前裁决 |
|---|---|---|---|---|---:|---:|---:|---:|---|---|
| **A** (`COHORT_A_SHORT_SQUEEZE_CONT`) | 空头挤压延续 | `LONG_ONLY` | `4h` | 1.5x / 2.5x | 72 | 0 | 0 (0) | 0 | `0.0` / `60` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |
| **B** (`COHORT_B_SHORT_SQUEEZE_EXHAUST`) | 空头挤压衰竭与反转 | `SHORT_ONLY` | `12h` | 1.5x / 2.2x | 72 | 0 | 0 (0) | 0 | `0.0` / `45` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |
| **C** (`COHORT_C_LONG_LIQ_CASCADE_EXHAUST`) | 多头强平瀑布衰竭反转 | `LONG_ONLY` | `4h` | 1.25x / 2.25x | 72 | 0 | 0 (0) | 0 | `0.0` / `60` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |
| **D** (`COHORT_D_SPOT_PERP_DIVERGENCE`) | 持续现货/永续流量背离 | `LONG_AND_SHORT` | `12h` | 1.5x / 2.2x | 72 | 18 | 1 (7) | 0 | `0.0` / `45` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |
| **E** (`COHORT_E_BREAKOUT_RETEST`) | 突破与回踩确认 | `LONG_AND_SHORT` | `24h` | 1.5x / 3.0x | 72 | 12 | 1 (7) | 0 | `0.0` / `45` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |
| **F** (`COHORT_F_RESISTANCE_REJECTION`) | 关键阻力/支撑位拒绝 | `LONG_AND_SHORT` | `12h` | 1.25x / 2.25x | 72 | 0 | 0 (0) | 0 | `0.0` / `45` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |
| **G** (`COHORT_G_PERSISTENT_OB_IMBALANCE`) | 持续盘口深度失衡 | `LONG_AND_SHORT` | `15m` | 1.0x / 1.8x | 72 | 0 | 0 (0) | 0 | `0.0` / `60` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |
| **H** (`COHORT_H_LIQ_WALL_ABSORB_CANCEL`) | 流动性挂单墙吸收与撤单 | `LONG_AND_SHORT` | `1h` | 1.0x / 1.8x | 72 | 54 | 3 (22) | 0 | `0.0` / `60` | `INSUFFICIENT_PROSPECTIVE_SAMPLE_PROFITABILITY_NOT_PROVEN` |

## 3. 相关性感知的有效样本量、统计功效与精确 30 / 60 / 90 天 O'Brien-Fleming 检查点

- **实测 BTC/ETH/SOL 1h 收益率成对平均相关性**: **`\bar{\rho} = 0.8633`**（基于 `8759` 根对齐 1h K 线），三资产同日汇总方差膨胀因子 **`VIF_3assets = 2.7266`**（意味着 3 个币种同日同时触发仅折算约 `1.10` 个独立事件，而非 3 个！）。
- **精确多元正态 O'Brien-Fleming I 类错误校验**（基于布朗运动相关矩阵 $\Sigma_{ij} = \sqrt{\min(t_i,t_j)/\max(t_i,t_j)}$ 精确数值求解）：
  - 家族总水准 $\alpha = 0.05$：常数 $C_{\text{fam}} = 1.709606$，三期联合精确 I 类错误率 **`0.0500000`** (`<= 0.05`)；
  - 单队列 Bonferroni 水准 $\alpha / 8 = 0.00625$：常数 $C_{\text{coh}} = 2.519104$，单队列三期联合精确 I 类错误率 **`0.0062501`** (`<= 0.00625`)，8 队列联合 FWER 上界 **`0.0500008`** (`<= 0.05`)。
- **多重检验与 80% 功效下的理论最小有效样本要求（采用 OBF 终期单队列 $Z_{\alpha} = 2.5191$ 及 Lo 2002 $\sqrt{1+0.5\cdot SR_d^2}$ 夏普方差修正）**:
  - 检验 `+8%` 校准方向优势（58% vs 50%）：至少需要 **`439`** 个独立事件聚类；
  - 检验 `+5%` 校准方向优势（55% vs 50%）：至少需要 **`1127`** 个独立事件聚类；
  - 检验年化净夏普 `>= 1.5`：至少需要 **`1838`** 个独立有效交易日；
  - 检验年化净夏普 `>= 1.0`：至少需要 **`4129`** 个独立有效交易日。

### 精确 O'Brien-Fleming 群序贯 $\alpha$ 消耗检查点（防止 30/60/90 天多次窥视膨胀假阳性）

| 检查点 | 信息比例 $t$ | 家族 OBF Z 边界 | 家族名义/累计 $\alpha$ | 单队列 OBF Z 边界 | 单队列名义/累计 $\alpha$ | 最小有效聚类地板 | 定位与约束 |
|---|---:|---:|---|---:|---|---:|---|
| **第 30 天** | 0.3333 | 2.9611 | 0.001533 / 0.001533 | 4.3632 | 0.000006 / 0.000006 | 30 | EARLY_DIAGNOSTIC_AND_FUTILITY_ONLY (cannot authorize promotion; N_eff floor=30) |
| **第 60 天** | 0.6667 | 2.0938 | 0.018138 / 0.018739 | 3.0853 | 0.001017 / 0.001020 | 45 | INTERIM_SPENT_ALPHA_REVIEW (exact OBF boundary; aligns with 12h/24h cohort floor=45) |
| **第 90 天** | 1.0000 | 1.7096 | 0.043669 / 0.050000 | 2.5191 | 0.005883 / 0.006250 | 60 | PRIMARY_90D_STATISTICAL_CHECKPOINT (exact OBF boundary; aligns with 15m/1h/4h floor=60, 12h/24h floor=45) |

## 4. V1 既有前瞻账本（独立于历史回测）当前相关性折算评估

- **账本完整性**: **`PASS`**（累计冻结 `72` 条，已三所对账 `21` 条）。
- **预测层（Forecasts，严格按到期价 `maturity_price_okx` 评分）**: 已结算 `21` 条，方向准确率 `52.38%`，Brier `0.24614`，LogLoss `0.68542`，相关性折算有效独立聚类仅 **`1.0`**（远低于统计检验门槛）。
- **模拟交易层（Simulated Trades）**: 已结算可操作交易 **`0`** 笔，毛利 **`+0.00 USDT`**，扣费后净利 **`+0.00 USDT`**。
- **总体前瞻盈利结论**: **`PROFITABILITY_NOT_PROVEN`**。
