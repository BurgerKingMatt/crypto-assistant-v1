# CRYPTO_ASSISTANT_V1 Phase 9 市场微观结构挑战策略、执行退出与外部情报研究报告

> **报告生成时间（北京时间）**: `2026-12-13 15:04:22 CST (UTC+8)` | **UTC审计时间**: `2026-12-13T07:04:22Z`  
> **强制安全契约**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN`  
> **隔离声明**: 严格隔离于 `Crypto` 独立工作区，零实盘下单、零私有交易权限、未触碰任何无关项目。

## 1. 严格实验设计与预注册纪律

- **预注册承诺锁定时间**: `2026-12-13 14:23:03 CST (UTC+8)`（UTC: `2026-12-13T06:23:03Z`），SHA-256 摘要：`5c5f7440e6d35df4c0c5e5019bc6a1974cdc9d0cde2fa5f3186d7dadcb6c236a`。
- **未见历史样本外数据获取时间**: `2026-12-13 14:26:20 CST (UTC+8)`（UTC: `2026-12-13T06:26:20Z`），严格晚于预注册锁定（`strict_temporal_order_verified=True`）。
- **严格数据分层**:
  1. **开发数据（DEVELOPMENT_DATA_ONLY）**: `2025-12-13 .. 2026-12-13`（含此前已开启的 Phase 4 25% 留出集，**永久降级**为开发集，绝不复用为未触碰样本外测试）。
  2. **未见历史样本外（UNSEEN_PRE_PERIOD_OOT_2025H2）**: `2025-06-13 .. 2025-12-12`（183 天，BTC/ETH/SOL 各 `4392` 根 OKX 1h 永续与现货 K 线全部 `PASS` + 官方 Binance 公开 `549` 条 8h 资金费率，与开发集 **0 重叠**）。明确声明：这是历史前序未见期的**一次性跨期泛化检验**，不能替代未来实时前瞻样本验证。
  3. **实时前瞻验证（PROSPECTIVE_FORWARD_VALIDATION）**: 持续写入不可变 `paper_ledger.db` 与 `microstructure_stream.db`，规定未满 30 笔独立前瞻结算样本绝不进入晋升评审。

## 2. 14 项微观结构挑战策略（A–N）数据可得性与综合实证结果

严格遵循零伪造铁律：历史 L2 盘口与历史强平明细不可回补，因此 **C、G、H** 明确标记为 `BLOCKED_HISTORICAL_REQUIRES_PROSPECTIVE_COLLECTION`（零历史伪造），已部署实时 SQLite 采集器进入前瞻研究；**A、B、D、E、M** 仅在真实历史覆盖窗口（30d/60d/26条官方美联储公告）内测试且明确标注样本量局限；**F、I、J、K、L、N** 在 365 天开发集与 183 天未见 2025H2 OOT 上完成全套冻结参数一次性验证。

| ID | 挑战策略 | 历史状态 | 开发集笔数 | 开发集毛利 (USDT) | 开发集净利 (USDT) | 开发集夏普 | 开发集 BH-FDR q | 开发集 DSR | 未见 2025H2 笔数 | 未见 2025H2 毛利 (USDT) | 未见 2025H2 净利 (USDT) | 未见 2025H2 夏普 | 未见 2025H2 q / DSR | 参数邻域正收益占比 | 最终结论 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **A** | 空头挤压识别与延续 (`CHAL_A_SHORT_SQUEEZE_CONT`) | `TESTABLE_LIMITED_HISTORY_DEV_ONLY` | 15 | +1025.1 | +614.6 | +1.45 | 1.000 | 0.149 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 50% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **B** | 空头挤压衰竭与反转 (`CHAL_B_SHORT_SQUEEZE_EXHAUST`) | `TESTABLE_LIMITED_HISTORY_DEV_ONLY` | 0 | +0.0 | +0.0 | +0.00 | 1.000 | 0.000 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 0% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **C** | 多头强平瀑布衰竭反转 (`CHAL_C_LONG_LIQ_CASCADE_EXHAUST`) | `BLOCKED`（前瞻采集中） | — | — | — | — | — | — | — | — | — | — | — | — | `BLOCKED_HISTORICAL_PROSPECTIVE_COLLECTION_ACTIVE` |
| **D** | 现货/永续累积成交量差(CVD)背离 (`CHAL_D_SPOT_PERP_CVD_DIV`) | `TESTABLE_LIMITED_HISTORY_DEV_ONLY` | 87 | +1124.7 | -854.7 | -1.07 | 1.000 | 0.028 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 25% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **E** | 价格与持仓量(OI)背离 (`CHAL_E_PRICE_OI_DIVERGENCE`) | `TESTABLE_LIMITED_HISTORY_DEV_ONLY` | 42 | -2340.6 | -3370.1 | -4.52 | 1.000 | 0.000 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 25% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **F** | 资金费率与基差错位 (`CHAL_F_FUNDING_BASIS_DISLOC`) | `TESTABLE_FULL_DEV_AND_UNSEEN_OOT` | 145 | -4323.9 | -7281.5 | -1.56 | 1.000 | 0.002 | 77 | -4180.4 | -5845.0 | -2.47 | 0.959 / 0.014 | 20% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **G** | 盘口深度失衡持续性 (`CHAL_G_OB_IMBALANCE_PERSIST`) | `BLOCKED`（前瞻采集中） | — | — | — | — | — | — | — | — | — | — | — | — | `BLOCKED_HISTORICAL_PROSPECTIVE_COLLECTION_ACTIVE` |
| **H** | 流动性挂单墙吸收与撤单检测 (`CHAL_H_LIQ_WALL_ABSORB_CANCEL`) | `BLOCKED`（前瞻采集中） | — | — | — | — | — | — | — | — | — | — | — | — | `BLOCKED_HISTORICAL_PROSPECTIVE_COLLECTION_ACTIVE` |
| **I** | 突破与回踩确认 (`CHAL_I_BREAKOUT_RETEST`) | `TESTABLE_FULL_DEV_AND_UNSEEN_OOT` | 365 | +11214.5 | +2718.2 | +0.43 | 1.000 | 0.143 | 214 | +2525.9 | -2556.4 | -0.58 | 0.959 / 0.150 | 100% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **J** | 假突破与阻力位拒绝 (`CHAL_J_FAILED_BREAKOUT_REJECT`) | `TESTABLE_FULL_DEV_AND_UNSEEN_OOT` | 570 | -4727.6 | -15412.3 | -2.77 | 1.000 | 0.000 | 304 | +879.7 | -5471.0 | -1.47 | 0.959 / 0.050 | 0% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **K** | 滚动VWAP均值回归（震荡状态过滤） (`CHAL_K_VWAP_MEAN_REVERSION`) | `TESTABLE_FULL_DEV_AND_UNSEEN_OOT` | 172 | -3452.0 | -6927.7 | -2.53 | 1.000 | 0.000 | 72 | -458.0 | -1996.7 | -1.51 | 0.959 / 0.039 | 0% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **L** | 周末低流动性与波动率状态策略 (`CHAL_L_WEEKEND_LIQ_VOL_REGIME`) | `TESTABLE_FULL_DEV_AND_UNSEEN_OOT` | 53 | -3130.2 | -4373.0 | -1.64 | 1.000 | 0.000 | 23 | -1071.5 | -1607.5 | -1.88 | 0.959 / 0.011 | 0% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **M** | 精确时间戳宏观事件反应策略 (`CHAL_M_MACRO_EVENT_REACTION`) | `TESTABLE_LIMITED_HISTORY_DEV_ONLY` | 18 | +2953.6 | +2447.0 | +1.55 | 1.000 | 0.232 | BLOCKED | BLOCKED | BLOCKED | BLOCKED | BLOCKED | 80% | `REJECTED_PROFITABILITY_NOT_PROVEN` |
| **N** | 多周期状态条件化集成策略 (`CHAL_N_MTF_REGIME_ENSEMBLE`) | `TESTABLE_FULL_DEV_AND_UNSEEN_OOT` | 392 | -4222.4 | -11149.7 | -1.99 | 1.000 | 0.000 | 191 | -3342.2 | -7452.5 | -2.35 | 0.959 / 0.013 | 0% | `REJECTED_PROFITABILITY_NOT_PROVEN` |

### 2.1 多重检验控制与“假阳性坍塌”核心发现

- **White's Reality Check（开发集 6 个全周期挑战者联合循环块自助法，2000 次抽样含有限样本连续性校正）**: 最优表现策略 `CHAL_I_BREAKOUT_RETEST`，联合检验 `p_WRC = 0.8071`（远高于 0.05 显著性门槛，无法拒绝零超额收益原假设）。
- **White's Reality Check（未见 2025H2 OOT 6 个全周期挑战者）**: `p_WRC = 1.0000`，最优策略日均收益仍为负值（`-0.000177`）。
- **样本外坍塌验证**：开发集上唯一净利为正的全周期策略 `CHAL_I_BREAKOUT_RETEST`（严格修正为真实突破位回踩后，开发集毛利 `+11214.5` / 净利 `+2718.2 USDT`，夏普 `+0.43`，365 笔）不仅未能通过开发集 BH-FDR（`q=1.000`）、同质 DSR（`0.143`）与 WRC（`p=0.807`），更在一次性未见 2025H2 OOT 上反转为 **`-2556.4 USDT`（夏普 `-0.58`，214 笔，DSR `0.150`）**。
- **有限历史样本谨慎披露**：`CHAL_A`（60 天 15 笔，净利 `+614.6`，BH-FDR `q=1.000`）与 `CHAL_M`（严格对齐至美联储公告后首根确认 K 线，18 笔，净利 `+2447.0`，BH-FDR `q=1.000`，DSR `0.232`）均受限于极小样本、未通过多重检验且无未见期验证；`CHAL_B` 在 60 天内严格四重条件触发 `0` 次（如实披露，未事后放宽预注册参数）。
- **通过全部历史稳健性与多重检验门槛的策略数**: **`0 / 14`**，总体结论严格维持 **`PROFITABILITY_NOT_PROVEN`**。

## 3. 五大基准策略对比（开发集 365 天 vs 未见 2025H2 OOT 183 天）

| 基准策略 | 开发集净利 (USDT) | 开发集夏普 | 开发集最大回撤 | 未见 2025H2 净利 (USDT) | 未见 2025H2 夏普 | 未见 2025H2 最大回撤 |
|---|---:|---:|---:|---:|---:|---:|
| `BL1_BUY_AND_HOLD_EW` (Equal-Weight Spot Buy & Hold (BTC/ETH/SOL)) | -26054.95 | -1.059 | 61.11% | -1951.05 | +0.164 | 42.34% |
| `BL2_CASH_NO_ACTION` (Cash / NO_ACTION) | +0.00 | +0.000 | 0.00% | +0.00 | +0.000 | 0.00% |
| `BL3_SIMPLE_MOMENTUM` (BL3_SIMPLE_MOMENTUM) | -5066.85 | -0.516 | 22.09% | -4809.81 | -1.106 | 16.39% |
| `BL4_SIMPLE_MEAN_REVERSION` (BL4_SIMPLE_MEAN_REVERSION) | -13046.27 | -1.931 | 30.45% | -16248.67 | -4.885 | 32.94% |
| `BL5_MARKET_IMPLIED_NAIVE_DRIFT` (BL5_MARKET_IMPLIED_NAIVE_DRIFT) | +3312.62 | +0.487 | 13.47% | +713.84 | +0.246 | 9.07% |

## 4. 成本敏感性分析（全周期挑战策略，开发集）

| 策略 | 0.5x 摩擦净利 | 1.0x 吃单净利 | 1.5x 摩擦净利 | 2.0x 摩擦净利 | Maker(2bps)+半价差净利 |
|---|---:|---:|---:|---:|---:|
| `CHAL_F_FUNDING_BASIS_DISLOC` | -5963.8 | -7281.5 | -8660.8 | -10323.9 | -6055.8 |
| `CHAL_I_BREAKOUT_RETEST` | +6728.4 | +2718.2 | -1681.8 | -5231.8 | +6326.1 |
| `CHAL_J_FAILED_BREAKOUT_REJECT` | -11065.4 | -15412.3 | -20012.1 | -23898.6 | -11508.2 |
| `CHAL_K_VWAP_MEAN_REVERSION` | -5318.6 | -6927.7 | -8832.5 | -10251.6 | -5416.0 |
| `CHAL_L_WEEKEND_LIQ_VOL_REGIME` | -3836.6 | -4373.0 | -5247.6 | -5771.9 | -3842.6 |
| `CHAL_N_MTF_REGIME_ENSEMBLE` | -7599.8 | -11149.7 | -14781.0 | -17857.2 | -7951.9 |

## 5. 执行、止损止盈、K线内撮合顺序与仓位稳健性研究（严格 1x 杠杆）

- **K 线内保守 vs 乐观顺序幻觉审计**: 在完全相同的 V1 12h 信号上，将同根 K 线同时触及止损与止盈的判定由保守顺序（先止损）改为乐观顺序（先止盈），即凭空制造 **`+845.22 USDT`** 虚假利润（涉及 `4` 次同柱冲突）。本模拟器全链路强制保守顺序、跳空止损按 `[low, high]` 内真实成交价执行（越界成交数 `out_of_bar_range_fills=0`）、止损施加 `1.5x` 滑点乘数、8h 资金费率按开盘价估值。

### 5.1 退出机制对比（V1 12h WF 信号流，1x 永续；`TIME_EXIT_ONLY_*` 为无隐藏止损的纯时间退出）

| 退出策略 | 交易笔数 | 净利 (USDT) | 夏普 | 最大回撤 | 止盈先于止损命中率 | 部分止盈次数 | 均持仓 (h) | 总成本 (USDT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FIXED_SL_1.5PCT_TP_2.5PCT` | 650 | -12421.37 | -2.885 | 26.65% | 30.9% | 0 | 8.6 | 12476.9 |
| `FIXED_SL_2.5PCT_TP_4.0PCT` | 335 | -5569.74 | -1.089 | 14.67% | 30.7% | 0 | 18.7 | 6860.2 |
| `ATR_SL_1.0x_TP_2.0x` | 925 | -15492.50 | -4.254 | 31.48% | 32.3% | 0 | 5.7 | 16643.1 |
| `ATR_SL_1.5x_TP_2.5x` | 729 | -13219.72 | -3.277 | 27.47% | 33.2% | 0 | 7.4 | 13534.7 |
| `ATR_SL_2.0x_TP_3.0x` | 464 | -9374.11 | -1.939 | 21.40% | 37.5% | 0 | 12.8 | 8876.4 |
| `TRAILING_STOP_1.5x_ATR_H24` | 790 | -13592.26 | -3.462 | 27.82% | 0.0% | 0 | 7.0 | 15061.1 |
| `TIME_EXIT_ONLY_4H` | 1192 | -15818.81 | -4.205 | 33.52% | N/A | 0 | 4.0 | 20927.6 |
| `TIME_EXIT_ONLY_12H` | 477 | -6052.51 | -1.282 | 17.35% | N/A | 0 | 12.0 | 9157.6 |
| `TIME_EXIT_ONLY_24H` | 265 | -4213.41 | -0.803 | 13.31% | N/A | 0 | 24.0 | 5206.9 |
| `TIME_EXIT_ONLY_48H` | 148 | -3782.42 | -0.642 | 14.21% | N/A | 0 | 48.0 | 2790.7 |
| `PARTIAL_TP_50PCT_AT_1ATR_PLUS_BE` | 757 | -11044.70 | -3.280 | 22.52% | 25.4% | 442 | 7.3 | 14608.4 |

### 5.2 交易弃权（EV 阈值 + 波动率状态过滤）与风控仓位对比（1x 永续）

| 策略 / 仓位规则 | 交易笔数 | 净利 (USDT) | 夏普 | 最大回撤 | 总成本 (USDT) |
|---|---:|---:|---:|---:|---:|
| `ABSTAIN_MIN_EV_10BPS` | 729 | -13219.72 | -3.277 | 27.47% | 13534.7 |
| `ABSTAIN_MIN_EV_20BPS` | 584 | -9809.28 | -2.608 | 19.99% | 11484.9 |
| `ABSTAIN_MIN_EV_40BPS` | 331 | -5896.19 | -2.171 | 13.04% | 7000.8 |
| `ABSTAIN_MIN_EV_60BPS` | 172 | -5802.67 | -2.565 | 13.32% | 3825.7 |
| `ABSTAIN_MIN_EV_20BPS_PLUS_NO_STRESS_VOL_P92` | 511 | -5743.57 | -1.630 | 13.79% | 10201.2 |
| `ABSTAIN_MIN_EV_20BPS_PLUS_NO_HIGH_STRESS_VOL_P80` | 450 | -6476.26 | -2.008 | 14.23% | 8651.4 |
| `SIZE_FIXED_NOTIONAL_30PCT` | 729 | -13219.72 | -3.277 | 27.47% | 13534.7 |
| `SIZE_RISK_BASED_0.5PCT_PER_TRADE` | 729 | -12001.60 | -3.071 | 25.33% | 13224.1 |
| `SIZE_RISK_BASED_0.25PCT_PER_TRADE` | 729 | -9409.26 | -3.345 | 20.41% | 10361.9 |
| `SIZE_INVERSE_VOL_12PCT_TARGET` | 729 | -4854.68 | -3.598 | 10.83% | 4926.7 |

- **执行退出核心结论（基于真实无越界撮合）**：提高 EV 与波动率弃权门槛（`ABSTAIN_MIN_EV_20BPS_PLUS_NO_HIGH_STRESS_VOL_P80`）将交易笔数由 `729` 压降至 `450`、最大回撤由 `27.47%` 压降至 `14.23%`、净亏损由 `-13219.72` 缩减至 `-6476.26 USDT`；50% 分批止盈+保本止损（修复跳空与同柱顺次平仓后）净利为 `-11044.70 USDT`；逆波动率仓位（12% 目标年化波动）将最大回撤压缩至 `10.83%`（净利 `-4854.68 USDT`）。然而**没有任何退出或仓位工程能把负期望信号转化为正 Alpha**——风控只能减损控回撤，绝不能替代真实预测优势。

## 6. 外部市场情报四时间戳审计、配对消融与 Gemini 运行时核验

- **四时间戳审计（observation / event / publication / ingestion）**: 审计全部 `162` 条去重情报与 `2545` 行滞后安全宏观面板（前序 Phase 2 采集时间 `2026-12-13T04:53:21Z`），发布时间晚于采集时间异常为 **`0`**，宏观面板单调滞后状态 **`PASS`**；并明确标注 `defillama_hacks` 为 `DATE_ONLY_NON_INTRADAY`（日级零点时间戳，不参与日内事件回测）。
- **配对净化走步外消融（M0 纯市场数据 vs M1 市场+滞后安全宏观/ETF特征，9 组 BTC/ETH/SOL × 4h/12h/24h）**:
  - 显著提升 Brier 组数（`p <= 0.05`）: **`0 / 9`**
  - 平均 ΔAUC (`M1 - M0`): **`+0.00011`**
  - 平均 ΔBrier (`M1 - M0`，负值为改进): **`+0.00176`**（加入外部宏观特征反而轻微恶化样本外校准误差）
  - 结论: **`NO_CONSISTENT_INCREMENTAL_PREDICTIVE_VALUE_PROVEN`**

| 币种 | 周期 | OOS 样本 | M0 AUC | M1 AUC | ΔAUC | M0 Brier | M1 Brier | ΔBrier (负优) | 块自助法 p 值 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC | 4h | 5248 | 0.5083 | 0.5039 | -0.0045 | 0.25077 | 0.25209 | +0.00132 | 0.8716 |
| BTC | 12h | 5235 | 0.5025 | 0.5085 | +0.0060 | 0.25156 | 0.25301 | +0.00145 | 0.7661 |
| BTC | 24h | 5216 | 0.5079 | 0.4956 | -0.0123 | 0.25117 | 0.25784 | +0.00667 | 0.9660 |
| ETH | 4h | 5248 | 0.5151 | 0.5224 | +0.0073 | 0.25143 | 0.25058 | -0.00085 | 0.0979 |
| ETH | 12h | 5235 | 0.5039 | 0.5091 | +0.0052 | 0.25228 | 0.25242 | +0.00013 | 0.5617 |
| ETH | 24h | 5216 | 0.5032 | 0.5115 | +0.0084 | 0.25426 | 0.25566 | +0.00140 | 0.6402 |
| SOL | 4h | 5248 | 0.5079 | 0.5075 | -0.0004 | 0.25089 | 0.25076 | -0.00013 | 0.3943 |
| SOL | 12h | 5235 | 0.5023 | 0.4958 | -0.0065 | 0.25101 | 0.25348 | +0.00247 | 0.8951 |
| SOL | 24h | 5216 | 0.4979 | 0.4955 | -0.0023 | 0.25233 | 0.25574 | +0.00341 | 0.9051 |

- **官方 Gemini 运行时核验**: 合约代码检查全部通过（`all_contract_checks_pass=True`：官方 `generativelanguage.googleapis.com` 端点、`x-goog-api-key` 请求头传参、无 URL 密钥泄露、严格 JSON 响应与防价格编造护栏）。当前环境未配置 `GEMINI_API_KEY`，如实保留确定性回退状态 **`FALLBACK_DETERMINISTIC_CREDENTIAL_MISSING`**，未伪造任何在线 API 成功响应。
