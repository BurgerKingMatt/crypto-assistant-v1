# CRYPTO_ASSISTANT_V1 独立加密货币量化研究系统最终总报告

> **强制安全契约（MANDATORY SAFETY CONTRACT — 全链路代码、配置、测试与清单硬锁定）**
> ```text
> REAL_MONEY=NO
> AUTO_TRADING=NO
> EXECUTION_AUTHORIZED=false
> execution_authorized=false
> PROMOTION=false
> PROFITABILITY_NOT_PROVEN
> OPERATION_MODE=PAPER_RESEARCH_ONLY
> ```
>
> **报告生成时间**：`2026-12-13 14:05:00 CST (UTC+8)` / `2026-12-13T06:05:00Z`
> **工作区路径（严格隔离）**：`/Users/mattli/Library/Mobile Documents/com~apple~CloudDocs/Assistant-Projects/Crypto`
> **专项盈利研究报告**：[CRYPTO_ASSISTANT_V1_PROFITABILITY_REPORT_ZH.md](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/CRYPTO_ASSISTANT_V1_PROFITABILITY_REPORT_ZH.md)
> **机器可读裁决文件**：[CRYPTO_ASSISTANT_V1_VERDICTS.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/CRYPTO_ASSISTANT_V1_VERDICTS.json)
> **SHA-256 证据清单**：[evidence_manifest.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/manifests/evidence_manifest.json)

---

## 1. 执行摘要：已完成实现 vs 受限 / 未配置 / 未证实事项明确区分

为确保绝对诚实透明，下表严格区分**已完成并经独立复审验证的工作**与**受外部凭据/客观时间/负样本外表现限制的未证实或受限事项**：

| 分类 | 项目明细 | 当前真实状态与客观证据 |
|---|---|---|
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 0 项目隔离、安全契约、Python 3.12 环境、配置与 SHA-256 证据清单 | 严格隔离于 `Crypto/` 目录，零接触 A 股 Original/V1/V2/C7、Football、Basketball；32/32 单元测试通过；公开接口白名单+禁止交易环境变量硬校验通过。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 1 公开行情采集与多所独立校验 | OKX 主源 2,125 次公开调用 + Binance (18/18) + Bybit (12/12) 独立校验；36/36 OHLCV 表与 6/6 实时盘口全部 `PASS`；100% 365 天 8h 资金费率（OKX+Binance 补齐）；真实期权 IV（BTC/ETH/SOL 全覆盖）与真实强平单；零伪造热力图/历史盘口。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 2 外部宏观与市场情报管道 | 32/32 公开请求成功：11 条 FRED 宏观序列（显式月度发布滞后 35–46 天及 H.15 次工作日 22:00 UTC）、13 条 Yahoo 跨资产/半导体/BTC&ETH 现货 ETF 序列、162 条去重带时间戳新闻/黑客事件（严格区分新旧消息，过滤 103 条过期旧闻）。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 3 八类独立量化模型与单调概率校准 | 覆盖 15m/1h/4h/8h/12h/24h 六个周期、BTC/ETH/SOL 三币种、8 个独立模型家族；经独立审计修复 15m 跨周期对齐泄露后全 59 个特征零泄露验证通过；45/45 单调 Platt 校准器斜率非负；保存 9 个 `.joblib` 模型工件。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 4 非重叠 Walk-Forward + 绝对未触碰 25% 留出集回测与 200 USDT/天假设验证 | 0%..75% 清洗隔离滚动前推与 75%+purge..100% 绝对未触碰留出集零重叠；含 OKX VIP0 费率、100% 资金费率、动态点差、平方根滑点、流动性上限、1 根延迟与合约张数梯度强平；完整评估 6 档本金 × 现货/永续 1x–5x 及 10x/20x 风险压测。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 5 不可篡改前瞻模拟账本与实盘前瞻周期 | SQLite 4 重 `BEFORE UPDATE/DELETE` 触发器 + `PRAGMA foreign_keys=ON` + SHA-256 哈希链 + 逐行 JSONL 校验；已完成 2 轮实时运行，共冻结 **18 条**前瞻预测，并按严格 1m 确认 K 线窗口完成 **3 条**已到期 `15m` 预测的三所交叉核验结算（价差 `0.00–1.14 bps`，账本完整性 `PASS`）。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 6 中文 Telegram 证据闸门通知与日报汇总 | 完整实现中文标准格式、每周期双 OOS 闸门、NaN/Bool 防绕过与账本完整性联动；实测评估 9 条信号、拦截 9 条（0 条误报）、输出标准中文模拟日报与脱敏 Dry-Run Outbox。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 7 严格隔离的网络安全 RWA（CRWD/PANW/OKTA/NET）与独立 SOXL 研究模块 | 实时独立核验 OKX 确实挂牌了全部 5 个合约（`CRWD/PANW/OKTA/NET/SOXL-USDT-SWAP` 及 `USD_UM_XPERP`），实测周日休市偏离与 30 天 DST 对齐同时收盘基差 vs 完整周末休市漂移，且经代码/模型静态验证与核心 BTC/ETH/SOL 训练数据 **100% 隔离**。 |
| **已完成并验证通过（IMPLEMENTED_AND_VERIFIED）** | Phase 8 独立新上下文 Gemini 双轮审计与闭环修复 | 两名第一轮独立审计员发现 4 项 `BLOCKING` + 16 项 `MAJOR` 缺陷 -> 全部修复并补齐回归测试 -> 两名全新上下文第二轮复审员（A2、B2）独立复算全部数据，双双给出 **`SUPPORTS_CLOSURE`**（0 项 `BLOCKING` 残留）。 |
| **外部凭据未配置（UNCONFIGURED_EXTERNAL）** | Telegram 真实在线推送 | 环境中未提供 `TELEGRAM_BOT_TOKEN` 与 `TELEGRAM_CHAT_ID`，故自动运行于安全 `DRY_RUN_OUTBOX` 模式（[outbox.jsonl](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/notifications/outbox.jsonl)）。配置 `.env` 后即可直连推送，且仍受 OOS 证据闸门严格约束。 |
| **外部凭据未配置（UNCONFIGURED_EXTERNAL）** | Phase 2 在线 Gemini REST API 实时研判 | 环境中未提供 `GEMINI_API_KEY`，Phase 2 情报解读自动降级为透明的确定性证据聚合回退（`gemini_deterministic_evidence_fallback`），接口已按 `x-goog-api-key` 请求头就绪（Phase 8 审计全程使用独立全新上下文 Gemini 子代理完成）。 |
| **尚未证实 / 明确否定（NOT_PROVEN / REJECTED）** | **日均 200 USDT 净收益盈利能力** | **明确裁定 `PROFITABILITY_NOT_PROVEN`**：全部回测策略均为 `REJECTED_OOS`；前瞻模拟账本目前仅累计 3 条已到期 `NO_ACTION` 核验（0 笔可操作前瞻交易），远不足以支撑任何盈利声明或实盘晋升（`PROMOTION=false`）。 |
| **客观外部限制（API_RETENTION_LIMIT）** | OKX 公开历史衍生品深度限制 | OKX 公开 API 仅保留约 60 天 1h 持仓量/永续主动买卖量及 30 天现货主动买卖量（均已诚实留空 `NaN` 不做伪造填充）；资金费率 95 天以前缺口已通过公开 Binance Futures 8h 资金费率补齐并标注来源与重叠期偏差。 |

---

## 2. 分阶段实施成果与核心实证数据

### Phase 0 — 项目隔离与可复现工程体系
- **核心文件**：[safety.py](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/src/crypto_assistant_v1/safety.py)、[config.py](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/src/crypto_assistant_v1/config.py)、[manifest.py](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/src/crypto_assistant_v1/manifest.py)、[safety_contract.yaml](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/configs/safety_contract.yaml)、[ARCHITECTURE.md](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/docs/ARCHITECTURE.md)。
- **安全护栏**：`assert_safety_contract()` 强制失闭（YAML 缺失即报错），检查大小写 `EXECUTION_AUTHORIZED` / `execution_authorized`、`PROFITABILITY_STATUS` 及全部 7 个禁止交易环境变量（`OKX/BINANCE/BYBIT` API 密钥）；`assert_public_endpoint()` 实施路径规范化 + 公开市场数据前缀白名单 + 私有交易接口黑名单双重拦截；`assert_workspace_path()` 阻止越界读写任何兄弟项目。

### Phase 1 — 公开市场数据基础设施（OKX 主源 + Binance/Bybit 独立校验）
数据报告：[quality_report.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/data/core/quality_report.json)、[okx_instrument_specs.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/data/core/specs/okx_instrument_specs.json)。
- **OHLCV 完整度**：BTC/ETH/SOL 现货+永续 × 6 周期（`1m, 5m, 15m, 1h, 4h, 1d`）共 **36/36 张表 `PASS`**（0 缺失跳档、0 未来/未收盘柱、0 OHLC 矛盾、0 NaN）。
- **多所独立校验**：
  - **BTC**：OKX 现货 `$48,003.65` vs Binance 差 **`2.43 bps`**；OKX 永续 `$47,980.15` vs Bybit 差 **`4.21 bps`**；1h 历史 499 根重叠验证通过。
  - **ETH**：OKX 现货 `$1,474.76` vs Binance 差 **`1.22 bps`**；OKX 永续 `$1,474.01` vs Bybit 差 **`1.29 bps`**。
  - **SOL**：OKX 现货 `$57.845` vs Binance 差 **`0.00 bps`**；OKX 永续 `$57.815` vs Bybit 差 **`1.73 bps`**。
- **盘口、衍生品与波动率**：
  - 实时 50 档盘口快照（已乘真实合约面值 `ctVal`：`BTC 0.01 / ETH 0.1 / SOL 1.0`）：BTC 永续前 20 档买/卖深度 `$452.4k / $133.8k`（不平衡度 `+0.544`）、ETH `$69.9k / $742.5k`（`-0.828`）、SOL `$2.07M / $2.34M`（`-0.061`）。**绝不伪造历史盘口**。
  - 真实资金费率：3 币种均覆盖完整 365 天 1,096 条 8h 记录（OKX 287–288 条 + Binance 预补 808–809 条）。
  - 真实期权隐含波动率（IV）与历史波动率（HV）：BTC 30d RV `81.5%` / ATM IV `58.6%`（1,706 个期权合约）；ETH 30d RV `86.3%` / ATM IV `59.8%`（1,308 个合约）；SOL 30d RV `89.6%` / ATM IV `76.8%`（134 个合约）。
  - 真实已成交强平记录：BTC 400 条、ETH 400 条、SOL 219 条。**绝不伪造强平热力图**。

### Phase 2 — 外部市场情报与防前视滞后面板
数据报告：[intelligence_report.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/data/intelligence/intelligence_report.json)、[events_deduped.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/data/intelligence/events_deduped.json)。
- **32/32 公开接口全部成功**：11 条 FRED 序列（CPI/PPI/失业率/非农/联邦基金利率均加 35–46 天保守发布滞后；DGS10/DGS2/DTWEXBGS/NASDAQ100/SP500/VIXCLS 全部按 `BDay(lag) + 22:00 UTC` 对齐，0 条周末泄露）+ 13 条 Yahoo 跨资产/半导体/现货 ETF 序列（`^NDX, QQQ, ^SOX, SOXX, SMH, ^VIX, DX-Y.NYB[22:30 UTC], ^TNX, IBIT, FBTC, GBTC, ETHA, FETH`）构建 `2,545` 行防泄露宏观面板。
- **事件去重与新旧分级**：采集 171 条原始事件（Fed、BLS、SEC、CoinDesk、Cointelegraph、The Block、DeFiLlama Hacks），剔除 9 条重复并输出 162 条唯一记录（0 条未来/无效时间戳，59 条近期新消息参与研判，103 条过期旧闻自动排除）。
- **当期外部综合研判**：**`利空`**（得分 `-0.4241`，引用真实近期 DeFi/Solana Hylo 安全攻击事件、NDX 5 日 `-2.17%`、DXY `+0.58%`、IBIT `-4.61%`，绝不编造价格且不替代量化模型）。

### Phase 3 & Phase 4 — 8 类独立量化模型与样本外盈利能力研究
完整定量细节见 [CRYPTO_ASSISTANT_V1_PROFITABILITY_REPORT_ZH.md](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/CRYPTO_ASSISTANT_V1_PROFITABILITY_REPORT_ZH.md)。
- 完整实现并独立评估全部 8 类模型家族：`momentum_trend`、`mean_reversion`、`breakout_retest`、`orderflow_liquidity`、`volatility_regime`、`funding_basis_oi`、`gradient_boosted_ml`、`calibrated_ensemble`。
- 同时预测方向、收益分位数（q10/q50/q90）、上下触碰概率（校准后 OOS ECE 全部 `< 0.06`）、先止盈于止损概率（保守盘中平局判先止损）、扣费后期望收益 EV 与有利/不利偏移（MFE/MAE），输出 `LONG / SHORT / NO_ACTION`。
- **样本外结果**：`0%..75%` Walk-Forward OOS 与 `75%+purge..100%` 绝对未触碰留出集上，所有现货 1x 与永续 1x–5x 组合均录得负净收益（最好 WF Sharpe `-0.911`，未触碰留出集 Sharpe `-2.67` 至 `-4.86`），**全部策略 `REJECTED_OOS`**，日均 200 USDT 目标在当前系统下**未获证实**。

### Phase 5 — 连续前瞻模拟账本（独立于历史回测）
账本文件：[paper_ledger.db](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/paper/paper_ledger.db)、[prospective_predictions.jsonl](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/paper/prospective_predictions.jsonl)、[prospective_outcomes.jsonl](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/paper/prospective_outcomes.jsonl)。
- **实盘前瞻记录**：
  - 第 1 轮（`2026-12-13 13:23:41–43 CST`）：冻结 9 条前瞻预测（BTC/ETH/SOL × `15m/4h/12h`），同步记录 OKX/Binance/Bybit 三所实时基准价与模型 SHA-256。
  - 第 2 轮（`2026-12-13 13:55:44–46 CST`）：按严格 `[05:24:00Z..05:38:42Z]` 确认 `1m` K 线窗口结算第 1 轮已到期的 3 条 `15m` 预测（BTC `$48,440.90` vs Binance/Bybit `$48,439.90` 差 `0.21 bps`；ETH `$1,486.64` 差 `1.14 bps`；SOL `$58.22` 差 `0.00 bps`；方向命中 `2/3 = 66.7%`，均为 `NO_ACTION` 故模拟 PnL `+0.00 USDT`），并冻结第 2 轮 9 条基于修复后 Round-2 模型的最新预测（累计 18 条冻结、3 条已核验、15 条待到期）。
- **不可篡改验证**：SQLite 4 个触发器禁止 `UPDATE/DELETE`，22 字段列-JSON 一致性 + 逐行 JSONL 哈希链核验 **`PASS`**。

### Phase 6 — 中文 Telegram 通知与严格证据闸门
报告与输出：[phase6_notification_report.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/notifications/phase6_notification_report.json)、[outbox.jsonl](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/notifications/outbox.jsonl)。
- 严格按每周期独立校验 WF + 未触碰留出集双 OOS 闸门（`{"4h": false, "12h": false, "24h": false}`，`15m` 默认 `false`）、账本完整性 `PASS`、NaN/Bool 防绕过、ECE 与扣费后 EV 门槛；本轮 9 条信号全部被闸门拦截（0 条误发可操作提醒），并生成包含明确免责标注（`非保证胜率`、`PAPER_RESEARCH_ONLY`）的中文标准消息与每日研究汇总。

### Phase 7 — 严格隔离的网络安全 RWA 与独立 SOXL 研究模块
数据报告：[phase7_rwa_report.json](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/artifacts/rwa/phase7_rwa_report.json)（完全存放于 `data/rwa/` 与 `artifacts/rwa/`，经静态与工件审计与 BTC/ETH/SOL 零混合）。
- **OKX 真实挂牌独立核验（`2026-12-13 12:58 CST` 扫描 SPOT 1,253 / SWAP 564 / FUTURES 299 / MARGIN 280）**：确认全部 5 个标的在 OKX 均有活跃挂牌合约：`CRWD-USDT-SWAP`（最高 20x）、`PANW-USDT-SWAP`（20x）、`OKTA-USDT-SWAP`（10x）、`NET-USDT-SWAP`（20x）及独立标的 `SOXL-USDT-SWAP`（50x，另有 4 个 `USD_UM_XPERP` 期货合约）。
- **真实周日休市偏离与 DST 对齐 30 天基差实证**（全部通过独立审计 B2 100% 复算验证）：

| 隔离分组 | 标的 | 美股周五收盘 (2026-12-11) | OKX 永续周日实时价 | 实时休市偏离 | 周日盘口点差 / 24h 成交额 | 30天美股同步收盘基差中位数 (n=20) | 30天完整周末/节假日休市漂移中位数 / P95 (n=335h) | 2年美股年化波动 / 最大回撤 / 周末最大跳空 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **网络安全 RWA** | **CRWD** | $231.40 | $232.83 | +61.8 bps | 7.3 bps / $47.8k | 13.02 bps | 77.23 / **487.27 bps** | 54.7% / 37.2% / -6.71% |
| **网络安全 RWA** | **PANW** | $439.82 | $444.50 | +106.4 bps | 8.3 bps / $408.4k | 8.88 bps | 139.33 / **336.58 bps** | 46.6% / 36.0% / +5.39% |
| **网络安全 RWA** | **OKTA** | $195.50 | $194.98 | -26.6 bps | 12.8 bps / $41.9k | 14.33 bps | 108.58 / **336.72 bps** | 62.2% / 50.6% / +7.77% |
| **网络安全 RWA** | **NET** | $309.43 | $315.62 | +200.1 bps | 14.0 bps / $92.8k | 11.65 bps | 131.21 / **424.83 bps** | 62.4% / 45.0% / +8.75% |
| **独立半导体3xETF** | **SOXL** | $33.73 | $34.68 | **+281.7 bps** | 2.9 bps / $93.38M | 19.00 bps | **410.99 / 1,357.12 bps** (max 38.08%) | **142.0% / 89.8% / -16.66%..+45.14%** |

- **风险洞察**：
  1. 网络安全四标的周日 OKX 资金费率冻结在 `0.00%`，流动性极薄（CRWD/OKTA/NET 24h 成交额不足 10 万美元），休市期间相对周五美股收盘偏离度较美股同步收盘基差放大 **6–16 倍**；且同期（2026-12-10）美国 CISA KEV 目录刚新增 `CVE-2026-0342`（Palo Alto PAN-OS 漏洞），印证安全事件与财报缺口风险（2 年内单日跳空 `>=5%` 出现 9–22 次）。
  2. **SOXL（严格单独分析）**存在严重的三倍日频再平衡复利损耗：过去 2 年（501 交易日）基础半导体指数 ETF `SOXX` 累涨 **`+84.70%`**（名义 3 倍为 `+254.11%`），而 `SOXL` 实际仅涨 **`+18.52%`**（路径依赖损耗高达 **`-235.59` 个百分点**），叠加密集的大幅隔夜/周末跳空（`>=5%` 跳空达 167 次），在 24/7 高杠杆永续合约上具有极高尾部基差与爆仓风险。

---

## 3. Phase 8 独立全新上下文 Gemini 审计与证据闭环记录

系统共执行**两轮**完全独立于开发上下文的只读 Gemini 审计（共 4 名全新上下文审计员覆盖全部 12 项审计维度）：

| 轮次 | 独立审计员 | 审计维度 | 审计报告文件 | 关键结论与修复闭环 |
|---|---|---|---|---|
| **Round 1** | 独立审计员 A (`f40c2f52`) | 维度 1–7（数据溯源、时间戳、前视泄露、校准、成本、强平、可复现） | [audit_round1_auditor_a.md](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/audits/audit_round1_auditor_a.md) | 识别 2 项 `BLOCKING`（15m 跨周期 `oi_1h/basis_1h` 对齐泄露、OKX 梯度保证金硬编码价格）及 10 项 `MAJOR` -> **全部修复并补齐回归测试**。 |
| **Round 1** | 独立审计员 B (`c6adf59d`) | 维度 8–12（账本、通知、跨项目隔离、安全密钥、盈利/RWA 真实性） | [audit_round1_auditor_b.md](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/audits/audit_round1_auditor_b.md) | 识别 2 项 `BLOCKING`（模拟结算 1m 窗口泄露/延迟价、RWA 周末/DST 基差口径）及 6 项 `MAJOR` -> **全部修复并重跑全链路**。 |
| **Round 2** | 独立复审员 A2 (`c6a529db`) | 维度 1–7 逐项复核 + 回归检查 | [audit_round2_auditor_a2.md](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/audits/audit_round2_auditor_a2.md) | **`SUPPORTS_CLOSURE`**：0 项 `BLOCKING`、0 项 `MAJOR`；维度 3（前视泄露）与维度 6（强平计算）获评 **`PASS`**。 |
| **Round 2** | 独立复审员 B2 (`895fd0f5`) | 维度 8–12 逐项复核 + 独立重算 | [audit_round2_auditor_b2.md](file:///Users/mattli/Library/Mobile%20Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/audits/audit_round2_auditor_b2.md) | **`SUPPORTS_CLOSURE`**：0 项 `BLOCKING`；维度 9/10/11/12 全部 **`PASS`**；发现 1 项面向长期守护进程的 `MAJOR` 预警（固定 180 根 1m 拉取长度截断未来 4h/12h 止损路径）及 4 项 `MINOR/INFO` -> **已在收口前全部修复并通过 32/32 测试与 22 字段账本校验**。 |

---

## 4. 运维指令与下一步研究建议（仅限模拟研究）

- **本地安全检查与全量测试**：`bash scripts/run_all_checks.sh`
- **持续运行前瞻模拟守护进程（仅限 PAPER_RESEARCH_ONLY）**：`.venv/bin/python -m crypto_assistant_v1.paper.daemon --cycles 96 --interval-seconds 900`
- **未来研究方向（暂不授权任何实盘）**：
  1. 探索 **Maker 挂单微观结构执行模型**（利用订单簿排队位置与成交概率建模，而非承担 `10–20 bps` 吃单成本）；
  2. 扩展 **低换手、非方向性或相对价值研究**（如资金费率期限结构/跨币种中性组合、极端情绪与期权隐含波动率曲面信号）；
  3. 持续积累 **至少 90–180 天、数百笔独立冻结并多所核验的前瞻模拟样本** 后，方具备重新评审统计盈利能力的证据基础。
