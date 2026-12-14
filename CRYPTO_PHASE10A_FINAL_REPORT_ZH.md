# CRYPTO_ASSISTANT_V1 Phase 10A 最终验收报告（定向运维可靠性与报告契约修复）

- **生成时间（北京时间）**: `2026-12-14 11:05:11 CST (UTC+8)` (`2026-12-14T03:05:11Z`)
- **Phase 10A 运维与报告修复总裁决**: **`PASS`**
- **强制安全与合规约束**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`
- **冻结模型与策略不变性**: `9/9` 个冻结 `.joblib` 模型 SHA-256 与基线 100% 一致；未重新训练任何模型，未放宽 Cohort G 的 180 秒 / 4 连续快照预注册门槛；未晋升 V1 做空策略，未停用 Cohort H。

---

## 总览裁决矩阵

| 工作流 | 裁决 | 核心实测证据 |
|---|---|---|
| 1. 外部情报定时刷新与新鲜度闸门 | **PASS** | 新增 `com.cryptoassistant.v1.intelligence`（1800s），实测 `32/32` 成功、`FRESH`（`24` 条新鲜验证 / `138` 条陈旧剔除）；失效时自动降级 `STALE`/`UNKNOWN`（实盘 `02:05Z` 已实测阻断旧 `利空` 复用） |
| 2. SOXL 与 RWA 严格隔离定时刷新 | **PASS** | 新增 `com.cryptoassistant.v1.rwa`（1800s），`5/5` 标的（SOXL/CRWD/PANW/OKTA/NET）+ 纳指/半导体上下文 + `30` 条新鲜验证情报（0 陈旧混入）；显式区分休市/盘前盘后/常规时段与非同步 T-1 基差；`soxl_profitability_validated=false` |
| 3. Cohort G 时序错配修复 | **PASS** | 修复前 `STALE_BOOK_SKIPPED = 504/1134`（`44.44%`），修复后 **`0/54`（`0.0%`）**；180s/4快照规则未放宽；`0` 次 429 限频，分离锁消除 `marketdata` 饥饿与负盘口年龄竞态 |
| 4. 概率报告契约 v2 与不可变历史注记 | **PASS** | 显式拆分 `p_up`/`p_down`/`probability_implied_direction`/`best_ev_side`/`best_side_probability`/`actionable_decision`，杜绝将 `calibrated_prob` 标为 `p_up`；原 `seq 1..9` 零改写，SHA-256 链式只追加注记账本 `PASS`（9 条历史覆层 + 7 条测试污染排除） |
| 5. 资金约束组合会计（重叠 vs 非重叠） | **PASS** | 原始重叠信号 `76` 笔（`33` 已结算）去重后仅 **`5` 笔独立信号**（重叠放大 `15.2x`）；全额堆叠需 `1x` 资金 `$440,000`，3 万 U 非重叠可执行组合已结算净收益 `$+204.93`（ROI `+0.683%`，MTM 最大回撤 `-1.119%`） |
| 6. 动态前瞻绩效汇总 | **PASS** | 随 `paper` 与 `watchdog` 周期自动刷新（精确 Gauss-Legendre OBF 求解加速至 `0.043s`）；V1 与 Phase 10 严格分表，`v1_short_strategy_promoted=false`，`cohort_h_disabled=false` |
| 7. 凭据安全与 LaunchAgent 对账 | **PASS** | `6/6` Crypto 专属 LaunchAgent 模板与已安装副本完全对账、0 密钥落盘、全部含 6 项安全环境变量；未复制其他项目凭据；Gemini 确定性回退与 Telegram `DRY_RUN_OUTBOX` 保持原样 |
| 8. 独立回归测试、运维取证与多轮独立审计 | **PASS** | 全量 pytest **`72 passed / 0 failed`**；三套账本完整性均 `PASS`；全部 6 个 `.err.log` 均 `0` 字节；历史 `ops_events.jsonl` 证实 **`0` 次真实交易所故障**；三轮独立新鲜上下文审计全部 `[BLOCKING]`/`[MAJOR]` 清零归档 |

---

## 1. 外部市场情报新鲜度修复

- **定时服务**: 新增独立 macOS LaunchAgent `com.cryptoassistant.v1.intelligence`（`StartInterval=1800s`，`RunAtLoad=true`，文件锁 `artifacts/phase9/ops/intelligence.lock`）。
- **最新实测采集**: `2026-12-14 10:44:26 CST (UTC+8)` (`2026-12-14T02:44:26Z`)，状态 **`FRESH`**，HTTP 请求 **`32/32` 全部成功**，新鲜验证事件 **`24` 条**，陈旧事件剔除 **`138` 条**，当前确定性情绪标签 **`利空`**。
- **分源新鲜度阈值与陈旧阻断**: 为加密媒体 RSS（6h 突发 / 12h 有效）、官方 SEC/Fed/BLS 源（24h / 168h）、安全事件库（24h / 72h）、Yahoo 日频（96h 观测 / 6h 抓取）、FRED 日频（144h / 6h）与月频（1560h / 24h）分别设置阈值，并记录 `published_at_utc` + `observed_at_utc`。
- **绝不复用陈旧标签实盘证明**: 在 `02:05:04Z`（新情报定时任务首次运行前），`paper/runner.py` 消费闸门检测到旧报告已超时 `76,008.8s`，在实盘预测中直接抑制旧 `利空` 标签并写入 `external_intel_label_zh = "STALE"`；`02:08:50Z` 新鲜采集完成后自动恢复 `FRESH`。
- **冻结策略契约不变**: `macro_panel_lag_safe.parquet` 的 88 列滞后安全结构与 `features/engineering.py` 100% 保持兼容，未改变任何冻结模型的输入特征或决策逻辑。

---

## 2. SOXL 与网络安全 RWA 严格隔离定时刷新（未验证研究结论）

- **定时服务**: 新增独立 LaunchAgent `com.cryptoassistant.v1.rwa`（`StartInterval=1800s`，文件锁 `artifacts/phase9/ops/rwa.lock`），覆盖 `SOXL` 及 `CRWD`、`PANW`、`OKTA`、`NET`。
- **最新实测采集**: `2026-12-14 10:40:32 CST (UTC+8)` (`2026-12-14T02:40:32Z`)，状态 **`OK`**，美股交易时段识别为 **`WEEKEND_CLOSED`**（`live_basis_reference_type = PRIOR_REGULAR_CLOSE_T_MINUS_1`，`live_basis_is_contemporaneous = false`），明确区分常规时段、盘前/盘后、隔夜休市、周末与美国法定节假日/提前休市日。

| 标的 | 分组 | OKX 永续最新价 | 标的美股前收盘价 (T-1) | 相对前收基差 (bps) | 资金费率 | 未平仓量 OI (USD) |
|---|---|---:|---:|---:|---:|---:|
| **SOXL** | 独立半导体 3x ETF | `34.57` | `33.73` | `249.04` | `0.0` | `$47,228,527` |
| **CRWD** | 网络安全 RWA | `233.11` | `231.4` | `73.9` | `0.0` | `$339,285` |
| **PANW** | 网络安全 RWA | `444.0` | `439.82` | `95.04` | `0.0` | `$724,621` |
| **OKTA** | 网络安全 RWA | `195.19` | `195.5` | `-15.86` | `0.0` | `$167,327` |
| **NET** | 网络安全 RWA | `312.24` | `309.43` | `90.81` | `0.0` | `$236,971` |

- **纳指与半导体宏观上下文**: `^NDX` `26312.8496` (`1.281%`), `QQQ` `640.57`, `^SOX` `9167.8398` (`4.24%`), `SOXX` `133.75`, `SMH` `427.03`, `^VIX` `23.25`, `^TNX` `4.883`。
- **独立外部情报**: 状态 **`FRESH`**，新鲜验证事件 **`30` 条**（`breaking_new=1`, `recent_new=29`），陈旧剔除 **`26` 条**，`latest_verified_events` 中 **0 条陈旧/未验证记录**。
- **隔离与诚实声明**: `tests/test_rwa_isolation.py` 已扩展至核心及 `phase9`/`phase10`/`phase10a` 全部量化模块（0 违规引用）；明确标注 **`soxl_profitability_validated = false`**（未验证研究观察，绝不宣称 SOXL 盈利能力已被证实）。

---

## 3. Cohort G 盘口时序错配修复

- **根因定位**: 此前 `marketdata`（300s 周期）与 Cohort G 预注册 `max_snapshot_age_seconds=180s` 存在约 40% 窗口错配，导致修复前 `STALE_BOOK_SKIPPED` 达 **`504/1134`（`44.44%`）**。
- **定向修复方案（零放宽 180s/4 快照规则）**:
  1. 在 `run_phase10_prospective_cohort_cycle` 内严格按 **先到期核验 -> 再同步盘口刷新 (`pre_freeze_hook`) -> 最后采集因果 `freeze_now_dt` 并执行 `<= now_iso` 上界查询** 顺序执行，彻底消除慢核验拖老盘口与负盘口年龄竞态。
  2. 拆分 `marketdata.lock`（全量周期 Step 2–5）与 `marketdata_orderbook.lock`（仅 Step 1 L2 盘口突发，全量周期有界等待 75s），避免同步突发饿死 300s `marketdata`，也避免同步突发被 75s OHLCV 拉取阻塞。
  3. 在 `orderbook_snapshots` 增加 SQLite `UNIQUE INDEX idx_ob_sym_exch_ts(symbol, exchange_ts_ms)` + `INSERT OR IGNORE`，并在新鲜度检查中强制最新 4 条快照相邻间隔 `<= 60_000 ms`。
- **实盘压测与修复效果**: 修复后 Cohort G 已累计 `54` 条预测，**`STALE_BOOK_SKIPPED = 0/54`（`0.0%`）**；最新同步突发实测（`02:51:59Z`）：在 `marketdata` 持全量锁并发期间，`lock_wait_seconds = 0.0s`，刷新后盘口年龄 **`2.34s`**，CPU 占用约 **`1.06%–2.63%`**，OKX `429` 限频错误 **`0` 次**，SQLite 重复快照 **`0` 条**；`02:51:59Z` 三标的 `15m` 冻结行全部对齐 `bar_close_utc = 2026-12-14T02:45:00Z` 且盘口年龄均为正值（BTC `4.2s`、ETH `3.2s`、SOL `3.2s`）。

---

## 4. 概率报告契约 v2 与不可变历史注记

- **显式六字段拆分 (`prob_contract_v2`)**: 每条新预测及兼容层输出均明确提供 `p_up`、`p_down`、`probability_implied_direction`、`best_ev_side`、`best_side_probability`、`actionable_decision`，并永久声明 `calibrated_prob` 是 `P(best_ev_side)` 而**绝非 `p_up`**；中文通知模板同步显式展示 `p_up`、`p_down`、`概率偏向` 与 `最高EV侧`。
- **零改写历史记录与只追加注记账本**: `paper_ledger.db` 中原始 `seq 1..9` 预测记录与哈希 **0 改写**；`artifacts/phase10a/historical_correction_annotations.jsonl` 以 SHA-256 哈希链保存 **`16` 条只追加注记**（`9` 条原始 `seq 1..9` 概率契约覆层 + `7` 条合成测试污染排除注记），`verify_integrity()` 为 **`PASS`**。
- **测试污染事件诚实披露**: Phase 10A 初期测试草稿因 `AppConfig` 属性覆写遗漏，曾向实盘 `paper_ledger.db` 追加 7 条 `model_version='v1_test'` 合成记录（`seq 641..647`）及 5 条合成结算（`out_seq 469..473`）。遵循“绝不改写或重算历史哈希链”的最高审计铁律，未对 `paper_ledger.db` 做任何删除或重算，而是通过只追加 `TEST_CONTAMINATION_EXCLUSION` 哈希链注记及全链路读层/核验层统一排除（`ledger.py`、`runner.py`、`telegram.py`、`gemini_and_telegram.py`、`portfolio_accounting.py`、`dynamic_reporting.py`、`prospective_validation.py`），确保实盘绩效与通知 `0` 污染，并已修复测试隔离根因与回归用例。

---

## 5. 资金约束组合会计（严格区分信号级重叠与组合可执行收益）

- **重叠根因与独立信号数**: V1 12h 做空模型每 15 分钟确认一根 K 线就可能触发一次 12h 空单信号，导致原始账本累计 `76` 笔可操作信号（已结算 `33` 笔，待结算 `43` 笔），但按同标的最大 1 笔持仓去重后仅含 **`5` 笔独立信号**（跳过 `71` 笔重叠信号，**重叠放大系数 `15.2x`**）。

| 口径 | 交易总数 (已结算/待结算) | 峰值并发仓位 / 峰值名义敞口 | 实际所需 1x 模拟资金 | 资金利用率 | 已实现净收益 (USDT) | 逐分钟 MTM 最大回撤 | 资金约束已实现 ROI / MTM ROI |
|---|---|---:|---:|---:|---:|---:|---:|
| 原始信号级账本（含重叠，不可直接当作 1x 收益） | `76` (`33`/`43`) | — | 不适用（非单份 1 万 U 可执行） | — | `$+1720.01` | — | — |
| 全额堆叠 1x 实资金组合（全部重叠均 1x 保证金承接） | `76` (`33`/`43`) | `44` 笔 / `$440,000` | `$440,000` | `67.60%` | `$+1720.01` | `-$7,099.67` (`-1.586%`) | `+0.391%` / `+0.456%` |
| **非重叠可执行 3 万 U 组合（每标的最多 1 笔 @ 1 万 U）** | **`5` (`3`/`2`)** | `2` 笔 / `$20,000` | `$30,000` | `65.55%` | **`$+204.93`** | `-$340.93` (`-1.119%`) | **`+0.683%` / `+0.627%`** |

- **结论**: 原始账本表面上的 `$+1720.01` 绝非 1 万 U 账户的可执行利润；按实际 1x 保证金或 3 万 U 非重叠可执行口径折算后，已实现 ROI 仅为 `+0.391%` / `+0.683%`，且独立样本量极小（仅 `3` 笔已结算独立交易、`N_eff = 2.0`），**绝不能证明盈利能力（`PROFITABILITY_NOT_PROVEN`）**。

---

## 6. 动态前瞻绩效汇总（V1 与 Phase 10 严格分表）

- **V1 前瞻模拟（全生命周期 / 近 24 小时，已排除 7 条注记测试记录）**:
  - 全周期冻结 `666` 条，已结算 `492` 条，方向准确率 **`58.74%`**，Brier `0.23854`，LogLoss `0.66966`，`N_eff = 2.0`。
  - 近 24 小时冻结 `666` 条，已结算 `492` 条，方向准确率 **`58.74%`**。
  - V1 做空策略晋升状态: **`v1_short_strategy_promoted = False`**（小样本重叠禁止晋升）。
- **Phase 10 队列 A–H 前瞻模拟（全生命周期）**:
  - 冻结预测 `9504` 条，就绪方向预测已结算 `903` 条，就绪方向准确率 **`42.19%`**；模拟交易全周期审计冻结 `401` 笔 / 已结算 `355` 笔。
  - Cohort H 治理状态: **`cohort_h_disabled = False`**（保留原预注册序贯检验方案，绝不因早期小样本停用）。
- **数值性能顺带修复**: 将 `prospective_validation.py` 中的精确 OBF 边界求解器由慢速 QMC `multivariate_normal.cdf`（12.4s / 后台 E 核数分钟）升级为等价 1D Gauss-Legendre 马尔可夫布朗运动积分（`0.043s`，误差 `< 1e-13`，6 位小数完全一致），使 `paper` 与 `watchdog` 周期可秒级动态刷新验证报告。

---

## 7. 凭据、LaunchAgent 对账与非 Crypto 项目隔离

- **凭据状态（未泄露任何密文，未复制其他项目凭据）**: `GEMINI_API_KEY` 未配置（保留确定性证据回退 `DETERMINISTIC_FALLBACK_PRESERVED`）；`TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` 未配置（保留 `DRY_RUN_OUTBOX_PRESERVED`）。
- **6 个 Crypto 专属 LaunchAgent 对账**: `marketdata`、`paper`、`dailysummary`、`watchdog`、`intelligence`、`rwa` 全部 `RECONCILED_MATCH`，全部通过 `plutil -lint`，全部内嵌 6 项安全环境变量，**0 密钥落盘**（仅已安装副本包含授权本机回环代理 `http://127.0.0.1:7892`，且 `install_launchagents.sh` 严格先校验 `@` 与回环地址再写入）。
- **模型与跨项目隔离校验**: `9/9` 冻结 `.joblib` 模型 SHA-256 100% 未变；零 Crypto 脚本或代码触碰任何 A 股、足球或篮球服务（注：第二轮独立审计观测到 `02:35:39Z–02:47Z` 期间 `~/Library/LaunchAgents` 中有 14 个外部 `com.bettingassistant.*`/`com.football.*` plist 由 Crypto 之外的外部会话移除，其余 39/39 非 Crypto plist 均与基线字节级一致）。

---

## 8. 历史运维事件取证与三轮独立新鲜上下文审计闭环

- **历史 `ops_events.jsonl` 取证对账**: 共审计 `93` 条记录；其中 **`genuine_live_exchange_failures_count = 0`**（`0` 次真实交易所故障），历史 `EXCHANGE_NETWORK_ERROR (HTTP 502 Bad Gateway)` 经时间与离线缓存 K 线交叉比对确认为 Phase 10 早期故障注入测试（`SYNTHETIC_FAULT_INJECTION_TEST`），另含 `3` 条单元测试、`3` 条初始冷启动告警、`2` 条验收重复触发测试、`1` 条正常幂等去重。
- **三轮独立新鲜上下文 Gemini 审计与修复闭环**:
  - **第 1 轮（双线独立审计）**: `b8136872`（运维/安全，发现 1 `[BLOCKING]` + 4 `[MAJOR]`）与 `2efe47c9`（量化/报告，发现 1 `[BLOCKING]` 末格 MTM 悬崖 + 3 `[MAJOR]`）-> **全部 2 项 `[BLOCKING]` 与 7 项 `[MAJOR]` 逐一修复**。
  - **第 2 轮（双线独立复审）**: `3b68b0c0`（量化/报告）给出 **`PASS_WITH_MINOR_FINDINGS`**（`0 [BLOCKING]`，`0 [MAJOR]`，独立逐分复算通过）；`4aff8124`（运维/安全）验证第 1 轮全部核心问题已修复并捕获 2 项第 1 轮修复引入的 `[MAJOR]` 回归（`prospective_cohorts.py` 漏导 `redact_secrets` 及代理守卫/锁分离单测缺口）-> **立即彻底修复并补齐真脚本调用单测**。
  - **第 3 轮（终审复核）**: `4b8bec19` 给出 **`PASS_WITH_MINOR_FINDINGS`**（**`0 [BLOCKING]`，`0 [MAJOR]`**），且对最后 2 处极小 `[MINOR]` 润色项（锁超时非致命状态分类与 `m3` 显式单测断言）已在终稿前同步补齐。
- **最终自动化检验**: 全量回归测试 **`72 passed / 0 failed`**；三套账本（`paper_ledger.db`、`prospective_cohorts.db`、`historical_correction_annotations.jsonl`）完整性均 **`PASS`**；全部 6 个 LaunchAgent 错误日志均 **`0` 字节**。
