# CRYPTO_ASSISTANT_V1 Phase 10 持续纸面研究部署与运行验收报告

> **报告生成时间（北京时间）**: `2026-12-13 16:33:32 CST (UTC+8)` | **UTC审计时间**: `2026-12-13T08:33:32Z`  
> **强制安全契约**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN`  
> **运行与隔离声明**: 严格 `PAPER_RESEARCH_ONLY` 纸面研究部署，零实盘下单、零私有交易凭据、零触碰 A 股 / 足球 / 篮球服务与工作区。

## 1. Phase 9 基线完整核对（部署前保留全部历史证据）

- **Phase 9 证据清单核验**: `294/294 (Phase 9 sealed baseline verified pre-deploy)` SHA-256 精确匹配。
- **回归测试结果**: Phase 9 基线 `50` 项；当前 Phase 10 全量测试 **`PASS (60/60)`**。
- **冻结资产保留**: 实测核验全部 `9` 个 V1 冻结 `.joblib` 模型、全部 Phase 1–9 报告及 `data/core/`（`93` 个文件，preserved=`True`）保持原状未篡改；Phase 10 实时多周期 OHLCV 独立写入 `microstructure_stream.db` (`ohlcv_live`) 与 `data/phase10/`。
- **不可变前瞻纸面账本**: 部署前基线 `36` 冻结 / `9` 已对账；当前实测 `72` 冻结 / `21` 已对账（哈希链 `PASS`）。

## 2. 专用 Crypto macOS LaunchAgents 实际安装与 `launchd` 运行验收

- **安装方式**: 仅通过既有脚本 `scripts/install_launchagents.sh install` 向 `~/Library/LaunchAgents/` 安装并激活 `4` 项 `com.cryptoassistant.v1.*` 服务，全部注入 6 项强制安全环境变量并按需透传不含认证凭据（严禁 `@`）的非敏感代理（`HTTP_PROXY`/`HTTPS_PROXY`），4/4 通过原生 `plutil -lint`。
- **跨项目 LaunchAgents 前后零触碰证明**: 部署前快照记录既有非 Crypto 服务 **`84`** 项；部署并运行验收后核验 **`84 / 84`** 项大小与修改时间 100% 未变更（`modified=[]`, `deleted=[]`），新增文件严格仅为 `4` 份 `com.cryptoassistant.v1.*.plist`（`isolation_status=PASS`）。

| 服务标签 (`Label`) | `launchd` 加载状态 | 实测最近退出码 | 实测 PID / 调度 | 日志字节数 (stdout / stderr) | 调度周期与核心职责 |
|---|---|---:|---|---|---|
| `com.cryptoassistant.v1.marketdata` | `ACTIVE (running)` | `0` | `pid=72096 (runs=10)` | `8086 B` / `0 B` | 每 300s：50 档 L2、v4 挂单墙生命周期、CVD/OI/资金费率/强平与 36 路 OHLCV |
| `com.cryptoassistant.v1.paper` | `ACTIVE (not running)` | `0` | `runs=5` | `27767 B` / `0 B` | 每 900s：幂等 V1 纸面推理 + Phase 10 A–H 前瞻队列评估与自动对账 |
| `com.cryptoassistant.v1.dailysummary` | `ACTIVE (not running)` | `0` | `runs=2` | `12196 B` / `0 B` | 每日 08:05 CST：单次合并中文纸面研究摘要（硬熔断禁用可操作交易信号） |
| `com.cryptoassistant.v1.watchdog` | `ACTIVE (not running)` | `0` | `runs=6` | `18417 B` / `0 B` | 每 600s：双账本全校验完整性、双新鲜度心跳与存储/日志归档维护 |

## 3. 实际心跳、数据落盘与容错恢复实测

- **实时心跳状态**: `heartbeat.json` 状态 **`FRESH`**（年龄 `491.0s`）；微观结构流状态 **`FRESH`**（年龄 `7.0s`）；总体运维健康度 **`HEALTHY_PAPER_ONLY`**。
- **实际数据落盘核验**: `microstructure_stream.db` 累计写入 L2 快照 `198` 条、挂单墙事件 `815` 条、强平 `429` 条、Taker/CVD `4536` 条、OI `624` 条、资金费率/基差 `27` 条、多周期 OHLCV `2156` 条；独立 A–H 前瞻账本 `prospective_cohorts.db` 已写入预测 `576` 条、模拟交易 `36` 条、已结算结果 `79` 条（哈希链 `PASS`）。

| 恢复与容错测试项 | 测试方式 | 实测结果 | 证据说明 |
|---|---|---|---|
| 重复触发防重 (`Duplicate Prevention`) | 同 15m K 线内再次 `launchctl kickstart` / 独占文件锁 `cohorts.lock` + 按标的单调水位 + SQLite 唯一索引 | **`PASS`** | 实机 launchctl kickstart 同 15m K 线二次触发 `com.cryptoassistant.v1.paper` 返回 `OK_DUPLICATE_PREVENTED_RECONCILE_ONLY` 且 0 重复冻结；叠加 `cohorts.lock` + 按标的水位 + SQLite 唯一索引回归测试通过 |
| 网络中断恢复 (`Network Failure Recovery`) | 模拟 OKX HTTP 502 异常后恢复正常调用（隔离临时目录集成测试） | **`PASS`** | `test_network_failure_recovery_resilience`（临时隔离目录）验证 OKX HTTP 502 返回结构化 `ERROR_EXCHANGE_NETWORK` 且恢复后即返回 `OK_*` |
| 休眠唤醒恢复 (`Sleep Recovery`) | 注入过期心跳 (>2x 周期) + 验证 V1 `paper/runner.py` 与 Phase 10 `prospective_cohorts.py` 双向 >60m/跨夜历史 1m K 线定点回补对账 | **`PASS`** | `detect_sleep_or_restart_gap` 检出过期心跳并记录 `SLEEP_OR_RESTART_GAP_RECOVERY`；V1 `paper/runner.py` 与 Phase 10 `prospective_cohorts.py` 均具备 OKX 历史 1m K 线定点回补（覆盖 >60m/跨夜休眠） |
| 服务重启恢复 (`Restart Recovery`) | 真实 `launchctl bootout + bootstrap` 重启 `com.cryptoassistant.v1.watchdog` 并核验 0 退出码与单次汇总 | **`PASS`** | 对 `com.cryptoassistant.v1.watchdog` 执行真实 `launchctl bootout + bootstrap` 重启后即时拉起新 PID 并以退出码 0 完成双账本全校验+双新鲜度巡检 |

## 4. 诚实运行时边界声明（严禁提前宣称长期稳定性）

- **当前连续实测观测时长**: `58.6 分钟`（单日部署验收窗口）。
- **严格声明**: 本次验收仅证明 4 个专用 Crypto LaunchAgents **已真实加载、执行、落盘并通过短时重启/防重/容错测试**；**尚未积累多日/多周无人值守跨休眠周期运行证据**，因此**不宣称已证实长期运维可靠性**，须待持续运行 7 天、30 天 Watchdog 连续心跳与零异常记录后方可评估长期稳定性。
