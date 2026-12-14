# CRYPTO_ASSISTANT_V1 Phase 9 持续纸面研究与 macOS 运维就绪报告

> **报告生成时间（北京时间）**: `2026-12-13 15:04:22 CST (UTC+8)` | **UTC审计时间**: `2026-12-13T07:04:22Z`  
> **强制安全契约**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN`  
> **隔离声明**: 严格隔离于 `Crypto` 独立工作区，零实盘下单、零私有交易权限、未触碰任何无关项目。

## 1. 专用 macOS LaunchAgents 架构与语法验证

- **原生 `plutil -lint` 校验结果**: **`PASS`**（4/4 `.plist` 全部通过）。
- **安装隔离策略**: Generated & lint-verified inside workspace ops/launchd/; user-triggered via `bash scripts/install_launchagents.sh install` so development session strictly respects workspace isolation.（安装脚本 `install` 时自动按需透传非敏感代理变量 `HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY` 至用户副本，不将环境配置硬编码进仓库模板）。

| LaunchAgent 标签 | 调度周期 | 职责 | 安全环境变量强制注入（全 6 项） | 日志路径（工作区内） |
|---|---|---|---|---|
| `com.cryptoassistant.v1.marketdata` | 每 300 秒（单次 6 快照 × 5s） | 实时公开 50 档 L2 盘口、成交、强平流采集（支持 C/G/H 前瞻积累） | `REAL_MONEY=NO`, `AUTO_TRADING=NO`, `EXECUTION_AUTHORIZED=false`, `execution_authorized=false`, `PROMOTION=false`, `PROFITABILITY_STATUS=PROFITABILITY_NOT_PROVEN` | `artifacts/phase9/ops/logs/marketdata.*.log` |
| `com.cryptoassistant.v1.paper` | 每 900 秒 | 幂等纸面模型推理、前瞻冻结、自动到期对账、>24h 休眠历史 1m 补账 | 同上（全 6 项） | `artifacts/phase9/ops/logs/paper.*.log` |
| `com.cryptoassistant.v1.dailysummary` | 每日 08:05 CST | 中文每日研究摘要派发（凭据缺失时保留 `DRY_RUN_OUTBOX` 并暴露投递失败） | 同上（全 6 项） | `artifacts/phase9/ops/logs/dailysummary.*.log` |
| `com.cryptoassistant.v1.watchdog` | 每 600 秒 | 心跳与微观结构流新鲜度监控、账本哈希链巡检（异常时非零退出） | 同上（全 6 项） | `artifacts/phase9/ops/logs/watchdog.*.log` |

一键安装/卸载/查看命令（严格仅管理 `com.cryptoassistant.v1.*`）：
```bash
bash scripts/install_launchagents.sh lint
bash scripts/install_launchagents.sh install
bash scripts/install_launchagents.sh status
bash scripts/install_launchagents.sh uninstall
```

## 2. 实时前瞻微观结构流采集实测（解除 C/G/H 历史阻塞的前瞻基础）

- **存储路径**: `/Users/mattli/Library/Mobile Documents/com~apple~CloudDocs/Assistant-Projects/Crypto/data/phase9/microstructure_stream.db`（仅追加 SQLite，绝不编造历史数据；检测器版本 `v2_side_filtered_50lvl`，Challenger G 失衡阈值严格对齐预注册 `±0.35` 且跨进程从 SQLite 恢复连续计数）。
- **Challenger H 挂单墙 v2 严格防误判规则**: 读取完整 50 档深度、施加上限美元名义门槛（BTC/ETH `>= 25,000 USDT`、SOL `>= 10,000 USDT`）、将移出 50 档视野的挂单归类为 `WALL_OUT_OF_BOOK_RANGE`（绝不误标为吸收）、并按成交主动方向（`sell` 击穿买墙 / `buy` 吃掉卖墙）严格过滤以杜绝双向重复计数。
- **本次实测采集时间（北京时间）**: `2026-12-13 14:57:01 CST (UTC+8)`（状态 `OK`）
- **累计真实前瞻记录数（v2 清洁数据）**:
  - OKX L2 盘口快照 (`orderbook_snapshots`, 供给 Challenger G): **`18`** 条
  - 流动性挂单墙演化事件 (`liquidity_wall_events`, 供给 Challenger H): **`46`** 条
  - 去重真实强平记录 (`liquidation_records`, 供给 Challenger C): **`300`** 条

## 3. 持续纸面推理、自动对账、幂等防重与故障恢复实测

- **Live 纸面循环 #1（实盘公开数据）**: 状态 `OK_CYCLE_EXECUTED`，前置新鲜度与 fail-closed 跨所价差门控全部通过（要求至少 1 家验证交易所可用且价差 `< 50 bps`），本轮新冻结前瞻预测 **`9`** 条，自动对账已到期预测 **`3`** 条，不可变账本完整性 **`PASS`**。
- **同 K 线即时重入防重 + 补对账实测（循环 #2）**: 状态 `OK_DUPLICATE_PREVENTED_RECONCILE_ONLY`，`duplicate_bar_detected=True`，新增预测 **`0`** 条（绝不重复冻结），同时仍执行 `freeze_new_predictions=False` 的真实到期对账通道（本轮补对账 `0` 条）。
- **并发锁 / 过期行情与验证所断连拒收 / 休眠重启恢复 / 异常保护**: 已实现并通过单元测试与集成模拟验证（`fcntl.flock` 排他锁、`>120s` 过期报价与验证所不可达 fail-closed 拒收、网络 5xx/损坏 JSON 捕获不崩溃并落盘 `ops_events.jsonl`、`heartbeat.json` 超过 `2x` 周期记录 `SLEEP_OR_RESTART_GAP_RECOVERY` 且 `runner.py` 支持定向拉取 >24h 历史 1m K 线补账）。
- **当前不可变前瞻账本累计状态**: 总冻结预测 **`36`** 条，已独立三所对账结算 **`9`** 条，待到期 **`27`** 条，哈希链校验 **`PASS`**。

## 4. 中文每日摘要与 Telegram 凭据阻塞透明披露

- **投递模式**: **`DRY_RUN_OUTBOX`**（`daily_summary_delivered=False`）
- **未验证可交易信号推送数**: **`0`**（被严格证据门控拦截 `9` 条，绝不推送未经样本外验证的交易信号）。
- **准确配置阻塞项**: `Missing ENV vars TELEGRAM_BOT_TOKEN and/or TELEGRAM_CHAT_ID; retained DRY_RUN_OUTBOX cleanly without faking delivery.`

## 5. Watchdog 健康检查总览

- **总体运维状态**: **`HEALTHY_PAPER_ONLY`**（纸面心跳 `FRESH`，年龄 `393.4s`；微观结构流 `FRESH`，年龄 `442.4s`；账本 `PASS`）。
- **凭据状态清单（严禁打印密钥内容）**:
  - `GEMINI_API_KEY`: `NOT_CONFIGURED (deterministic fallback active)`
  - `TELEGRAM_BOT_TOKEN`: `NOT_CONFIGURED (DRY_RUN_OUTBOX active)`
  - `TELEGRAM_CHAT_ID`: `NOT_CONFIGURED (DRY_RUN_OUTBOX active)`
