# CRYPTO_ASSISTANT_V1 Phase 10 市场微观结构持续采集与数据治理报告

> **报告生成时间（北京时间）**: `2026-12-13 16:33:32 CST (UTC+8)` | **UTC审计时间**: `2026-12-13T08:33:32Z`  
> **强制安全契约**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `EXECUTION_AUTHORIZED=false` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN`  
> **运行与隔离声明**: 严格 `PAPER_RESEARCH_ONLY` 纸面研究部署，零实盘下单、零私有交易凭据、零触碰 A 股 / 足球 / 篮球服务与工作区。

## 1. 实时公开微观结构数据覆盖总览（零伪造原则）

- **主数据源**: OKX v5 Public REST API (public market/rubik/liquidation endpoints only)
- **独立交叉验证源**: Binance Public Futures REST API, Bybit v5 Public Linear REST API
- **当前挂单墙检测器版本**: `v4_lifecycle_50lvl_exact`（全 50 档前值查找 + 排除第 51+ 档自然滚入伪创建）
- **SQLite 完整性 (`PRAGMA integrity_check`)**: **`ok`** | **综合质量状态**: **`PASS`**
- **多周期实时 OHLCV 覆盖**: **`36/36`**（BTC/ETH/SOL × swap/spot × 1m/5m/15m/1h/4h/1d，每路独立记录 `ingested_at_utc` 存入 `ohlcv_live` 表，V1 `data/core/` 100% 保持原状）。
- **时间戳与防污染校验**: 未来时间戳异常 **`0`** 条；旧版 `v1_legacy` 污染挂单墙记录 **`0`** 条；SQLite 并发采用短事务提交 + WAL + `busy_timeout=30000ms` + `marketdata.lock` 协调。

| 微观结构数据表 | 采集内容 | 当前真实累计行数 |
|---|---|---:|
| `orderbook_snapshots` | 50 档 OKX L2 盘口快照 + Top5/10/20 失衡 + 跨进程连续计数 (Cohort G) | 198 |
| `liquidity_wall_events` | 流动性挂单墙全生命周期（`WALL_CREATED`/`ABSORBED`/`CANCELLED`/`PERSISTING`/`OUT_OF_BOOK_RANGE`，Cohort H） | 815 |
| `liquidity_deterioration_snapshots` | 买卖价差扩张比（无 0.05 bps 截断偏差）、Top10 深度骤降比与流动性恶化标志 | 180 |
| `taker_flow_and_cvd` | 现货与永续已确认主动买卖量（含 120s 结算缓冲）及 SQLite 权威滚动 24 根因果 CVD（Cohort D） | 4536 |
| `open_interest_snapshots` | 确认态合约持仓量 OI 及其变化率（5m & 1h，Cohort A/B） | 624 |
| `funding_and_basis_snapshots` | 资金费率、标记/指数价偏离、永续-现货基差及 OKX/Binance/Bybit 跨所价差 | 27 |
| `liquidation_records` | 去重真实公开强平记录（Cohort C） | 429 |
| `ohlcv_live` | 6 周期实时已确认 OHLCV（1m/5m/15m/1h/4h/1d × swap/spot） | 2156 |

## 2. 分标的（BTC / ETH / SOL）实测微观结构质量与跨所核验

| 标的 | L2 快照数 | 最新年龄 (s) | 均价差 (bps) | 最大失衡连续数 | 均永续现货基差 (bps) | 均标记指数偏离 (bps) | 最大跨所价差 (bps) | HALT 次数 | 强平数 | OI 行数 | Taker/CVD 行数 | 实时 OHLCV 路数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BTC** | 66 | 7.0 | 0.0206 | 6 | -5.07 | -5.61 | 2.04 | 0 | 179 | 208 | 1512 | 12/12 |
| **ETH** | 66 | 7.0 | 0.0671 | 3 | -5.20 | -5.24 | 2.48 | 0 | 146 | 208 | 1512 | 12/12 |
| **SOL** | 66 | 7.0 | 1.7204 | 0 | -6.30 | -5.92 | 3.44 | 0 | 104 | 208 | 1512 | 12/12 |

### 挂单墙生命周期实测分布（按标的与检测器版本透明分层）

- **BTC（合计）**: `{"WALL_ABSORBED": 23, "WALL_CANCELLED_OR_SPOOFED": 65, "WALL_CREATED": 97, "WALL_OUT_OF_BOOK_RANGE": 41, "WALL_PARTIAL_MIXED": 23, "WALL_PERSISTING": 49}`
- **ETH（合计）**: `{"WALL_ABSORBED": 32, "WALL_CANCELLED_OR_SPOOFED": 154, "WALL_CREATED": 179, "WALL_OUT_OF_BOOK_RANGE": 4, "WALL_PARTIAL_MIXED": 25, "WALL_PERSISTING": 113}`
- **SOL（合计）**: `{"WALL_CANCELLED_OR_SPOOFED": 1, "WALL_CREATED": 1, "WALL_PERSISTING": 8}`
- **检测器版本 `v2_side_filtered_50lvl`**: `{"WALL_ABSORBED": 3, "WALL_CANCELLED_OR_SPOOFED": 19, "WALL_OUT_OF_BOOK_RANGE": 7, "WALL_PARTIAL_MIXED": 8, "WALL_PERSISTING": 9}`
- **检测器版本 `v3_lifecycle_side_filtered_50lvl`**: `{"WALL_ABSORBED": 12, "WALL_CANCELLED_OR_SPOOFED": 64, "WALL_CREATED": 97, "WALL_OUT_OF_BOOK_RANGE": 3, "WALL_PARTIAL_MIXED": 15, "WALL_PERSISTING": 48}`
- **检测器版本 `v4_lifecycle_50lvl_exact`**: `{"WALL_ABSORBED": 40, "WALL_CANCELLED_OR_SPOOFED": 137, "WALL_CREATED": 180, "WALL_OUT_OF_BOOK_RANGE": 35, "WALL_PARTIAL_MIXED": 25, "WALL_PERSISTING": 113}`
- **版本治理说明**: 早期采集的 `v3_lifecycle_side_filtered_50lvl` 挂单墙事件按不可变历史原则保留原样未删改（其中 `WALL_CREATED` 曾存在 Top-20 截断导致的滚入偏高问题）；当前采集已全面升级为 `v4_lifecycle_50lvl_exact`（全 50 档核对并过滤第 51+ 档滚入），后续研究统计须按 `detector_version='v4_lifecycle_50lvl_exact'` 过滤 `WALL_CREATED`。

## 3. 存储保留、压缩归档、数据库维护与磁盘监控

- **维护状态**: **`PASS`**（执行时间 `2026-12-13 16:24:55 CST (UTC+8)`）
- **保留与压缩策略**: 原始 L2 JSON 深度明细在库内保留 `14` 天，超期自动压缩归档为 `gzip (.jsonl.gz)` 存入 `data/phase10/archives/` 后瘦身释放空间；同时支持 `.out.log` 超过 10 MB 自动 gzip 轮转（本次轮转 `0` 个文件）。
- **数据库体积与 WAL 维护**: 当前体积 **`1.484 MB`**（预算上限 `512.0 MB`），本次归档行数 `0`，已执行 `PRAGMA wal_checkpoint(TRUNCATE)` 与 `PRAGMA optimize`（超期归档释放页采用 freelist 复用/增量回收），`PRAGMA integrity_check = ok`。
- **磁盘空间监控**: 工作区所在卷剩余 **`49.24 GB`**（使用率 `89.31%`），告警列表 `[]`。
