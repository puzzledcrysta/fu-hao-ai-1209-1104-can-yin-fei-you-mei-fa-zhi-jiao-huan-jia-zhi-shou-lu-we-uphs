# 数据契约与接口规范（SPEC）

## 1. 核心业务实体：反应釜进料批次样本（`FeedstockLot`）

每条餐饮废油酶法酯交换采样记录包含以下字段：

| 字段名 | 类型 | 单位 / 范围 | 业务语义 |
|---|---|---|---|
| `kettle_id` | `str` | 非空标识 | 酯交换反应釜编号（如 `KTL-01`） |
| `feed_lot` | `str` | 非空标识 | 餐饮废油原料批次号（如 `WCO-20260401-001`） |
| `free_fatty_acid_pct` | `float` | `0.0 ~ 30.0` (%) | 原料游离脂肪酸质量分数 |
| `methanol_molar_ratio` | `float` | `1.5 ~ 12.0` | 甲醇与油脂摩尔比 |
| `lipase_dosage_wt` | `float` | `0.1 ~ 15.0` (wt%) | 固定化脂肪酶投加比例 |
| `water_content_ppm` | `float` | `>= 0.0` (ppm) | 反应体系微量水分（含高基准偏移传感读数） |
| `reactor_temp_c` | `float` | `20.0 ~ 75.0` (°C) | 反应釜内控温读数 |
| `agitation_rpm` | `float` | `>= 0.0` (rpm) | 机械搅拌桨转速 |
| `fame_yield_pct` | `float` | `0.0 ~ 100.0` (%) | 实测脂肪酸甲酯（FAME）收率 |
| `lot_volume_l` | `float` | `> 0.0` (L) | 有效投料体积，用作梯度加权系数 |
| `is_void_slot` | `bool` | `False` / `True` | 对齐填充空槽标记；为 `True` 时零贡献 |
| `batch_ts` | `int` | Unix 秒时间戳 | 批次采样完成时间戳 |

## 2. 传感器哨兵与物理越界约定

`enzyme_scale` 在特征归一化前过滤以下无效读数，避免其污染批次统计量或梯度：

- 非有限浮点值：`NaN`、`+Inf`、`-Inf`；
- 已知仪表断线/未就绪哨兵值：`-999.0`、`-9999.0`、`99999.0`；
- 物理不可达读数：负值体积、负值 FFA、超范围收率（`< 0.0` 或 `> 100.0`）。

## 3. SQLite WAL 持久化表结构（`kettle_store`）

1. **`enzyme_profiles`**：记录酶活缩放与归一化参数版本。
   - 关键字段：`profile_version` (PK)、`enzyme_lot_code`、`feature_centers_json`、`feature_scales_json`、`activity_decay`、`is_active`、`created_at`。
2. **`fame_checkpoints`**：记录甲酯收率模型参数修订快照。
   - 关键字段：`revision` (PK)、`profile_version`、`weights_json`、`bias`、`total_lots`、`total_volume_l`、`step_count`、`digest`、`is_active`、`created_at`。
3. **`kettle_commit_history`**：记录批次提交幂等账本与回滚状态。
   - 关键字段：`idempotency_key` (PK)、`batch_id`、`profile_version`、`base_revision`、`new_revision`、`lot_count`、`accepted_volume_l`、`grad_norm`、`status` (`committed` / `rolled_back`)、`committed_at`。
4. **`isolated_lots`**：记录被高酸门控或回滚流程隔离的异常原料批次与反应釜。
   - 关键字段：`isolation_id` (PK)、`kettle_id`、`feed_lot`、`profile_version`、`reason_code`、`ffa_pct`、`water_ppm`、`created_at`。

## 4. CLI 子命令契约

入口模块：`python3 -m biodiesel_yield_sync.cli`

- `demo [--db PATH]`：初始化默认酶活配方，灌入包含高酸废油、空槽位与多反应釜分片的样本，输出主链路同步结果与对账 JSON。
- `bench --items N --batches B`：在指定样本量与批次数下运行全链路，输出总耗时（ms）、单批 P95 时延（ms）、吞吐（lots/s）以及 `tracemalloc` 峰值内存（KiB）。
- `fault-replay`：执行五态（逐条、微批、合批、乱序、分片）数值对拍，随后模拟并发提交乐观锁冲突、配方换版陈旧梯度拒绝及版本回滚隔离，输出各项断言通过状态。
- `serve --host HOST --port PORT [--db PATH]`：启动标准库多线程 HTTP 服务。

## 5. HTTP API 响应格式

所有接口返回 `application/json; charset=utf-8`：

- `GET /healthz` -> `200`：`{"status": "ok", "journal_mode": "wal", "active_profile": "...", "active_revision": 1}`
- `GET /routes` -> `200`：`{"service": "biodiesel_yield_sync", "routes": [...]}`
- `POST /api/ester/lots` -> `200`（或冲突 `409` / 参数错误 `400`）：
  - 请求体：`{"batch_id": "...", "idempotency_key": "...", "expected_revision": 0, "cutoff_ts": 1700000000, "lots": [...]}`
  - 响应体：包含 `revision`、`profile_version`、`idempotent_replay`、`accepted_lots`、`downweighted_lots`、`isolated_lots`、`reconciliation`。
- `GET /api/ester/profiles` -> `200`：`{"active_profile": {...}, "profiles": [...], "active_checkpoint": {...}}`
- `POST /api/ester/rollback` -> `200`（或版本不存在 `404`）：
  - 请求体：`{"target_revision": 1, "reason": "..."}`
  - 响应体：包含 `rolled_back_to`、`invalidated_commits`、`active_checkpoint`。
- `GET /api/ester/reconcile` -> `200`：`{"active_revision": ..., "active_profile": ..., "watermark_ok": true, "isolated_count": ..., "recent_commits": [...]}`
