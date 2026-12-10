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
5. **`batch_holds`**：记录对账建议暂缓（hold）的批次台账，独立于已经换版的在线模型。
   - 关键字段：`hold_id` (PK)、`batch_id`、`idempotency_key`、`profile_version`、`checkpoint_revision`、`hold_reason`、`reconcile_digest`、`status` (`open` / `superseded`)、`created_at`、`resolved_at`。
   - 语义：高酸价批次即便在线检查点已经推进，挂起建议仍落库；酶活配方换版或回滚越线时，相关 `open` 挂起在同一事务内自动置为 `superseded`，不再裁决新生效模型。
6. **`retest_lots`**：待复测批次票据，登记后该样本被排除在在线梯度之外，但不阻塞同釜其他批次。
   - 关键字段：`ticket_id` (PK)、`kettle_id`、`feed_lot`、`batch_ts`、`profile_version`、`registered_revision`、`reason_code`、`status` (`pending` / `reusable` / `rework_required`)、`verdict_basis`、`adjudicated_revision`、`created_at`、`adjudicated_at`。
   - 复测裁决依据：配方版本一致且注册修订仍处于生效提交谱系（含修订 0 基线）则可沿用；配方切换或注册修订被回滚撤出则判返工。回滚会把基于被撤修订裁决过的票据自动重置为 `pending`。

## 3.1 对账快照与并发一致性

- `KettleStore.reconcile_snapshot()` 在单一仓库锁内一次性读取生效检查点、配方、提交账本、隔离记录、挂起台账与待复测票据，返回不可变 `ReconcileSnapshot`。
- `effective_commits` 仅包含 `status='committed'` 且 `new_revision <= active_revision` 的记录；被回滚或越过水位的记录进入 `rolled_back_commits`。回滚与查询并发时，对账响应内所有字段必然描述同一个实际生效版本。
- `yield_check.audit_snapshot_watermark()` 仅基于快照计算水位，不再触碰可变存储；修订 0 为无提交记录的建模基线，回滚至基线时空生效账本与 `total_lots=0` 视为一致。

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
- `POST /api/ester/lots` -> `200`（或冲突 `409` / 参数错误 `400` / 不可处理 `422`）：
  - 请求体：`{"batch_id": "...", "idempotency_key": "...", "expected_revision": 0, "cutoff_ts": 1700000000, "lots": [...]}`
  - 响应体：包含 `revision`、`profile_version`、`idempotent_replay`、`accepted_lots`、`downweighted_lots`、`isolated_lots`、`pending_retest_excluded`、`reconciliation`、`batch_hold`、`release_verdict`。
  - 待复测样本在归约前经 `retest_desk` 掩码剔除，不写入在线模型，同釜其余样本照常提交；若整批均待复测则返回 `422`。
- `GET /api/ester/profiles` -> `200`：`{"active_profile": {...}, "profiles": [...], "active_checkpoint": {...}}`
- `POST /api/ester/rollback` -> `200`（或版本不存在 `404`）：
  - 请求体：`{"target_revision": 1, "reason": "..."}`
  - 响应体：包含 `rolled_back_to`、`invalidated_commits`、`active_checkpoint`、`reopened_retest_tickets`。
- `GET /api/ester/reconcile` -> `200`：基于单一对账快照返回 `active_revision`、`active_profile`、`watermark_ok`、`effective_commits`、`open_holds`、`superseded_holds`、`pending_retest_tickets`。
  - 查询参数：`include_rolled_back=true` 时附带 `rolled_back_commits`（默认不暴露已撤批次）；`include_holds=false` 可省略挂起台账。
- `POST /api/ester/retest/register` -> `200`（或参数错误 `400`）：登记待复测票据，请求体 `{"kettle_id", "feed_lot", "batch_ts", "reason_code"}`，幂等返回同一 `ticket_id`。
- `GET /api/ester/retest?status=pending|reusable|rework_required` -> `200`：列出复测票据。
- `POST /api/ester/retest/adjudicate` -> `200`（或票据缺失 `400`）：请求体 `{"ticket_id": "..."}`，响应 `adjudication.decision`（`reusable` / `rework_required`）与 `basis_code`、`basis_detail` 说明沿用或返工依据。

## 6. 放行裁决顺序不变量

`yield_check.issue_release_verdict()` 仅消费顺序无关的不变量（定点归约摘要 `grad_digest`、对账摘要 `reconcile_digest`、排序后的 `reason_codes`），其 `verdict_digest` 与 `batch_id`/传输标签无关。同批样本无论逐条、乱序、微批切批还是按釜分片提交，放行结论（`released` / `held`）与模型参数修订必须严格一致；`ester_probe` 的乱序切批探针与五态对拍共同守护该不变量。

## 7. 连跑资源预算

`bench --items 600 --batches 30` 的 `tracemalloc` 峰值内存须保持在 32 MiB（32768 KiB）预算内，单样本内存占用有界、不随提交历史线性膨胀；总耗时与 P95 单批时延由 `BenchReport` 输出并作为回归测试断言。
