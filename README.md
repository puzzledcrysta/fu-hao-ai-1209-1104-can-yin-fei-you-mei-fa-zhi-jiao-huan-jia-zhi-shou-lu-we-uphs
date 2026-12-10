> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# biodiesel_yield_sync — 餐饮废油酶法酯交换甲酯收率微批梯度累积与数值对齐系统

面向餐饮废油（WCO）酶法酯交换工艺的多反应釜脂肪酸甲酯（FAME）收率建模与微批参数同步引擎。系统基于 Python 3.11 纯标准库与 SQLite WAL 持久化构建，支持多釜分片微批切片、空槽掩码零贡献过滤、高偏移工艺传感稳健归一化、跨切批/乱序/分片确定性梯度归约、高酸价异常釜体降权隔离、酶活配方版本锁定与回滚对账。

## 快速开始（本机纯 Python，免容器直跑）

确认本机已安装 Python 3.11+（零第三方依赖，无需额外安装包）：

```bash
# 1. 运行全量单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 若本机装有 pytest，也可直接执行
PYTHONPATH=src pytest -q

# 3. 跑通餐饮废油多反应釜酶法酯交换主链路演示
PYTHONPATH=src python3 -m biodiesel_yield_sync.cli demo

# 4. 执行可配置规模的吞吐、P95 时延与 tracemalloc 内存基准
PYTHONPATH=src python3 -m biodiesel_yield_sync.cli bench --items 600 --batches 30

# 5. 执行五态数值对拍与换版/回滚冲突故障回放
PYTHONPATH=src python3 -m biodiesel_yield_sync.cli fault-replay

# 6. 启动本地标准库 HTTP 诊断与同步服务（默认端口 18483）
PYTHONPATH=src python3 -m biodiesel_yield_sync.cli serve --host 127.0.0.1 --port 18483
```

## 系统模块与工艺职责

代码位于 `src/biodiesel_yield_sync/`，按反应釜进料与甲酯收率同步流程划分为八个物理独立的业务子包，跨模块协作仅通过各自公开的 `contracts` 与 `service` 接口完成：

- `lipid_batch`：餐饮废油进料微批切片、反应釜分片路由、空槽掩码（`is_void_slot`）标记与批次截止时间窗裁剪。
- `enzyme_scale`：绑定当前酶活配方版本的进料特征归一化（游离脂肪酸 FFA、醇油摩尔比、脂肪酶投加量、微量水分 ppm、反应温度与搅拌转速）、传感器哨兵值过滤与零方差保护。
- `reactor_sum`：多反应釜体积加权甲酯收率梯度确定性归约器，保障逐条、微批、合批、乱序与分片归约结果一致。
- `acid_gate`：高游离脂肪酸与高水分异常反应釜的软降权与硬隔离裁决，保留长尾高酸餐饮废油有效样本并拦截皂化/失活釜体。
- `ester_step`：微批梯度累积、L2 范数裁剪、脂肪酶失活衰减学习率步进、酶活配方版本强校验与乐观锁检查点提交。
- `kettle_store`：SQLite WAL 事务存储（`enzyme_profiles`、`fame_checkpoints`、`kettle_commit_history`、`isolated_lots`、`batch_holds`、`retest_lots`），提供幂等批次去重、乐观锁并发保护、版本回滚隔离与单版本对账快照。
- `yield_check`：批前/批后甲酯收率预测残差对比、对账摘要签发、确定性放行裁决、异常批次挂起及回滚水位核验。
- `retest_desk`：待复测批次票据登记、在线梯度排除掩码（不阻塞同釜其他批次）以及换版/回滚/新批次上线后的复测沿用裁决与依据说明。
- `ester_probe`：五态等价对拍探测、并发换版回滚故障回放、复测裁决/快照并发/放行顺序不变量探针与有界内存基准评估。

## HTTP 接口清单

服务基于 Python 标准库 `http.server.ThreadingHTTPServer` 监听 `18483` 端口：

- `GET /healthz`：服务活性与数据库 WAL 状态检查。
- `GET /routes`：返回全部可用端点及请求说明。
- `POST /api/ester/lots`：提交餐饮废油反应釜微批样本，执行归一化、复测掩码、酸价门控、确定性归约与幂等检查点更新，响应附带对账摘要、挂起台账与确定性放行裁决。
- `GET /api/ester/profiles`：查询当前生效与历史酶活配方版本及最新甲酯模型检查点。
- `POST /api/ester/rollback`：将生效酶活配方与检查点回滚至指定修订版本，并自动隔离失效提交记录、重开受影响复测票据。
- `GET /api/ester/reconcile`：基于单一对账快照拉取实际生效版本的对账报告、挂起台账、待复测票据与回滚水位核验摘要（`?include_rolled_back=true` 才附带已撤批次）。
- `POST /api/ester/retest/register`：登记待复测批次，幂等开票并将其排除出在线梯度。
- `GET /api/ester/retest`：按状态查询复测票据。
- `POST /api/ester/retest/adjudicate`：裁决复测结果在换版/回滚/新批次上线后能否沿用，并给出 `basis_code` 依据。

详细设计边界与接口契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 可选容器部署（Docker Compose）

若需以单容器方式启动服务（无需外部数据库或消息中间件，默认映射宿主机 `18483` 端口）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18483/healthz
```
