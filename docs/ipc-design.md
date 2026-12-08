# Mini-SGLang 进程间通信设计说明（ZMQ + mp.Queue）

> 本文基于仓库 `HEAD`（本地提交 `c733345`，基线为上游 `sgl-project/mini-sglang@9a91cfa`）的代码整理，
> 所有结论均给出 `file:line` 证据。目标是回答两个问题：
>
> 1. ZMQ 地址与 `mp.Queue` 为什么会同时出现，它们各自负责什么；
> 2. 这些进程、地址、bind/connect、消息在各模式下如何对应，是否存在不一致。

---

## 0. 结论速览

- **ZMQ 与 `mp.Queue` 并存不是设计矛盾，而是分层**：
  - `mp.Queue` 只用于**启动阶段的一次性就绪握手（控制面）**，传输内容是**字符串**，不承载任何请求或张量；
  - ZMQ `ipc://` 承担**运行期的全部数据面消息**（请求、token、结果、TP 广播）。
- 该设计来自**上游 mini-sglang**，不是本地引入；本地三个"注释"提交只做了大规模注释/docstring 改写。
- 五条 ZMQ 地址在两种 tokenizer 模式下的 `bind/connect` 关系是**自洽的**：每条被启用的地址恰好只有一个 bind 方，没有双 bind 或无人 bind。
- 但审计发现若干真实隐患，其中 **P0 是本地提交 `c733345` 把 `import multiprocessing as mp` 误改成裸表达式 `p`**，会让服务端一启动就 `NameError`。详见第 7 节。

---

## 1. 进程拓扑

`launch_server()` 启动的进程（`python/minisgl/server/launch.py:59-103`）：

| 进程 | 数量 | 入口 | 职责 |
|---|---|---|---|
| Frontend（父进程） | 1 | `run_api_server` / uvicorn | HTTP/SSE、分配 uid、收 `UserReply` |
| Scheduler | `world_size`（TP 并行度） | `_run_scheduler` | 推理调度、KV cache、采样 |
| Detokenizer | 1 | `tokenize_worker` | 增量 detokenize |
| Tokenizer | `num_tokenizer`（默认 0） | `tokenize_worker` | 编码请求 |

```
                 ┌──────────────────────────────────┐
 HTTP/SSE ──────▶│ Frontend（父进程，asyncio）        │
                 │ PULL bind  minisgl_3              │
                 │ PUSH bind/conn minisgl_4 | _1     │
                 └───────┬──────────────────▲────────┘
      TokenizeMsg/Abort  │                  │ UserReply
                         ▼                  │
                 ┌──────────────────────────────────┐
                 │ tokenizer×N / detokenizer×1       │
                 │ PULL  minisgl_4 / minisgl_1       │
                 │ PUSH  minisgl_0, minisgl_3        │
                 └───────┬──────────────────▲────────┘
       UserMsg/Abort     │                  │ DetokenizeMsg
                         ▼                  │
                 ┌──────────────────────────────────┐
                 │ Scheduler rank0                   │
                 │ PULL bind minisgl_0               │
                 │ PUSH conn/bind minisgl_1          │
                 │ PUB  bind minisgl_2               │
                 └───────┬──────────────────▲────────┘
                 PUB raw │                  │ SUB
                         ▼                  │
                 ┌──────────────────────────────────┐
                 │ Scheduler rank1..N                │
                 │ SUB connect minisgl_2             │
                 └──────────────────────────────────┘

  子进程 ──"ready" 字符串──▶ mp.Queue ──▶ 父进程（仅启动期）
  scheduler 各 rank ◀── gloo barrier / count broadcast ──▶ tcp://127.0.0.1:(port+1)
```

---

## 2. 通信机制分工

系统里其实有 **4 种** 通信机制，各管一段：

| 机制 | 端点 | 生命周期 | 传输内容 | 代码位置 |
|---|---|---|---|---|
| `multiprocessing.Queue` | 父 ↔ 子 | **仅启动期** | 就绪字符串 | `server/launch.py:57,110-111`；`tokenizer/server.py:78-79` |
| ZMQ over `ipc://` | frontend / tokenizer / detokenizer / scheduler | 全程 | msgpack 序列化的请求与结果 | `utils/mp.py:12-151` |
| ZMQ PUB/SUB | scheduler rank0 → rank1..N | 全程（TP>1） | 原始消息字节 | `scheduler/io.py:66-81,120-134` |
| `torch.distributed` | scheduler 各 rank | 全程 | barrier、消息条数、模型张量 | `scheduler/io.py:95-97,129-130,148-149`；`engine/engine.py:146-180` |

### 为什么 `mp.Queue` 不承载数据

`mp.Queue` 中只出现三种字符串：

- `"Scheduler is ready"`（仅主 rank，`launch.py:24-25`）
- `"Tokenize server <id> is ready"`（每个 tokenizer/detokenizer，`tokenizer/server.py:78-79`）

请求与 token 实际走 ZMQ：tokenizer 把 `UserMsg`（含 `input_ids` 张量）编码后 PUSH 给 scheduler（`tokenizer/server.py:114-127`），scheduler 从 PULL 解码（`scheduler/io.py:53-57`）。`input_ids` 在消息层被序列化成 numpy bytes 随 msgpack 传输（`message/utils.py:43-49,87-94`），与 `mp.Queue` 无关。

---

## 3. 读拓扑前必须知道的 ZMQ 概念

### 3.1 bind vs connect

ZMQ 的地址是**端点描述符**，不是本地网卡绑定：

- **bind 方**：`bind(addr)`，真正**创建**端点。`ipc://` 下会创建对应的 socket 文件；同一地址**只能有一个 bind**。
- **connect 方**：`connect(addr)`，传入的是**对方 bind 的地址**，只是"去连它"。它不创建 socket 文件、不需要自己的 IPC 路径，本地端由内核/ZMQ 分配；允许在 bind 方启动前先 connect（ZMQ 会重连）。

本项目 6 个队列类都是同一行逻辑（`utils/mp.py:21,42,63,93,114,138`）：

```python
self.socket.bind(addr) if create else self.socket.connect(addr)
```

因此：**`create=True` 严格等价 bind，`create=False` 严格等价 connect**。

### 3.2 类型定方向，数量定 fan-in/fan-out

- **方向由 socket 类型决定**：PUSH 只能发、PULL 只能收；PUB 只能发、SUB 只能收。
- **一对多由拓扑决定**：多少端 connect 到同一个 bind 端点。
- `PUSH/PULL` **不是广播**：每条消息只投递给一个对端。
  - 1 个 PULL + N 个 PUSH connect：PULL 端 fair-queue，**多发送者 → 一个接收者（fan-in）**；
  - 1 个 PUSH + N 个 PULL connect：PUSH 端 round-robin，**一个发送者 → 多个接收者，但每条只到一个人（负载均衡）**。
- 真正的"复制给所有人"是 **PUB/SUB**（本项目 TP 广播 `minisgl_2`）。

### 3.3 分发算法是 ZMQ 内置的

- PUSH 的 round-robin、PULL 的 fair-queue 都由 **libzmq 在 socket 层实现**，开发者只需 `bind/connect` + `send/recv`，不需要手写分发代码。
- 轮询只发生在"可用"的 peer 之间；某 peer 发送队列满（`HWM`）时会被跳过。

### 3.4 `ipc://` vs `tcp://`

| 维度 | `ipc://` | `tcp://` |
|---|---|---|
| 底层 | Unix domain socket（`AF_UNIX`） | TCP/IP |
| 范围 | **仅本机** | 可跨机 |
| 地址 | 文件路径 `/tmp/minisgl_0.pid=...` | `host:port` |
| bind 创建 | 文件系统里的 socket 文件 | 监听端口 |
| 性能 | 不走网络协议栈，延迟更低 | 走内核 TCP 栈 |
| 权限 | socket 文件权限 | 防火墙 / TLS |

本项目所有 `minisgl_0..4` 都用 `ipc://`（同机多进程）；`distributed_addr` 用 `tcp://127.0.0.1:(port+1)`，因为 `torch.distributed` 的 rendezvous 需要 TCP。

---

## 4. 地址与链路

### 4.1 地址定义与隔离

地址由前缀 + PID 后缀构成，后缀在**父进程**构造 `ServerArgs` 时求值，并通过 `dataclasses.replace` 复制给所有子进程（`server/launch.py:60-63`），因此同一服务进程树共享一组地址，不同实例按父进程 PID 隔离：

| 名称 | 地址 | 定义位置 |
|---|---|---|
| `zmq_backend_addr` | `ipc:///tmp/minisgl_0.pid=<pid>` | `scheduler/config.py:34-36` |
| `zmq_detokenizer_addr` | `ipc:///tmp/minisgl_1.pid=<pid>` | `scheduler/config.py:38-41` |
| `zmq_scheduler_broadcast_addr` | `ipc:///tmp/minisgl_2.pid=<pid>` | `scheduler/config.py:43-46` |
| `zmq_frontend_addr` | `ipc:///tmp/minisgl_3.pid=<pid>` | `server/args.py:45-48` |
| `zmq_tokenizer_addr` | split：`ipc:///tmp/minisgl_4.pid=<pid>`；shared：等于 `zmq_detokenizer_addr` | `server/args.py:50-57` |

后缀生成本身：`scheduler/config.py:14-18,31`。

### 4.2 五条链路总表

`shared` = `num_tokenizer == 0`（tokenizer 与 detokenizer 共用一个进程）；`split` = `num_tokenizer > 0`。

| 地址 | 链路 | shared 模式 | split 模式 | 消息 |
|---|---|---|---|---|
| `minisgl_0` | tokenizer/detok → scheduler | **PULL bind**：scheduler rank0；**PUSH connect**：detokenizer | **PULL bind**：scheduler rank0；**PUSH connect**：detokenizer + N 个 tokenizer（实际发送者只有 tokenizer） | `UserMsg` / `AbortBackendMsg`，可包成 `BatchBackendMsg` |
| `minisgl_1` | scheduler → detokenizer（shared 下还承载 frontend → tokenizer） | **PULL bind**：detokenizer；**PUSH connect**：scheduler rank0 **和** frontend | **PUSH bind**：scheduler rank0；**PULL connect**：detokenizer | `DetokenizeMsg`；shared 下同一 PULL 还收 `TokenizeMsg` / `AbortMsg` |
| `minisgl_2` | rank0 → rank1..N | TP>1：**PUB bind**：rank0；**SUB connect**：每个非主 rank（`SUBSCRIBE ""`） | 同 shared | 原始 `BaseBackendMsg` 字节；条数另走 gloo |
| `minisgl_3` | tokenizer/detok → frontend | **PULL bind**：frontend；**PUSH connect**：detokenizer + N 个 tokenizer | 同 shared | `UserReply` / `BatchFrontendMsg` |
| `minisgl_4` | frontend → tokenizer | **不使用**（`zmq_tokenizer_addr` 复用 `minisgl_1`） | **PUSH bind**：frontend；**PULL connect**：N 个 tokenizer | `TokenizeMsg` / `AbortMsg` |

补充：

- `minisgl_2` 仅在 `tp_info.size > 1` 时启用；`tp==1` 时既无 bind 也无 connect（`scheduler/io.py:66-81` 的 `if` 不进入）。
- shared 模式下，`minisgl_1` 同一个 PULL socket 同时接 frontend 与 scheduler 两路 PUSH，靠消息类（`TokenizeMsg` vs `DetokenizeMsg`）区分。
- 所有消费端统一用 `BatchTokenizerMsg.decoder` / `BaseBackendMsg.decoder` 等，按 `__type__` 还原具体子类（`message/utils.py:77-101`）。

### 4.3 `create` 开关闭环与 bind 唯一性

`create` 标志在两种模式下严格互补（`server/args.py:59-70` + `scheduler/config.py:53-55`）：

| 开关 | shared | split |
|---|---|---|
| `tokenizer_create_addr` | `True` | `False` |
| `frontend_create_tokenizer_link` | `False` | `True` |
| `backend_create_detokenizer_link` | `False` | `True` |

结论：**每条被启用的地址恰好一个 bind 方**。

- `minisgl_0`：始终 scheduler rank0 bind（`io.py:51-57`，仅 `is_primary()`）；
- `minisgl_1`：shared 由 detokenizer PULL bind，split 由 scheduler rank0 PUSH bind（所有权翻转）；
- `minisgl_3`：始终 frontend PULL bind 一次（`api_server.py:581-587`）；
- `minisgl_4`：split 由 frontend PUSH bind，shared 不使用；
- `minisgl_2`：TP>1 时 rank0 PUB bind，TP==1 不启用。

这些属于设计内的多对一/一对多，不是双 bind。

### 4.4 TP 多卡为什么用两种传输

`scheduler/io.py:112-154`：rank0 从 tokenizer 收到消息后，需要让其他 rank 看到同一批消息：

- **消息体**：rank0 `get_raw()` 拿原始字节，经 `ZmqPubQueue.put_raw()` 原样 PUB；rank>0 从 SUB 收（`io.py:120-121,132-134`）；
- **消息条数**：走 `torch.distributed` 的 CPU gloo `broadcast`（`io.py:129-130,148-149`）。

两条路径在结构上是对称的：blocking 时 rank0 先发 1 条再广播 `count` 再发剩余；rank1 先收 1 条再收 `count` 再收剩余；非 blocking 时两边都跳过首条、只按 `count` 收发。但**它们不是原子的**，见 7.2 的死锁风险。

---

## 5. 启动时序与 ack

```
parse_args（父进程生成 pid 后缀）
  └─ run_api_server
       ├─ 创建 frontend 的 ZMQ 队列（bind minisgl_3；split 下 bind minisgl_4）
       └─ start_backend() = start_subprocess()
            ├─ mp.set_start_method("spawn", force=True)      # launch.py:52
            ├─ ack_queue = mp.Queue()                        # launch.py:57
            ├─ spawn world_size 个 scheduler                 # launch.py:59-69
            ├─ spawn 1 个 detokenizer                        # launch.py:71-87
            ├─ spawn num_tokenizer 个 tokenizer              # launch.py:88-103
            └─ 阻塞收 num_tokenizers + 2 条 ack              # launch.py:105-111
       └─ uvicorn.run(app)                                   # api_server.py:599-600
```

### 为什么是 `num_tokenizers + 2`

- 1 条：**主 rank** scheduler 的 ack（非主 rank 不发，`launch.py:24-25`）；
- 1 条：detokenizer 的 ack；
- `num_tokenizers` 条：每个 tokenizer 一条。

非主 rank 不发 ack 的原因：所有 rank 在 `Scheduler` 构造后先执行 `sync_all_ranks()`（gloo barrier，`launch.py:21-25`；`io.py:95-97`），主 rank 在 barrier 返回后才 ack，因此这 1 条 ack 已隐含"所有 TP rank 完成初始化"。

### spawn 相关

- `set_start_method("spawn", force=True)` 在创建任何 `mp.Queue` / `Process` 之前调用，顺序本身安全；
- 目标函数 `_run_scheduler` / `tokenize_worker` 都是模块级函数，`ServerArgs` 是可 pickle 的 frozen dataclass；
- `mp.Queue` 作为 spawn 的进程参数传递是安全的；
- 隐患是 `force=True` 会强制覆盖宿主已选的启动方式，且这是库函数内部的全局副作用。

---

## 6. 消息序列化

`message/utils.py`：

- 每条消息编码为 `{"__type__": "<ClassName>", ...字段}`；
- `dict / list / tuple / int / float / str / bool / None / bytes` 递归处理；
- 一维 `torch.Tensor` 编码为 `{"__type__": "Tensor", "buffer": bytes, "dtype": "torch.int32"}`，反序列化时 `np.frombuffer` 后 copy 回 `torch.Tensor`；
- 外层用 `msgpack.packb(..., use_bin_type=True)`，ZMQ 传输原始 bytes。

限制：当前只支持一维 Tensor；`dtype` 通过 `getattr(np, name)` 还原，**numpy 没有 `bfloat16`**，若将来用它传 bf16 张量会失败。目前只传 `int32` 的 `input_ids`，暂不触发。

---

## 7. 一致性审计

### 7.1 通过项

- `create=True` ≡ bind、`create=False` ≡ connect（`utils/mp.py:21,42,63,93,114,138`）。
- 两种模式下每条被启用地址恰好一个 bind 方，无双 bind（见 4.3）。
- ack 数量 `num_tokenizers + 2` 与进程启动数量一致，且与 `world_size` 无关（非主 rank 不发 ack）。
- 多卡消息体（ZMQ）与条数（gloo）在阻塞/非阻塞两条路径上语义对称。
- 结果回送只有 rank0 执行，从 rank 的 `send_result` 是 no-op（`io.py:156-166`）。
- `offline_mode=True` 时完全跳过 ZMQ，改用 `offline_receive_msg` / `offline_send_result`（`io.py:45-49`；`llm/llm.py:57-64`）。

### 7.2 风险与已知问题

| 级别 | 问题 | 证据 | 影响 |
|---|---|---|---|
| **P0** | `launch.py:48` 为裸表达式 `p`，由本地提交 `c733345` 把 `import multiprocessing as mp` 误改而来；`p` 在模块与函数内均无绑定 | `server/launch.py:48`；`ruff --select F821` 报错；`start_subprocess` 在启动时被调用（`api_server.py:596`） | **服务端启动即 `NameError`**，100% 不可用 |
| **P1** | TP>1 的 PUB/SUB slow-joiner 可能死锁：rank0 先 PUB 首条再广播条数，从 rank 先阻塞 SUB 再参与 broadcast；barrier 只保证 socket 创建，不保证订阅已传播 | `io.py:119-121,129-130,143-149`；`utils/mp.py:105-140`（PUB 无 HWM/无回执，SUB 无确认） | 首条广播被丢弃时，从 rank 永久阻塞在 `get`，rank0 永久阻塞在 `broadcast` |
| **P1** | `num_tokenizer < 0` 无校验：argparse 只按 int 解析，`share_tokenizer` 只判断 `== 0` | `server/args.py:37-43,180-186` | 负数落入 split 模式，`range(-1)` 不启动 tokenizer，`minisgl_4` 的 PULL 无人 connect，请求永久挂起 |
| **P1** | 启动 ack 无超时；非主 rank 在 barrier 之后、`run_forever` 之前失败无法被父进程发现 | `launch.py:110-111`；`launch.py:24-25` | 子进程崩溃时父进程永久挂起；或 HTTP 已就绪但某 rank 已失效 |
| **P2** | scheduler 侧 ZMQ socket 无 `stop()`；tokenizer 仅有 `except KeyboardInterrupt: pass`，无 `finally` | `io.py:53-81`；`scheduler/scheduler.py:150-153`；`tokenizer/server.py:81-137`；仅前端 `api_server.py:317-320` 关闭 | 退出时资源依赖进程回收，不属于优雅关闭 |
| **P2** | 离线路径 `EngineConfig.distributed_addr` 固定 `tcp://127.0.0.1:2333` | `engine/config.py:80-82`；`llm/llm.py:57-64` | 多实例并发离线推理会抢占同一端口 |
| **P2** | 所有 ZMQ `recv` 均为阻塞、无超时/重连/健康检查 | `utils/mp.py:66-68,142-144`；`io.py:107,120,145,153`；`tokenizer/server.py:84` | 对端死亡时永久阻塞 |
| **P3** | `ExitMsg` 从未被任何代码发送，`Scheduler` 中的优雅退出分支不可达 | `scheduler/scheduler.py:196-197`；全仓无发送点 | 服务模式不会走优雅退出 |
| **P3** | 子进程 `daemon=False` 且父进程不保存句柄、不 join/terminate；`set_start_method(force=True)` 为全局强制 | `launch.py:64-103`；`launch.py:52` | 父进程异常退出时子进程可能成为孤儿；仅有 shell 模式用 psutil 清理（`api_server.py:548-557`） |
| **P3** | 序列化不支持 `bfloat16` | `message/utils.py:87-94` | 仅当将来用该通道传 bf16 张量时触发 |

> 写作时的仓库状态：`HEAD c733345` 含 P0 问题；工作区存在一处**未提交**的一行修复（`launch.py:48` 已改回 `import multiprocessing as mp`）。提交或部署前请确认使用哪一版。

---

## 8. 本地提交审计（git / AST）

`git log`：`9a91cfa`（上游）→ `1a301b8` → `f2fb2e4` → `c733345`。

对 55 个被改 `.py` 文件做"剥离 docstring 后的 AST 对比"：

| 提交 | 改动文件 | 非注释语义差异 |
|---|---|---|
| `1a301b8` | 1 | 0（仅行尾 `#`） |
| `f2fb2e4` | 55 | 2 个文件：`attention/base.py`、`kvcache/base.py`，均为 `...` → docstring，**运行期等价** |
| `c733345` | 55 | **1 个文件**：`server/launch.py` 的 `import multiprocessing as mp` → 裸 `p` |

结论：核心设计（ZMQ + `mp.Queue` 分层）与全部 IPC 逻辑来自上游；本地改动是一次覆盖 55 个文件的大规模注释/docstring 改写，唯一真正的语义破坏是 `p`。这类"逐行中文注释 + 全文件 docstring + 注释与代码不一致"的痕迹，与批量 AI 改写相符；`ruff` 的 `F821` 本可拦住它，说明改写后没有做静态检查或启动验证。

---

## 9. 修复与改进建议

1. **P0 修复**（`launch.py:48`）：删除该行，或恢复
   ```python
   import multiprocessing as mp
   ```
   模块顶部第 4 行已有 `import multiprocessing as mp`，直接删除也安全。
2. **CI**：加入 `ruff check --select F821,F401`，可自动拦住未定义名。
3. **启动健壮性**：给 `ack_queue.get()` 加 `timeout`，保存 `mp.Process` 句柄并检查 `is_alive()`；为 TP>1 的从 rank 增加独立健康信号。
4. **PUB/SUB 握手**：rank0 首次广播前增加"订阅已建立"的显式同步（如 rank1 先发一条 ready 或使用 XPUB/XSUB + 订阅计数），并设置合理 HWM。
5. **参数校验**：`--num-tokenizer` 校验 `>= 0`。
6. **退出清理**：为 scheduler 的 ZMQ socket 增加 `stop()`，tokenizer 用 `finally` 关闭；服务模式在 lifespan 中通知/回收子进程。

---

## 10. 代码位置索引

| 文件 | 内容 |
|---|---|
| `python/minisgl/server/launch.py` | 进程启动、`mp.Queue` ack、spawn |
| `python/minisgl/server/args.py` | CLI 参数、frontend/tokenizer 地址、create 开关 |
| `python/minisgl/scheduler/config.py` | backend/detokenizer/broadcast 地址、PID 后缀 |
| `python/minisgl/scheduler/io.py` | rank0/rank1 收发、TP 广播、barrier |
| `python/minisgl/tokenizer/server.py` | tokenizer/detokenizer 主循环、ZMQ 队列 |
| `python/minisgl/server/api_server.py` | FastAPI/SSE、frontend ZMQ 队列、监听任务 |
| `python/minisgl/utils/mp.py` | ZMQ PUSH/PULL/PUB/SUB 及 asyncio 封装 |
| `python/minisgl/message/*.py` | 消息类型与 msgpack 序列化 |
| `python/minisgl/engine/engine.py` | `torch.distributed` 初始化与 TP 通信 |
