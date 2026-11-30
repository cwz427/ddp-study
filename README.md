# 从零演进的极简 DDP

唯一的演进文件是 [`ddp.py`](ddp.py)。**每做一次优化 = 一个 git commit**，用 `git log --oneline` 和 `git diff HEAD~1 -- ddp.py`（或 `git diff <旧commit> <新commit> -- ddp.py`）查看每一步改了什么。
其余文件是稳定的公共设施，平时不用动。

| 文件 | 作用 | 是否随优化改动 |
|---|---|---|
| `ddp.py` | DDP 实现，函数式接口：`init / pre_forward / post_backward` | **是**（唯一演进点） |
| `common.py` | 进程启动（mp.spawn + FileStore + gloo）、测试模型、确定性数据、跨 rank 逐比特校验 | 否 |
| `check.py` | 正确性校验：每步 grads + weights 与单进程参考比对，并检查各 rank 逐比特一致；覆盖各类边界场景 | 新特性需要新场景时才改 |
| `bench.py` | 性能压测：`local`（无通信下界）/ `ours` / 官方 `torch` DDP 同口径对比 | 否 |

## 运行

```powershell
python check.py --world 2 3 --steps 5      # 每次改完 ddp.py 必跑
python bench.py --world 2                   # 默认 MLP 1024x8，梯度 32 MiB
python bench.py --world 2 --width 64 --depth 64   # 大量小张量：放大逐张量启动延迟（alpha 项）
```

> [!NOTE]
> 在 Windows 上，gloo 需要在本机回环地址上建立 TCP 连接。如果在受限沙盒里运行，进程会卡在 `init_process_group`；请在普通终端里运行。

## 每次优化的固定流程

1. 修改 `ddp.py`（保持三个接口签名不变）
2. `python check.py` 全部通过（如有新特性，先在 `SCENARIOS` 里加对应场景）
3. `python bench.py`，把结果追加到下方的“演进记录”
4. `git commit -m "vN: <优化名>"`

## 演进路线（提议）

| 版本 | 优化 | 解决的瓶颈 |
|---|---|---|
| **v0** | 朴素实现：backward 结束后逐参数 `all_reduce` | 基准 |
| v1 | 合并通信：展平所有梯度后只做一次 `all_reduce` | N 次启动延迟 `N·α` 变成 1 次 |
| v2 | 分桶（`bucket_cap_mb`） | 避免一次性分配大块临时缓冲；为通信与计算重叠做准备 |
| v3 | 通信与反向重叠：`register_post_accumulate_grad_hook` + 异步 `all_reduce` | 消除通信与反向计算的串行等待 |
| v4 | 持久连续缓冲 / `gradient_as_bucket_view` | 消除每步 `cat`/拷回的分配与拷贝开销 |
| v5 | `no_sync()` 梯度累积 | 累积 k 步只通信 1 次 |
| v6 | `find_unused_parameters` | 支持动态计算图（v0 遇到会对称报错） |
| v7 | 通信钩子：FP16/BF16 压缩、PowerSGD | 降低带宽 β 项 |
| v8 | 按实际梯度就绪顺序重建分桶 / `static_graph` | 避免队头阻塞 |
| 分支 | ZeRO-1 → ZeRO-2 → ZeRO-3/FSDP | 用 ReduceScatter + AllGather 分片显存 |

## 演进记录

### v0 朴素实现

**正确性**（world 2 和 3，各 5 步）：`basic` / `alternating` 两种场景各在 `set_to_none=True/False` 下运行，加上 `unused_everywhere`，与单进程参考的最大差异在 1e-8 量级，且各 rank 逐比特一致。`divergent` 场景（只有部分 rank 用到某参数）在所有 rank 上同时抛出 `RuntimeError`，没有挂起。

**性能**（Windows CPU，gloo 回环，world=2，每个 rank 8 线程，MLP 1024×8：18 个参数张量，梯度 32.09 MiB；两次运行分别统计 20 步和 30 步）：

| impl | median (ms) | mean (ms) | 每步通信 |
|---|---|---|---|
| local | 17.2 / 18.0 | 17.9 / 17.7 | 无 |
| ours v0 | 160.1 / 174.1 | 153.8 / 177.5 | 19 次 all_reduce（18 个梯度 + 1 次存在性检查），32.09 MiB |
| torch DDP | 206.9 / 203.6 | 205.4 / 201.1 | 2 个 bucket |

与官方 DDP 训练 25 和 35 步后，权重差异 `max|w_ours − w_torch| = 0`（world=2 时 ÷2 是精确运算，所以“先求和再除”与官方的“先除再求和”逐比特相同；world=3 时预计会有末位差异）。

**定量分析（α-β 模型，两种配置对照）**：

| 配置 | 张量数 N | 梯度 S | 通信耗时 = ours − local | 主导项 |
|---|---|---|---|---|
| MLP 1024×8 | 18 (+1 次检查) | 32.09 MiB | 174.1 − 18.0 ≈ 156 ms | 带宽 β |
| MLP 64×64 | 130 (+1 次检查) | 1.25 MiB | 76.4 − 11.8 ≈ 64.5 ms | 启动延迟 α |

- 大张量配置：ring all-reduce 每个 rank 的收发量为 2(W−1)/W·S，W=2 时等于 S = 32.09 MiB，折合有效带宽 ≈ 32.09 / 0.156 ≈ 206 MiB/s。
- 小张量配置：带宽部分 ≈ 1.25 / 206 ≈ 6 ms，剩下 ≈ 58.5 ms 来自 131 次启动，得出 α ≈ 58.5 / 131 ≈ **0.45 ms/次**。官方 DDP 只用 2 个 bucket（23.4 ms），比 v0 快 3.3 倍。
- 代回大张量配置：19 × 0.45 ≈ 8.5 ms，只占 156 ms 的约 5%。所以 v1（合并通信）的收益**主要体现在小张量配置上**，在大张量配置上上限约 5%。

> [!WARNING]
> 在大张量配置下，CPU + gloo 回环的“网络传输”本质是 CPU 内存拷贝，会和反向计算抢 CPU 核，所以官方 DDP 的通信重叠在这里反而比 v0 更慢（推测原因：桶拷贝和后台通信线程与计算争用核心，尚未用 profiler 证实）。这一结论**不能**外推到多 GPU 的 NCCL/NVLink/RDMA 场景；本仓库没有在多卡上实测。
