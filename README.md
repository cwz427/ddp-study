# 从零演进的极简 DDP

唯一的演进文件是 [`ddp.py`](ddp.py)。**每做一次优化 = 一个 git commit**，用 `git log --oneline` 和 `git diff HEAD~1 -- ddp.py`（或 `git diff <旧commit> <新commit> -- ddp.py`）查看每一步改了什么。
其余文件是稳定的公共设施，平时不用动。

| 文件 | 作用 | 是否随优化改动 |
|---|---|---|
| `ddp.py` | DDP 实现，函数式接口：`init / pre_forward / post_backward` | **是**（唯一演进点） |
| `common.py` | 进程启动（mp.spawn + FileStore + gloo）、测试模型、确定性数据、跨 rank 逐比特校验 | 否 |
| `check.py` | 正确性校验：每步 grads + weights 与单进程参考比对，并检查各 rank 逐比特一致；覆盖各类边界场景 | 新特性需要新场景时才改 |
| `bench.py` | 性能压测：`local`（无通信下界）/ `base`（git 旧版交错 A/B）/ `ours` / 官方 `torch` DDP 同口径对比 | 仅在升级测时能力时改 |

## 运行

```powershell
python check.py --world 2 3 --steps 5                          # 每次改完 ddp.py 必跑（覆盖混合 dtype / 未用分支 / 发散报错）
python bench.py --world 2 --base HEAD --rounds 3               # 与上一提交交错跑 3 轮同口径 A/B（若尚未提交可用 --base staged）
python bench.py --world 2 --width 64 --depth 64 --base HEAD --rounds 3   # 大量小张量配置（放大启动延迟 alpha 项）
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
| **v1** | 合并通信：按 `dtype` 展平拼接所有张量，每组只做 1 次集合通信 | N 次启动延迟 `N·α` 变成每 `dtype` 1 次 |
| v2 | 分桶（`bucket_cap_mb`） | 限制临时缓冲峰值（消除 `+1×S` 整块分配），避开超大单块传输劣化，为重叠做准备 |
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

---

### v1 合并通信（Coalesced Communication）

**核心改动（`v0 -> v1` 代码级 `diff`）**：用按 `dtype` 分组的拼接通信原语 `_coalesced` 统一替代逐张量循环，把 `init`、`pre_forward` 和 `post_backward` 的集合通信次数从 $O(N)$ 压缩到 $O(\text{\#dtypes})$：

```diff
-def _broadcast_all(state, tensors):
+def _coalesced(state, tensors, collective):
+    groups = {}
     for t in tensors:
-        if t.numel() == 0:          # 空张量不参与集合通信
-            continue
-        dist.broadcast(t.detach(), src=0)
-        _record(state, t)
+        if t.numel() > 0:           # 空张量不参与集合通信；不同 dtype 不能混拼
+            groups.setdefault(t.dtype, []).append(t)
+    for ts in groups.values():
+        flat = torch.cat([t.detach().reshape(-1) for t in ts])       # 拷入：分配 +1*S 临时连续缓冲
+        collective(flat)                                             # 每个 dtype 仅 1 次集合通信
+        _record(state, flat)
+        for t, chunk in zip(ts, flat.split([t.numel() for t in ts])):
+            t.detach().copy_(chunk.view_as(t))                       # 拷回：写回原张量
...
-    # ② 逐参数同步：SUM 后除以 world = 各 rank 梯度的平均
-    for p, c in zip(state.params, counts):
-        if c == 0:                  # 所有 rank 都没用到：一致跳过，grad 保持 None
-            continue
-        dist.all_reduce(p.grad)
-        p.grad.div_(state.world)
-        _record(state, p.grad)
+    # ② 合并同步：所有 rank 都有的梯度拼成一块，1 次 all_reduce(SUM)，整块除以 world 后拷回
+    def all_reduce_mean(flat):
+        dist.all_reduce(flat)
+        flat.div_(state.world)
+
+    _coalesced(state, [p.grad for p, c in zip(state.params, counts) if c], all_reduce_mean)
```

**正确性**（`ToyNet` 新增 `int64` 计数 buffer `counter` 并对 `rank != 0` 显式扰动，`world=2, 3` 各 5 步，12 组场景全通过）：
- 与单进程全批量参考最大误差 `1.49e-08 ~ 5.96e-08`，跨 rank 参数、梯度、双 `dtype` buffer 全部逐比特一致（`rtol=0, atol=0`）；`divergent` 场景在 step 0 对称抛出 `RuntimeError` 无挂起。
- 通信次数账本完全闭合：`init` 2 次（`fp32` 组 + `int64` 组）+ 5 步 ×（`pre_forward` 2 次 + `has` 检查 1 次 + 合并梯度 `all_reduce` 1 次）= **22 次**（`v0` 同配置需 79 次）。

**同进程交错 3 轮 A/B 性能对比**（`bench.py --base staged --rounds 3`，每个 impl 汇总 `3 × 20 = 60` 个测量步，消除系统负载漂移；训练 25 步后 `max|w_ours − w_base| = 0`、`max|w_ours − w_torch| = 0`）：

| 配置 | `local` (无通信) | `base` (v0 逐张量) | `ours` (v1 整块合并) | `torch` DDP | v0 → v1 变化 |
|---|---|---|---|---|---|
| **小张量延迟主导** `MLP 64×64`（130 张量，`1.25 MiB`） | 12.77 / 12.67 ms | 67.66 / 66.04 ms（131 次/步） | **28.99 / 31.49 ms**（2 次/步） | 21.77 / 25.48 ms（2 桶） | **2.33× 端到端加速**（通信耗时缩短 3.38×） |
| **大张量带宽主导** `MLP 1024×8`（18 张量，`32.09 MiB`） | 15.64 / 16.03 ms | **161.36 / 161.41 ms**（19 次/步） | 217.18 / 223.39 ms（2 次/步） | 204.82 / 208.98 ms（2 桶） | **退化 +55.8 ms（慢 34.6%）** |

**定量拆解与探针实证（为什么小张量大幅变快、32 MiB 单块反而退化？）**：

1. **小张量账本（`1.25 MiB`）**：通信+拼拷耗时从 `67.66 − 12.77 = 54.89 ms` 降至 `28.99 − 12.77 = 16.22 ms`，净省 `38.67 ms`，消除了 `130 − 1 = 129` 次逐张量集合通信启动开销。
2. **大张量分阶段探针实测（`MLP 1024×8`，`32.09 MiB`）**：
   - `fwd + bwd`：`13.18 ms`
   - `v0` 逐张量 `all_reduce`（主体为 8 个 `4 MiB` 矩阵）：`151.58 ms`
   - `v1` 拆解：`torch.cat` 拷入 `4.59 ms` + 单次 `32 MiB all_reduce` `168.54 ms` + `split/copy_` 拷回 `3.93 ms` = **`177.06 ms`**
   - 两遍额外内存拷贝（读写总量 $\approx 3 \times 32.09 \approx 96.3\text{ MiB}$）仅占 `8.52 ms`；主要退化来自 **Gloo 在 Windows TCP 回环上跑单块 `32 MiB` 比跑 `8 × 4 MiB` 更慢**。
3. **Gloo 回环消息切块曲线探针（固定总传输量 `32 MiB`，改变单次块大小，15 步中位数）**：

   | 切块方式 | `512 × 64 KiB` | `128 × 256 KiB` | `64 × 512 KiB` | `32 × 1 MiB` | `8 × 4 MiB` (v0 主体) | `2 × 16 MiB` | `1 × 32 MiB` (v1) |
   |---|---|---|---|---|---|---|---|
   | **耗时 (ms)** | 138.85 | **47.90 (最优)** | 54.43 | 241.89 (断崖) | 101.22 | 154.77 | 142.88 |

   过小（`64 KiB`）受启动延迟 $\alpha$ 拖累，过大（`16~32 MiB`）超出 L3 Cache 且单块 Ring 流水粒度过粗（`1 MiB` 处还有回环缓冲阈值断崖）。
4. **峰值内存账本**：`v0` 原地通信，额外梯度缓冲为 `0`，峰值梯度内存 $= 1\times S = 32.09\text{ MiB}$；`v1` 每步 `torch.cat` 额外分配整块连续缓冲 $+1\times S$，峰值梯度内存翻倍至 **$2\times S = 64.18\text{ MiB}$**（若为 7B 模型 FP32 梯度 $S=28\text{ GB}$，`v1` 将瞬间多申请 $28\text{ GB}$ 连续显存导致 OOM）。

> [!IMPORTANT]
> **向 v2（分桶 Bucketing）演进的直接动机**：`v0`（逐张量，耗时卡在 $N\alpha$）和 `v1`（全模型拼成单块，峰值内存 $+1\times S$、大块传输退化、且必须等 backward 全部算完才能发）刚好是两个极端。引入 `bucket_cap_mb` 把张量切成固定上限的分桶，就能同时控住启动次数、临时缓冲上限与单次消息粒度，并为 `v3` 反向计算与通信流水重叠铺平道路。

<!-- test PR from account B -->
