"""性能压测（与官方 DDP 同口径）：python bench.py --world 2 --width 1024 --depth 8 --batch 32

impl:
  local : 不做任何通信，纯计算下界（各 rank 权重会发散，仅用于测时）
  ours  : 本仓库 ddp.py 当前版本
  torch : 官方 torch.nn.parallel.DistributedDataParallel（默认 bucket_cap_mb=25）
测时口径：每步前 barrier 对齐起跑线；步时取各 rank 的 max（由最慢 rank 决定）；
          warmup 之后统计 >=15 步的 median + mean。
"""
import argparse
import statistics
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

import ddp
from common import global_batch, launch, local_slice, make_mlp


def run_impl(rank, world, impl, a):
    torch.manual_seed(0)                    # 三种 impl 从同一初始化出发
    model = make_mlp(a.d_in, a.width, a.depth, a.d_out)
    state, net = None, model
    if impl == "ours":
        state = ddp.init(model)
    elif impl == "torch":
        net = DistributedDataParallel(model)
    opt = torch.optim.SGD(net.parameters(), lr=1e-3)

    times, stats0 = [], None
    for step in range(a.warmup + a.iters):
        if step == a.warmup and state is not None:
            stats0 = dict(state.stats)
        x, y = global_batch(step, world, a.batch, a.d_in, a.d_out)
        xl, yl = local_slice(x, rank, a.batch), local_slice(y, rank, a.batch)
        dist.barrier()
        t0 = time.perf_counter()
        if state is not None:
            ddp.pre_forward(state)
        F.mse_loss(net(xl), yl).backward()
        if state is not None:
            ddp.post_backward(state)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step >= a.warmup:
            times.append(time.perf_counter() - t0)

    tt = torch.tensor(times, dtype=torch.float64)
    dist.all_reduce(tt, op=dist.ReduceOp.MAX)
    ms = [t * 1e3 for t in tt.tolist()]
    info = {"median": statistics.median(ms), "mean": statistics.mean(ms)}
    if impl == "ours":
        info["comm"] = (f"{(state.stats['collectives'] - stats0['collectives']) / a.iters:.0f} 次 all_reduce/步, "
                        f"{(state.stats['bytes'] - stats0['bytes']) / a.iters / 2**20:.2f} MiB/步")
    elif impl == "torch":
        # 从官方 Reducer 动态读取桶数，不手写
        info["comm"] = f"{len(net.reducer._get_zeros_like_grad_buckets())} 个 bucket -> 同数量 all_reduce/步"
    else:
        info["comm"] = "无通信"
    weights = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    return info, weights


def worker(rank, world, a):
    results, weights = {}, {}
    for impl in a.impls:
        results[impl], weights[impl] = run_impl(rank, world, impl, a)
    if rank != 0:
        return
    n_tensors = sum(1 for _ in make_mlp(a.d_in, a.width, a.depth, a.d_out).parameters())
    n_bytes = weights[a.impls[0]].numel() * 4
    print(f"world={world}  MLP width={a.width} depth={a.depth}  参数张量 {n_tensors} 个, "
          f"梯度 {n_bytes / 2**20:.2f} MiB (fp32)  local batch={a.batch}  "
          f"threads/rank={torch.get_num_threads()}  warmup={a.warmup} iters={a.iters}")
    print(f"{'impl':<6} {'median(ms)':>11} {'mean(ms)':>9}   comm")
    for impl, r in results.items():
        print(f"{impl:<6} {r['median']:>11.2f} {r['mean']:>9.2f}   {r['comm']}")
    if "ours" in weights and "torch" in weights:
        d = (weights["ours"] - weights["torch"]).abs().max().item()
        print(f"同口径一致性: 训练 {a.warmup + a.iters} 步后 max|w_ours - w_torch| = {d:.2e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--impls", nargs="+", default=["local", "ours", "torch"])
    ap.add_argument("--d_in", type=int, default=1024)
    ap.add_argument("--d_out", type=int, default=16)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    launch(worker, ap.parse_args().world, ap.parse_args())
