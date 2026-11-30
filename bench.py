"""性能压测（与官方 DDP 同口径）：python bench.py --world 2 --width 1024 --depth 8 --batch 32

impl:
  local : 不做任何通信，纯计算下界（各 rank 权重会发散，仅用于测时）
  base  : 旧版本 ddp.py，从 git 读取（--base HEAD / --base HEAD~1 / --base staged=暂存区）
  ours  : 工作区当前的 ddp.py
  torch : 官方 torch.nn.parallel.DistributedDataParallel（默认 bucket_cap_mb=25）
测时口径：每步前 barrier 对齐起跑线；步时取各 rank 的 max（由最慢 rank 决定）；
          --rounds R 时把所有 impl 轮流跑 R 轮（交错执行抵消机器负载漂移），
          每个 impl 汇总 R * iters 个测量步，报告 median + mean。
"""
import argparse
import importlib.util
import os
import shutil
import statistics
import subprocess
import tempfile
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

import ddp
from common import global_batch, launch, local_slice, make_mlp


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_impl(rank, world, impl, a, impl_mod):
    torch.manual_seed(0)                    # 所有 impl 从同一初始化出发
    model = make_mlp(a.d_in, a.width, a.depth, a.d_out)
    state, net = None, model
    if impl in ("ours", "base"):
        state = impl_mod.init(model)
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
            impl_mod.pre_forward(state)
        F.mse_loss(net(xl), yl).backward()
        if state is not None:
            impl_mod.post_backward(state)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step >= a.warmup:
            times.append(time.perf_counter() - t0)

    tt = torch.tensor(times, dtype=torch.float64)
    dist.all_reduce(tt, op=dist.ReduceOp.MAX)
    if state is not None:
        comm = (f"{(state.stats['collectives'] - stats0['collectives']) / a.iters:.0f} 次集合通信/步, "
                f"{(state.stats['bytes'] - stats0['bytes']) / a.iters / 2**20:.2f} MiB/步")
    elif impl == "torch":
        # 从官方 Reducer 动态读取桶数，不手写
        comm = f"{len(net.reducer._get_zeros_like_grad_buckets())} 个 bucket -> 同数量 all_reduce/步"
    else:
        comm = "无通信"
    weights = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    return [t * 1e3 for t in tt.tolist()], comm, weights


def worker(rank, world, a, base_path):
    mods = {"ours": ddp, "base": load_module(base_path, "ddp_base") if base_path else None}
    ms = {impl: [] for impl in a.impls}
    comm, weights = {}, {}
    for _ in range(a.rounds):
        for impl in a.impls:
            t, comm[impl], weights[impl] = run_impl(rank, world, impl, a, mods.get(impl))
            ms[impl] += t
    if rank != 0:
        return
    n_tensors = sum(1 for _ in make_mlp(a.d_in, a.width, a.depth, a.d_out).parameters())
    n_bytes = weights[a.impls[0]].numel() * 4
    print(f"world={world}  MLP width={a.width} depth={a.depth}  参数张量 {n_tensors} 个, "
          f"梯度 {n_bytes / 2**20:.2f} MiB (fp32)  local batch={a.batch}  threads/rank={torch.get_num_threads()}  "
          f"warmup={a.warmup} iters={a.iters} rounds={a.rounds}" + (f"  base={a.base}" if a.base else ""))
    print(f"{'impl':<6} {'median(ms)':>11} {'mean(ms)':>9}   comm")
    for impl in a.impls:
        print(f"{impl:<6} {statistics.median(ms[impl]):>11.2f} {statistics.mean(ms[impl]):>9.2f}   {comm[impl]}")
    for other in ("base", "torch"):
        if "ours" in weights and other in weights:
            d = (weights["ours"] - weights[other]).abs().max().item()
            print(f"同口径一致性: 训练 {a.warmup + a.iters} 步后 max|w_ours - w_{other}| = {d:.2e}")


def export_base(rev, tmp):
    """从 git 导出旧版 ddp.py；rev='staged' 表示暂存区。"""
    spec = ":ddp.py" if rev == "staged" else f"{rev}:ddp.py"
    src = subprocess.run(["git", "show", spec], capture_output=True, check=True).stdout
    path = os.path.join(tmp, "ddp_base.py")
    with open(path, "wb") as f:
        f.write(src)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--impls", nargs="+", default=None, help="默认: local [base] ours torch")
    ap.add_argument("--base", default=None, help="git 版本，如 HEAD / HEAD~1 / staged")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--d_in", type=int, default=1024)
    ap.add_argument("--d_out", type=int, default=16)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    if a.impls is None:
        a.impls = ["local"] + (["base"] if a.base else []) + ["ours", "torch"]
    tmp = tempfile.mkdtemp(prefix="ddp_base_")
    try:
        base_path = export_base(a.base, tmp) if "base" in a.impls else None
        launch(worker, a.world, a, base_path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
