"""稳定的公共设施（不随 ddp.py 演进而改动）：进程启动、模型、数据、跨 rank 校验工具。"""
import datetime
import os
import shutil
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- 启动器
def _entry(rank, fn, world, store_path, args):
    # 每个 rank 限制线程数，避免多进程在 CPU 上互相抢核造成测时抖动
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(world, 2)))
    dist.init_process_group(
        "gloo", init_method=f"file:///{store_path}", rank=rank, world_size=world,
        timeout=datetime.timedelta(seconds=120),
    )
    try:
        fn(rank, world, *args)
    finally:
        dist.destroy_process_group()


def launch(fn, world, *args):
    """用 FileStore 而非固定 TCP 端口，避免端口冲突；fn 必须是模块顶层函数（Windows spawn 需可 pickle）。"""
    tmp = tempfile.mkdtemp(prefix="ddp_store_")
    store = os.path.join(tmp, "store").replace("\\", "/")
    try:
        mp.spawn(_entry, args=(fn, world, store, args), nprocs=world, join=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- 模型
class ToyNet(nn.Module):
    """正确性校验用：覆盖 冻结参数 / 确定性 buffer / 混合 dtype buffer / 可选分支（未用参数）。"""

    def __init__(self, d_in=16, d_h=32, d_out=4):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_h)
        self.norm = nn.LayerNorm(d_h)
        self.frozen = nn.Linear(d_h, d_h)
        self.frozen.requires_grad_(False)
        self.fc2 = nn.Linear(d_h, d_h)
        self.branch = nn.Linear(d_h, d_h)
        self.head = nn.Linear(d_h, d_out)
        self.register_buffer("scale", torch.ones(d_h))
        # int64 buffer（不参与 forward）：检验合并通信的按 dtype 分组路径
        self.register_buffer("counter", torch.zeros(3, dtype=torch.long))

    def forward(self, x, use_branch=True):
        h = F.relu(self.norm(self.fc1(x)))
        h = h + self.frozen(h)
        h = F.relu(self.fc2(h)) * self.scale
        if use_branch:
            h = h + self.branch(h)
        return self.head(h)


def make_mlp(d_in, width, depth, d_out):
    """压测用：depth 个 width x width 的 Linear。"""
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------- 数据
def global_batch(step, world, b_local, d_in, d_out, seed=0):
    """每一步的全局 batch 由 (seed, step) 唯一确定；rank r 取第 r 段，单进程参考取整段。"""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    x = torch.randn(world * b_local, d_in, generator=g)
    y = torch.randn(world * b_local, d_out, generator=g)
    return x, y


def local_slice(t, rank, b_local):
    return t[rank * b_local:(rank + 1) * b_local]


# ----------------------------------------------------------------------------- 跨 rank 校验
def assert_rank_equal(tensors, what):
    """逐比特校验所有 rank 上的张量完全一致（rtol=0, atol=0）。

    先 all_gather 一个"是否为 None"的掩码：不对称的 None 会在所有 rank 上同时报错，
    而不是让校验器自己因 all_gather 形状不一致而死锁。
    """
    world = dist.get_world_size()
    mask = torch.tensor([t is not None for t in tensors], dtype=torch.int32)
    masks = [torch.empty_like(mask) for _ in range(world)]
    dist.all_gather(masks, mask)
    if any(not torch.equal(m, masks[0]) for m in masks):
        raise AssertionError(f"[{what}] 各 rank 的 None 分布不一致: {[m.tolist() for m in masks]}")
    present = [t.detach().reshape(-1) for t in tensors if t is not None]
    if not present:
        return
    flat = torch.cat(present)
    outs = [torch.empty_like(flat) for _ in range(world)]
    dist.all_gather(outs, flat)
    for r, o in enumerate(outs):
        if not torch.equal(o, outs[0]):
            raise AssertionError(f"[{what}] rank {r} 与 rank 0 不逐比特一致, max|diff|={(o - outs[0]).abs().max():.3e}")
