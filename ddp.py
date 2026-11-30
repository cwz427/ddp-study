"""极简 DDP —— 本仓库唯一的"演进文件"。每做一次优化 = 一个 git commit，用 `git diff` 看每一步改了什么。

当前版本: v0 Naive DDP（最原始基准，无任何增强）
    init()          : rank0 -> 全体，逐个 broadcast 参数 + buffer，保证起点一致
    pre_forward()   : 每次 forward 前逐个 broadcast buffer（对齐官方 broadcast_buffers=True 语义）
    post_backward() : 等 backward **全部结束**后，逐参数 all_reduce(SUM) 再除以 world

对外接口（后续版本保持不变，harness 无需改动）:
    state = init(model)
    pre_forward(state)
    loss.backward()
    post_backward(state)      # 之后再 optimizer.step()

v0 的已知瓶颈（= 后续优化的靶子）:
    1. 每个参数张量一次 all_reduce -> N 次通信启动延迟 (N*alpha)
    2. 通信与反向计算完全串行，backward 期间网络空闲
    3. 不支持梯度累积 (no_sync)、未用参数自动处理、通信压缩等
"""
from dataclasses import dataclass, field

import torch
import torch.distributed as dist


@dataclass
class DDPState:
    model: torch.nn.Module
    world: int
    params: list            # requires_grad 的参数，顺序由 model.parameters() 决定，各 rank 一致
    buffers: list
    stats: dict = field(default_factory=lambda: {"collectives": 0, "bytes": 0})


def _record(state, t):
    state.stats["collectives"] += 1
    state.stats["bytes"] += t.numel() * t.element_size()


def _broadcast_all(state, tensors):
    for t in tensors:
        if t.numel() == 0:          # 空张量不参与集合通信
            continue
        dist.broadcast(t.detach(), src=0)
        _record(state, t)


def init(model):
    state = DDPState(
        model=model,
        world=dist.get_world_size(),
        params=[p for p in model.parameters() if p.requires_grad],
        buffers=list(model.buffers()),
    )
    with torch.no_grad():
        # 冻结参数也要广播：它们虽不更新，但参与 forward，必须各 rank 一致
        _broadcast_all(state, [*model.parameters(), *state.buffers])
    return state


def pre_forward(state):
    with torch.no_grad():
        _broadcast_all(state, state.buffers)


def post_backward(state):
    if not state.params:            # 全冻结模型：没有梯度要同步
        return

    # ① 对称存在性检查（1 次很小的 all_reduce）：所有 rank 拿到同一份计数，
    #    从而一致地决定"跳过 / 同步 / 报错"。若不做这一步，某 rank 的 grad 为 None 而另一 rank 不是，
    #    后续逐参数 all_reduce 会错配 -> 死锁或静默算错。
    has = torch.tensor([p.grad is not None for p in state.params], dtype=torch.int32)
    dist.all_reduce(has)
    _record(state, has)
    counts = has.tolist()
    bad = [i for i, c in enumerate(counts) if 0 < c < state.world]
    if bad:
        # 所有 rank 在同一位置、同样的集合通信之后一起抛错，不会有挂起的通信
        raise RuntimeError(
            f"[naive-ddp] {len(bad)} 个参数只在部分 rank 上有梯度 (param idx {bad[:8]}...)，"
            f"各 rank 计算图不一致；v0 不支持 find_unused_parameters。"
        )

    # ② 逐参数同步：SUM 后除以 world = 各 rank 梯度的平均
    for p, c in zip(state.params, counts):
        if c == 0:                  # 所有 rank 都没用到：一致跳过，grad 保持 None
            continue
        dist.all_reduce(p.grad)
        p.grad.div_(state.world)
        _record(state, p.grad)
