"""极简 DDP —— 本仓库唯一的"演进文件"。每做一次优化 = 一个 git commit，用 `git diff` 看每一步改了什么。

当前版本: v1 合并通信 (Coalesced)
    init()          : 参数 + buffer 按 dtype 拼成连续缓冲，每个 dtype 只 broadcast 1 次
    pre_forward()   : buffer 合并广播（对齐官方 broadcast_buffers=True 语义）
    post_backward() : backward 全部结束后，把所有梯度拼成一块，1 次 all_reduce 后再拷回

对外接口（后续版本保持不变，harness 无需改动）:
    state = init(model)
    pre_forward(state)
    loss.backward()
    post_backward(state)      # 之后再 optimizer.step()

v0 -> v1 解决了: 每个参数张量一次 all_reduce 的 N*alpha 启动延迟 -> 每个 dtype 1 次
v1 的已知瓶颈（= 后续优化的靶子）:
    1. 每步 torch.cat 临时分配一整块梯度大小的缓冲，并多出"拷入 + 拷回"两遍内存拷贝
    2. 一整块缓冲必须等 backward 全部结束才能发，通信与反向计算仍完全串行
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


def _coalesced(state, tensors, collective):
    """把同 dtype 的张量拼成一块连续缓冲，做 1 次集合通信，再按原形状拷回原处。

    必须按 dtype 分组：torch.cat 不能拼不同 dtype（如 fp32 权重 + int64 计数 buffer）。
    分组顺序由 tensors 的顺序决定，各 rank 一致 -> 集合通信一一对应。
    """
    groups = {}
    for t in tensors:
        if t.numel() > 0:           # 空张量不参与集合通信
            groups.setdefault(t.dtype, []).append(t)
    for ts in groups.values():
        flat = torch.cat([t.detach().reshape(-1) for t in ts])       # 拷入：临时连续缓冲
        collective(flat)
        _record(state, flat)
        for t, chunk in zip(ts, flat.split([t.numel() for t in ts])):
            t.detach().copy_(chunk.view_as(t))                       # 拷回：写回原张量


def _broadcast_from_rank0(flat):
    dist.broadcast(flat, src=0)


def init(model):
    state = DDPState(
        model=model,
        world=dist.get_world_size(),
        params=[p for p in model.parameters() if p.requires_grad],
        buffers=list(model.buffers()),
    )
    with torch.no_grad():
        # 冻结参数也要广播：它们虽不更新，但参与 forward，必须各 rank 一致
        _coalesced(state, [*model.parameters(), *state.buffers], _broadcast_from_rank0)
    return state


def pre_forward(state):
    with torch.no_grad():
        _coalesced(state, state.buffers, _broadcast_from_rank0)


def post_backward(state):
    if not state.params:            # 全冻结模型：没有梯度要同步
        return

    # ① 对称存在性检查（1 次很小的 all_reduce）：所有 rank 拿到同一份计数，
    #    从而一致地决定"跳过 / 同步 / 报错"，并保证各 rank 拼出的缓冲布局完全相同。
    has = torch.tensor([p.grad is not None for p in state.params], dtype=torch.int32)
    dist.all_reduce(has)
    _record(state, has)
    counts = has.tolist()
    bad = [i for i, c in enumerate(counts) if 0 < c < state.world]
    if bad:
        # 所有 rank 在同一位置、同样的集合通信之后一起抛错，不会有挂起的通信
        raise RuntimeError(
            f"[naive-ddp] {len(bad)} 个参数只在部分 rank 上有梯度 (param idx {bad[:8]}...)，"
            f"各 rank 计算图不一致；当前版本不支持 find_unused_parameters。"
        )

    # ② 合并同步：所有 rank 都有的梯度拼成一块，1 次 all_reduce(SUM)，整块除以 world 后拷回
    #    所有 rank 都没用到的参数：一致跳过，grad 保持 None
    def all_reduce_mean(flat):
        dist.all_reduce(flat)
        flat.div_(state.world)

    _coalesced(state, [p.grad for p, c in zip(state.params, counts) if c], all_reduce_mean)
