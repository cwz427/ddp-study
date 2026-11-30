"""正确性校验（每次修改 ddp.py 后必跑）：python check.py --world 2 3 --steps 5

每一步同时做两类强校验：
  A. 与单进程全批量参考对比（grads + weights，allclose）
       - 各 rank 本地 loss 取 mean、本地 batch 等大 => 各 rank 梯度的平均 == 全局 batch 的梯度
  B. 跨 rank 逐比特一致（grads + weights + buffers，torch.equal，rtol=0, atol=0）
"""
import argparse
import copy

import torch
import torch.nn.functional as F

import ddp
from common import ToyNet, assert_rank_equal, global_batch, launch, local_slice

D_IN, D_H, D_OUT, B_LOCAL, LR = 16, 32, 4, 8, 0.05
RTOL, ATOL = 1e-5, 1e-6

# (名称, zero_grad 是否 set_to_none, 分支开关 fn(rank, step), 是否预期抛 RuntimeError)
SCENARIOS = [
    ("basic",            True,  lambda r, s: True,        False),
    ("basic",            False, lambda r, s: True,        False),
    ("alternating",      True,  lambda r, s: s % 2 == 0,  False),  # 所有 rank 同步地交替使用分支
    ("alternating",      False, lambda r, s: s % 2 == 0,  False),
    ("unused_everywhere", True, lambda r, s: False,       False),  # 分支永不使用 -> grad 一致为 None
    ("divergent",        True,  lambda r, s: r == 0,      True),   # 仅 rank0 用分支 -> 必须对称报错且不挂起
]


def make_model(rank):
    torch.manual_seed(1234 + rank)          # 各 rank 初始化故意不同
    m = ToyNet(D_IN, D_H, D_OUT)
    if rank != 0:
        m.scale.fill_(99.0)                 # 扰动确定性 buffer，防止"默认值相同"导致广播校验假阳性
        m.counter.fill_(7 + rank)           # int64 buffer 同样扰动
    return m


def assert_close_to_ref(xs, refs, what):
    for i, (a, b) in enumerate(zip(xs, refs)):
        if (a is None) != (b is None):
            raise AssertionError(f"[{what}] 第 {i} 个张量 None 状态与参考不一致")
        if a is not None:
            torch.testing.assert_close(a, b, rtol=RTOL, atol=ATOL, msg=lambda m: f"[{what}] #{i}: {m}")


def run_scenario(rank, world, steps, name, set_to_none, branch_fn, expect_error):
    model = make_model(rank)
    before = copy.deepcopy(model.state_dict())
    state = ddp.init(model)

    # ---- 初始广播校验：rank0 自身不变 + 全体逐比特一致 => 全体 == rank0 的原始值
    if rank == 0:
        for k, v in model.state_dict().items():
            assert torch.equal(v, before[k]), f"rank0 的 {k} 被广播改动了"
    assert_rank_equal([*model.parameters(), *model.buffers()], f"{name}/init")

    ref = copy.deepcopy(model)              # 单进程参考，从同一起点出发
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    ref_opt = torch.optim.SGD(ref.parameters(), lr=LR, momentum=0.9)

    for step in range(steps):
        x, y = global_batch(step, world, B_LOCAL, D_IN, D_OUT)
        use_branch = branch_fn(rank, step)

        ddp.pre_forward(state)
        loss = F.mse_loss(model(local_slice(x, rank, B_LOCAL), use_branch=use_branch), local_slice(y, rank, B_LOCAL))
        loss.backward()
        try:
            ddp.post_backward(state)
        except RuntimeError as e:
            if expect_error:
                return f"按预期对称抛出 RuntimeError (step {step})"
            raise
        if expect_error:
            raise AssertionError(f"[{name}] 预期抛 RuntimeError 但没有")

        F.mse_loss(ref(x, use_branch=use_branch), y).backward()

        params, ref_params = list(model.parameters()), list(ref.parameters())
        grads, ref_grads = [p.grad for p in params], [p.grad for p in ref_params]
        assert_rank_equal(grads, f"{name}/step{step}/grads")
        assert_close_to_ref(grads, ref_grads, f"{name}/step{step}/grads")

        opt.step(); ref_opt.step()
        opt.zero_grad(set_to_none=set_to_none); ref_opt.zero_grad(set_to_none=set_to_none)

        assert_rank_equal([*params, *model.buffers()], f"{name}/step{step}/weights+buffers")
        assert_close_to_ref(params, ref_params, f"{name}/step{step}/weights")

    max_diff = max((a - b).abs().max().item() for a, b in zip(model.parameters(), ref.parameters()))
    return f"{steps} 步全部通过, 末步 max|w - w_ref| = {max_diff:.2e}, 通信次数 {state.stats['collectives']}"


def worker(rank, world, steps):
    for name, set_to_none, branch_fn, expect_error in SCENARIOS:
        msg = run_scenario(rank, world, steps, name, set_to_none, branch_fn, expect_error)
        if rank == 0:
            print(f"  [PASS] {name:<18} set_to_none={str(set_to_none):<5} -> {msg}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--steps", type=int, default=5)
    a = ap.parse_args()
    for w in a.world:
        print(f"== world_size = {w} ==", flush=True)
        launch(worker, w, a.steps)
    print("ALL CHECKS PASSED")
