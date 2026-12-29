"""E067 参数分支。冻结块不参加 Adam；仍对全部叶子反传以保留同口径诊断。"""
import copy

import numpy as np
import torch

KEYS = ("p", "q", "s", "a", "c")
MASKS = dict(C0S1=(), C1S1=("c",), C0S0=(), C1S0=("c",),
             XYZ=("q", "s", "a", "c"), QSA=("p", "c"), REP=())
ARMS = tuple(MASKS)
SECOND = ("C0S1", "C1S1", "REP")


def require(cond, why):
    if not cond:
        raise ValueError(why)


def locked(arm):
    return MASKS[arm]


def compare_trees(a, b, disjoint=False):
    """逐值核实优化器状态和参数，检查形状、dtype、设备与跨臂别名。"""
    require(type(a) is type(b), "state type")
    if isinstance(a, torch.Tensor):
        require(a.dtype == b.dtype and a.device == b.device and a.shape == b.shape
                and torch.equal(a, b), "state tensor")
        if disjoint and a.numel():
            require(a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr(), "shared tensor")
    elif isinstance(a, np.ndarray):
        require(a.dtype == b.dtype and np.array_equal(a, b), "state array")
        if disjoint:
            require(not np.shares_memory(a, b), "shared metadata")
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), "state keys")
        for k in a:
            compare_trees(a[k], b[k], disjoint)
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            compare_trees(x, y, disjoint)
    else:
        require(a == b, "state scalar")


def values(m):
    for i, key in enumerate(KEYS):
        require(m.params[i] is getattr(m, key) and m.params[i].is_leaf and
                m.params[i].requires_grad and m.opt.param_groups[i]["params"][0] is m.params[i],
                "broken parameter binding")
    return dict(n=m.n, params=m.params, grads=tuple(p.grad for p in m.params),
                meta=m.meta, heat=m.heat, seen=m.seen, adam=m.opt.state_dict())


def clone(model):
    branch = copy.deepcopy(model)
    for p, q in zip(model.params, branch.params, strict=True):
        q.grad = p.grad.detach().clone() if p.grad is not None else None
    compare_trees(values(model), values(branch), True)
    return branch


def advance_locked(model, names, fn, *args):
    if not names:
        return fn(model, *args)
    blocks = tuple(getattr(model, k) for k in names)
    saved = [p.detach().clone() for p in blocks]

    def omit(opt, positional, keywords):
        # Adam 的 None 语义跳过参数、时间与一二阶矩；给零梯度仍会推进动量。
        for p in blocks:
            p.grad = None

    handle = model.opt.register_step_pre_hook(omit)
    try:
        return fn(model, *args)
    finally:
        handle.remove()
        # 原 advance 在 Adam 后统一归一化四元数并裁剪。固定块逐位还原。
        with torch.no_grad():
            for p, q in zip(blocks, saved, strict=True):
                p.copy_(q)


def lineage(old, new, step):
    source = old.meta["id"]
    target = np.where(new.meta["born"] == step, new.meta["parent"], new.meta["id"])
    order = np.argsort(source)
    pos = np.searchsorted(source[order], target)
    require((pos < len(order)).all() and np.array_equal(source[order[pos]], target), "ancestor")
    return torch.as_tensor(order[pos], device=old.p.device, dtype=torch.long)


@torch.no_grad()
def inherit(old, new, step, names):
    if not names:
        return
    require(tuple(names) == ("c",), "only locked gray can split")
    new.c.copy_(old.c.index_select(0, lineage(old, new, step)))


@torch.no_grad()
def check_transition(old, new, step, names):
    """独立从 ID 追到旧行，验证 axis 更新对每个参数的动量和时间处理。"""
    index = lineage(old, new, step)
    born = torch.as_tensor(new.meta["born"] == step, device=old.p.device)
    for key in KEYS:
        p, q = getattr(old, key), getattr(new, key)
        target = p.index_select(0, index)
        require(torch.equal(q[~born], target[~born]), "survivor "+key)
        if key in names:
            require(torch.equal(q, target), "child lock "+key)
        a, b = old.opt.state[p], new.opt.state[q]
        compare_trees(a["step"], b["step"], True)
        for attr in ("exp_avg", "exp_avg_sq"):
            ref = a[attr].index_select(0, index)
            ref[born] = 0.
            compare_trees(ref, b[attr])
    return dict(survivors=int((~born).sum()), children=int(born.sum()), moments_match=True)


@torch.no_grad()
def check_locked(start, current, names, evolved):
    index = lineage(start, current, 80) if evolved else None
    if not evolved:
        compare_trees(start.meta, current.meta)
    for key in names:
        p, q = getattr(start, key), getattr(current, key)
        target = p if index is None else p.index_select(0, index)
        require(torch.equal(target, q), "locked parameter "+key)
        for k, v in start.opt.state[p].items():
            if index is not None and k != "step":
                v = v.index_select(0, index)
                v[torch.as_tensor(current.meta["born"] == 80, device=q.device)] = 0.
            compare_trees(v, current.opt.state[q][k])
    return {k: int(current.opt.state[getattr(current, k)]["step"].item()) for k in KEYS}
