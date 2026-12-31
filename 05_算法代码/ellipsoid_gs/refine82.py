"""R403 双目光度与旧射线保护。全场权重通过实际 DGR 光栅合成，不调整观测位置。"""
import numpy as np
import torch
from torch.nn.functional import normalize

if __package__:
    from . import stereo78 as api
else:
    import stereo78 as api

need = api.need
TAU = .01  # m
LAMBDA = (4/255)**2
CENTER = 2.  # 仅平移二次矩的展开原点，单位 m
METHODS = ("base", "freeze", "gray", "mean", "double", "mix")


def references(pair, old):
    """旧核单独合成的稀疏参照，右眼为已定格点。保护区与训练参数无关。"""
    result = []
    for eye, frame in enumerate(pair):
        m = old[eye] & (frame["alpha"] > 1.e-6)
        y, x = np.nonzero(m)
        ref = frame["z"][m]
        need(len(y) > 0 and np.isfinite(ref).all() and (ref > 0).all(), "old rays")
        result.append((torch.as_tensor(y, device="cuda"), torch.as_tensor(x, device="cuda"),
                       api.tensor(ref).double()))
    return result


def moments(frame, second, ref):
    """同一射线上全场均值漂移与补核的非负二阶矩。只在固定旧射线求值。"""
    y, x, z0 = ref
    a, m = frame[1:, y, x].double().unbind(0)
    z = m/a.clamp_min(1.e-6)
    first = torch.log1p(((z-z0)/TAU).square()).mean()
    zero = first.new_zeros(())
    if second is None:
        return first, zero, zero, zero
    mass, h, h2 = second[:, y, x].double().unbind(0)
    offset = z0-CENTER
    # 保留带符号舍入残差，仅对物理非负量的负数部分投影到零。
    spread = (h2-2*offset*h+offset.square()*mass)/a.clamp_min(1.e-6)
    cost = torch.log1p(spread.clamp_min(0)/TAU**2).mean()
    return first, cost, (spread < 0).sum(), spread.min()


def leakage(model, cam, born):
    """只在补核写入颜色通道，所有核仍参与遮挡与排序。"""
    xyz = model.xyz()
    z = xyz[:, 2]-CENTER
    col = torch.stack([born, born*z, born*z.square()], dim=1)
    return api.splat(cam, xyz, model.s.exp(), normalize(model.q, dim=1),
                     model.a.sigmoid(), col)[0]


class Update:
    """每次独立重启后构造。冻住的是初始原生值，不用重新反投影覆盖旧答。"""
    def __init__(self, model, method, refs):
        need(method in METHODS and not model.opt.state, "method or optimizer")
        self.m, self.method, self.refs = model, method, refs
        self.old = torch.as_tensor(model.meta["born"] == 0, device=model.p.device)
        self.born = (~self.old).float()
        self.locked = [t.detach().clone() for t in model.params] if method != "base" else None

    def step(self, cams, obs, mask):
        m, method = self.m, self.method
        if method == "base":
            raw = m.step(cams, obs, mask)
            return np.r_[raw, np.zeros(8)]
        m.opt.zero_grad(set_to_none=True)
        extra, stats = [], []
        protected = method in ("mean", "double", "mix")
        for i, cam in enumerate(cams):
            frame = m.render(cam, measure=protected)[0]
            mse = ((frame[0]-obs[i]).square()*mask[i]).sum()/mask[i].sum()
            loss = mse
            stats.append(mse.detach())
            if protected:
                second = leakage(m, cam, self.born) if method == "mix" else None
                first, spread, count, low = moments(frame, second, self.refs[i])
                loss = loss+LAMBDA*((2 if method == "double" else 1)*first+spread)
                extra.extend(a.detach().double() for a in (first, spread, count, low))
                del second, first, spread
            (.5*loss).backward()
            del frame, mse, loss
        with torch.no_grad():
            if method == "gray":
                for t in m.params[:-1]:
                    t.grad.zero_()
            else:
                for t in m.params:
                    t.grad[self.old] = 0.
            stats.extend(t.grad.norm() for t in m.params)
            stats.append(m.p.grad[:, 2].norm())
            grad = api.array(torch.stack(stats))
            log = api.array(torch.stack(extra)) if extra else np.zeros(8)
            result = np.r_[grad, log]
            need(np.isfinite(result).all(), "nonfinite step")
            m.opt.step()
            if method == "gray":
                for t, orig in zip(m.params[:-1], self.locked[:-1], strict=True):
                    t.copy_(orig)
            else:
                m.q.copy_(normalize(m.q, dim=1))
                # 旧四元数重复归一也会动末位。五块一起逐位恢复。
                for t, orig in zip(m.params, self.locked, strict=True):
                    t[self.old] = orig[self.old]
            m.guard()
        return result
