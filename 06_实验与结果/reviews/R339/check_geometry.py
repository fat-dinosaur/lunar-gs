"""人工三轴场的 CPU 正反向核对。无数据输入。"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditional import Local, at, mixture, prepare, features, unpack, short_plane

T = lambda x: torch.tensor(x, dtype=torch.float64)
INTR = (110., 130., 50., 30.)


def direct(X, R, s, intr, lam):
    # 仅作正常条件数下的独立基准，显式组协方差和舒尔补
    fx, fy, cx, cy = intr
    x, y, z = X.unbind(-1)
    zero = torch.zeros_like(x)
    J = torch.stack((fx/z, zero, -fx*x/z**2, zero, fy/z, -fy*y/z**2), 1).view(-1, 2, 3)
    S = R @ torch.diag_embed(s.square()) @ R.mT
    C = J @ S @ J.mT + lam*torch.eye(2, dtype=X.dtype)
    cov = (J @ S)[:, :, 2]
    b = torch.linalg.solve(C, cov.unsqueeze(-1)).squeeze(-1)
    v = S[:, 2, 2]-(b*cov).sum(1)
    return Local(torch.stack((fx*x/z+cx, fy*y/z+cy), 1), z, b, v), S, C


def rotation(a):
    x, y, z = a.unbind(-1)
    o = x*0
    return torch.matrix_exp(torch.stack((o, -z, y, z, o, -x, -y, x, o), 1).reshape(-1, 3, 3))


def worst(a, b):
    return float(((a-b).abs()/(1+b.abs())).detach().max())


def parameters():
    return [T([[0., 0., 3.1], [.06, -.1, 3.2], [.1, .02, 3.3]]),
            T([[.3, .5, .2], [-.2, .1, .4], [.1, -.6, -.7]]),
            T([[.12, .08, .015], [.10, .19, .021], [.09, .08, .04]]).log(),
            T([[.6, .17, .09], [.21, .3, .33], [.1, .5, .05], [.7, .05, .11]]),
            T([[50., 30.], [51., 28.], [50., 31.], [52., 29.]])]


def contrast(lam, inverse):
    args = [x.requires_grad_() for x in parameters()]

    def value(xs, independent=False):
        X, angle, logs, w, p = xs
        R, s = rotation(angle), logs.exp()
        if independent:
            loc, _, _ = direct(X, R, s, INTR, lam)
            t = (loc.b*(p[:, None, :]-loc.uv)).sum(-1)
            m = 1/loc.z-t/loc.z**2 if inverse else loc.z+t
            v = loc.v/loc.z**4 if inverse else loc.v
            pi = w/w.sum(-1, keepdim=True)
            mean, within = (pi*m).sum(1), (pi*v).sum(1)
            between = ((m.unsqueeze(2)-m.unsqueeze(1)).square()
                       *pi.unsqueeze(1)*pi.unsqueeze(2)).sum((1, 2))/2
        else:
            loc = prepare(X, R, s, INTR, lam=lam)
            mean, within, between = mixture(*at(loc, p, inverse=inverse), w, freeze=False)
        return (mean*.031+within+between).sum()

    actual, target = value(args), value(args, True)
    g = torch.autograd.grad(actual, args)
    g_ref = torch.autograd.grad(target, args)
    mx = max(worst(a, b) for a, b in zip(g, g_ref))
    assert mx < 1.e-8 and worst(actual, target) < 1.e-8
    errors = []
    for k in range(len(args)):
        dx = torch.cos(torch.arange(args[k].numel(), dtype=torch.float64)+.3).reshape_as(args[k])
        top, bot = list(args), list(args)
        step = 1.e-6
        top[k], bot[k] = args[k]+step*dx, args[k]-step*dx
        errors.append(worst((g[k]*dx).sum(), (value(top)-value(bot))/(2*step)))
    assert max(errors) < 1.e-5
    print("gradient", lam, "inverse", inverse, "two implementations %.4g, FD %.4g" % (mx, max(errors)))
    # 默认阻断的是权重通道，几何通道仍能导
    x, a, logs, w, p = args
    out = mixture(*at(prepare(x, rotation(a), logs.exp(), INTR, lam=lam),
                      p, inverse=inverse), w)
    gs = torch.autograd.grad((out[1]+out[2]).sum(), (x, a, logs, w), allow_unused=True)
    assert gs[-1] is None and all(y.abs().sum() > 0 for y in gs[:-1])


def full():
    X, angle, logs, _, p = parameters()
    R, s = rotation(angle), logs.exp()
    orig = prepare(X, R, s, INTR)
    for lam in [0., .3]:
        new = prepare(X, R, s, INTR, lam=lam)
        ref, S, C = direct(X, R, s, INTR, lam)
        diff = max(worst(a, b) for a, b in zip(new, ref))
        assert diff < 1.e-8
        assert worst(new.v-orig.v, lam*(new.b*orig.b).sum(1)) < 1.e-8
        f = prepare(X.float(), R.float(), s.float(), INTR, lam=lam)
        print("forward", lam, "FP64 %.4g FP32 %.4g" %
              (diff, max(worst(a, b) for a, b in zip(f, ref))))
        if lam:
            continue
        q, vq = at(new, p, inverse=True)
        d = torch.cat(((p-T(INTR[2:]))/T(INTR[:2]), torch.ones_like(p[:, :1])), 1)
        Q = torch.linalg.inv(S)
        u = p[:, None, :]-new.uv
        e = torch.einsum("pni,nij,pnj->pn", u, torch.linalg.inv(C), u)
        t = q/(q*q+vq*e)
        width = new.v/(q*q+vq*e)/new.z.square()
        denom = torch.einsum("pi,nij,pj->pn", d, Q, d)
        numer = torch.einsum("pi,nij,nj->pn", d, Q, X)
        assert worst(t, numer/denom) < 1.e-8
        assert worst(width, 1/denom) < 1.e-8
        print("line mean & width squared", "%.4g" % max(worst(t, numer/denom), worst(width, 1/denom)))


def plane():
    # z=1+x，正交单位轴，切向方差 2、1，法向标准差 t
    f = (1., 1., 0., 0.)
    p = T([[0., 0.]])
    X = T([[0., 0., 1.], [.5, 0., 1.5]])
    R = rotation(T([[0., -math.pi/4, 0.]]*2))
    w = T([[.5, .5]])
    print("t lam z_within z_between q_within q_between old_within old_between")
    for t in [.1, .01, .001, 1.e-6]:
        s = T([[math.sqrt(2), 1., t]]*2)
        for lam in [0., .3]:
            loc = prepare(X, R, s, f, lam=lam)
            z = mixture(*at(loc, p), w)
            q = mixture(*at(loc, p, inverse=True), w)
            old = mixture(loc.z[None, :], (R[:, 2, :]*s).square().sum(1), w)
            print("%.1g %.1f" % (t, lam), *("%.9g" % float(a) for a in (*z[1:], *q[1:], *old[1:])))
            if not lam:
                assert q[1] <= 2*t*t and q[2] <= 4*t**4
                if t < 1.e-5:
                    assert abs(float(z[2])-1/64) < 1.e-8
            else:
                assert q[1] > .1
    # 极薄取消。第一核的 v0=2t²/(1+t²/2)，用解析目标检验
    for dtype in [torch.float32, torch.float64]:
        for t in [1.e-4, 1.e-9]:
            s = T([[math.sqrt(2), 1., t]]*2).to(dtype)
            a = prepare(X.to(dtype), R.to(dtype), s, f)
            b = direct(X.to(dtype), R.to(dtype), s, f, 0.)[0]
            goal = 2*t*t/(1+t*t/2)
            print("thin", dtype, t, "stable/true %.9g subtract/true %.9g" %
                  (float(a.v[0])/goal, float(b.v[0])/goal))
            assert abs(float(a.v[0])/goal-1) < (2.e-6 if dtype == torch.float32 else 1.e-8)


def channels():
    xs = [x.requires_grad_() for x in parameters()]
    X, angle, logs, w, p = xs
    origin = (51., 29.)
    for lam in [0., .3]:
        for inv in [False, True]:
            loc = prepare(X, rotation(angle), logs.exp(), INTR, lam=lam)
            anchor = 1/3.2 if inv else 3.2
            a = mixture(*at(loc, p, inverse=inv), w, freeze=False)
            b = unpack(w @ features(loc, origin, anchor, inverse=inv), p, origin, anchor)
            g = torch.autograd.grad(sum(a).sum(), xs, retain_graph=True)
            h = torch.autograd.grad(sum(b).sum(), xs)
            err = max(worst(m, n) for m, n in zip((*a, *g), (*b, *h)))
            assert err < 1e-8
            print("features", lam, inv, "%.4g" % err)


def finite_plane():
    f = (1., 1., 0., 0.)
    p = T([[-.2, .1], [0., .1], [.3, .2]])
    X = T([[0., 0., 1.], [.5, 0., 1.5], [0., .5, 1.]])
    R = rotation(T([[0., -math.pi/4, 0.]]*3))
    s = T([[1., 1.5, .25], [2., .5, .2], [1., 1., .3]])
    opt = dict(ratio_limit=.5, offset_floor=.1)
    q = short_plane(X, R, s, f, p, **opt)
    truth = 1-p[:, 0, None]
    ok = worst(q, truth)
    a, _ = at(prepare(X, R, s, f), p, inverse=True)
    assert ok < 1e-8 and worst(a, truth) > 1.e-3
    # 联动置换轴与轴长，法向反号，平面不变
    order = [2, 1, 0]
    rev = R[:, :, order].clone()
    rev[:, :, 0] *= -1
    assert worst(q, short_plane(X, rev, s[:, order], f, p, **opt)) < 1e-8
    print("finite plane maximum absolute errors %.4g %.4g" %
          (float((q-truth).abs().max()), float((a-truth).abs().max())))
    for ss, pp in [(torch.ones_like(s), p), (s, T([[1.1, .2]]))]:
        try:
            short_plane(X, R, ss, f, pp, **opt)
        except ValueError:
            continue
        raise AssertionError("短轴退化或背后交点未拒绝")


def guards():
    # 非正或空覆盖不能填零
    for m, w in [(T([[0., 1.]]), T([[1., 1.]])), (T([[1., 1.]]), T([[0., 0.]]))]:
        try:
            mixture(m, T([1., 1.]), w)
        except ValueError:
            pass
        else:
            raise AssertionError("危险支持未识别")


if __name__ == "__main__":
    if not __debug__ or torch.get_num_threads() != 1:
        raise RuntimeError("请启用断言并设置单线程")
    print("torch", torch.__version__)
    full()
    for l in [0., .3]:
        for inv in [False, True]:
            contrast(l, inv)
    plane()
    channels()
    finite_plane()
    guards()
    print("OK")
