"""独立数值实现。正下视 5×5 支持与共用分位数事件。"""
from fractions import Fraction
from bisect import bisect_left, insort
from itertools import groupby
from operator import itemgetter

import numpy as np

DY, DX = (v.ravel() for v in np.mgrid[-2:3,-2:3])
KERNEL = np.exp(-(DX*DX+DY*DY)/(2*.45**2))
GUARD = 1.e-4


def window(arr):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(arr, 2), (5,5)).reshape(*arr.shape, 25)


def interval_support(total, mode, take):
    """总不透明度给出中心支配性的充分条件。仅对固定规则格点模型有效。"""
    w = total.astype(float)
    # 对任意一个前景项，理想合成总量不小于其 alpha。
    lower, upper = np.maximum(0, w-GUARD), np.minimum(1, w+GUARD)
    halo_kernel = KERNEL.copy()
    halo_kernel[12] = 0
    neighbor = window(upper)*halo_kernel
    trans = np.prod(1-neighbor, axis=-1)
    center_min = lower-(1-trans)
    margin = center_min-neighbor.max(axis=-1)
    if not np.isfinite(margin).all() or margin.min() <= 2*GUARD:
        raise ArithmeticError("unable to certify central mode")
    # 用总量乘积恒等式迭代夹住中心 alpha，同时检查邻点不会被完全遮挡。
    a, b = np.maximum(0, 1-(1-lower)/trans), upper.copy()
    for _ in range(12):
        t_low = np.prod(1-window(b)*halo_kernel, axis=-1)
        t_high = np.prod(1-window(a)*halo_kernel, axis=-1)
        a = np.maximum(a, 1-(1-lower)/t_low)
        b = np.minimum(b, 1-(1-upper)/t_high)
    if not np.all((0 < a) & (a <= b) & (b < 1)):
        raise ArithmeticError("degenerate support")
    z = window(mode.astype(float))[take]
    order = np.argsort(-z, axis=1, kind="stable")
    first, last = [np.take_along_axis(window(field)[take]*KERNEL, order, axis=1)
                   for field in (a,b)]
    height = np.take_along_axis(z, order, axis=1)

    def through(alpha):
        return np.cumprod(np.column_stack((np.ones(len(alpha)), 1-alpha[:,:-1])), axis=1)

    tiny = first*through(last)
    if tiny.min() < 1.e-20:
        raise ArithmeticError("check finite numerical support")
    # 条件性夹界，判断哪些项必然或可能达到 1%。
    low = (1-GUARD)*tiny / w[take,None]
    high = (1+GUARD)*last*through(first) / w[take,None]
    diag = dict(min_opacity=w.min(), max_opacity=w.max(), min_center_w=center_min.min(),
                min_win_margin=margin.min(), min_alpha=a.min(), max_alpha=b.max(),
                positive_w_floor=tiny.min(), ambiguous_1pct=int(((low<.01)&(high>=.01)).sum()))
    return height, low, high, diag


def rays(z, peak, take):
    """重拟合场的独立 CPU 重算。用无填充方窗，不经过分条、分块、渲染钩子。"""
    import torch
    dx, dy = (torch.tensor(v, dtype=torch.float32) for v in (DX,DY))
    gx = torch.exp((-0.5/.45**2)*dx.square())
    gy = torch.exp(-0.5*(dy/.45).square())
    h = window(z)[take]
    order = np.argsort(-h, axis=1, kind="stable")
    alpha = torch.from_numpy(window(peak)[take])*gy*gx
    alpha = torch.gather(alpha, 1, torch.from_numpy(order))
    w = alpha*torch.cat((torch.ones_like(alpha[:,:1]), (1-alpha[:,:-1]).cumprod(1)),1)
    return np.take_along_axis(h, order, axis=1).astype(float), w.numpy().astype(float)


def shared_q(h, w, rim):
    """二进制浮点按精确有理数处理。相等的断点同时更新，枚举所有真实区间。"""
    events = []
    for i, row in enumerate(w):
        ratios = [float(x).as_integer_ratio() for x in row]
        scale = max(d for _,d in ratios)
        mass = [n*(scale//d) for n,d in ratios]
        total, running = sum(mass), 0
        assert min(mass)>0
        for j,x in enumerate(mass[:-1]):
            running += x
            events.append((Fraction(running,total), i, j))
    buckets = [sorted(h[~rim,0]), sorted(h[rim,0])]

    def median(row):
        return (row[(len(row)-1)//2]+row[len(row)//2])/2

    def value():
        return median(buckets[1])-median(buckets[0])

    top, bottom = -np.inf, np.inf
    start, groups = Fraction(0), 0
    for q, block in groupby(sorted(events), key=itemgetter(0)):
        v = value()
        if v>top:
            top, best = v, (start,q)
        bottom = min(bottom,v)
        for _,i,j in block:
            row = buckets[int(rim[i])]
            assert row.pop(bisect_left(row,h[i,j])) == h[i,j]
            insort(row,h[i,j+1])
        groups += 1
        start = q
    if value()>top:
        top, best = value(), (start,Fraction(1))
    return dict(q_lo_m=min(bottom,value()), q_hi_m=top, q_cells=groups+1,
                best_left=str(best[0]), best_right=str(best[1]))


def specific_q(h, w, rim, q):
    vals = []
    for row, masses in zip(h,w):
        target = q*sum(Fraction(float(x)) for x in masses)
        for z,x in zip(row,masses):
            target -= Fraction(float(x))
            if target <= 0:
                vals.append(z)
                break
    assert len(vals)==len(w)
    return np.median(np.array(vals)[rim])-np.median(np.array(vals)[~rim])


def probe_q(h,w,rim,exact,reported):
    left, right = (Fraction(exact[k]) for k in ("best_left","best_right"))
    mid = float((left+right)/2)
    assert left < Fraction(mid) <= right
    assert specific_q(h,w,rim,Fraction(mid)) == exact["q_hi_m"]
    row = dict(q_width=float(right-left),safe_mid=format(mid,".17g"),
               q1_m=specific_q(h,w,rim,Fraction(1)),
               printed_q=reported, printed_minus_right="", printed_double_m="", printed_exact_m="")
    if reported:
        q = float(reported)
        cdf = (w/w.sum(axis=1,keepdims=True)).cumsum(1)
        cdf /= cdf[:, -1:]
        vals = h[np.arange(len(h)),(cdf<q).sum(1)]
        row.update(printed_minus_right=float(Fraction(q)-right),
                   printed_double_m=np.median(vals[rim])-np.median(vals[~rim]),
                   printed_exact_m=specific_q(h,w,rim,Fraction(q)))
    return row


def test_q():
    # 两条射线跳变间隔小于 binary64 在 1 旁的间距，首尾分位点都不是最佳。
    w = np.array([[1.,2.**-70],[1.,2.**-69]])
    h = np.array([[2.,0.],[2.,0.]])
    which = np.array([True,False])
    r = shared_q(h,w,which)
    assert r["q_hi_m"] == 2 and r["q_cells"] == 3
    assert float(Fraction(r["best_left"])) == float(Fraction(r["best_right"])) == 1
    assert shared_q(h,w[[0,0]],which)["q_hi_m"] == 0
    # 普通小整数质量。按合并断点逐点重算，与增量维护的结果比较。
    rng = np.random.default_rng(40040)
    for _ in range(100):
        h = -np.sort(-rng.integers(-3,4,(7,5)), axis=1).astype(float)
        w = rng.integers(1,9,h.shape)
        which = np.arange(len(h))<3
        cdf = [[Fraction(int(x),int(sum(p))) for x in np.cumsum(p)] for p in w]
        vals = []
        for q in set().union(*cdf):
            z = np.array([h[i,bisect_left(row,q)] for i,row in enumerate(cdf)])
            vals.append(np.median(z[which])-np.median(z[~which]))
        r = shared_q(h,w,which)
        assert (r["q_lo_m"],r["q_hi_m"]) == (min(vals),max(vals))
    print("quantile checks", 102)
