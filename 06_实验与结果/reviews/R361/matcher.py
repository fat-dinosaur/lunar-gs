"""R361。固定候选的极线照片代价差。只用有理数，按共享核分组。"""
from fractions import Fraction as F
from math import ceil, floor, isqrt
from typing import NamedTuple


class Missing(ValueError):
    """整个比较未决，不删点或更换分母。"""


def _q(x):
    if isinstance(x, (float, bool)):
        raise TypeError("请给整数、Fraction 或明确的十进制字符串")
    return F(x)


def _intensity(x):
    if x is None:
        return None
    y = _q(x)
    if not 0 <= y <= 1:
        raise ValueError("需要 [0,1] 强度")
    return y


def line(image, y):
    """先完成固定行坐标的竖直插值。None 表示缺测。"""
    y = _q(y)
    if not 0 <= y <= len(image)-1:
        raise Missing("行缺支撑")
    lo, hi = floor(y), ceil(y)
    a = list(map(_intensity, image[lo]))
    b = list(map(_intensity, image[hi]))
    return tuple(None if i is None or j is None else i+(y-lo)*(j-i)
                 for i, j in zip(a, b, strict=True))


def read(row, x):
    """水平插值，不跨空洞。"""
    x = _q(x)
    i, j = floor(x), ceil(x)
    if i < 0 or j >= len(row) or row[i] is None or row[j] is None:
        raise Missing("列缺支撑")
    a, b = _intensity(row[i]), _intensity(row[j])
    return a+(x-i)*(b-a)


class Tap(NamedTuple):
    left: object        # 一个固定的左图强度
    row: tuple          # 对应右图固定行
    base: object        # 右核中心列 + 行回归项
    arm: object         # 左横向去行回归的剩余位移
    weight: object = 1


class Kernel(NamedTuple):
    a: object           # 左横向剩余方差，px²
    b: object           # 右横向剩余方差，px²
    taps: tuple
    bands: object = None  # k 的可行区间并的闭包；空为不相容，None 为全域


class Bounds(NamedTuple):
    low: F
    high: F
    arglow: tuple
    arghigh: tuple
    outer: bool  # 对无理端点使用了有理外包


def shape(left, right, blur=(0, 0)):
    """左右给 (xx,xy,yy)，blur 为各眼已知附加各向同性方差。"""
    x, u, t = map(_q, left)
    z, v, s = map(_q, right)
    l, r = map(_q, blur)
    if min(l, r) < 0 or t-l != s-r or t <= l:
        raise ValueError("行方差不相容")
    V = t-l
    a, b = x-l-u*u/V, z-r-v*v/V
    if min(a, b) <= 0:
        raise ValueError("去模糊边际不正定")
    return V, u/V, v/V, a, b


def _clean(kernel):
    a, b = map(_q, kernel[:2])
    if a <= 0 or b <= 0:
        raise ValueError("非正剩余方差")
    pp = []
    for left, row, base, arm, weight in kernel.taps:
        if left is None or not row:
            raise Missing("空采样")
        if _q(weight) <= 0:
            raise ValueError("需要固定正权")
        pp.append(Tap(_intensity(left), tuple(map(_intensity, row)),
                      _q(base), _q(arm), _q(weight)))
    if not pp:
        raise Missing("空核")
    if kernel.bands is None:
        # 2^-64 网格向外取整；有理平方时精确
        z = b/a
        m, n = isqrt(z.numerator), isqrt(z.denominator)
        outer = F(m, n)**2 != z
        if outer:
            k = F(isqrt((z.numerator << 128)//z.denominator)+1, 1 << 64)
        else:
            k = F(m, n)
        return Kernel(a, b, tuple(pp), ((-k, k),)), outer
    bands = tuple((_q(l), _q(u)) for l, u in kernel.bands)
    if not bands or any(l > u or max(l*l, u*u)*a > b or l == u and l*l*a >= b
                        for l, u in bands):
        raise ValueError("空域、超出正定闭包或仅含奇异核")
    return Kernel(a, b, tuple(pp), bands), False


ZERO = (F(0),)*3


def _add(p, q, scale=1):
    return tuple(a+scale*b for a, b in zip(p, q, strict=True))


def _eval(p, x):
    return p[0]+x*(p[1]+x*p[2])


def _ext(p, lo, hi):
    x = [lo, hi]
    if p[2]:
        r = -p[1]/(2*p[2])
        if lo < r < hi:
            x.append(r)
    vals = [(_eval(p, z), z) for z in x]
    return min(vals), max(vals)


def _knots(tap, h, k, lo, hi):
    pts = {lo, hi}
    if tap.arm:
        for shift in (h, k):
            a = tap.base+shift
            x, y = sorted((a+lo*tap.arm, a+hi*tap.arm))
            for j in range(max(0, ceil(x)), min(len(tap.row), floor(y)+1)):
                pts.add((j-a)/tap.arm)
    return sorted(pts)


def _loss(tap, shift, point):
    o = tap.base+shift
    x = o+tap.arm*point
    v = read(tap.row, x)
    # 在开段内部取值。整数点仅在常数轨迹或单点域出现。
    slope = tap.arm*(tap.row[ceil(x)]-tap.row[floor(x)])
    u = v-slope*point-tap.left
    return u*u, 2*u*slope, slope*slope


def _poly(tap, h, k, point):
    return _add(_loss(tap, h, point), _loss(tap, k, point), -1)


def _band(taps, h, k, lo, hi):
    if lo == hi:
        x = sum(t.weight*_eval(_poly(t, h, k, lo), lo) for t in taps)
        return (x, lo), (x, lo)
    events = {lo: ZERO, hi: ZERO}
    for t in taps:
        knots = _knots(t, h, k, lo, hi)
        for x, y in zip(knots, knots[1:]):
            p = _poly(t, h, k, (x+y)/2)
            events[x] = _add(events.get(x, ZERO), p, t.weight)
            events[y] = _add(events.get(y, ZERO), p, -t.weight)
    grid = sorted(events)
    low = high = None
    cur = ZERO
    for x, y in zip(grid, grid[1:]):
        cur = _add(cur, events[x])
        u, v = _ext(cur, x, y)
        low = u if low is None else min(low, u)
        high = v if high is None else max(high, v)
    return low, high


def bounds(kernels, h, k=0):
    """所有核比较同一对中心列增量 h,k。每个核独立选择一个共享斜率。"""
    h, k = _q(h), _q(k)
    lower, upper, W, outer = [], [], F(0), False
    for group in kernels:
        g, wide = _clean(group)
        outer |= wide
        pairs = [_band(g.taps, h, k, l, u) for l, u in g.bands]
        lower.append(min(z[0] for z in pairs))
        upper.append(max(z[1] for z in pairs))
        W += sum(t.weight for t in g.taps)
    if not W:
        raise Missing("无核")
    return Bounds(sum(z[0] for z in lower)/W, sum(z[0] for z in upper)/W,
                  tuple(z[1] for z in lower), tuple(z[1] for z in upper), outer)


def decision(kernels, shifts, margin=0):
    """候选第一个为原解。仅允许对原解有严格余量者竞争，以最坏遗憾和登记次序决胜。"""
    d, groups, gap = tuple(map(_q, shifts)), tuple(kernels), _q(margin)
    if not d or d[0] or len(set(d)) != len(d) or gap < 0:
        raise ValueError("须先列零位、候选互异、余量非负")
    try:
        intervals = {(p, q): bounds(groups, p, q) for p in d for q in d}
    except Missing:
        return "missing", d[0], None
    regret = {p: max(intervals[p, q].high for q in d) for p in d}
    good = [p for p in d if intervals[p, d[0]].high < -gap]
    if not good:
        return "keep", d[0], regret
    return "replace", min(good, key=regret.get), regret


def _majorant(tap, h, k, A, B):
    # 寻找最小截距 C，使 G(x) ≤ A x² + B x + C。
    # 无穷远与含缺口的开段一律按未知灰度 [0,1] 处理。
    if A < 0 or (not A and B):
        raise ValueError("尾部需非负二次项，纯一次非零项不可能全轴覆盖")
    unknown = (max(tap.left, 1-tap.left)**2, F(0), F(0))
    norm = (F(0), B, A)
    pts = sorted({j-tap.base-shift for j in range(len(tap.row)) for shift in (h, k)})
    tail = _add(unknown, norm, -1)
    C = max(_eval(tail, pts[0]), _eval(tail, pts[-1]))
    if A and not pts[0] < -B/(2*A) < pts[-1]:
        C = max(C, _eval(tail, -B/(2*A)))
    unit = tap._replace(arm=F(1))
    for x, y in zip(pts, pts[1:]):
        try:
            curve = _poly(unit, h, k, (x+y)/2)
        except Missing:
            curve = unknown
        C = max(C, _ext(_add(curve, norm, -1), x, y)[1][0])
    return C


def thick_upper(kernels, h, k, coefficients):
    """任意条件律的期望代价差保守上界。coefficients[g][j] 为 (A,B)。"""
    W, result = F(0), F(0)
    for group, specs in zip(kernels, coefficients, strict=True):
        g, _ = _clean(group)
        poly = ZERO
        for tap, spec in zip(g.taps, specs, strict=True):
            A, B = map(_q, spec)
            C = _majorant(tap, _q(h), _q(k), A, B)
            p = C+A*g.b, B*tap.arm, A*(tap.arm*tap.arm-g.a)
            poly = _add(poly, p, tap.weight)
            W += tap.weight
        result += max(_ext(poly, l, u)[1][0] for l, u in g.bands)
    if not W:
        raise Missing("无核")
    return result/W


def ray_upper(kernels, h, k, rays):
    """一阶均值到正射线马氏最近点的转移。rays[g][j] 是 (B0, A)，见 PROOF。"""
    groups = tuple(kernels)
    base = bounds(groups, h, k).high
    W, extra = F(0), F(0)
    for group, tags in zip(groups, rays, strict=True):
        g, _ = _clean(group)
        for tap, (B0, A) in zip(g.taps, tags, strict=True):
            B0, A = _q(B0), _q(A)
            if A < 0:
                raise ValueError("A 是平方距离")
            G = F(0)
            for l, u in g.bands:
                x, y = sorted((tap.arm*l, tap.arm*u))
                if B0 <= y:
                    raise Missing("正射线最近点不受保证")
                closest = min(u, max(l, F(0)))
                # 上界允许放宽，使用 B 的下界与区间内最大条件方差
                gap = A*(g.b-g.a*closest**2)/(B0-y)
                band_loss = F(0)
                for shift in map(_q, (h, k)):
                    a, b = tap.base+shift+x-gap, tap.base+shift+y
                    read(tap.row, a)
                    read(tap.row, b)
                    lip = F(0)
                    for j in range(floor(a), ceil(b)):
                        lip = max(lip, abs(read(tap.row, j)-read(tap.row, j+1)))
                    eta = min(1, lip*gap)
                    band_loss += 2*eta-eta**2
                G = max(G, band_loss)
            extra += G*tap.weight
            W += tap.weight
    return base+extra/W
