"""R361：从已去平滑的边际构造一份不看已训练交叉项的正定代表。"""
from fractions import Fraction as F
from math import isqrt
from typing import NamedTuple

if __package__:
    from .matcher import _q, shape, Tap, Kernel, line, read
    from .thick.bounds import domain, accepts, inverse_columns
else:
    from matcher import _q, shape, Tap, Kernel, line, read
    from thick.bounds import domain, accepts, inverse_columns


class Frozen(NamedTuple):
    V: F
    p: F
    q: F
    a: F
    b: F
    band: tuple
    slope: F
    Sigma: tuple

    def sample(self, left, right, ul, ur, v, dx, dy, weight=1):
        """中心 (ul,v),(ur,v) 与左偏移 (dx,dy)，单位 px。"""
        ul, ur, v, dx, dy = map(_q, (ul, ur, v, dx, dy))
        return Tap(read(line(left, v+dy), ul+dx), line(right, v+dy),
                   ur+self.q*dy, dx-self.p*dy, weight)

    def kernel(self, taps):
        return Kernel(self.a, self.b, tuple(taps), (self.band,))


def _sqrt(z):
    n, d = isqrt(z.numerator), isqrt(z.denominator)
    if n*n != z.numerator or d*d != z.denominator:
        raise ValueError("此接口要求各带半径为有理数。请用精确偏移验解或退回无附加界外包")
    return F(n, d)


def freeze(A, left, right, blur=(0, 0), *, lower=0, upper=None, projected=(), ordered=False):
    """A 行顺序 L,R,Y。输出协方差、闭包域与代表；只接受有理端点。"""
    A = tuple(tuple(map(_q, v)) for v in A)
    V, p, q, a, b = shape(left, right, blur)
    x, z, u, v = a+p*p*V, b+q*q*V, p*V, q*V
    h0 = p*q*V
    bands = domain(A, (x, z, V, u, v), lower, upper, projected)
    if not bands:
        raise ValueError("无正定交集")
    # 先求裸域。对已覆盖现有区间的额外闭带直接跳过。
    lo, hi = h0-_sqrt(a*b), h0+_sqrt(a*b)
    if ordered:
        lo = h0
    for w in bands[1:]:
        if w.contains(lo) and w.contains(hi):
            continue
        r = _sqrt(w.rad2)
        lo, hi = max(lo, w.mid-r), min(hi, w.mid+r)
    h = (lo+hi)/2
    if hi < lo or not accepts(bands, h) or (ordered and h <= h0):
        raise ValueError("无合格代表")
    C = ((x, h, u), (h, z, v), (u, v, V))
    g = inverse_columns(A)
    S = tuple(tuple(sum(g[i][r]*C[i][j]*g[j][s] for i in range(3) for j in range(3))
                    for s in range(3)) for r in range(3))
    return Frozen(V, p, q, a, b, ((lo-h0)/a, (hi-h0)/a), (h-h0)/a, S)
