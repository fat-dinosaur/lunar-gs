"""低维外部标定。模式系数在 [-1,1] 内，可再给线性不等式，全部用分数。"""

from fractions import Fraction as F
from itertools import combinations
from typing import NamedTuple

if __package__:
    from .joint import Hit, _q, _data, _loss, _affine
else:
    from joint import Hit, _q, _data, _loss, _affine


class Result(NamedTuple):
    mae: tuple
    mse: tuple
    update_max: Hit      # 真值与更新内积，严格为负保证增益下降
    cost_min: Hit        # 增益下降时，严格为正保证投影误差严格增大
    post_min: Hit        # 真值与精修估计内积
    headroom_min: Hit    # 真值与 真值减原始 的内积


def _dot(x, y):
    return sum((a*b for a, b in zip(x, y, strict=True)), F(0))


def _unique(equations):
    """方阵满秩则返回唯一解，奇异跳过。"""
    a = [list(row)+[rhs] for row, rhs in equations]
    for j in range(len(a)):
        i = next((i for i in range(j, len(a)) if a[i][j]), None)
        if i is None:
            return None
        a[i], a[j] = a[j], a[i]
        a[j] = [x/a[j][j] for x in a[j]]
        for i in range(len(a)):
            if i != j and a[i][j]:
                a[i] = [x-a[i][j]*y for x, y in zip(a[i], a[j])]
    return tuple(row[-1] for row in a)


def calibrated(rows, scan, modes=(), center=None, restrictions=()):
    """h=center+Σz_k modes[k]。附加条件 (c,r) 表示 c·z<=r。空集报错。"""
    scan = tuple(map(_q, scan))
    n = len(scan)
    center = (F(0),)*n if center is None else tuple(map(_q, center))
    modes = tuple(tuple(map(_q, v)) for v in modes)
    if any(len(v) != n for v in (center, *modes)):
        raise ValueError("模式、中心、参考长度须一致")
    rows, _ = _data(rows, [(0, 0)]*n)
    k = len(modes)
    idx = range(k)
    hard = [(tuple(map(_q, c)), _q(r)) for c, r in restrictions]
    if any(len(c) != k for c, _ in hard):
        raise ValueError("系数约束维数不符")
    hard.extend((tuple(F(s*(i == j)) for i in idx), F(1)) for j in idx for s in (-1, 1))
    cuts = set(hard)
    features = []
    for i, j, a, p, w in rows:
        g = tuple(v[j]-v[i] for v in modes)
        q, shift = scan[j]-scan[i], center[j]-center[i]
        features.append((q+shift, g, q+a, q+p, w))
        if a != p and any(g):
            cuts.update(((g, a-shift), (g, p-shift)))

    def feasible(z):
        return z is not None and all(_dot(c, z) <= r for c, r in hard)

    def h(z):
        return tuple(x+sum(t*v[i] for t, v in zip(z, modes)) for i, x in enumerate(center))

    intercept, coeff = _affine(rows, n)
    small = large = low = high = upd = post = None
    for eqs in combinations(sorted(cuts), k):
        z = _unique(eqs)
        if not feasible(z):
            continue
        x = h(z)
        a, s = Hit(_loss(rows, x), x), Hit(intercept+_dot(x, coeff), x)
        d = Hit(sum(w*(y+_dot(g, z))*(p-r) for y, g, r, p, w in features), x)
        b = Hit(sum(w*(y+_dot(g, z))*p for y, g, r, p, w in features), x)
        if small is None:
            small, large, low, high, upd, post = a, a, s, s, d, b
        else:
            small, large, low, high = min(small, a), max(large, a), min(low, s), max(high, s)
            upd, post = max(upd, d), min(post, b)
    if small is None:
        raise ValueError("标定约束不可行")

    def quadratic(m):
        # 最小化 Σ w (m Y² - Y [R+(m-1)P])。逐面求驻点，含零维面。
        gram = [[sum(2*m*w*g[i]*g[j] for y, g, r, p, w in features)
                 for j in idx] for i in idx]
        rhs = [sum(w*(r+(m-1)*p-2*m*y)*g[i] for y, g, r, p, w in features)
               for i in idx]
        best = None
        for dim in range(k+1):
            for face in combinations(hard, dim):
                eqs = [(gram[i]+[a[i] for a, _ in face], rhs[i]) for i in idx]
                eqs.extend((a+(F(0),)*dim, t) for a, t in face)
                u = _unique(eqs)
                if u is not None and feasible(u[:k]):
                    z, v = u[:k], F(0)
                    for y, g, r, p, w in features:
                        t = y+_dot(g, z)
                        v += w*t*(m*t-r-(m-1)*p)
                    q = Hit(v, h(z))
                    best = q if best is None else min(best, q)
        assert best is not None
        return best

    return Result((small, large), (low, high), upd, quadratic(2), post, quadratic(1))
