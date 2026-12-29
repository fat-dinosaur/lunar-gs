"""双灯共享端点的确定性证书。输入以有理数表示，正号为精修损失增加。"""

from fractions import Fraction as F
from itertools import combinations, product
from typing import NamedTuple


class Hit(NamedTuple):
    value: F
    h: tuple  # 同一组真值减参考的端点误差


class Crossing(NamedTuple):
    start: F
    tie_radius: F | None
    tie: Hit | None
    strict_inf: F | None
    opposite: Hit | None  # 严格反号例，通常不在下确界上


def _q(x):
    if isinstance(x, (float, bool)):
        raise TypeError("请传整数、分数或十进制字符串")
    return F(x)


def _data(rows, box):
    b = tuple((_q(l), _q(u)) for l, u in box)
    if any(l > u for l, u in b):
        raise ValueError("空端点盒")
    r = []
    for i, j, raw, post, w in rows:
        if any(type(k) is not int or not 0 <= k < len(b) for k in (i, j)) or i == j:
            raise ValueError("端点编号须不同且在盒内")
        w = _q(w)
        if w <= 0:
            raise ValueError("仅接收正权，缺边应明确排除")
        r.append((i, j, _q(raw), _q(post), w))
    if not r:
        raise ValueError("空支撑")
    s = sum(t[-1] for t in r)
    return tuple((i, j, a, p, w/s) for i, j, a, p, w in r), b


def _loss(rows, h):
    return sum(w*(abs(p-h[j]+h[i])-abs(a-h[j]+h[i])) for i, j, a, p, w in rows)


def _linear(offset, coeff, box):
    def end(sign):
        h = tuple(u if sign*c > 0 else l for c, (l, u) in zip(coeff, box, strict=True))
        return Hit(offset + sum(c*x for c, x in zip(coeff, h)), h)
    return end(-1), end(1)


def _affine(rows, n):
    c = [F(0)]*n
    for i, j, a, p, w in rows:
        t = 2*w*(p-a)
        c[i] += t
        c[j] -= t
    return sum(w*(p*p-a*a) for _, _, a, p, w in rows), c


def mse(rows, box, modes=()):
    """精修减原始的 MSE 范围。每个附加模式的系数独立取 [-1,1]。"""
    rows, b = _data(rows, box)
    modes = [tuple(map(_q, v)) for v in modes]
    d, c = _affine(rows, len(b))
    dual = [sum(x*y for x, y in zip(v, c, strict=True)) for v in modes]
    ans = []
    for k, (value, h) in enumerate(_linear(d, c, b)):
        z = [1 if (2*k-1)*s > 0 else -1 for s in dual]
        shift = tuple(x + sum(t*v[i] for t, v in zip(z, modes)) for i, x in enumerate(h))
        ans.append(Hit(value + sum(t*s for t, s in zip(z, dual)), shift))
    return tuple(ans)


def _lines(rows, b, varying):
    """增广图的树基。生成 h(t)=c+v*t，固定盒时 v=0。"""
    root = len(b)
    planes = {}
    for i, j, a, p, _ in rows:
        if i > j:
            i, j, a, p = j, i, -a, -p
        if a != p:
            planes.setdefault((i, j), set()).update(((a, 0), (p, 0)))
    for i, (l, u) in enumerate(b):
        planes[root, i] = {(0, -1), (0, 1)} if varying else {(l, 0), (u, 0)}
    # 一组 n 条无向边若能从根遍历所有节点，就是一棵树
    for links in combinations(planes, root):
        g = [[] for _ in range(root+1)]
        for k, (i, j) in enumerate(links):
            g[i].append((j, k, 1))
            g[j].append((i, k, -1))
        seen = {root}
        queue, order = [root], []
        for i in queue:
            for j, k, sign in g[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
                    order.append((i, j, k, sign))
        if len(order) != root:
            continue
        for cuts in product(*(sorted(planes[e]) for e in links)):
            c, v = [F(0)]*(root+1), [0]*(root+1)
            for i, j, k, sign in order:
                a, p = cuts[k]
                c[j], v[j] = c[i]+sign*a, v[i]+sign*p
            yield tuple(c[:-1]), tuple(v[:-1])


def mae(rows, box):
    """任意小图，连续有理端点盒的 MAE 增量两端与联合见证。"""
    rows, b = _data(rows, box)
    lo = hi = None
    for h, _ in _lines(rows, b, False):
        if all(l <= x <= u for x, (l, u) in zip(h, b)):
            z = Hit(_loss(rows, h), h)
            lo, hi = (z if lo is None else min(lo, z)), (z if hi is None else max(hi, z))
    assert lo is not None
    return lo, hi


def mae_crossing(rows, n):
    """任意小图，所有 |h_i|<=t，最先平局与严格反号的下确界。"""
    rows, b = _data(rows, [(0, 0)]*n)
    base = _loss(rows, (0,)*n)
    if not base:
        return Crossing(base, F(0), Hit(base, (F(0),)*n), None, None)
    s = 1 if base > 0 else -1
    cap = (n-1)*max(max(abs(a), abs(p)) for _, _, a, p, _ in rows)/2
    tie = strict = None
    for c, v in _lines(rows, b, True):
        # 每个 v_i 恰为 ±1。盒约束化成常数符号条件与 t 的下界
        x = [u*w for u, w in zip(c, v)]
        if max(x) > 0:
            continue
        left = -min(x)/2
        if left > cap:
            continue
        cuts = {left, cap}
        for i, j, a, p, _ in rows:
            if v[i] != v[j]:
                for y in (a, p):
                    t = (y-c[j]+c[i])/(v[j]-v[i])
                    if left < t < cap:
                        cuts.add(t)

        def at(t):
            h = tuple(u+t*w for u, w in zip(c, v))
            return Hit(_loss(rows, h), h)

        prev = None
        for t in sorted(cuts):
            end = at(t)
            y = s*end.value
            if y <= 0:
                date = t
                if prev is not None and prev[1] >= 0 and prev[1] > y:
                    t0, y0 = prev
                    date = t0+(t-t0)*y0/(y0-y)
                if tie is None or date < tie[0]:
                    tie = date, at(date)
                if y < 0 and (strict is None or date < strict[0]):
                    strict = date, end
            prev = t, y
    if tie:
        assert not tie[1].value
    return Crossing(base, *(tie or (None, None)), *(strict or (None, None)))


class Grid(NamedTuple):
    outer_min: F
    low: Hit
    high: Hit
    outer_max: F


def _pair(data, start, g, left, right):
    """同一对端点先合并。各列为格值、格值、连续下包络节点、连续上包络节点。"""
    def value(d):
        return sum(w*(abs(p-d)-abs(a-d)) for a, p, w in data)
    seq = {k: [value(start+g*k)]*4 for k in range(-left, right+1)}
    for a, p, _ in data:
        for d in (a, p):
            k, t = divmod((d-start)/g, 1)
            if not t or not -left <= k < right:
                continue
            gap = value(d)-(1-t)*seq[k][0]-t*seq[k+1][0]
            for r in (k, k+1):
                y = seq[r]
                y[2], y[3] = min(y[2], y[0]+gap), max(y[3], y[0]+gap)
    return seq


def grid(rows, box, step, order=None, limit=1_000_000):
    """小消元宽度的精确格点解 + 连续域外包。盒宽须为 step 整数倍。"""
    rows, b = _data(rows, box)
    g = _q(step)
    if g <= 0:
        raise ValueError("步长应为正")
    widths = [(u-l)/g for l, u in b]
    if any(x.denominator != 1 for x in widths):
        raise ValueError("每个端点盒的宽须为步长的整数倍")
    counts = [int(x)+1 for x in widths]
    n = len(b)
    order = tuple(range(n) if order is None else order)
    if sorted(order) != list(range(n)):
        raise ValueError("消元次序须为端点置换")
    rank = {j: k for k, j in enumerate(order)}
    groups = {}
    for i, j, a, p, w in rows:
        if rank[i] > rank[j]:
            i, j, a, p = j, i, -a, -p
        groups.setdefault((i, j), []).append((a, p, w))

    # 每次只在当前变量与尚未消去的相邻变量上枚举，记录两个格点最优回指
    pairs, buckets = [[] for _ in order], [[] for _ in order]
    for (i, j), data in groups.items():
        pairs[i].append((j, data))
    memo = {}
    total = [F(0)]*4
    for i in order:
        nbr = {j for j, _ in pairs[i]}
        for keys, _ in buckets[i]:
            assert keys[0] == i
            nbr.update(keys[1:])
        keys = tuple(sorted(nbr, key=rank.get))
        size = counts[i]
        for j in keys:
            size *= counts[j]
        if size > limit:
            raise ValueError("局部枚举超过上限，改变消元次序或格距")
        edges = [(j, _pair(data, b[j][0]-b[i][0], g, counts[i]-1, counts[j]-1))
                 for j, data in pairs[i]]
        out, back = {}, {}
        for state in product(*(range(counts[j]) for j in keys)):
            x = dict(zip(keys, state))
            best = [None]*4
            arg = [0, 0]
            for v in range(counts[i]):
                x[i] = v
                factors = [seq[x[j]-v] for j, seq in edges]
                factors += [tab[tuple(x[k] for k in scope)] for scope, tab in buckets[i]]
                for k in range(4):
                    z = sum((f[k] for f in factors), F(0))
                    if best[k] is None or (z > best[k] if k % 2 else z < best[k]):
                        best[k] = z
                        if k < 2:
                            arg[k] = v
            out[state] = best
            back[state] = arg
        memo[i] = keys, back
        if keys:
            buckets[keys[0]].append((keys, out))
        else:
            total = [a+b0 for a, b0 in zip(total, out[()])]
        buckets[i].clear()

    def hit(k):
        ix = [0]*n
        for i in reversed(order):
            keys, back = memo[i]
            ix[i] = back[tuple(ix[j] for j in keys)][k]
        h = tuple(l+g*v for (l, _), v in zip(b, ix))
        assert _loss(rows, h) == total[k]
        return Hit(total[k], h)

    return Grid(total[2], hit(0), hit(1), total[3])
