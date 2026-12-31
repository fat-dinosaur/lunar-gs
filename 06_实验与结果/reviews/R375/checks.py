"""R375 additional audits, deterministic. No files read except the implementation."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import combinations, product
from math import nextafter, inf
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'05_算法代码'/'ellipsoid_gs'))
from raybox77 import action_edge, raybox, edge_change, footprint, prefix_outer


def value(z, a):
    t, n = F(1), F(0)
    for i in sorted(range(len(z)), key=z.__getitem__):
        n += t*a[i]*z[i]
        t *= 1-a[i]
    return None if t == 1 else n/(1-t)


def solve(rows):
    """Unique intersection of rational facet equations, or None."""
    a = [list(map(F, row)) for row in rows]
    for j in range(len(a)):
        i = next((i for i in range(j, len(a)) if a[i][j]), None)
        if i is None:
            return None
        a[i], a[j] = a[j], a[i]
        a[j] = [x/a[j][j] for x in a[j]]
        for i in range(len(a)):
            if i != j and a[i][j]:
                a[i] = [x-a[i][j]*y for x, y in zip(a[i], a[j])]
    return [row[-1] for row in a]


def vertices(z, lo, hi, region):
    """Use first-hit weights directly, independently of switch patterns."""
    n = len(z)
    order = sorted(range(n), key=z.__getitem__)
    planes = [([t]*i+[1]+[0]*(n-i-1)+[t], sign)
              for i, j in enumerate(order) for t, sign in ((lo[j], -1), (hi[j], 1))]
    planes.extend([([1]*n+[t], sign) for t, sign in zip(region, (-1, 1))])
    for idx in combinations(range(len(planes)), n):
        w = solve(planes[i][0] for i in idx)
        if w is None or not sum(w):
            continue
        if all(s*(sum(a*b for a, b in zip(w, row))-row[-1]) <= 0 for row, s in planes):
            yield sum(a*z[i] for a, i in zip(w, order))/sum(w)


def coverage():
    rng = Random(375)
    total = no = partial = 0
    for k in range(100):
        n = k % 4 + 1
        zs = [sorted([rng.randrange(1, 9), rng.randrange(1, 9)]) for _ in range(n)]
        aa = [sorted([F(rng.randrange(5), 4), F(rng.randrange(5), 4)]) for _ in range(n)]
        x, y = zip(*zs)
        l, u = zip(*aa)
        region = sorted([F(rng.randrange(9), 8), F(rng.randrange(9), 8)])
        if k % 3 == 0:
            region[1] = region[0]
        got = raybox(x, y, l, u, coverage=region)
        v = min(vertices(x, l, u, region), default=None)
        w = max(vertices(y, l, u, region), default=None)
        total += 1
        if v is None:
            no += 1
            assert w is None and got.outer is None
        else:
            assert got.outer == (v, w)
            for hit in (got.minimum, got.maximum):
                assert region[0] <= hit.coverage <= region[1]
                assert value(hit.z, hit.alpha) == hit.D
                assert all(a <= t <= b for a, b, t in zip(l, u, hit.alpha))
                count = sum(a < t < b for a, b, t in zip(l, u, hit.alpha))
                assert count <= 1
                partial += count
    r = raybox([1, 3], [1, 3], [0, 0], [1, 1], coverage=(F(3, 4), F(3, 4)))
    assert r.outer == (1, 3)
    assert raybox([], [], [], [], coverage=(0, 0)).outer is None
    print("mass windows", total, "infeasible or no answer", no, "partial witnesses", partial)


def guards():
    rng = Random(375)
    total = 0
    for trial in range(60):
        n = 3
        z = tuple(F(rng.randrange(1, 7)) for _ in range(n))
        lo = tuple(t-F(1, 2) for t in z)
        hi = tuple(t+F(3, 4) for t in z)
        p, q = [[F(rng.randrange(1, 5), 4) for _ in z] for _ in range(2)]
        a = (p, p, p)
        b = (q, q, q)
        if trial % 3 == 0:
            b = (q, [q[0], 0, 0], [q[0], 1, 1])
        edge = edge_change(z, lo, hi, a, b)
        assert edge.before == value(z, q)-value(z, p)
        obs = []
        for m in product(*zip(lo, z, hi)):
            for op in sorted(set(product(*zip(b[1], q, b[2])))):
                gap = value(m, op)-value(m, p)-edge.before
                assert edge.outer[0] <= gap <= edge.outer[1]
                obs.append(gap)
                total += 1
        if edge.fixed_order and trial % 3 != 0:
            assert edge.outer == (min(obs), max(obs))
    print("edge states", total)
    # Identical profiles on both pixels. Every depth can change, even ordering.
    a = ([F(1, 2)]*2,)*3
    exact = edge_change([1, 2], [1, 1], [3, 3], a, a)
    assert exact.outer == (0, 0) and exact.separate == (-2, 2)
    assert edge_change([1, 2], [1, 1], [3, 3], a, a, coverage_floor=F(3, 4)) is None
    print("shared", exact.outer, "separate", exact.separate)


def actions():
    rng = Random(375)
    total = missing = exact = equal = 0
    for test in range(96):
        n = 1+test % 6
        count = 2+(test % 4 == 0)
        def entry(i):
            a, b = rng.randrange(5), rng.randrange(5)
            origin = 2+i*((test//6) % 4)
            return (F(origin+rng.randrange(4)), F(a, 4), F(b, 4))
        options = [[entry(j) for _ in range(count)] for j in range(n)]
        got = action_edge(options, limit=1000)
        gaps = []
        for state in product(*options):
            total += 1
            z, p, q = zip(*state)
            x, y = value(z, p), value(z, q)
            gaps.append(None if x is None or y is None else y-x)
        if None in gaps:
            assert got.status == "missing"
            missing += 1
        else:
            assert got.status == "ok"
            truth = (min(gaps)-gaps[0], max(gaps)-gaps[0])
            assert got.outer[0] <= truth[0] <= truth[1] <= got.outer[1]
            if len(got.counts) == 1:
                assert got.outer == truth
                exact += 1
            equal += got.outer == truth
    assert action_edge([[(1, 1, 1), (2, 1, 1)]]*9).status == "limit"
    assert action_edge([[(1, 1, 1), (2, F(1, 2), 1)]], coverage_floor=F(1, 2)).status == "missing"
    print("actions groups=96, assignments", total, "missing", missing,
          "one-block answered", exact, "equal", equal)


def extremes():
    tiny = nextafter(0., inf)
    bad = 0
    largest = 0.
    for v in (tiny, 1e-100, 1e-45, 1e-20, 1e-12):
        for a in (.1, .125, .3, .5, .9):
            for z in ([1., 2.], [1., 1000.]):
                x = [0., a]
                y = [v, a]
                r = raybox(z, z, x, y)
                s = raybox(z, z, x, y, mode="float")
                assert s.outer[0] <= r.minimum.D <= r.maximum.D <= s.outer[1]
                largest = max(largest, (s.outer[1]-s.outer[0])/s.outer[0])
                if s.minimum.alpha[0] == 0.:
                    bad += 1
                    assert r.minimum.alpha[0] == F(v)
    print("small changes", 50, "nonoptimal approx witnesses", bad, "max relative span", largest)
    coarse = raybox([1, 2], [1, 2], [0, 1], [tiny, 1], mode="float")
    assert coarse.maximum.alpha[0] == tiny and coarse.maximum.D == 2
    exact_hit = value(tuple(map(F, coarse.maximum.z)), tuple(map(F, coarse.maximum.alpha)))
    assert exact_hit == 2-F(tiny) < 2
    print("rounded tie: returned maximum witness loses one min-subnormal vs exact optimum")
    al = [F(99, 100), F(1, 10), F(99, 100)]
    z = [1, 1, 101]
    full = value(z, al)
    tol = F(1, 10000)
    lower, upper = prefix_outer((full, full), (1, 101), tol, before=True, cap=max(al))
    pre = value(z[:2], al[:2])
    assert pre < full and lower <= pre <= upper and full-pre > 80*tol*100
    post = prefix_outer((full, full), (1, 101), tol, before=False)
    assert post[0] > pre
    print("stop before", float(pre), "full", float(full), "before interval", (lower, upper))


def exponent():
    rng = Random(375)
    count = 0
    with localcontext() as c:
        c.prec = 85

        def dec(x):
            return Decimal(x.numerator)/x.denominator

        for _ in range(50):
            x, y, s, p = F(rng.randrange(-20, 21), 5), F(rng.randrange(-8, 9), 4), F(1, 3), F(7, 8)
            lo, hi = footprint(x, y, (1, s, 2), p, (-2, 2))
            for k in range(-20, 21):
                u = x+F(k, 10)
                r = (2*u*u-2*s*u*y+y*y)/(2*(2-s*s))
                alpha = min(dec(F(99, 100)), dec(p)*(-dec(r)).exp())
                if alpha < dec(F(1, 255)):
                    alpha = Decimal(0)
                assert dec(lo) <= alpha <= dec(hi)
                count += 1
    assert footprint(0, 0, (1, 0, 1), F(1, 255)) == (F(1, 255),)*2
    assert footprint(0, 0, (1, 0, 1), 1) == (F(99, 100),)*2
    print("opacity comparisons", count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    coverage()
    guards()
    actions()
    extremes()
    exponent()
    print("OK")
