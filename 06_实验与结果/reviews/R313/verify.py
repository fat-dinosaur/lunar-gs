"""R313. 有理数与整数平方根夹逼，按原始逐世界约束检查正动作。"""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
import json
from math import isqrt
from pathlib import Path

OUT = Path(__file__).with_name("checks.json")
THETA = (F(1), F(4, 3), F(3, 2), F(2))
GAP = F(1, 10**4)
SHAVE = F(1, 10**12)
EPS = F(1, 2**32)
SUPPORTS = (
    *((0, k - 1, k) for k in (2, 3, 6, 10, 64)),
    *(tuple(range(n)) for n in (4, 5, 9)),
    *((0, k, k + 1, 2*k + 1) for k in (2, 4, 16, 100)),
    (0, 1, 2, 6), (0, 10, 11, 12), (0, 10, 11, 12, 13), (0, 9, 10, 11),
    (0, 3, 4, 18), (0, 3, 5, 8), (0, 4, 6, 9),
)


def roots(x):
    """包住非负平方根。恰为有理平方时返回精确值。"""
    n, d = x.as_integer_ratio()
    r, s = isqrt(n), isqrt(d)
    if r*r == n and s*s == d:
        return F(r, s), F(r, s)
    k = 2**160
    p = isqrt(n*k*k // d)
    assert F(p, k)**2 < x < F(p+1, k)**2
    return F(p, k), F(p+1, k)


def bound(lam, theta):
    c = 2 - theta
    if c*c > lam*theta:
        assert c > lam*theta
        g = 4 - (1-lam)*theta*c/(c-lam*theta)
        return g, g
    lo, hi = roots(lam*lam + 8*lam)
    return 2+(lam-hi)/2, 2+(lam-lo)/2


def weights(xs):
    l = F(min(xs[1]-xs[0], xs[-1]-xs[-2]), xs[-1]-xs[0])
    a = min(F(min(j-i, k-j), k-i) for i, j, k in combinations(xs, 3))
    assert 0 < a <= l <= F(1, 2)
    return l, a


def costs(act, old, worlds):
    assert min(act) > 0
    err = max(abs(t-w) for row in worlds for t, w in zip(act, row, strict=True))
    damage = max((t-w)**2-(o-w)**2 for row in worlds
                 for t, o, w in zip(act, old, row, strict=True))
    return err, damage


def affine(xs, row):
    assert min(row) > 0
    slope = (1/row[-1]-1/row[0])/(xs[-1]-xs[0])
    assert all(1/y == 1/row[0]+slope*(x-xs[0])
               for x, y in zip(xs, row, strict=True))


def fixture(xs, eps):
    """真行二定在全局两端。由 B、A 两个旧值定旧行。"""
    b, a, c = ((xs[0], xs[-2], xs[-1]) if xs[1]-xs[0] >= xs[-1]-xs[-2]
               else (xs[-1], xs[1], xs[0]))

    def line(i, y, j, z):
        u = (1/z - 1/y)/(j-i)
        return tuple(1/(1/y+(x-i)*u) for x in xs)

    flat = (F(2),)*len(xs)
    steep = line(b, eps, c, F(4))
    old = line(b, F(2), a, steep[xs.index(a)])
    for row in flat, steep, old:
        affine(xs, row)
    worlds = flat, steep
    mid = tuple((v+w)/2 for v, w in zip(*worlds, strict=True))
    err, damage = costs(mid, old, worlds)
    assert err == 1 and damage <= 1 and abs(flat[xs.index(c)]-steep[xs.index(c)]) == 2
    return old, worlds


def line_test(xs, old, worlds, theta, t, outer):
    """外盒失败是下界。内盒通过时返回可直接代回原所有约束的动作。"""
    lower, upper = [], []
    for o, ys in zip(old, zip(*worlds, strict=True), strict=True):
        h, l = max(ys), min(ys)
        left = h-min(t, roots((h-o)**2+theta**2)[int(outer)])
        right = l+min(t, roots((l-o)**2+theta**2)[int(outer)])
        lower.append(1/right)
        upper.append(1/left if left > 0 else None)
    # 对逆深度直线消去截距，所有有序地址对给出斜率区间。
    lo, hi = None, None
    for i, j in product(range(len(xs)), repeat=2):
        if upper[j] is None:
            continue
        if i == j:
            if lower[i] > upper[j]:
                return None
            continue
        s = (lower[i]-upper[j])/(xs[i]-xs[j])
        if xs[i] > xs[j]:
            lo = s if lo is None else max(lo, s)
        else:
            hi = s if hi is None else min(hi, s)
    if lo is not None and hi is not None and lo > hi:
        return None
    s = lo if lo is not None else (hi if hi is not None else F(0))
    b = max(v-s*x for v, x in zip(lower, xs, strict=True))
    inv = tuple(b+s*x for x in xs)
    assert all(u is None or p <= u for p, u in zip(inv, upper, strict=True))
    act = tuple(1/p for p in inv)
    if not outer:
        affine(xs, act)
        err, damage = costs(act, old, worlds)
        assert err <= t and damage <= theta**2
    return act


def fixtures():
    results = []
    for xs in SUPPORTS:
        l, a = weights(xs)
        old, worlds = fixture(xs, EPS)
        values, strict = [], []
        for theta in THETA:
            low, high = bound(l, theta)
            al, ah = bound(a, theta)
            if a < l and theta > 1:
                assert high < al
                strict.append(str(theta))
            else:
                assert (low, high) == (al, ah)
            assert high-GAP < low-SHAVE
            assert line_test(xs, old, worlds, theta, high-GAP, True) is None, (xs, theta)
            assert line_test(xs, old, worlds, theta, low-SHAVE, False) is not None, (xs, theta)
            values.append(round(float(low), 9))
        results.append(dict(xs=list(xs), end=str(l), all=str(a), G=values,
                            strict_improvement=strict))
    xs = (0, 1, 2)
    old, worlds = fixture(xs, F(1, 10))
    assert old == (F(2), F(8, 41), F(4, 39))
    r = F(83, 33)
    assert line_test(xs, old, worlds, F(1), r-SHAVE, True) is None
    act = line_test(xs, old, worlds, F(1), r, False)
    assert act == (F(1), F(49, 41), F(49, 33))
    assert costs(act, old, worlds) == (r, F(1))
    # 恰好达到还须代入强制端，不由有限位小数断言。
    assert 2/(1+1/(4-r)) == old[1]+1
    bad = (F(201, 4)-100/F(1, 10))/101
    assert bad == F(-3799, 404) < 0
    return dict(theta=list(map(str, THETA)), epsilon=str(EPS),
                finite_case=str(r), bad_extension=str(bad),
                count=len(SUPPORTS)*len(THETA), cases=results,
                gap_greater_or_equal=str(SHAVE), gap_less_than=str(GAP))


def H(b, p, q):
    """本程序 b 是第二个变量的权，与推导的 H_a 对应。"""
    assert p > 0 and q > 0
    return p*q/((1-b)*q + b*p)


def offsets(l, theta):
    lower, upper = bound(l, theta)
    if lower != upper:
        # 理论分支核验只代入有理分界。夹根的实例仍在 fixtures 中全检。
        return
    t = lower
    if t <= theta:
        yield 2-t, 2-t, t
    else:
        for s, v, u in ((t, theta, theta), (theta, t, theta), (theta, theta, t)):
            yield 2-s, 2-v, u


def crossing(l, b, m, w, c, d, u, counts):
    """只含有理数的两条等值线交点及余量。"""
    a, z = 1-b, l/(1-l)
    p, q = m+w+1, w-1
    assert H(b, p, q) == m and H(b, p, q+2) == m+2
    assert w*w == 1+b*m*(m+2) and m > 0 and q > b*m
    y, e = q+d, 2+c-d
    j0 = b*u*e-d*(2+c-u)
    j = -y*y+(u-e)*y+b*(m+u)*(m+e)
    assert j == j0+(u-c-d)*q+b*(u+c-d)*m
    if b >= l or b > z*z:
        dw = b*(m+1)/w
        dj = (u-c-d)*dw+b*(u+c-d)
        assert dw > b and dw*dw < b and dj > 0
        counts["positive_derivative"] += 1
    if y > 0:
        assert j == (m+u-H(b, p+c, y))*(a*y+b*(p+c))
    if b >= l or p <= (a+b/l)*m:
        if y > 0:
            assert j > 0
            counts["allowed_crossing"] += 1
    elif y > 0 and j < 0:
        counts["negative_if_extension_dropped"] += 1
    # 在两道曲线上直接代入截断前后的候选点。
    for x in (m, (p+m)/2, p, 2*p):
        M = m if x <= p else m+2
        v = b*M*x/(x-a*M)-(M-m)
        if x+c <= 0 or v+d <= 0 or (b < l and x > (a+b/l)*m):
            continue
        assert H(b, x+c, v+d) < m+u
        counts["curve_samples"] += 1


def algebra():
    counts = Counter()
    lambdas = {weights(xs)[0] for xs in SUPPORTS}
    lambdas.update(F(1, k) for k in (3, 4, 5, 8, 9, 16, 32, 64))
    lambdas.update(c*c/(2-c) for c in (F(3, 4), F(1, 2), F(1, 4)))
    budgets = {*THETA, F(17, 16), F(5, 4), F(7, 4), F(7, 5), F(11, 8)}
    for l, theta in product(sorted(lambdas), sorted(budgets)):
        z = l/(1-l)
        for c, d, u in offsets(l, theta):
            C, D = max(c, d), min(c, d)
            if d > 0:
                assert H(1-l, d, 2+c) <= u
            if D >= 0:
                assert u > 2*(1-l)*C
                assert u >= 3*C or l*u*u >= C*C
            counts["offsets"] += 1
            if (2-theta)**2 == l*theta:
                counts["critical"] += 1
            if D == 0:
                counts["zero_shift"] += 1
            bs = {l, 1-l, F(1, 2), l/2, l/3, 3*l/4}
            if z*z < l:
                bs.update((z*z, (z*z+l)/2, (3*z*z+l)/4))
            for b in sorted(bs):
                a = 1-b
                for r in (F(1, 4), F(1, 2)):
                    k = b*(1+r*a)
                    m = 2*(k-b)/(b-k*k)
                    crossing(l, b, m, 1+k*m, c, d, u, counts)
                if b < l and b <= z*z:
                    S = a+b/l
                    P, Q = a/S**2, b/(l*S)**2
                    assert P < 1 and Q <= 1 and c*P+d*Q < u
                    counts["tangent"] += 1
                    if b == z*z:
                        assert Q == 1
                        counts["tangent_boundary"] += 1
                if z*z < b < l:
                    m = 2*z*(1+z)/(b-z*z)
                    q = z*(m+2)
                    p = m+q+2
                    assert m > 2 and q == l*p and p == (a+b/l)*m
                    crossing(l, b, m, q+1, c, d, u, counts)
                    if d <= 0:
                        counts["intersection_nonpositive_d"] += 1
                        continue
                    e = 2+c-d
                    if c < 0:
                        assert l*u*e == z*(2+c)*(u-d)
                        counts["intersection_negative_c"] += 1
                    else:
                        v = (3+2*z)*(u-d)+(2*z-1)*c-u*e/(2*(1+z))
                        j = b*u*e-d*(2+c-u)+(u-c-d)*q+b*(u+c-d)*m
                        assert j/(2*z) > v >= (2+2*z+l)*u-4*C > 0
                        counts["intersection_nonnegative_c"] += 1
                # 第二向，按 l_B >= l_C 排序。混合负偏移允许任意切点。
                for ratio in (F(1, 100), l, F(1, 2), F(1), F(10)):
                    if D >= 0 and (ratio > 1 or (b < l and ratio < l)):
                        continue
                    h = H(b, F(1), ratio)
                    p, q = a*h*h, b*(h/ratio)**2
                    bound0 = C*(p+q) if D >= 0 else c*p+d*q
                    assert bound0 + min(0, 2-2*p, 2-2*q) < u
                    counts["second_direction"] += 1
    required = ("critical", "zero_shift", "negative_if_extension_dropped",
                "tangent_boundary", "intersection_negative_c",
                "intersection_nonnegative_c", "intersection_nonpositive_d")
    assert all(counts[k] for k in required), counts
    return dict(sorted(counts.items()))


def crowded():
    groups = {"strict": [], "tight": []}
    for large in range(2, 13):
        for small in range(2, large+1):
            for h in range(1, small):
                xs = [0, large, large+h, large+h+small]
                l, a = weights(xs)
                assert (a == l) == (large*(small-h) <= h*h)
                groups["tight" if a == l else "strict"].append(xs)
    res = {}
    for key, cases in groups.items():
        span = min(xs[-1] for xs in cases)
        res[key] = dict(count=len(cases), shortest=[xs for xs in cases if xs[-1] == span])
    assert res["tight"]["shortest"] == [[0, 3, 5, 8]]
    assert res["strict"]["shortest"] == [[0, 2, 3, 5]]
    return res


def main():
    if not __debug__:
        raise RuntimeError("需启用断言")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = dict(fixtures=fixtures(), algebra=algebra(), crowded=crowded())
    if args.write:
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    else:
        assert json.loads(OUT.read_text(encoding="utf-8")) == report
    print("R313", report["fixtures"]["count"], report["algebra"])


if __name__ == "__main__":
    main()
