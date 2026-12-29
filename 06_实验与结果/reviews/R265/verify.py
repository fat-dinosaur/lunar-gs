"""R265 四角端点核查。只用标准库，直接构造世界，不导入作者程序。"""

from collections import Counter
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import json
import sys

counts = Counter()
sample = {}


def rational(*values):
    assert all(isinstance(x, (int, F)) for x in values), values


def inv(values):
    rational(*values)
    assert all(x > 0 for x in values)
    return tuple(F(1) / x for x in values)


def plane(z):
    a, b, c, y = inv(z)
    assert a + y == b + c


def endpoints(worlds):
    for row in worlds:
        plane(row)
    return [(min(xs), max(xs)) for xs in zip(*worlds, strict=True)]


def witness(z0, worlds, tau, action, radius, shared, window=None):
    plane(z0)
    if shared:
        plane(action)
    rational(*action, tau, radius)
    assert min(action) > 0
    if window:
        assert min(action) >= window[0] and max(action) <= window[1]
    worst = F(0)
    for row in worlds:
        for b, z, x in zip(z0, row, action, strict=True):
            assert (x - z) ** 2 <= (b - z) ** 2 + tau**2
            worst = max(worst, abs(x - z))
    assert worst == radius
    counts["exact_witnesses"] += 1


def root_up(x):
    # 严格向外多留一个单位，含根号恰好在格点的情形。
    unit = 2**288
    return F(1 + isqrt(x.numerator * unit**2 // x.denominator), unit)


def exclude(z0, worlds, tau, trial, shared, window=None):
    """放宽约束后还不可行。仅排除给定 trial，解析等号见正文。"""
    plane(z0)
    rational(tau, trial)
    lo, hi = [], []
    for b, (l, u) in zip(z0, endpoints(worlds), strict=True):
        x = max(u - trial, u - root_up((u - b) ** 2 + tau**2))
        y = min(l + trial, l + root_up((l - b) ** 2 + tau**2))
        if window:
            x, y = max(x, window[0]), min(y, window[1])
        rational(x, y)
        if x > y or y <= 0:
            counts["excluded_single"] += 1
            return
        lo.append(F(1) / y)
        hi.append(F(1) / x if x > 0 else None)
    assert shared, (z0, worlds, trial)
    for a, y, b, c in [(0, 3, 1, 2), (1, 2, 0, 3)]:
        if hi[a] is not None and hi[y] is not None and hi[a] + hi[y] < lo[b] + lo[c]:
            counts["excluded_sum"] += 1
            return
    raise AssertionError((z0, worlds, tau, trial, window))


def exact(z0, worlds, tau, ind, r, common, R, window=None):
    assert 0 < r <= R
    for shared, action, radius in [(False, ind, r), (True, common, R)]:
        witness(z0, worlds, tau, action, radius, shared, window)
        exclude(z0, worlds, tau, radius * (1 - F(1, 10**32)), shared, window)
    if window is None:
        depths = [x for row in [z0, *worlds] for x in row]
        k = max(depths) / min(depths)
        theta = tau / r
        assert R / r < 1 + 2 * k**2
        if theta < 1:
            assert R / r < 3 + (1 - theta) * k**2
        else:
            assert R / r <= max(2, 4 - theta)


def sharp(k, theta, scale):
    r = min(k - 1, F(1)) / (scale * k**2)
    tau = theta * r
    w = (1 + theta) * r
    u, v = 1 + w, k
    D = 1 / (u - w) - 1 / u
    h = min(2 * r, v - 1 / (1 / v + D))
    E = 1 / (v - h - w) - 1 / (v - h)
    H = 1 / (v - h) - 1 / v
    z0 = (u, u - w, v - h - w, 1 / (D + 1 / (v - h - w)))
    assert min(z0) >= 1 and max(z0) <= k
    worlds = []
    for i, j, l, n in [(0, D, E, H), (D, 0, E, H), (E, D, 0, H), (H, D, E, 0)]:
        worlds.append(inv([1 / u + i, 1 / (u - w) - j, 1 / (v - h - w) - l, 1 / v + n]))
    assert endpoints(worlds) == [
        (u - w, u), (u - w, u), (v - h - w, v - h), (v - h, v)
    ]
    near = (u - tau, u - r, v - h - r)
    ind = (*near, v - h / 2)
    d = (1 - theta) * r
    R = h + r + d * (v - h - r)**2 / ((u - r) * (u - tau) + d * (v - h - r))
    exact(z0, worlds, tau, ind, r, (*near, v - R), R)
    cap = min(1 + 2 * k**2, 3 + (1 - theta) * k**2)
    if theta == 1:
        assert R == 3 * r
        counts["sharp_attained"] += 1
    if scale == 10**20:
        assert 0 <= (cap - R / r) / cap < F(1, 10**16)
    branch = (1 + theta) * k**2 - 2
    counts["sharp_" + ("joint" if branch == 0 else "small" if branch < 0 else "large")] += 1
    if (k, theta, scale) == (F(2), F(1), F(5, 2)):
        sample["attained"] = dict(initial_m=list(map(str, z0)), worlds_m=[list(map(str, z)) for z in worlds],
                                  theta="1", independent_radius_m=str(r), shared_radius_m=str(R))


def two_worlds(a, k, theta):
    d, X = 1 + theta, k * a
    assert X >= a + 2 * d
    g = (1 - theta) / ((a + theta) * (a + 1))
    for width in [F(0), d]:
        c = X - width
        z0 = (a + d, a, c, 1 / (1 / c + d / (a * (a + d))))
        worlds = [(a, a, c, c), (a + d, a + d, X, X)]
        ind = (a + 1, a + theta, X - width / d, X - width / d)
        assert min(z0) >= a and max(z0) <= X
        answers = []
        for window in [None, (a, X)]:
            qc = max(1 / (c + theta), 1 / X - g)
            if window:
                qc = max(qc, 1 / X)
            common = (*ind[:2], 1 / qc, 1 / (qc + g))
            R = max(F(1), X - common[-1])
            if width:
                assert R == 1 + (X - 1)**2 * g / (1 + (X - 1) * g)
            exact(z0, worlds, theta, ind, F(1), common, R, window)
            answers.append(R)
        assert answers[0] <= answers[1]
        counts["two_world_pairs"] += 1
        if answers[0] < answers[1]:
            assert width == 0
            counts["window_changes"] += 1
        if not width and (a, k, theta) == (4, 4, F(1, 2)):
            assert answers == [F(161, 41), F(256, 61)]
            sample["free_and_window"] = list(map(str, answers))


def original_threshold(w):
    z0 = inv((1, 1 - w, 1 - w, 1 - 2 * w))
    worlds = [inv(row) for row in [
        (1, 1, 1, 1), (1 - w, 1 - w, 1, 1),
        (1 - w, 1, 1 - w, 1), (1 - w, 1, 1, 1 + w),
    ]]
    r = w / (2 * (1 - w))
    ind = tuple((l + u) / 2 for l, u in endpoints(worlds))
    exact(z0, worlds, r, ind, r, (1 + r,) * 4, r * (1 + 2 * (1 - w) / (1 + w)))
    counts["R259_threshold"] += 1


def fixed(k, theta):
    t = 1 / (k - 1)
    D = t / (1 - t + 4 * t**2)
    r = D / (1 + min(theta, 1))
    tau = theta * r
    c = min(tau, D / 2)
    z0 = inv((1, 1, 2 * t, 2 * t))
    worlds = []
    for w in (t, t + t**4):
        h, f = 2 * t - w, 1 + 4 * t**2
        worlds.append(inv((1 + h, 1, 2 * t, w)))
        worlds.append(inv((1, 1 - h / f, 2 * t - 4 * t**2 * h / f, w)))
    near = (1 - c, 1 + c, 1 / (2 * t) + c)
    y = (1 / t + 1 / (t + t**4)) / 2
    low = 2 * t / (1 + 2 * t * c) - 2 * c / (1 - c**2)
    x = max(F(0), t / (1 + t) - r)
    high = 1 / near[1] + 1 / near[2] - 1 / (1 - x)
    rational(x, low, high)
    assert 0 < low <= high and high > t + t**4, (k, theta, low, high)
    q = max(low, 1 / y)
    A = 1 / (1 / near[1] + 1 / near[2] - q)
    assert x <= 1 - A <= c
    R = max(r, 1 / t - 1 / low)
    exact(z0, worlds, tau, (*near, y), r, (A, *near[1:], 1 / q), R)
    counts["fixed_equal" if r == R else "fixed_larger"] += 1
    return R / r


def transitions():
    for k in map(F, (6, 8, 16, 32, 100, 1000, 10**6, 10**12)):
        for theta in (F(0), F(1, 4), F(1, 2), F(9, 10), F(1), F(3, 2), F(2)):
            fixed(k, theta)
        for c in (1, 2, 3, 4):
            val = fixed(k, 1 - c / k)
            if c == 1 and k >= 16:
                assert val == 1
            if k == 10**12 and c > 2:
                assert abs(val / k - (c - 2)) < F(1, 10**8)
        for beta in [F(-4), F(-3), F(-5, 2), F(-2), F(0), F(1), F(4)]:
            val = fixed(k, 1 - 2 / k - beta / k**2)
            if k == 10**12:
                target = max(F(1), F(7, 2) + beta)
                assert abs(val - target) < F(1, 10**8)
                counts["layer_within_1e-8"] += 1
        # 对每个尺度各算一次原文中联合变化的双远角加窗对照。
        two_worlds(k**2, k, 1 - 1 / k)


def scale_examples(t):
    c = 1 / (2 - t)
    z0 = (c, F(1), F(1), 1 / t)
    worlds = [(c,) * 4, (F(1),) * 4]
    exact(z0, worlds, F(0), (*z0[:3], F(1)), 1 - c, z0, 1 / t - c)
    assert (1 / t - c) / (1 - c) == 2 / t
    h = (1 - t) / 2
    triplets = [(0, h, h), (h, 0, h), (h, h, 0)]
    z0 = (F(1),) * 4
    worlds = [inv((1 + p, 1 - q, 1 - s, t)) for p, q, s in triplets]
    exact(z0, worlds, F(0), (*z0[:3], 1 / t), (1 - t) / (1 + t), z0, (1 - t) / t)
    z0 = inv((2 - t, 1, 1, t))
    worlds = [inv((2 - t - p, 1 + q, 1 + s, 1)) for p, q, s in triplets]
    exact(z0, worlds, F(0), (*z0[:3], F(1)), (1 - t) / (3 - t), z0, 1 / t - 1)
    counts["scale_zero"] += 3


def bounded_initial(theta):
    p = (1 - theta) / 16
    e = p**2 / 20
    t = e * p**2
    z0 = inv((1 + p - e, 1, p, e))
    worlds = [inv((1 + p - e + x, 1 - e + t + x, p, t)) for x in (0, e - t, (e - t) / 2)]
    r = (e - t) / ((1 - e + t) * (1 + theta))
    tau = theta * r
    J = 1 / (1 + tau) + p / (1 + p * tau) - (1 + p - e) / (1 - (1 + p - e) * tau)
    assert t < J <= e
    ind = (z0[0] - tau, 1 + tau, 1 / p, 1 / t)
    common = (ind[0], ind[1], 1 / p + tau, 1 / J)
    exact(z0, worlds, tau, ind, r, common, 1 / t - 1 / J)
    counts["initial_only"] += 1


def truth_scales(theta):
    for J in map(F, (24, 32, 100, 1000, 10**6)):
        t = 3 / J
        tau = theta * t
        e = theta**2 * t
        z0 = inv((2 - e, 1, 1, e))
        worlds = [inv((2 / u - t, 1 / u, 1 / u, t)) for u in (1 - t, 1 + t)]
        assert max(max(row) / min(row) for row in worlds) <= J
        ind = (*z0[:3], 1 / t)
        witness(z0, worlds, tau, ind, t, False)
        exclude(z0, worlds, tau, t * (1 - F(1, 10**32)), False)
        exclude(z0, worlds, tau, 1 / (26 * theta**2 * t), True)
        counts["truth_only_large"] += 1
    # 平行真平面用宽松预算 3θ/4，覆盖隐式 θr 的所有可能解。
    e = theta**2
    z0 = inv((3 - e, F(3, 2), F(3, 2), e))
    worlds = [(F(1, 4),) * 4, (F(1),) * 4]
    exclude(z0, worlds, 3 * theta / 4, 1 / (76 * theta**2), True)
    counts["truth_only_parallel"] += 1


def report():
    for k in [F(101, 100), F(11, 10), F(6, 5), F(5, 4), F(4, 3),
              F(7, 5), F(3, 2), F(2), F(5), F(16), F(10**4)]:
        for theta in sorted({F(0), F(1, 10), F(1, 8), F(7, 25), F(1, 2), F(9, 10),
                             1 - 1 / k, 1 - 1 / k**2, F(1), max(F(0), 2 / k**2 - 1)}):
            for scale in (100, 10**6, 10**20):
                sharp(k, theta, scale)
    sharp(F(2), F(1), F(5, 2))  # 正文手算例
    for k in map(F, [4, 5, 10, 16, 100, 10**6]):
        for theta in [F(0), F(1, 4), F(1, 2), F(9, 10), F(1)]:
            two_worlds(k, k, theta)
    for w in (F(49, 100), F(1, 4), F(1, 10), F(1, 1000), F(1, 10**12)):
        original_threshold(w)
        scale_examples(w)
    transitions()
    for theta in [F(0), F(1, 2), F(9, 10), F(99, 100), 1 - F(1, 10**4)]:
        bounded_initial(theta)
    for theta in [F(1, 10), F(1, 20), F(1, 100), F(1, 10**6)]:
        truth_scales(theta)
    return {"counts": dict(counts), "samples": sample}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("请开启断言")
    result = report()
    if sys.argv[1:] == ["--verify"]:
        expected = json.loads(Path(__file__).with_name("checks.json").read_text(encoding="utf-8"))
        assert result == expected
    elif sys.argv[1:]:
        raise SystemExit("usage: verify.py [--verify]")
    print(json.dumps(result, indent=2, sort_keys=True))
