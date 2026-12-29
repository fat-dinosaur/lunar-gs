"""只用有理数检查两灯的同观测反例。运行时不读数据，不写文件。"""

from fractions import Fraction as F
from itertools import product


def plus(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def times(a, x):
    return tuple(F(a) * b for b in x)


def minus(x, y):
    return plus(x, times(-1, y))


def diff(x):
    return tuple(b - a for a, b in zip(x[:-1], x[1:], strict=True))


def smooth(x):
    # 路径端点只取一位邻居。直接求加权和，不利用特征值。
    return tuple((6 * b + sum(x[j] - b for j in (i - 1, i + 1)
                              if 0 <= j < len(x))) / F(6)
                 for i, b in enumerate(x))


def mean(x):
    return sum(x, F(0)) / len(x)


def losses(x):
    return mean(tuple(map(abs, x))), mean(tuple(a*a for a in x))


def edge_scores(x, t):
    return losses(diff(minus(x, t)))


def cross(x, y, s):
    a, b = diff(minus(x, s)), diff(minus(y, s))
    return mean(tuple(i*j for i, j in zip(a, b, strict=True)))


def stratified(x, t, s):
    # 用扫描选中心。每中心取左右两边，同一边随两个相邻中心出现时照计。
    e = diff(minus(x, t))
    groups = {}
    for i, c in enumerate(diff(diff(s))):
        groups.setdefault(abs(c), []).extend((e[i], e[i+1]))
    return {k: (len(v), *losses(v)) for k, v in groups.items()}


def visible(raw, refined, scan):
    """观测端只接收五列。另显式核对文中列出的可见指标。"""
    def period(lamps):
        a, b = lamps
        per_lamp = tuple((losses(minus(x, scan))[0], *edge_scores(x, scan),
                          stratified(x, scan, scan)) for x in lamps)
        return per_lamp, edge_scores(a, b), cross(a, b, scan)

    return raw, refined, scan, period(raw), period(refined)


def two():
    w = (-1, 1)
    raw = tuple(times(a, w) for a in (6, 9))
    refined = tuple(map(smooth, raw))
    assert refined == tuple(times(a, w) for a in (4, 6))
    records = []
    for a, expected in ((8, [(4, 8), (2, 4)]), (4, [(4, 0), (10, 4)])):
        t = times(a, w)
        s = plus(t, times(6-a, w))
        records.append(visible(raw, refined, s))
        for x, y, (m, n) in zip(raw, refined, expected, strict=True):
            assert edge_scores(x, t) == (m, m*m)
            assert edge_scores(y, t) == (n, n*n)
    assert records[0] == records[1]


V, U = (-1, 2, -1), (-1, 0, 1)
EXPECTED = {
    20: ((30, 1044), (25, 1201)),
    28: ((30, 1044), (48, 2929)),
    12: ((36, 2196), (25, 625)),
    40: ((48, 3204), (84, 7681)),
    0: ((72, 6084), (36, 1921)),
}


def paths(n):
    assert n in (3, 9)
    v = V * (n // 3)
    u = U if n == 3 else U + U[::-1] + U
    raw = tuple(plus(times(24, v), times(b, u)) for b in (30, -30))
    refined = tuple(map(smooth, raw))
    assert refined == tuple(plus(times(12, v), times(b, u)) for b in (25, -25))
    obs = None
    for a, (before, after) in EXPECTED.items():
        t = times(a, v)
        noise = times(20-a, v)
        assert sum(noise) == sum(i*b for i, b in enumerate(noise)) == 0
        s = plus(t, noise)
        packet = visible(raw, refined, s)
        if obs is None:
            obs = packet
        assert packet == obs
        for pair, expected in ((raw, before), (refined, after)):
            for x in pair:
                if n == 3:
                    assert edge_scores(x, t) == expected
                    if a in (28, 12):
                        k = (24 if pair is raw else 96) if a == 28 else (72 if pair is raw else 0)
                        assert abs(diff(diff(minus(x, t)))[0]) == k
                else:
                    m, q = map(F, expected)
                    assert stratified(x, t, s) == {120: (6, m, q), 60: (8, m/2, q/2)}
    if n == 3:
        assert raw == ((-54, 48, 6), (6, 48, -54))
        assert refined == ((-37, 24, 13), (13, 24, -37))
        assert obs[2] == (-20, 40, -20)
        for period, point, scores, mutual, prod in (
                (obs[3], F(68, 3), (30, 1044), (60, 3600), -756),
                (obs[4], 22, (25, 1201), (50, 2500), -49)):
            lamps, between, co = period
            for lamp in lamps:
                assert lamp[:3] == (point, *scores)
            assert (between, co) == (mutual, prod)
    return raw, refined, obs[2]


def sign(a):
    return int(a > 0) - int(a < 0)


def thresholds(raw, refined):
    cut = F(4163, 216)
    assert 2 * (20-cut) == F(157, 108)
    knots = tuple(map(F, (-50, F(11, 3), 12, 14, 18, cut, 20,
                          F(61, 3), 22, 24, 34, 80)))
    probes = knots + tuple((a+b)/2 for a, b in zip(knots[:-1], knots[1:], strict=True))
    for a in probes:
        t = times(a, V)
        for x, y in zip(raw, refined, strict=True):
            m0, q0 = edge_scores(x, t)
            m1, q1 = edge_scores(y, t)
            assert m0 == max(3*abs(a-24), 30)
            assert m1 == max(3*abs(a-12), 25)
            assert q1-q0 == 216*a - 4163
            assert sign(q1-q0) == sign(a-cut)
            assert sign(m1-m0) == sign(a-22)
    return len(probes)


def independent_noise(raw, s):
    # 枚举所有可能的扫描、原始灯一和原始灯二误差。精修由原始值唯一确定。
    scan_atoms = tuple(times(b, V) for b in (-8, 8))
    lamp_atoms = tuple(plus(times(a, V), times(b, U))
                       for a, b in product((-12, -4, 4, 12), (-30, 30)))
    for atoms in (scan_atoms, lamp_atoms):
        assert all(sum(row) == 0 for row in zip(*atoms, strict=True))
    for a in (28, 12):
        t = times(a, V)
        hits, total = 0, 0
        for es, e1, e2 in product(scan_atoms, lamp_atoms, lamp_atoms):
            total += 1
            hits += ((plus(t, es), plus(t, e1), plus(t, e2)) == (s, *raw))
        assert (hits, total) == (1, 128)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需要启用断言")
    two()
    r, p, ref = paths(3)
    paths(9)
    count = thresholds(r, p)
    independent_noise(r, ref)
    print("PASS paths=2,3,9 strata=60,120 thresholds=157/108,4 probes=" + str(count))
    print("P(packet | 28v) = P(packet | 12v) = 1/128")
    for x0, (b0, a0) in EXPECTED.items():
        print(f"T={x0}v  (edge MAE, edge MSE)  {b0} -> {a0}")
