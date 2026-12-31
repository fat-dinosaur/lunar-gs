"""R361。人工输入，以直接插值、逐段三点重建和独立矩计算检查。"""
import math
import sys
from fractions import Fraction as Q
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matcher import Tap, Kernel, bounds, decision, thick_upper, ray_upper, shape, line, read, Missing


def independent(taps, t, delta):
    def at(x, row):
        j = math.floor(x)
        return row[j] if x == j else (j+1-x)*row[j]+(x-j)*row[j+1]

    def term(z):
        y = z.base+t*z.arm
        return z.weight*((at(y+delta, z.row)-z.left)**2-(at(y, z.row)-z.left)**2)
    return sum(term(z) for z in taps)/Q(sum(z.weight for z in taps))


def oracle(taps, lo, hi, delta):
    # 不构造事件系数。收齐所有断点后，各段仅问直接插值的两端和中点。
    xs = {lo, hi}
    for z in taps:
        if z.arm:
            for j in range(len(z.row)):
                for shift in (0, delta):
                    x = (j-z.base-shift)/Q(z.arm)
                    if lo < x < hi:
                        xs.add(x)
    pts = sorted(xs)
    val = {x: independent(taps, x, delta) for x in pts}
    for l, u in zip(pts, pts[1:]):
        m = (u+l)/2
        f = independent(taps, m, delta)
        a = (val[u]+val[l])/2-f
        b = (val[u]-val[l])/2
        if a and abs(b) < 2*abs(a):
            x = m-(u-l)*b/(4*a)
            val[x] = independent(taps, x, delta)
    return min(val.values()), max(val.values())


def sweep_check():
    rng = Random(361)
    gap = 0
    for trial in range(120):
        taps = []
        for _ in range(1+trial % 5):
            row = tuple(Q(rng.randrange(9), 8) for _ in range(15))
            taps.append(Tap(Q(rng.randrange(9), 8), row, Q(rng.randrange(18, 25), 3),
                            Q(rng.randint(-8, 8), 3), rng.randint(1, 4)))
        domain = (((-Q(1), Q(1)),), ((Q(0), Q(1)),),
                  ((-Q(4, 5), -Q(2, 5)), (Q(2, 5), Q(4, 5))),
                  ((Q(1, 3), Q(1, 3)),))[trial % 4]
        shift = Q(rng.randint(-7, 7), 3)
        g = Kernel(1, 1, taps, domain)
        d = bounds([g], shift)
        r = [oracle(taps, a, b, shift) for a, b in domain]
        assert (d.low, d.high) == (min(x for x, y in r), max(y for x, y in r))
        assert independent(taps, d.arglow[0], shift) == d.low
        assert independent(taps, d.arghigh[0], shift) == d.high
        assert not d.outer
        if trial % 4 == 0:
            probes = [independent(taps, Q(k, 32), shift) for k in range(-32, 33)]
            gap += int(max(probes) < d.high)
    print("sweep exact=120; misses of upper extremum on grid=%d/30" % gap)


def handmade():
    one = Q(1, 2)
    taps = tuple(Tap(one, (0, one, 1), Q(3, 4), c) for c in (-one, one))
    G = Kernel(1, 1, taps, ((0, 1),))
    d = bounds([G], Q(1, 4))
    wrong = bounds([G._replace(taps=[z]) for z in taps], Q(1, 4))
    assert d.low == d.high == -Q(1, 64) and wrong.high == Q(1, 64)
    print("shared vs split", d.high, wrong.high)
    p = Kernel(1, 1, (Tap(0, (0, 1, 0, one, one, one), 4, 1),))
    a = bounds([p], -3)
    assert a.low == -Q(1, 4) and a.high == Q(3, 4)
    assert independent(p.taps, Q(3, 4), -3) < 0 < independent(p.taps, Q(1, 4), -3)
    # 这里正、负两段都受外部宽度上限。
    restricted = p._replace(bands=((-1, -Q(3, 4)), (Q(3, 4), 1)))
    assert bounds([restricted], -3).high == -Q(3, 16)
    print("tent full", a.low, a.high, "restricted", bounds([restricted], -3).high)
    p = Kernel(1, 1, (Tap(one, (0, 1, Q(9, 16), Q(9, 16)), Q(3, 8), Q(1, 4)),))
    interior = bounds([p], 2)
    assert interior.high == Q(1, 256) and interior.arghigh == (one,)
    assert max(independent(p.taps, Q(k), 2) for k in (-1, 0, 1)) < 0
    assert decision([p], [0, 2])[0] == "keep"
    print("interior upper", interior.high, "at", interior.arghigh[0])
    tie = Kernel(1, 1, (Tap(0, (0, 1, 0, 1, 1, 1), 4, 1),))
    assert bounds([tie], -3).high == 0
    # 两核偏好相反，不能先各自挑对手。
    p1, p2 = [Kernel(1, 1, (Tap(v, (0, 1), 0, 0),)) for v in (0, 1)]
    assert decision([p1, p2], (0, 1))[2] == {0: 0, 1: 0}
    assert sum(decision([x], (0, 1))[2][0] for x in (p1, p2))/2 == Q(1, 2)
    assert decision([Kernel(1, 1, (Tap(0, (0, None, 1), 1, 1),))], (0, 1))[0] == "missing"
    assert decision([p1], (0, 1, 2))[0] == "missing"
    try:
        bounds([p1._replace(bands=((1, 1),))], 0)
    except ValueError:
        pass
    else:
        raise AssertionError("未拒绝仅含奇异端的约束")
    assert bounds([p1._replace(a=2)], 0).outer


def ramp():
    # 同一正序直线纹理在两图相差 198 px。冻结核中心给 200 px。
    right = tuple(Q(i, 32) for i in range(33))
    left = [None]*198+list(right)
    taps = [Tap(read(left, 214+u), right, 14, u) for u in (-Q(5, 4), Q(5, 4))]
    g = Kernel(1, 1, taps)
    d = bounds([g], 2)
    status, chosen, regrets = decision([g], (0, 1, 2, 3))
    assert d.low == d.high == -Q(1, 256) and chosen == 2 and regrets[2] == 0
    assert decision([g], (0, 2), Q(1, 256))[0] == "keep"
    coeff = [(Q(1, 512), Q(1, 256))]*2
    big = thick_upper([g], 2, 0, [coeff])
    assert big == -Q(7, 8192)
    # 省略厚度信息时仍可有结论。反过来过宽的上包络不应声称反例。
    loose = thick_upper([g], 2, 0, [[(0, 0)]*2])
    assert loose > 0
    tags = [(200+z.arm, z.arm**2) for z in taps]
    upper = ray_upper([g], 2, 0, [tags])
    assert upper < 0
    print("ramp", status, chosen, "regret /1024", [v*1024 for v in regrets.values()])
    print("ramp upper: mean", d.high, "moment", big, "loose", loose, "ray", float(upper))
    # 不在主程序中构造误差律。此处另用精确有限方差律复核。
    for u in (Q(-4, 5), Q(-3, 5), Q(0), Q(3, 5), Q(4, 5)):
        std = {Q(4, 5): Q(3, 5), Q(3, 5): Q(4, 5), Q(0): 1}[abs(u)]
        for tail in (1, 3, 20, 100):
            score = 0
            for z in taps:
                for t, mass in ((0, 1-Q(1, tail**2)), (-tail, Q(1, 2*tail**2)),
                                (tail, Q(1, 2*tail**2))):
                    x = z.arm*u+std*t
                    try:
                        diff = (read(right, 16+x)-z.left)**2-(read(right, 14+x)-z.left)**2
                    except Missing:
                        diff = max(z.left, 1-z.left)**2
                    score += mass*diff/2
            assert score <= big
    print("bounded/discrete moment checks=20")


def axes():
    a = (Q(23, 10), 1, Q(13, 10))
    b = (Q(23, 10), -1, Q(13, 10))
    model = shape(a, b, (Q(3, 10),)*2)
    assert model == (1, 1, -1, 1, 1)
    assert shape(a, b)[1] == Q(10, 13)
    # 行混合需要两个源像素都有效。竖直和横向均作分数插值。
    r = line(((0, None, 1, 0), (0, 0, 0, 1)), Q(1, 3))
    assert read(r, Q(5, 2)) == Q(1, 2) and r[1] is None
    for args in [(a, b, (0, 1)), (a, b, (1, 1))]:
        try:
            shape(*args)
        except ValueError:
            continue
        raise AssertionError("未拒绝去模糊冲突或非正解")
    # 精确一阶秩二保序与严格正定代理的往返收缩
    for k in (Q(-3, 4), Q(0), Q(1, 2), Q(1)):
        y, x = Q(1, 2), Q(3, 2)
        l = y+x
        r = -y+k*x
        again = y+k*(r+y)
        assert again-l == (k*k-1)*x
    print("blur shear", model[1], shape(a, b)[1])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需启用断言")
    axes()
    handmade()
    sweep_check()
    ramp()
    print("OK")
