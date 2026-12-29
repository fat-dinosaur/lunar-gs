"""只用手造有理数。对照程序直接枚举，不调用主程序的目标函数或剪枝。"""
import sys
from pathlib import Path
from fractions import Fraction as F
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint import mae, mae_crossing, mse, grid


def score(rows, h, p):
    return sum(F(w)*(abs(h[j]-h[i]-b)**p-abs(h[j]-h[i]-a)**p)
               for i, j, a, b, w in rows)/sum(t[4] for t in rows)


def dense(box, step):
    def domain(l, u):
        n = F(u-l)/step
        assert n.denominator == 1
        return [l+step*i for i in range(int(n)+1)]
    return product(*(domain(l, u) for l, u in box))


def example():
    # 两条同向边。单边可翻转，共用中点不能同时翻转
    rows = [(0, 1, -3, 5, 1), (1, 2, -3, 5, 1)]
    b = [(-F(3, 4), F(3, 4))]*3
    for fn, limits in [(mae, (F(1, 2), F(7, 2))), (mse, (4, 28))]:
        out = fn(rows, b)
        assert tuple(x.value for x in out) == limits
        assert all(fn([e], b)[0].value < 0 for e in rows)
        print(fn.__name__, *limits, "at", *[" ".join(map(str, x.h)) for x in out], sep=" | ")
    assert mae_crossing(rows, 3).tie_radius == 1
    # 共同常项消去，线性模式累加
    for a in (0, 1, F(3, 2)):
        modes = [(17, 17, 17), (-a, 0, a)]
        two = mse(rows, b, modes)
        alt = []
        for h in product(*b):
            for u, v in product((-1, 1), repeat=2):
                z = [h[k]+u*modes[0][k]+v*modes[1][k] for k in range(3)]
                alt.append(score(rows, z, 2))
        assert [x.value for x in two] == [min(alt), max(alt)] == [4-16*a, 28+16*a]
        assert all(x.value == score(rows, x.h, 2) for x in two)
    # 两灯同边。平局后有平台，或只有平局，或起点平局
    rows = [(0, 1, 0, 2, 1), (0, 1, 3, 5, 1)]
    c = mae_crossing(rows, 2)
    assert (c.tie_radius, c.strict_inf) == (1, F(3, 2))
    assert c.opposite.value < 0
    print("plateau", c.tie_radius, c.strict_inf)
    rows = [(0, 1, 0, -2, 1), (0, 1, 0, 2, 1)]
    c = mae_crossing(rows, 2)
    assert c.tie_radius == 1 and c.strict_inf is None
    assert {x.value for x in mse(rows, [(-9, 9)]*2)} == {4}
    rows = [(0, 1, -1, 1, 1)]
    assert mae_crossing(rows, 2).start == 0

    # 独立几何反证。三点、两个方向、无固定顶点，格点两端漏差可达 g/2
    rows = [(0, 1, F(1, 2), 0, 1), (2, 1, -F(1, 2), 0, 1)]
    for i in range(2):
        g = grid(rows, [(0, 1)]*3, 1)
        a, z = mae(rows, [(0, 1)]*3)
        assert (g.outer_min, g.outer_max) == (a.value, z.value)
        assert (z.value-g.high.value, g.low.value-a.value)[i] == F(1, 2)
        print("gap", g.outer_min, g.low.value, g.high.value, g.outer_max)
        rows = [(u, v, p, r, w) for u, v, r, p, w in rows]
    rows += [(0, 1, 2, 1, F(1, 2))]
    g = grid(rows, [(0, 1)]*3, 1)
    assert g.high.value == -F(1, 5) and mae(rows, [(0, 1)]*3)[1].value == F(1, 5)
    # 一条边正反同址恰好抵消，合并折点后包络也是零
    cancel = [(0, 1, F(1, 2), 1, 3), (1, 0, -1, -F(1, 2), 3)]
    g = grid(cancel, [(-2, 2)]*2, 1)
    assert g.outer_min == g.outer_max == 0


def crossing_check():
    # 两条等权整数记录，|折点|<=1，n=3，上限1。每1/8取一个预算。
    # 整个 [-1,1]^3 按 1/8 穷举。按所需最小预算取首个平局、严格反号。
    points = [(max(abs(i), abs(j), abs(k)), j-i, k-j, k-i)
              for i, j, k in product(range(-8, 9), repeat=3)]
    done = active = 0
    for a, b, c, d in product((-1, 0, 1), repeat=4):
        for i, j, index in [(1, 2, 2), (0, 2, 3), (0, 1, 1)]:
            rows = [(0, 1, a, b, 1), (i, j, c, d, 1)]
            ans = mae_crossing(rows, 3)
            done += 1
            base = abs(b)-abs(a)+abs(d)-abs(c)
            assert ans.start == F(base, 2)
            if not base:
                assert ans.tie_radius == 0 and ans.strict_inf is None
                continue
            active += 1
            weak = strict = 9
            for point in points:
                k, x, y = point[0], point[1], point[index]
                z = (abs(x-8*b)-abs(x-8*a)+abs(y-8*d)-abs(y-8*c))*base
                if z <= 0:
                    weak = min(weak, k)
                if z < 0:
                    strict = min(strict, k)
            assert weak < 9 and ans.tie_radius == F(weak, 8)
            assert ans.strict_inf == (None if strict == 9 else F(strict-1, 8))
            assert max(map(abs, ans.tie.h)) == ans.tie_radius
            assert score(rows, ans.tie.h, 1) == ans.tie.value == 0
            if ans.opposite is not None:
                assert score(rows, ans.opposite.h, 1) == ans.opposite.value
                assert ans.opposite.value*base < 0
    print("threshold systems, nonzero, brute points per nonzero", done, active, len(points))


def exhaustive():
    # 轴盒与折点同 1/2 网格。对照穷举给连续精确答案。
    done = visits = 0
    for a, b, c in product((-1, -F(1, 2), 0, F(1, 2), 1), repeat=3):
        rows = [(0, 1, a, b, 1), (1, 2, b, c, 2),
                (2, 0, c, a+b, 3), (1, 0, c, -b, 2)]
        box = [(-1, 1), (0, 1), (-1, -1 if c == 1 else 0)]
        points = list(dense(box, F(1, 2)))
        visits += len(points)
        done += 1
        for p, fn in [(1, mae), (2, mse)]:
            scores = [score(rows, h, p) for h in points]
            lo, hi = fn(rows, box)
            assert (lo.value, hi.value) == (min(scores), max(scores))
            for h in (lo, hi):
                assert all(l <= x <= u for (l, u), x in zip(box, h.h))
                assert h.value == score(rows, h.h, p)
            if p != 1:
                continue
            fine = grid(rows, box, F(1, 2), order=(2, 1, 0))
            assert lo.value == fine.outer_min == fine.low.value
            assert hi.value == fine.outer_max == fine.high.value
            rough = grid(rows, box, 1, order=(1, 2, 0))
            enum = [score(rows, h, 1) for h in dense(box, 1)]
            assert (rough.low.value, rough.high.value) == (min(enum), max(enum))
            assert rough.low.value-F(1, 2) <= rough.outer_min <= lo.value
            assert rough.high.value+F(1, 2) >= rough.outer_max >= hi.value
    print("cycle systems, brute points", done, visits)

    # 相互错开格子原点，四边形带对角线与孤点
    box = [(F(i, 3), F(i, 3)+1) for i in range(5)]
    rows = [(0, 1, 0, 3, 1), (1, 2, 2, -1, 1), (2, 3, 1, -1, 1),
            (3, 0, -1, -2, 3), (0, 2, F(1, 4), 2, 1)]
    r, s = mae(rows, box)
    z = grid(rows, box, F(1, 2), order=[4, 1, 0, 3, 2])
    enum = [score(rows, h, 1) for h in dense(box, F(1, 2))]
    assert z.outer_min <= r.value <= z.low.value == min(enum)
    assert z.outer_max >= s.value >= z.high.value == max(enum)
    print("shifted grid", z.outer_min, r.value, z.low.value, z.high.value, s.value, z.outer_max)


def path_check():
    n = 1025
    # 系数与权值均以格为单位，三格宽的候选集合，穷举整张图不可取
    rows = [(k, k+1, -3, 5, 1) for k in range(n-1)]
    z = grid(rows, [(-1, 1)]*n, 1)
    assert z.outer_min == z.low.value == 2-F(4, n-1)
    assert z.outer_max == z.high.value == 2+F(4, n-1)
    print("path", n, z.outer_min, z.outer_max)
    for bad in [lambda: grid(rows, [(-1, 1)]*n, F(1, 3), limit=48),
                lambda: grid(rows, [(-1, 1)]*n, 3),
                lambda: mae([], [(0, 2)]),
                lambda: mse([(0, 1, 0, 0, 1)], [(0, 2)]),
                lambda: grid([(0, 1, 0, 0, 1)], [(0, 2)]*2, 0.1)]:
        try:
            bad()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("无效输入未拒绝")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需要启用断言")
    example()
    crossing_check()
    exhaustive()
    path_check()
    print("OK")
