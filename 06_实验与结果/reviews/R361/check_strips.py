"""R361 独立对照。穷举每点右像素段组合，在每组内直接求所有二维顶点。"""
from fractions import Fraction as F
from itertools import product, combinations
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matcher import Kernel, Tap, bounds, decision
from strips import feasible, guarded


def brute(g, hbox, tolerance):
    facets = []
    for t in g.taps:
        choices = []
        for j, (f, z) in enumerate(zip(t.row, t.row[1:])):
            if min(f, z)-tolerance > t.left or max(f, z)+tolerance < t.left:
                continue
            a = t.arm
            scale = z-f
            bias = f+scale*(t.base-j)-t.left
            choices.append([(1, a, j+1-t.base), (-1, -a, t.base-j),
                            (scale, a*scale, tolerance-bias),
                            (-scale, -a*scale, tolerance+bias)])
        facets.append(choices)
    projection = []
    for l, u in g.bands:
        box = [(1, 0, hbox[1]), (-1, 0, -hbox[0]), (0, 1, u), (0, -1, -l)]
        for choice in product(*facets):
            lines = box+sum(choice, [])
            pts = set()
            for (a, b, c), (d, e, f) in combinations(lines, 2):
                det = a*e-b*d
                if det:
                    h, k = F(c*e-b*f, det), F(a*f-c*d, det)
                    if all(p*h+q*k <= r for p, q, r in lines):
                        pts.add(h)
            if pts:
                projection.append((min(pts), max(pts)))
    # 用所有**投影端点**划段，与主程序不同
    edges = sorted({p for z in projection for p in z})
    out = []
    for i, h in enumerate(edges):
        if not i or not any(a < h <= b for a, b in projection):
            out.append((h, h))
        else:
            out[-1] = (out[-1][0], h)
    return tuple(out)


def checks():
    row = tuple(F(i, 16) for i in range(17))
    taps = tuple(Tap(F(9, 16)+m/32, row, 8, m) for m in (F(-2), F(2)))
    a = Kernel(1, 1, taps)
    box, tol = (-2, 2), F(1, 64)
    shared = feasible([a], box, tol)
    split = feasible([a._replace(taps=(z,)) for z in taps], box, tol)
    print("ramp", shared, split)
    assert shared[1] == ((F(3, 4), F(5, 4)),) and shared[0] == "positive"
    assert split[1] == ((F(-1, 4), 2),) and split[0] == "keep"
    assert feasible([a], box, 0)[1] == ((1, 1),)
    assert guarded([a], (0, -1, 1, 2), box, tol)[:2] == ("replace", 1)
    assert guarded([a], (0, F(3, 2)), box, tol)[0] == "keep"
    # 负方向作镜像
    mirror = a._replace(taps=tuple(t._replace(left=t.left-F(1, 8)) for t in taps))
    assert guarded([mirror], (0, -1, 1, 2), box, tol)[:2] == ("replace", -1)
    anchor = Kernel(1, 1, (Tap(F(3, 8), row, 8, 0),), ((0, 0),))
    assert feasible([anchor], box, 0) == ("negative", ((-2, -2),), False)
    assert feasible([a, anchor], box, tol)[0] == "inconsistent"
    assert feasible([anchor], (-2, -2), 0)[1] == ((-2, -2),)
    bad = list(row)
    bad[9] = None
    assert feasible([Kernel(1, 1, (Tap(0, bad, 8, 1),))], box, tol)[0] == "missing"

    row = tuple(j % 2 for j in range(17))
    alt = Kernel(16, 1, tuple(Tap(F(7, 8), row, 8, m) for m in (-1, 1)), ((0, F(1, 4)),))
    positive_first = decision([alt], (0, 1, -1))
    negative_first = decision([alt], (0, -1, 1))
    possible = feasible([alt], (-1, 1), 0)
    assert positive_first[1] == 1 and negative_first[1] == -1
    # k=0 允许两像素落在同一点，另有平移 ±7/8 两个解
    assert possible[1] == ((-1, -1), (-F(7, 8), -F(7, 8)), (F(7, 8), F(7, 8)), (1, 1))
    strict = alt._replace(bands=((F(1, 16), F(3, 16)),))
    refined = feasible([strict], (-1, 1), 0)
    assert refined == ("keep", ((-1, -1), (1, 1)), False)
    assert bounds([alt], 1).high == -F(3, 8)
    assert guarded([strict], (0, 1, -1), (-1, 1), 0)[:2] == ("keep", 0)
    print("periodic: worst change", bounds([alt], 1).high,
          "action order", positive_first[1], negative_first[1], "strict", refined)


def enumerate_scenes():
    rng, total, count, disconnected = Random(361), 0, 0, 0
    for trial in range(60):
        taps = []
        for _ in range(1+trial % 3):
            row = tuple(F(rng.randrange(5), 4) for _ in range(7))
            taps.append(Tap(F(rng.randrange(5), 4), row, 3, F(rng.randint(-3, 3), 2)))
        bands = (((-1, 1),), ((-1, -F(1, 4)), (F(1, 4), 1)), ((F(1, 2), F(1, 2)),))
        g = Kernel(1, 1, taps, bands[(trial//3) % len(bands)])
        budget = F(rng.randrange(3), 8)
        status, found, _ = feasible([g], (-1, 1), budget)
        expected = brute(g, (-1, 1), budget)
        assert found == expected and status != "missing", (trial, found, expected)
        total += 1
        count += bool(found)
        disconnected += len(found) > 1
    print("independent polygons", total, "nonempty", count, "disconnected", disconnected)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需启用断言")
    checks()
    enumerate_scenes()
    print("OK")
