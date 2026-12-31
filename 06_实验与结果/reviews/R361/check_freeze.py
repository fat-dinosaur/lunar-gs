"""在物方重建代表、回投、按照片查询，另外直接验算精确针孔射线最近点。"""
import sys
from fractions import Fraction as F
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze import freeze
from matcher import decision, ray_upper, Missing
from thick.bounds import inverse_columns


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def direct(A, s):
    return tuple(tuple(sum(a[i]*s[i][j]*b[j] for i, j in product(range(3), repeat=2))
                       for b in A) for a in A)


def back():
    A = ((100, 0, -10), (100, 0, 10), (0, 100, 0))
    m = F(1, 10**6)
    v = (F(13, 10), 0, F(13, 10))
    models = [freeze(A, v, v, (F(3, 10),)*2, **t) for t in
              ({}, {"ordered": True}, {"lower": m, "upper": 100*m,
                                       "projected": [((0, 0, 1), m, 4*m)]})]
    assert [t.slope for t in models] == [0, F(1, 2), F(1999, 2000)]
    assert models[-1].band == (F(1249, 1250), F(4999, 5000))
    for t in models:
        assert direct(A, t.Sigma) == ((1, t.slope, 0), (t.slope, 1, 0), (0, 0, 1))
    # 斜切的边际，交叉项包含回归截距
    t = freeze(A, (2, 1, 1), (5, -1, 1), ordered=True)
    assert t.band == (0, 2) and t.slope == 1
    assert direct(A, t.Sigma) == ((2, 0, 1), (0, 5, -1), (1, -1, 1))
    print("representatives", [str(t.slope) for t in models])
    t = models[0]
    right = [[F(i, 32) for i in range(33)]]
    left = [[None]*198+right[0]]
    taps = [t.sample(left, right, 214, 14, 0, x, 0) for x in (-F(5, 4), F(5, 4))]
    assert decision([t.kernel(taps)], [0, 1, 2, 3])[:2] == ("replace", 2)
    try:
        ray_upper([t.kernel(taps)], 2, 0, [[(1, 1)]*2])
    except Missing:
        pass
    else:
        raise AssertionError("需拒绝可能在背后的最近点")


def exact_peak():
    # f=10, Z=10, B=4，左光心为零
    A = ((1, 0, -F(1, 5)), (1, 0, F(1, 5)), (0, 1, 0))
    X = (2, 0, 10)
    count = 0
    for k in [F(0), F(1, 2), F(-3, 4)]:
        # 通过 Z 向物方方差约束给出单个精确正定代表
        var = F(25, 2)*(1-k)
        t = freeze(A, (1, 0, 1), (1, 0, 1), projected=[((0, 0, 1), var, var)])
        assert t.slope == k
        Q = inverse_columns(t.Sigma)  # 对称矩阵的列也是行
        for l, y in product((-1, 0, 1), (-1, 0, 1)):
            d = (F(2+l, 10), F(y, 10), 1)
            ray = tuple(dot(row, d) for row in Q)
            z = dot(ray, X)/dot(ray, d)
            coord = l+4-40/z
            formula = k*l-(l*l+y*y)*(1-k*k)/(4+l-k*l)
            assert coord == formula
            count += 1
            if (l, y) == (0, 1):
                print("k", k, "ray", coord, "linear", k*l)
    print("peak checks", count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需启用断言")
    back()
    exact_peak()
    print("OK")
