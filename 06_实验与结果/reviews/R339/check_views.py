"""补充的多视角反证，固定等权，不读图像。"""
from fractions import Fraction as F
from itertools import product


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def plane(m, c, Q):
    x = sub(m, c)
    y = tuple(dot(row, x) for row in Q)
    return tuple(F(z, dot(x, y)) for z in y)


def skew():
    for s, t in product((-1, 0, 1), (-1, 0, 1)):
        Q = ((1, 0, 0), (0, 1, -t), (0, -t, 1+t*t))
        n = plane((0, t, 1), (s, 0, 0), Q)
        for a, b in product((-1, 1), repeat=2):
            u, v = F(a, 2), F(b, 2)
            assert dot(n, (u, v, 1)) == (1-s*u)/(1+s*s) > 0
    print("skew lines: 3 views x 3 centers x 4 pixels")


def triangle():
    half = F(1, 2)
    pts = [(0, 0, 1), (half, 0, 1), (0, half, 1)]
    for k in (1, 2, 10, 100, 1000):
        Q = ((1, 0, 0), (0, 1, 0), (0, 0, k))
        total = 0
        for c in ((0, 0, 0), (half, 0, 0)):
            normals = [plane(x, c, Q) for x in pts]
            for x, y in product((-half, half), repeat=2):
                q = [dot(n, (x, y, 1)) for n in normals]
                assert min(q) > 0
                mean = sum(q)/3
                total += sum((z-mean)**2 for z in q)/12
        lower = F(1, 3240*k*k)
        assert lower <= total <= F(1, k*k)
        print("K", k, "loss", total, "K^2 loss", float(k*k*total), "lower", lower)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("需启用断言")
    skew()
    triangle()
