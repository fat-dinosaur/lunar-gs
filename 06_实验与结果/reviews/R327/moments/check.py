"""R327 二阶矩、条件选择、MAE 反例。运行 py312 python -B -I -S check.py。"""
from fractions import Fraction as F
from itertools import product
from math import comb


def signs(n):
    return product((F(-1), F(1)), repeat=n)


def make(s, t, x0, x1, p, **tags):
    d = sum(x1) / 2 - sum(x0) / 2
    return dict(s=s, t=t, x=(x0, x1), p=p, d=d, err=s-t, **tags)


def expect(rows, f):
    return sum(r["p"] * f(r) for r in rows)


def mean2(x):
    return sum(x) / 2


def loss(r, j, z, k):
    return mean2([abs(x-r[z])**k for x in r["x"][j]])


def ledger(label, rows):
    assert expect(rows, lambda r: 1) == 1
    assert all(r["p"] > 0 for r in rows)
    c = expect(rows, lambda r: r["d"] * r["err"])
    dw = {z: expect(rows, lambda r: loss(r, 1, z, 2)-loss(r, 0, z, 2))
          for z in ("t", "s")}
    assert dw["t"] == dw["s"] + 2*c
    assert expect(rows, lambda r: r["t"]*r["d"]) == (
        expect(rows, lambda r: r["s"]*r["d"]) - c)
    for r in rows:
        for j, k in product(range(2), repeat=2):
            x, y = r["x"][j], r["x"][k]
            s = r["s"]
            g = ((x[0]-s)*(y[1]-s) + (x[1]-s)*(y[0]-s))/2
            h = (x[0]-x[1])*(y[0]-y[1])/4
            assert g == (mean2(x)-s)*(mean2(y)-s)-h
            if j == k:
                assert g == loss(r, j, "s", 2)-2*h
    print(f"{label}: n={len(rows)}, C={c}, dMSE(scan)={dw['s']}, dMSE(true)={dw['t']}")
    return c, dw["s"], dw["t"]


def zero_calibration(rows, s, all_outputs):
    assert expect(rows, lambda r: r["err"]) == 0
    assert expect(rows, lambda r: r["err"]**2) == s
    assert expect(rows, lambda r: r["err"]*r["t"]) == 0
    if all_outputs:
        for j, l in product(range(2), repeat=2):
            assert expect(rows, lambda r: r["err"] * r["x"][j][l]) == 0


def gains(rows):
    t = expect(rows, lambda r: r["t"]**2)
    a = [expect(rows, lambda r: r["t"] * mean2(r["x"][j]))/t for j in range(2)]
    for j in range(2):
        remain = expect(rows, lambda r: (mean2(r["x"][j])-a[j]*r["t"])**2)
        half = expect(rows, lambda r: (r["x"][j][0]-r["x"][j][1])**2/4)
        assert expect(rows, lambda r: loss(r, j, "t", 2)) == t*(1-a[j])**2+remain+half
    return tuple(a), t*((a[1]-1)**2-(a[0]-1)**2)


def extremal():
    for world, c in enumerate([F(1, 2), F(-1, 2), F(0)]):
        rows = []
        for a, b, f, l, n, m in signs(6):
            t = (a, b, (a+b+f+l)/2)[world]
            x = [a+b/2+3*f/2+u for u in (n, m)]
            y = [b+a/2+3*f/2+u for u in (n, m)]
            rows.append(make(a+b, t, x, y, F(1, 64)))
        zero_calibration(rows, 1, world == 2)
        assert ledger(f"known-{world}", rows) == (c, 0, 2*c)
        assert expect(rows, lambda r: r["s"]) == expect(rows, lambda r: r["d"]) == 0
        v = expect(rows, lambda r: r["s"]**2)
        vd = expect(rows, lambda r: r["d"]**2)
        b = expect(rows, lambda r: r["s"]*r["d"])
        assert (v, vd, b) == (2, F(1, 2), 0)
        assert (1-1/v)*(vd-b**2/v) == F(1, 4)
        assert gains(rows)[0] == [(1, F(1, 2)), (F(1, 2), 1), (F(3, 2), F(3, 2))][world]


def unknown_variance():
    for world in (0, 1):
        rows = []
        for a, b, f, n, m in signs(5):
            x, y = [2*a+n, 2*a+m], [a+n/2, a+m/2]
            rows.append(make(a+b+f, a+world*b, x, y, F(1, 32), common=(2*a, a)))
        zero_calibration(rows, 2-world, True)
        assert ledger(f"unknown-{world}", rows) == (0, F(-7, 4), F(-7, 4))
        assert gains(rows) == [((2, 1), -1), ((1, F(1, 2)), F(1, 2))][world]
        for j, k in product(range(2), repeat=2):
            def private(r, l):
                return (r["x"][j][l]-r["common"][j])*(r["x"][k][l]-r["common"][k])

            emp = expect(rows, lambda r: (private(r, 0)+private(r, 1))/2)
            pair = expect(rows, lambda r:
                          (r["x"][j][0]-r["x"][j][1])*(r["x"][k][0]-r["x"][k][1])/2)
            assert emp == pair
            assert expect(rows, lambda r: r["x"][j][0]*r["x"][k][1]) == (2-j)*(2-k)
            for l in range(2):
                assert expect(rows, lambda r: r["s"]*r["x"][j][l]) == 2-j


def curvature():
    def edges(z):
        return z[1]-z[0], z[2]-z[1]

    rows = []
    for a, b, f, l, n, m in signs(6):
        t, s = (0, a, 0), (b/4, a+f, l/4)
        high = abs(s[0]-2*s[1]+s[2]) > 2
        assert high == (a == f)
        for i in (0, 1):
            x = [edges((0, a/2+u/4, 0))[i] for u in (n, m)]
            y = [edges((0, a+u/4, 0))[i] for u in (n, m)]
            rows.append(make(edges(s)[i], edges(t)[i], x, y, F(1, 128), high=high))
    assert ledger("all", rows) == (0, F(-1, 4), F(-1, 4))
    for high, c, ds in [(True, F(1, 2), F(-5, 4)), (False, F(-1, 2), F(3, 4))]:
        group = [dict(r, p=2*r["p"]) for r in rows if r["high"] == high]
        assert expect(group, lambda r: r["err"]) == 0
        assert ledger(f"high-{high}", group) == (c, ds, F(-1, 4))


def polynomial(rows, j, l, n=8, bound=4):
    """从扫描残差与已知标定矩反推原始残差矩，检查二项逼近。"""
    moments = []
    noise = [expect(rows, lambda r: (-r["err"])**k) for k in range(n+1)]
    for k in range(n+1):
        scanned = expect(rows, lambda r: (r["x"][j][l]-r["s"])**k)
        lower = sum(comb(k, i)*moments[i]*noise[k-i] for i in range(k))
        moments.append(scanned-lower)
        assert moments[k] == expect(rows, lambda r: (r["x"][j][l]-r["t"])**k)
    assert all(abs(r["x"][j][l]-r["t"]) <= bound for r in rows)
    # (1+r/M)^h (1-r/M)^(n-h) 的展开式。
    q = sum(F(bound*abs(2*h-n)*comb(n, h)*comb(h, u)*comb(n-h, v)*(-1)**v,
              n*2**n*bound**(u+v))*moments[u+v]
            for h in range(n+1) for u in range(h+1) for v in range(n-h+1))
    err = q - expect(rows, lambda r: abs(r["x"][j][l]-r["t"]))
    assert err >= 0 and n*err**2 <= bound**2


def mae():
    for world in (0, 1):
        rows = []
        for p, a, n, m in signs(4):
            for b, w in ((F(0), 6), (F(-2), 1), (F(2), 1)):
                for i, k in product((0, 1), repeat=2):
                    prob = F(w*3**(2-i-k), 16*8*16)
                    x = [p+3*n/4, p+3*m/4]
                    y = [p+2*i*n, p+2*k*m]
                    rows.append(make(p+a+b, p+(a, b)[world], x, y, prob))
        zero_calibration(rows, 1, True)
        assert ledger(f"MAE-{world}", rows) == (0, F(7, 16), F(7, 16))
        vals = [expect(rows, lambda r: loss(r, j, "t", 1)) for j in range(2)]
        assert vals == [[1, F(5, 4)], [F(17, 16), F(7, 8)]][world]
        print(f"MAE-{world}: dMAE(true)={vals[1]-vals[0]}")
        for j, l in product(range(2), repeat=2):
            polynomial(rows, j, l)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("核对依赖 assert，请关闭 -O")
    extremal()
    unknown_variance()
    curvature()
    mae()
    print("All exact checks passed.")
