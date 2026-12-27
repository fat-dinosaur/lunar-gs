"""Only the two-step positive-area test of R208, at a different, exact midpoint."""
from functools import lru_cache
from model import (n, I, D, F, DIRECTION, V3, LOCK, SUN, VIEW, CAM,
                   absolute, add, sub, mul, dot, low, high, light)

SKEW = DIRECTION[1]/DIRECTION[0]


def hull(a, b):
    return I(min(a.lo, b.lo), max(a.hi, b.hi))


def square(x):
    return sum(absolute(t)**2 for t in x)


def intersect(u, a, sign):
    if not sign:
        return u, n(0)
    z = I(min(0, 2*sign*D), max(0, 2*sign*D))
    for _ in range(9):
        z = (2*sign)*(-square(add(u, mul(z, a)))/2048).exp()
    return add(u, mul(z, a)), z


def step(u, j, other):
    x, z = intersect(u, CAM[2], 1)
    b = add(u, mul(z, sub(CAM[2], CAM[j])))
    y, h = intersect(b, CAM[j], other)
    assert (z-h).lo > 0
    delta = mul(z-h, sub(CAM[2], CAM[j]))
    for r in (u, b, x, y, add(u, delta)):
        assert all(absolute(t).hi < 64*D for t in r)
    return delta, mul(-z/1024, x), mul(-h/1024, y)


def gap(center, yrange, other):
    m = (n(center), yrange)
    left, right = [step(m, j, other)[0] for j in range(2)]
    assert left[0].hi < 0 < right[0].lo
    lr = left[0]+step(add(m, left), 1, other)[0][0]
    rl = right[0]+step(add(m, right), 0, other)[0][0]
    return rl-lr, left[0], right[0]


@lru_cache(None)
def order(center, other, layers, half):
    y = n(half)
    bands = []
    for i in range(layers):
        a, b = (y*(2*k-layers)/layers for k in (i, i+1))
        bands.append(gap(center, I(a.lo, b.hi), other))
    def joint(xs):
        return I(min(x.lo for x in xs), max(x.hi for x in xs))
    result = tuple(joint(t) for t in zip(*bands))
    assert (result[0].lo > 0 if center < 0 else result[0].hi < 0), (center, result[0])
    return result


def factor(p, j, t, mix):
    def inc(f):
        x = f[2]-dot(f[:2], p)
        assert x.lo > 0
        return x
    i, k = inc(SUN[j]), inc(t)
    lam = k/i
    ls = lam*(i+inc(VIEW[j]))/(k+inc(V3))
    return hull(lam, ls) if mix else ls


def jacobian(p, q, j):
    def den(slope, k):
        return 1-dot(slope, CAM[k])
    val = den(p, j)*den(q, 2)/(den(p, 2)*den(q, j))
    assert val.lo > 0
    return val


@lru_cache(None)
def rectangles(center, other, j, outer, half, nx, ny):
    # The binding to one outer interval is fixed by the order check for this band.
    xmin, xmax = ((n(0), n(F(outer, D))) if j == 0 else (n(F(outer, D)), n(0)))
    rect = []
    for i in range(nx):
        r = xmin+(xmax-xmin)*I(n(F(i, nx)).lo, n(F(i+1, nx)).hi)
        for k in range(ny):
            t = I(n(F(2*k-ny, ny)).lo, n(F(2*k+2-ny, ny)).hi)
            y = n(half)*t+SKEW*r
            delta, p, q = step((center+r, y), j, other)
            rect.append((delta[0], p, q, jacobian(p, q, j)))
    return rect


def run():
    # alt, E, log-weight slope per metre, half transverse width, order subdivision.
    cases = ((0, -29, "-.012", ".5", 128), (0, 34, ".015", ".5", 128),
             (-1, -44, "0", ".01", 8), (-1, 44, "0", ".01", 8))
    modes = (("pure_low", n(".35"), False, n(".075")),
             ("pure_lock", LOCK, False, n(".044")),
             ("mixed_lock", LOCK, True, n(".044")))
    # Keep the failed direct transplant at +/-20 m as a sign check.
    for c in (-20, 20):
        wrong = gap(c, n(0), -1)[0]
        assert (wrong.hi < 0 if c < 0 else wrong.lo > 0)
    rows = []
    for other, center, alpha, half, layers in cases:
        comm, west, east = order(center, other, layers, half)
        for name, h, mix, target in modes:
            t = light(h)
            ratios = []
            for j, outer in enumerate((east.hi, west.lo)):
                check = []
                for dx, p, q, det in rectangles(center, other, j, outer, half, 10, 8):
                    H = factor(p, j, t, mix)
                    B = factor(q, j, t, mix)
                    movement = det*(n(alpha)*dx).exp()
                    if center < 0:
                        a = low(H)/(high(B)*movement)
                    else:
                        a = low(B)*movement/high(H)
                    check.append((a/target.exp()).lo)
                assert min(check) > D, (center, name, j, min(check)/D)
                ratios.append(I(min(check), min(check)))
            rows.append(dict(name=name, center=center, other=other, alpha=alpha, half=half,
                             layers=layers, gap=comm, west=west, east=east, threshold=target,
                             factor1=ratios[0], factor2=ratios[1]))
    return rows


if __name__ == "__main__":
    for row in run():
        print(row["center"], row["name"], row["gap"], row["factor1"], row["factor2"])
