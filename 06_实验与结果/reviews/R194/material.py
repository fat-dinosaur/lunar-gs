"""A single bounded, smooth material for both relief signs and both lights."""
from fractions import Fraction as F
from scalar import A, OLD, coeff, dot, number, D
import numpy as np

R = 10**8
N = 256                       # spatial bins per 32 m
HALF = 5*N//2                 # [-2.5,2.5]
SMOOTH = R//1024+1             # covers smoothing radius 1/1024
LIMIT = 1999000               # 0.01999
assert R % N == 0 and R == 10**8


def outward(x):
    x = number(x)
    return x.lo*R//D, -((-x.hi*R)//D)


def check(x, maximum):
    assert x.dtype == np.int64
    assert int(np.max(x)) <= maximum and int(np.min(x)) >= -maximum


def linear(row, x, y):
    def term(a, z):
        l, h = outward(a)
        assert max(abs(l), abs(h)) < 10*R
        check(z[0], 3*R)
        check(z[1], 3*R)
        pairs = (l*z[0], l*z[1], h*z[0], h*z[1])
        return np.minimum.reduce(pairs)//R, -((-np.maximum.reduce(pairs))//R)
    a, b = term(row[0], x)
    c, d = term(row[1], y)
    return a+c, b+d


def near(x):
    return np.maximum(0, np.maximum(x[0], -x[1]))


def step_hi(x, y):
    # Upper bound on A/16 * exp(-(u^2+w^2)/2) via the reciprocal of a
    # positive degree-7 Taylor lower bound on exp((u^2+w^2)/16), raised to power 8.
    p, q = near(x), near(y)
    check(p, 3*R)
    check(q, 3*R)
    u = (p*p+q*q)//(16*R)
    check(u, R)
    v = R+u//7
    for j in range(6, 0, -1):
        check(v, 3*R)
        v = R+(u*v)//(j*R)
    # reciprocal upper, then raise to the eighth power
    z = -((-R*R)//v)
    for _ in range(3):
        check(z, R)
        z = -((-z*z)//R)
    return -((-z*outward(A/16)[1])//R)


def taylor_region():
    for s in OLD:
        m, n = coeff(s)
        diff = tuple(x-y for x, y in zip(m, n))
        for vec, cap in ((m, "1.51"), (n, "1"), (diff, "1.4")):
            (A*dot(vec, vec).sqrt()).bound(0, cap)
    (number(1)/16*(-number(".5")).exp()).bound(0, ".038")
    # radial lower threshold 2.4 for rays whose integration path touches exterior
    speed = number("2.4")/16*(-number("2.4")**2/2).exp()
    (speed*number("1.4")/(1-speed*number("1.51"))).bound(0, ".01999")


def bands(x, y):
    # Every displacement segment touching a smoothed cell, not just its midpoint.
    shape = (y[0].size, x[0].size)
    low = np.full(shape, -100*R, dtype=np.int64)
    high = -low
    for sigma in (-1, 1):
        z = (x[0]-(sigma < 0)*2400000, x[1]+(sigma > 0)*2400000)
        step = step_hi(z, y)
        z = (x[0]-(sigma < 0)*step, x[1]+(sigma > 0)*step)
        step = step_hi(z, y)
        check(step, 2400000)
        assert int(step.min()) > 0
        slack = (LIMIT*R)//step
        for sun in OLD:
            m, n = coeff(sun)
            # target derivative: -(m-n).X / (1+sigma*h*(m+n).X/2) * atanh(t)/t
            c, d = linear([b-a for a, b in zip(m, n)], z, y)
            l, r = linear([sigma*(a+b)/2 for a, b in zip(m, n)], z, y)
            check(l, 32*R)
            check(r, 32*R)
            left = R+(step*np.minimum(0, l))//R
            right = R-((-step*np.maximum(0, r))//R)
            check(c, 32*R)
            check(d, 32*R)
            assert np.all(left > R//2)
            lo = np.minimum((c*R)//left, (c*R)//right)
            hi = np.maximum(-((-d*R)//left), -((-d*R)//right))
            # |t| < .029, 1 <= atanh(t)/t < 1.0003
            lo += (np.minimum(lo, 0)*3)//10000
            hi -= (-np.maximum(hi, 0)*3)//10000
            low = np.maximum(low, hi-slack)
            high = np.minimum(high, lo+slack)
    return low, high


def grid():
    taylor_region()
    step = R//N
    U = np.arange(-HALF, HALF, dtype=np.int64)[None, :]*step
    W = np.arange(-HALF, HALF+1, dtype=np.int64)[:, None]*step
    x = U-SMOOTH, U+step+SMOOTH
    margin = 100*R
    rows = []
    for i in range(0, len(W), 32):
        w = W[i:i+32]
        y = w-step-SMOOTH, w+step+SMOOTH
        lo, hi = bands(x, y)
        margin = min(margin, int(np.min(hi-lo)))
        assert margin >= 0, margin
        rows.append(np.clip(np.zeros_like(lo), lo, hi))
    f = np.concatenate(rows)
    check(f, 10*R)
    assert not (f[[0, -1]].any() or f[:, [0, -1]].any())
    values = np.cumsum(np.pad(f, ((0, 0), (1, 0))), axis=1)
    H = 2*values-(values.max(axis=1)+values.min(axis=1))[:, None]  # units 1/(2RN)
    maximum = int(np.max(abs(H)))
    span = number(F(maximum, R*N))
    gx, gy = [number(F(int(np.max(abs(np.diff(H, axis=j)))), 2*R*32)) for j in (1, 0)]
    diag = dict(nodes=len(W), margin_units=margin, max_units=maximum, log_range=span,
                ratio=span.exp(), longitudinal=gx, transverse=gy, gradient=(gx*gx+gy*gy).sqrt())
    diag["ratio"].bound("32.15", "32.16")
    gx.bound(0, ".06159")
    diag["gradient"].bound(0, ".142")
    return H, diag


if __name__ == "__main__":
    print(grid()[1])
