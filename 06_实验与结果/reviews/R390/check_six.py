"""Exact 3D ray check independent of profile80's row model; synthetic only."""
from fractions import Fraction as F
from itertools import product
from math import isqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'05_算法代码'/'ellipsoid_gs'))
from profile80 import certified, interior, lift, regions, thickness


def inv(A):
    n = len(A)
    b = [[*map(F, r), *(F(i == j) for j in range(n))] for i, r in enumerate(A)]
    for i in range(n):
        # Only used on SPD matrices.
        assert b[i][i] > 0
        b[i] = [v/b[i][i] for v in b[i]]
        for j in range(n):
            if i != j:
                b[j] = [v-b[j][i]*w for v, w in zip(b[j], b[i])]
    return tuple(tuple(r[n:]) for r in b)


def form(u, H, v):
    return sum(u[i]*H[i][j]*v[j] for i, j in product(range(len(H)), repeat=2))


l, r, v0, fx, fy, Z, B = map(F, (29, -11, 13, 1000, 970, 5, '0.2'))
d = l-r
m = (l*Z/fx, v0*Z/fy, Z)
J = ((fx/Z, 0, -l/Z), (0, fy/Z, -v0/Z), (0, 0, 1/Z))


def physical(q, p, w):
    P = (*p, F(1))
    G = tuple(tuple((q[i][j] if max(i, j) < 2 else 0)+P[i]*P[j]/w
                    for j in range(3)) for i in range(3))
    return tuple(tuple(form(x, G, y) for y in zip(*J)) for x in zip(*J))


def ray(H, eye, t, y, near=F(1), far=F(10)):
    a = (m[0]-B*eye, m[1], m[2])
    b = (((l, r)[eye]+t)/fx, (v0+y)/fy, F(1))
    z = form(a, H, b)/form(b, H, b)
    used = min(far, max(near, z))
    return (form(a, H, a)-2*used*form(a, H, b)+used**2*form(b, H, b), z)


def root(a):
    t = F(isqrt(a.numerator), isqrt(a.denominator))
    assert t*t == a
    return t


def recover(g):
    # Two left, one right. Absolute polynomial coordinates relative to left.
    m2, p2, right = (4/g[0], 4/g[1], 1/g[2])
    b = (p2-m2)/4
    x = 1-d
    c = (right-(m2+p2)/2-b*x)/(x*x-4)
    a = (m2+p2)/2-4*c
    w = c-b*b/(4*a)
    h = b/(2*a)
    neg, pos = 2*root(1/g[3]-w), 3*root(1/g[4]-w)
    slope = (pos-neg)/5
    intercept = neg+2*slope
    k = slope/intercept
    q11, q22 = 1/a, 1/intercept**2
    q12 = ((1+h+2*k)**2/(1/g[5]-w)-q11-4*q22)/4
    return ((q11, q12), (q12, q22)), (h, k), w


def check():
    q = ((F(1, 4), F(1, 20)), (F(1, 20), F(1, 9)))
    p, w = (F(1, 80), -F(1, 90)), F(1, 1600)
    H = physical(q, p, w)
    cov = inv(H)
    samples = [(0, -2, 0), (0, 2, 0), (1, 1, 0), (0, 0, -2), (0, 0, 3), (0, 1, 2)]
    g, z = zip(*(ray(H, *x) for x in samples))
    assert 1 < min(z) <= max(z) < 10
    assert recover(g) == (q, p, w)
    assert inv(physical(*recover(g))) == cov
    print("g", *g, "z*", *map(float, z))
    rows = [(e, (l, r)[e]+t, a, a) for (e, t, _), a in zip(samples[:3], g)]
    A = 1/q[0][0]
    h, D = -p[0]*A, w+p[0]**2*A
    block = A, A+d*h, A+2*d*h+d*d*D
    assert not interior(rows, l, r, fx*B, 1, 10)
    sect, = regions(rows, l, r, fx*B, 1, 10)
    extra = ray(H, 1, -1, 0)[0]
    four = rows+[(1, r-1, extra, extra)]
    assert certified(four, l, r, fx*B, 1, 10) == (sect,)
    thickness_check = thickness(four, l, r, fx*B, 1, 10)
    assert thickness_check.infimum == thickness_check.sup_lower == Z**2*w
    assert thickness_check.min_block == thickness_check.near_max_block == block
    assert sect.low_block == block == sect.high_block == sect.block
    assert sect.low == sect.high == F(1, 2)
    S = inv(H)
    # Recover the unmeasured vertical moments from the synthetic truth only.
    V = form(J[1], S, J[1])
    R = tuple(a+d*b for a, b in zip(J[0], J[2]))
    sh = tuple(form(j, S, J[1])/V for j in (J[0], R))
    assert lift(block, l, r, fx, fy, B, row=v0, vertical=V, shears=sh) == (m, S)
    print("row", *block, "rho^2", sect.low, "vertical", V, *sh)
    wrong = (1-d)**2/g[2]
    assert wrong != 1/g[2]
    print("wrong right numerator factor", wrong*g[2])

    # All axis-only rays miss Q12, with any positive/negative offsets.
    alt = physical(((q[0][0], -q[0][1]), (-q[1][0], q[1][1])), p, w)
    assert inv(alt) != S
    assert all(ray(alt, *x) == ray(H, *x) for x in samples[:5]+[(0, 0, 2)])
    assert ray(alt, *samples[5]) != ray(H, *samples[5])

    near = F(4999, 1000)
    clipped = [(e, (l, r)[e]+t, a, a) for e, t in product((0, 1), (-2, 2))
               for a, _ in [ray(H, e, t, 0, near)]]
    assert clipped[1][2] != g[1] and z[1] < near
    assert not interior(clipped, l, r, fx*B, near, 10)
    assert not regions(clipped, l, r, fx*B, near, 10)
    print("clipped L+2", g[1], clipped[1][2], "conditional branch empty")
    try:
        certified(clipped, l, r, fx*B, near, 10)
    except ValueError as error:
        assert "endpoint" in str(error)
    else:
        raise AssertionError("unconditional inversion erroneously allowed")
    print("OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check()
