"""R047 exact rational counterexamples. Float conversions are only for display."""
from fractions import Fraction as F
from math import comb
from itertools import product

A = F(9, 16)
EPS = F(1, 2**20)
SCALE = 2**180


def enclose(s):
    """Integer enclosure, denominator SCALE, of exp(-8s/9)*(1-s/36)^4."""
    assert 0 <= s < 36
    y = s / 72  # (8s/9) / 64 in [0, 1/2).
    small = 1 - y + y*y/2 - y**3/6
    lo = (small*SCALE).__floor__()
    hi = ((small + y**4/24)*SCALE).__ceil__()
    for _ in range(6):
        lo = lo*lo // SCALE
        hi = (hi*hi + SCALE - 1) // SCALE
    taper = (1 - s/36)**4
    return (lo*taper).__floor__(), (hi*taper).__ceil__()


def prior_bounds(points, test):
    mass_lo = mass_hi = lower = upper = 0
    for (i, j), s in points.items():
        v = test(i, j)
        assert v >= 0
        lo, hi = enclose(s)
        mass_lo += lo
        mass_hi += hi
        lower += lo*v
        upper += hi*v
    return F(lower, mass_hi), F(upper, mass_lo)


def gauss(p, k):
    return sum(F(comb(k, r)) * p**(k-r) * mu
               for r, mu in ((0, 1), (2, A), (4, 3*A*A)) if k >= r)


def planes():
    # A strictly positive 7x7 product support, inside s<36 for all N>=1.
    core = {i: F([1074, 459, 27, 1][abs(i)], 2048) for i in range(-3, 4)}
    for k in range(6):
        assert sum(w * i**k for i,w in core.items()) == gauss(F(0), k)
    target = 3*A**2 - A
    print("required E[j^4-j^2]", target)
    for n in (1, 2, 4, 8, 16, 24, 28, 32, 40, 64):
        points = {(i, j): F(i*i, n*n)+j*j
                  for i, j in product(range(-6*n+1, 6*n), range(-5, 6))
                  if i*i + n*n*j*j < 36*n*n}
        assert set(product(core, repeat=2)) < points.keys()
        lo, hi = prior_bounds(points, lambda i, j: i**4 - i**2)
        infeasible = EPS*lo > target
        if n >= 32:
            assert infeasible
        print(n, "active", len(points), "reserve Q in", f"{float(EPS*lo):.9g}",
              f"{float(EPS*hi):.9g}", "separated", infeasible)


def solve(matrix, b):
    # Gauss-Jordan over fractions. Failure to find a pivot would refute full rank.
    n = len(b)
    m = [list(map(F, row)) + [F(v)] for row, v in zip(matrix, b, strict=True)]
    for i in range(n):
        k = next(k for k in range(i, n) if m[k][i])
        m[i], m[k] = m[k], m[i]
        m[i] = [x/m[i][i] for x in m[i]]
        for k in range(n):
            if i != k and m[k][i]:
                m[k] = [x-m[k][i]*y for x, y in zip(m[k], m[i], strict=True)]
    return [row[-1] for row in m]


def shear():
    # All entries of P and q here are binary rationals. Solve exact material
    # moments at the exact phase implied by the given screen query.
    p, a = F(1, 2**120), F(509, 256)
    py = F(1, 4) - p/12
    points = {}
    for i, j in product(range(-6, 7), repeat=2):
        s = (a*(i-p))**2 + (F(i, 8) + F(3*j, 2) - F(3, 8))**2
        if s < 36:
            points[i, j] = s
    assert set(i for i,j in points) == set(range(-2, 4))
    assert [(i, j) for i,j in points if i == 3] == [(3, 0)]
    core = set(product(range(-2, 3), range(-2, 4)))
    assert core < points.keys()
    wx = {i: F([1094, 444, 33][abs(i)], 2048) for i in range(-2, 3)}
    yy = range(-2, 4)
    wy = solve([[j**k for j in yy] for k in range(6)], [gauss(F(1,4),k) for k in range(6)])
    weights = {(i,j): wx[i]*wy[j+2] if (i,j) in core else F(1, 2**180) for i,j in points}
    pivots = [(i, j) for i,j in sorted(core) if i+j <= 1] + [(3, 0)]
    powers = [(a, k-a) for k in range(6) for a in range(k+1)]
    assert len(pivots) == len(powers) == 21
    def discrepancy(r, s):
        return gauss(p, r)*gauss(py, s) - sum(w*i**r*j**s for (i,j),w in weights.items())
    matrix = [[x**i*y**j for x,y in pivots] for i,j in powers]
    correction = solve(matrix, [discrepancy(i,j) for i,j in powers])
    for point, delta in zip(pivots, correction, strict=True):
        weights[point] += delta
    assert min(weights.values()) > 0
    assert all(not discrepancy(i,j) for i,j in powers)
    forced = (p**5 + F(5,8)*p**3 + F(79,256)*p)/120
    assert weights[3,0] == forced
    lo, hi = prior_bounds(points, lambda i,j: int(i == 3))
    assert EPS * lo > forced
    print("shear", len(points), "rank", len(pivots), "minimum constructed",
          f"{float(min(weights.values())):.9g}", "forced", f"{float(forced):.9g}",
          "reserve bounds", f"{float(EPS*lo):.9g}", f"{float(EPS*hi):.9g}",
          "lower ratio", f"{float(EPS*lo/forced):.9g}")


if __name__ == "__main__":
    planes()
    shear()
