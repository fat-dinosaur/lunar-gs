"""R043 only. Exact rational calculations, no E015 code or data imports."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import log2

a = Q(9, 16)
p = (Q(1, 5), Q(-2, 7))


@dataclass(frozen=True)
class Jet:
    """Value and ordinary derivative at t=0."""
    v: Q
    d: Q = Q(0)

    def __add__(self, x):
        z = jet(x)
        return Jet(self.v + z.v, self.d + z.d)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v, -self.d)

    def __sub__(self, x):
        return self + (-x)

    def __rsub__(self, x):
        return x + (-self)

    def __mul__(self, x):
        z = jet(x)
        return Jet(self.v * z.v, self.d * z.v + self.v * z.d)

    __rmul__ = __mul__

    def __truediv__(self, x):
        z = jet(x)
        return Jet(self.v / z.v, (self.d * z.v - self.v * z.d) / (z.v * z.v))

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        ans = Jet(Q(1))
        for _ in range(n):
            ans *= self
        return ans


def jet(x):
    return x if isinstance(x, Jet) else Jet(Q(x))


def b3(x):
    r = x if x.v >= 0 else -x
    if r.v >= 2:
        return jet(0)
    if r.v >= 1:
        return (2 - r)**3 / 6
    return (4 - 6 * r**2 + 3 * r**3) / 6


def k(x):
    b = (a - Q(1, 3)) / 2
    return (1 - 2*b) * b3(x) + b * (b3(x-1) + b3(x+1))


def solve(mat, rhs):
    (v, w), (x, y) = mat
    det = v*y - x*w
    assert det.v > 0   # for these examples only
    return ((y*rhs[0] - w*rhs[1])/det, (v*rhs[1] - x*rhs[0])/det)


def example(h, refine):
    """Phase p and h are used to generate the projections and the reference."""
    # z[j] for P_t(x,y) = (x + x^2/8 + t, y), q = P_0(hp).
    z = {(i, j): (Jet(i-p[0] + h*(i**2-p[0]**2)/8, 1/h), jet(j-p[1]))
         for i, j in product(range(-4, 5), repeat=2)}
    idx = list(product(range(-3, 4), repeat=2))
    axes = (0, 1)
    offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))
    f = {(i, j): tuple((1+2*a) * z[i,j][l] - a/2 *
                       sum(z[i+u,j+v][l] for u, v in offsets) for l in axes)
         for i, j in idx}

    # Fixed anchor j0 = (0,0) in this local example. No X, p, J in the estimator.
    mat = [[(z[u,v][l] - z[-u,-v][l])/2 for u, v in ((1, 0), (0, 1))]
           for l in axes]
    s = tuple(-x for x in solve(mat, z[0,0]))
    for n in range(refine+1):
        assert all(abs(x.v) < 1 for x in s)
        tau = {(i, j): k(i-s[0])*k(j-s[1]) for i, j in idx}
        assert sum(tau.values()) == jet(1)
        assert all(sum(c.v**2 for c in z[j]) < 36 for j in idx if tau[j].v)
        m = [sum(tau[j]*f[j][l] for j in idx) for l in axes]
        if n < refine:
            ds = solve(mat, m)
            s = tuple(s[l]-ds[l] for l in axes)

    u = {j: [f[j][l]-m[l] for l in axes] for j in idx}
    cov = [[sum(tau[j]*u[j][l]*u[j][r] for j in idx) for r in axes] for l in axes]
    coeff = solve(cov, m)
    factors = {j: 1 - sum(u[j][l]*coeff[l] for l in axes) for j in idx}
    w = {j: tau[j]*factors[j] for j in idx}
    assert min(g.v for g in factors.values()) > 0
    assert min(c.v for c in w.values()) >= 0
    assert sum(w.values()) == jet(1)
    assert all(sum(w[j]*f[j][l] for j in idx) == jet(0) for l in axes)

    # All mixed moments of degree <=3, plus the primary x^4 test.
    center = (Jet(h*p[0], -1/(1+h*p[0]/4)), jet(h*p[1]))
    def target(x, n):
        v = a*h*h
        return [jet(1), x, x**2+v, x**3+3*v*x, x**4+6*v*x**2+3*v*v][n]

    err = {}
    for b, c in [(b, c) for b, c in product(range(4), repeat=2) if b+c <= 3] + [(4, 0)]:
        val = sum(w[i,j]*(h*i)**b*(h*j)**c for i, j in idx)
        err[b,c] = val - target(center[0], b)*target(center[1], c)
    assert err[0,0] == jet(0)
    assert all(isinstance(v, Q) for x in err.values() for v in (x.v, x.d))
    low = [x for key, x in err.items() if key != (4, 0)]
    e = err[4,0]
    return (e.v, e.d, min(g.v for g in factors.values()),
            max(abs(x.v) for x in low)/h**4, max(abs(x.d) for x in low)/h**3)


def windows():
    """Solve the four marginal rows and their derivatives by elimination."""
    h = Q(1, 7)
    for nodes, expected in [((-1, 0, 1, 2), (Q(621, 128), Q(-81, 32))),
                            ((-2, 0, 1, 3), (Q(141, 128), Q(-201, 32)))]:
        def z(j):
            return Jet(j-Q(1, 2), h*j*j)
        for full, reference in zip((True, False), expected):
            def row(j, n):
                x = z(j)**n
                if n == 3 and not full:
                    return x
                return x - a/2 * (z(j-1)**n + z(j+1)**n - 2*x)
            mat = [[row(j, n) for j in nodes] + [jet(int(n == 0))] for n in range(4)]
            for col in range(4):
                pivot = mat[col][col]
                mat[col] = [x / pivot for x in mat[col]]
                for k0 in range(4):
                    if k0 != col:
                        m = mat[k0][col]
                        mat[k0] = [x-m*y for x, y in zip(mat[k0], mat[col])]
            w = [line[-1] for line in mat]
            assert min(x.v for x in w) > 0
            for n in range(4):
                assert sum(x*row(j, n) for x, j in zip(w, nodes)) == jet(int(n == 0))
            pred = sum(x*(h*j)**3 for x, j in zip(w, nodes))
            center = Jet(h/2, -h*h/4)
            error = pred - (center**3 + 3*a*h*h*center)
            assert error == Jet(Q(0), reference*h**4)
    print("Two windows: full and raw derivative coefficients OK")


def cusp():
    # j^4-j^2 = 12 at the sole new column, j^3-j = +/-6.
    # Check the x-marginal and the cutoff geometry. Full feasibility for
    # sufficiently small |p| is proved separately, not inferred by sampling.
    for sign in (-1, 1):
        for k0 in range(8, 14):
            x = sign*Q(1, 2**k0)
            ys = [(i, j) for i, j in product(range(-3, 4), range(-6, 7))
                  if 9*(i-x)**2+j*j < 36 and abs(i) >= 2]
            assert ys == [(2*sign, 0)]
            r = (abs(x)**3+(3*a-1)*abs(x))/6
            b, c = x-2*sign*r, x*x+a-4*r
            weights = {-1: (c-b)/2, 0: 1-c-r, 1: (c+b)/2, 2*sign: r}
            assert min(weights.values()) > 0
            assert [sum(w*(i-x)**n for i, w in weights.items()) for n in range(4)] == [1,0,a,0]
            assert sum(w*i**4 for i, w in weights.items()) == a+x*x+12*r
    print("Cusp: cutoff and x marginal OK (12 signed phases)")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for refine in (1, 0):
        print(f"refine={refine}    e4/h^4       e4'/h^3       min_factor    max_low/h^4   max_low'/h^3")
        results = []
        for power in range(2, 7):
            h = Q(1, 2**power)
            ev, ed, fac, lv, ld = example(h, refine)
            results.append((ev, ed))
            print(f"h=1/{2**power:<3d}    " + " ".join(f"{float(x): .8e}" for x in (ev/h**4, ed/h**3, fac, lv, ld)))
        slopes = [log2(abs(results[-2][k0]/results[-1][k0])) for k0 in range(2)]
        print("last pair: " + " ".join(f"{x:.8f}" for x in slopes))
        assert abs(slopes[0]-4) <= 0.3 and abs(slopes[1]-3) <= 0.3
    windows()
    cusp()
