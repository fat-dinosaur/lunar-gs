"""Check archived Fourier examples without NumPy, floating quadrature or a solver.

Laurent polynomials represented by harmonic index -> (real, imaginary), all rational.
The omitted series and irrational-input errors are bounded in PERIODIC.md.
"""
import ast
from fractions import Fraction as Q
from math import comb, factorial
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = Q("6.283185307179586") / 16
I = (0, 1)
ONE = {0: (Q(1), Q(0))}
DEG = 8


def test(ok, what):
    if not ok:
        raise ArithmeticError(what)


def constants():
    # Interpret printed A constants as the exact decimals appearing in camera.py.
    src = (HERE.parent / "shape_truth" / "camera.py").read_text(encoding="utf-8")
    values = {}
    for stmt in ast.parse(src).body:
        if isinstance(stmt, ast.Assign) and stmt.targets[0].id in ("SUN", "VIEW"):
            values[stmt.targets[0].id] = [[Q(ast.get_source_segment(src, x)) for x in row.elts]
                                           for row in stmt.value.args[0].elts]
    return list(zip(values["SUN"], values["VIEW"], strict=True))


def add(a, b):
    return a[0]+b[0], a[1]+b[1]


def prod(a, b):
    return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]


def scale(p, x):
    return {n: prod(v, x) for n, v in p.items()}


def plus(p, q):
    out = dict(p)
    for n, v in q.items():
        out[n] = add(out.get(n, (0, 0)), v)
    return out


def mul(p, q, target=None):
    out = {}
    for n, v in p.items():
        for m, w in q.items():
            if target is None or n+m == target:
                out[n+m] = add(out.get(n+m, (0, 0)), prod(v, w))
    return out


def series(x, coeff):
    out = {}
    for c in reversed(coeff):
        out = plus(mul(out, x), scale(ONE, (c, 0)))
    return out


def norm_cap(p):
    return sum(abs(a) + abs(b) for a, b in p.values())


def check(law, row, geom):
    d = [Q(v) for v in row["coefficients"]]
    def pair(i):
        return {m: (d[i+abs(m)-1], d[4+i+abs(m)-1]*(1 if m > 0 else -1)) for m in (-2, -1, 1, 2)}
    a, z = pair(0), pair(2)
    g = {m: prod(v, (0, m*K)) for m, v in z.items()}
    test(max(norm_cap(z), norm_cap(a)) < Q("0.4") and norm_cap(g) < Q("0.099"), "field bound")
    for j, (sun, view) in enumerate(geom):
        s, t = sun[0]/sun[2], view[0]/view[2]
        c = (sun[0]+view[0])/(sun[2]+view[2])
        test(abs(s)<Q(".8") and abs(t)<Q(".41") and abs(c)<Q(".54"), "geometry bound")
        base = mul(plus(ONE, a), mul(plus(ONE, scale(g, (-s, 0))), plus(ONE, scale(g, (-t, 0)))))
        if law == "Lambert":
            coeff = [Q((-1)**k*comb(2*k, k), 4**k) for k in range(DEG+1)]
            factor = series(mul(g, g), coeff)
        else:
            factor = series(scale(g, (c, 0)), [Q(1)]*(DEG+1))
        weight = mul(base, factor)
        phase = (Q(".25"), Q(".968245836551854"))
        test(abs(phase[1]**2-Q(15, 16)) < Q("1e-14"), "phase enclosure")
        for m in (1, 2):
            exponent = scale(z, (0, m*K*t))
            approx = series(exponent, [Q(1, factorial(r)) for r in range(DEG+1)])
            got = mul(weight, approx, m)[m]
            want = (Q(".001"), 0)
            if j:
                want = prod(want, phase) if m == 1 else prod((-want[0], 0), prod(phase, phase))
            gap = sum(abs(x-y) for x, y in zip(got, want))
            test(gap < Q("1e-8"), "truncated integral")
            print(law, j+1, m, "rational gap < 1e-8")


def arctan_bounds(n):
    terms = [Q((-1)**j, (2*j+1)*n**(2*j+1)) for j in range(18)]
    return sum(terms), sum(terms[:-1])


if __name__ == "__main__":
    lo, hi = arctan_bounds(5)
    lv, hv = arctan_bounds(239)
    test(8*(K-Q("1e-13")) < 16*lo-4*hv < 16*hi-4*lv < 8*(K+Q("1e-13")), "pi/8")
    data = json.loads((HERE / "periodic.json").read_text("ascii"))
    for name in ("Lambert", "LS"):
        check(name, data["laws"][name], constants())
