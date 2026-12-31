"""Exact models and the first audit's numerical comparison. No original file is modified."""
from pathlib import Path
from fractions import Fraction as Q
from random import Random
from math import prod
import hashlib
import json
import sys
import warnings

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/"audits/R375"
SRC = HERE.parents[2]/"05_算法代码/ellipsoid_gs"
sys.path.insert(0, str(HERE))
from hull import LP, certified, primal, require, identity

PINS = {OLD/"lp_check.py": "4fe3ba9c9e7e69945ac8e33eed77f841121c26d8abadbbbdc36814acac2a9d36",
        OLD/"initial.json": "081f403ab76ed71f8bab660792aebf876331f4d7209ec8fbbc35ecb52c1e2035",
        SRC/"raybox77.py": "726416e359ba76060180ea13f715db4e602b42f739f305d029a4c6d0a21b8992"}
for path, h in PINS.items():
    require(hashlib.sha256(path.read_bytes()).hexdigest() == h, path.name)
sys.path.insert(0, str(SRC))
from raybox77 import raybox

FIRST = json.loads((OLD/"initial.json").read_bytes())
OLD_ISSUES = {(r[0], r[1]): r for r in FIRST["issues"]}
TOL = Q(1, 10_000_000)


def cases():
    """Recreate the predeclared generator, with no SciPy import for offline verification."""
    rng = Random(37501)
    data = []
    for n in [1, 2, 4, 8, 16, 32]:
        for window in range(48):
            rows = []
            for _ in range(n):
                z = sorted([Q(rng.randrange(1, 161), 8), Q(rng.randrange(1, 161), 8)])
                r = sorted([Q(rng.randrange(17), 16), Q(rng.randrange(17), 16)])
                rows.append((*z, *r))
            mass = 1-prod(1-(a+b)/2 for _, _, a, b in rows)
            options = [(0, 1), (mass, mass), (Q(1, 4), Q(3, 4)), (Q(15, 16), 1)]
            data.append((rows, options[window % 4]))
    return data + [
        ([(1, 2, 0, 0)], (0, 1)),
        ([(2, 3, 1, 1), (4, 6, Q(1, 3), 1)], (1, 1)),
        ([(3, 3, 0, 1)]*4, (Q(1, 5), Q(1, 5))),
        ([(2, 7, Q(2, 5), Q(4, 5)), (4, 5, Q(1, 4), Q(1, 2))], (Q(3, 5), Q(2, 3))),
        ([(1, 2, 0, 1)], (0, 0)),
    ]


def binary(x):
    return Q.from_float(float(x))


def typed(rows, bounds, conv):
    return [tuple(map(conv, row)) for row in rows], tuple(map(conv, bounds))


def model(rows, bounds, side):
    sign = 1-2*side
    order = sorted(range(len(rows)), key=lambda i: rows[i][side])
    c = tuple(sign*Q(rows[i][side]) for i in order)
    lo, hi = (tuple(Q(rows[i][j]) for i in order) for j in (2, 3))
    return LP(c, lo, hi, *map(Q, bounds))


def assembly(p):
    # Equivalent bounded-coverage form of the exact problem defined by
    # the rounded entries of the matrix, objective and t bounds.
    def rounded(U):
        return 1/binary(1/U) if U else Q(0)
    return LP(tuple(map(binary, p.c)), tuple(map(binary, p.low)), tuple(map(binary, p.high)),
              rounded(p.L), rounded(p.U))


def package(rows, bounds, mode="exact"):
    cols = zip(*rows) if rows else ((), (), (), ())
    return raybox(*cols, coverage=bounds, mode=mode)


def witness(rows, bounds, side, hit, p, cert):
    require((hit is None) == (cert is None), "author feasibility")
    if hit is None:
        return
    require(tuple(hit.z) == tuple(row[side] for row in rows), "z endpoint")
    order = tuple(sorted(range(len(rows)), key=lambda i: hit.z[i]))
    require(tuple(hit.order) == order and len(hit.alpha) == len(rows), "sort")
    w, t = [], Q(1)
    for i in order:
        a = hit.alpha[i]
        require(rows[i][2] <= a <= rows[i][3], "alpha")
        w.append(t*a)
        t *= 1-a
    P = 1-t
    require(P == hit.coverage and 0 < P and bounds[0] <= P <= bounds[1], "coverage")
    x = tuple(v/P for v in w)
    require(primal(p, x, 1/P) == cert.r == (1-2*side)*hit.D, "author optimum")
    # The independent dual must also certify the author's other optimal witness.
    _, eq, bound, terms = identity(p, cert, x, 1/P)
    require(eq == bound == 0 and not any(terms), "author slack")


def exact_set(rows, bounds):
    data = package(rows, bounds)
    reverse = package(rows[::-1], bounds)
    for result in (data, reverse):
        require(result.unanswered == all(a == 0 for _, _, a, _ in rows), "zero allowed")
        require(result.outer == (None if not result.minimum else (result[0].D, result[1].D)),
                "outer")
    for side in range(2):
        p = model(rows, bounds, side)
        cert = certified(p)
        witness(rows, bounds, side, data[side], p, cert)
        # Reindex ties before checking the second witness. A tie can have different
        # ordered opacity constraints, so regenerate a dual when the model changes.
        reverse_p = model(rows[::-1], bounds, side)
        other = cert if reverse_p == p else certified(reverse_p)
        witness(rows[::-1], bounds, side, reverse[side], reverse_p, other)
        require(cert is None or cert.r == other.r, "permutation")
        yield p, cert


def numerical(p):
    """Original SciPy arrays. Only thread count is set. No tolerance changes."""
    if p.U == 0:
        return "empty", None, None, None
    from scipy.optimize import linprog, OptimizeWarning
    n = len(p.c)
    a = []
    for i, (lo, hi) in enumerate(zip(p.low, p.high)):
        for rate, s in ((lo, -1.), (hi, 1.)):
            a.append([float(rate)*s]*i+[s]+[0.]*(n-1-i)+[-float(rate)*s])
    limits = (float(1/p.U), float(1/p.L) if p.L else None)
    b = assembly(p)
    # Independent coefficient audit. Every ratio is reconstructed as an exact
    # rational binary64 number, including the bounds after taking reciprocals.
    for j, row in enumerate(a):
        i, upper = divmod(j, 2)
        alpha = b.high[i] if upper else b.low[i]
        require(tuple(map(binary, row)) ==
                tuple((1 if upper else -1)*(alpha if k < i else int(k == i))
                      for k in range(n))+((-1 if upper else 1)*alpha,), "matrix")
    require(binary(limits[0])*b.U == 1 and
            ((b.L == 0 and limits[1] is None) or binary(limits[1])*b.L == 1), "t bounds")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected: .*threads.*",
                                category=OptimizeWarning)
        r = linprog([*map(float, p.c), 0.], A_ub=a, b_ub=[0.]*(2*n),
                    A_eq=[[1.]*n+[0.]], b_eq=[1.], bounds=[(0., 1.)]*n+[limits],
                    method="highs", options={"threads": 1})
    if r.status == 2:
        return "infeasible", None, None, None
    require(r.status == 0 and r.success, r.message)
    return "ok", binary(r.fun), tuple(map(binary, r.x[:-1])), binary(r.x[-1])


def residual(p, x, t):
    rem, rows, alphas = t, [], []
    for a, lo, hi in zip(x, p.low, p.high):
        rows.append(max(Q(0), lo*rem-a, a-hi*rem))
        alphas.append(a/rem if rem > 0 else None)
        rem -= a
    return dict(mass=abs(sum(x)-1), row=max(rows), row_index=rows.index(max(rows)),
                t_bound=max(Q(0), 1/p.U-t, t-1/p.L if p.L else Q(0)),
                x_bound=max(Q(0), -min(x), max(x)-1),
                alpha=max((max(Q(0), lo-r, r-hi)
                           for lo, hi, r in zip(p.low, p.high, alphas) if r is not None),
                          default=Q(0)),
                nonpositive_prefix=sum(r is None for r in alphas),
                violations=sum(a > 0 for a in rows))


def exact_ok(res):
    return not any(res[k] for k in ("mass", "row", "t_bound", "x_bound"))
