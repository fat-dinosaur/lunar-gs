"""R055. Exact outward intervals, based only on the reviewer's R053 functions."""
import hashlib
import json
import sys
import subprocess
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent/"R053"))
from bounds import I, S, HALF, QUARTER, ZERO, ONE, pt, rational, kernel, require, digits, show, up
from cert import dot, preconditioner

REV = "1afea39e9cf1caeeae03737a4f743b0caeeb3966"
RAW = 10**30
R = S//10**20
END = S//1024
SMALL = S//(2**26)
FILES = ("roots", "extra", "envelope", "results")


def read(name):
    require(name in FILES, "non-certificate input")
    data = subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", "show",
                                    REV+":01_基础知识/psf_noise_limit/"+name+".json"], cwd=ROOT)
    return json.loads(data), hashlib.sha256(data).hexdigest()


def transpose(a):
    return list(zip(*a, strict=True))


def norm(a):
    return max(sum(map(abs, row)) for row in a)


def inflate(x, t):
    return I(x.lo-t, x.hi+t)


@lru_cache(maxsize=7500)
def atom(x):
    return kernel(pt(x), ONE)


def jet(x):
    c = x.mid()
    rad = x.hi-c
    k, kp, h = atom(c)
    # K<=1, |K'|<=1, |K''|<4. Bounds retain the very small off-diagonal derivatives.
    dk = min(rad, up((kp.mag()+2*rad)*rad, S))
    df = min(rad, up((k.mag()+rad)*rad, S))
    return inflate(k, dk), inflate(h, df)


def odd(r, t):
    # Antisymmetry about 1/4. Only integrate the positive half in this coordinate.
    val = ((-1)**(len(r)+1))+2*atom(S//4-t)[2]
    grad = []
    for j, x in enumerate(r, 1):
        a, b = jet(x-pt(t))
        u, v = jet(HALF-x-pt(t))
        sign = 2*(-1)**j
        val += sign*(b+v)
        grad.append(sign*(a-u))
    return [val]+grad


def add(x, y, sign=1, den=1):
    return [(a+sign*b).div(den) for a, b in zip(x, y, strict=True)]


def equations(r, eps, h, k, switch=False):
    """Return interval [value, gradient] lists. A switch appends epsilon as a variable."""
    m = len(r)
    require(h in (0, 1) and 0 <= k < m-h, "direction range")
    q, t = [], []
    for i in range(m+1):
        a = [v*((-1)**i) for v in odd(r, S*i)]
        b = [v*((-1)**i) for v in odd(r, S*i+S//2)]
        q.append(add(a, b))
        t.append([2*eps-b[0]]+[-v for v in b[1:]])
    score = [add(a, b, den=2) for a, b in zip(t, t[1:])] if h else t
    rows = []
    for j in range(1, m+1):
        if j <= h:
            row = q[j][:]
        elif j <= h+k:
            row = add(score[j-h], score[0], -1)
        else:
            row = [q[j][0]-4*eps]+q[j][1:]
        if switch:
            row.append(pt(-4*S if j > h+k else 0))
        rows.append(row)
    if switch:
        rows.append(add(score[k+1], score[0], -1)+[ZERO])
    return [x[0] for x in rows], [x[1:] for x in rows], q, t, score


def defect(b, matrix):
    cols = transpose(matrix)
    return [[(int(i == j)-dot(row, c)).mag() for j, c in enumerate(cols)] for i, row in enumerate(b)]


def linear(b, matrix, rhs):
    # Solution to M x = rhs by a residual and componentwise contraction iteration.
    d = defect(b, matrix)
    q = norm(d)
    require(2*q < S, "linear contraction")
    x = [dot(row, rhs).mid() for row in b]
    r = [y-dot(x, row) for y, row in zip(rhs, matrix, strict=True)]
    base = [dot(row, r).mag() for row in b]
    error = [up(max(base)*S, S-q)]*len(x)
    for _ in range(5):
        error = [v+up(sum(a*t for a, t in zip(row, error, strict=True)), S)
                 for row, v in zip(d, base, strict=True)]
    return [inflate(pt(v), e) for v, e in zip(x, error, strict=True)]


def dual(jac, gradient, h, k, b):
    lam = linear(transpose(b), transpose(jac), [-x for x in gradient])
    alpha = [ONE-sum(lam[h:h+k])]+lam[h:h+k]
    margin = [v.lo for v in alpha]+[-v.hi for v in lam[h+k:]]
    if h:
        margin += [lam[0].lo, (sum(alpha[:2]).div(2)-lam[0]).lo]
    slope = 2*ONE-4*sum(lam[h+k:])
    return slope, min(margin), lam


def gaps(eps, h, k, q, t, a):
    # A named gap and the partial epsilon derivative at fixed r.
    for j, v in enumerate(t):
        yield "T"+str(j), v, 2
    for i in range(k+1, len(a)):
        yield "A"+str(i), add(a[i], a[0], -1), 0
    for j in range(h+1, h+k+1):
        yield "Q"+str(j), q[j], 0
        yield "cap"+str(j), [4*eps-q[j][0]]+[-v for v in q[j][1:]], 4


def newton(seed, eps, h, k, switch=False):
    x = list(seed)+([eps] if switch else [])
    for _ in range(12):
        y = list(map(pt, x))
        f, jac, *_ = equations(y[:len(seed)], y[-1] if switch else pt(eps), h, k, switch)
        step = [dot(row, f).mid() for row in preconditioner(jac)]
        x = [v-d for v, d in zip(x, step, strict=True)]
        if max(map(abs, step)) < R//10000:
            return tuple(x)
    raise ArithmeticError("candidate")


def ordered(x):
    require(x[0].lo > S//4 and all(a.hi < b.lo for a, b in zip(x, x[1:])), "jump order")


def root(c, eps, h, k, switch=False):
    mid = list(map(pt, c))
    y = [inflate(x, R) for x in mid]
    if switch:
        mid.append(pt(eps))
        y.append(inflate(pt(eps), R))
    ordered(y[:len(c)])
    f, jac, *_ = equations(mid[:len(c)], mid[-1] if switch else pt(eps), h, k, switch)
    b = preconditioner(jac)
    e = y[-1] if switch else pt(eps)
    _, a, q, t, score = equations(y[:len(c)], e, h, k, switch)
    rho = norm(defect(b, a))
    eta = max(dot(row, f).mag() for row in b)
    require(2*rho < S and 2*eta < R, "root box")
    return eta, rho, a, q, t, score, b


def certify(c, eps, h, k):
    eta, rho, jac, q, t, a, b = root(c, eps, h, k)
    slope, dmargin, lam = dual(jac, a[0][1:], h, k, b)
    pmargin = min(z[0].lo for _, z, _ in gaps(pt(eps), h, k, q, t, a))
    val = a[0][0]
    require(min(pmargin, dmargin) > 0 and val.lo > 34*S//1000 and (val-slope*pt(eps)).lo > 0,
            "primal or dual sign")
    return dict(eta=digits(eta, 34, True), contraction=digits(rho, 25, True),
                primal_margin=digits(pmargin, 19), dual_margin=digits(dmargin, 19),
                value=show(val), slope=show(slope), dual=[show(x) for x in lam],
                magnitudes=[show(x[0]) for x in t],
                constraints=[show(x[0]) for x in q[h+1:h+k+1]])
