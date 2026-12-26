"""E023 deterministic finite-field diagnostics. No images or inputs on disk."""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[var] = "1"

import json
from fractions import Fraction
from pathlib import Path
import sys
from mpmath import mp

ROOT = Path(__file__).resolve().parent
INDEX = (-1, 0, 1, 2)
CORE = (0, 1)
N = 18
C = 4*33**15
DENOM = 4*20*160*C*C
TIMES = (8, 65536)
DIRECTIONS = ((1, 0, 1), (-1, 0, 1), (0, 1, 1), (3, 4, 5),
              (-3, -4, 5), (5, -12, 13))
PREC = 125


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def vector(triple):
    a, b, c = triple
    require(a*a+b*b == c*c, "unit direction")
    return mp.mpf(a)/c, mp.mpf(b)/c


def target(i, j, v):
    sx, sy = (-1)**int(i), (-1)**int(j)
    y = -i*sx-j*sy+sx*sy
    a, b = vector((3, 4, 5))
    # g R_v = (g.u) v^T + (g.Ju) (Jv)^T
    q, r = sx*a+sy*b, sy*a-sx*b
    return y, q, q*v[0]-r*v[1], q*v[1]+r*v[0]


def taper(x):
    return mp.sinc(x/10)**N


def factor(shift):
    """The pair for each n reproduces 1 and x-n (values and derivatives)."""
    nodes = [mp.mpf(n)+h for n in INDEX for h in (0, 0, shift, shift)]
    out = {}
    for k in INDEX:
        for power in (0, 1):
            def data(w):
                return (w-k)**power/taper(w)

            def jet(w, order):
                if abs(w-k) > mp.mpf("0.25"):
                    return mp.mpf(0)
                return mp.diff(data, w, order)/mp.factorial(order)

            work = [jet(w, 0) for w in nodes]
            diagonal = [work[0]]
            for order in range(1, len(nodes)):
                for i in range(len(nodes)-order):
                    delta = nodes[i+order]-nodes[i]
                    work[i] = ((work[i+1]-work[i])/delta if delta
                               else jet(nodes[i], order))
                diagonal.append(work[0])
            # Convert the Newton form to monomial coefficients in increasing order.
            poly = [diagonal[-1]]
            for i in reversed(range(len(nodes)-1)):
                poly = [a-nodes[i]*b for a, b in zip([diagonal[i]]+poly, poly+[0])]
            require(mp.fsum(abs(p)*10**k for k, p in enumerate(poly)) <= C, "factor norm")
            out[k, power] = mp.matrix(poly)
    return out


def coefficients(t, v):
    bx, by = [factor(t*s) for s in v]
    coeff = mp.matrix(16, 16)
    for i in INDEX:
        for j in INDEX:
            y, _, gx, gy = target(i, j, v)
            coeff += ((y*bx[i, 0]+gx*bx[i, 1])*by[j, 0].T
                      + gy*bx[i, 0]*by[j, 1].T)
    return coeff


def basis(x):
    # Independent evaluation of monomial and first derivative multiplied by taper.
    s = mp.mpf(1) if not x else 10*mp.sin(x/10)/x
    ds = (mp.cos(x/10)-s)/x if x else 0
    val, grad = s**N, N*s**(N-1)*ds
    rows = [[val]+[val*x**k for k in range(1, 16)],
            [grad]+[(k*val+grad*x)*x**(k-1) for k in range(1, 16)]]
    return mp.matrix(rows)


def field(coeff, t, v):
    x, y = [[basis(i+t*w) for i in INDEX] for w in v]
    return {(i, j): x[i+1]*coeff*y[j+1].T for i in INDEX for j in INDEX}


def tensor_error(rows):
    return max(abs(mp.fsum(g[i]*g[j] for g in rows)/len(rows)-int(i == j))
               for i in (0, 1) for j in (0, 1))


def run_case(denominator, direction):
    t, v = mp.mpf(1)/denominator, vector(direction)
    u = vector((3, 4, 5))
    coeff = coefficients(t, v)
    norm = mp.fsum(abs(coeff[i, j])*10**(i+j) for i in range(16) for j in range(16))
    require(20*norm/DENOM <= mp.mpf(1)/4, "global amplitude")
    data = [field(coeff, tau, v) for tau in (0, t)]
    errors = dict(value=0, gradient=0, gram=0, flow=0)
    for phase, obs in enumerate(data):
        grads, centered = [], []
        for (i, j), mat in obs.items():
            y, q, gx, gy = target(i, j, v)
            errors["value"] = max(errors["value"], abs(mat[0, 0]-y-phase*t*q))
            errors["gradient"] = max(errors["gradient"], abs(mat[1, 0]-gx),
                                     abs(mat[0, 1]-gy), abs(mat[1, 1]))
            if i not in CORE or j not in CORE:
                continue
            d = ((obs[i+1, j][0, 0]-obs[i-1, j][0, 0])/2,
                 (obs[i, j+1][0, 0]-obs[i, j-1][0, 0])/2)
            g = mat[1, 0], mat[0, 1]
            grads.append(g)
            centered.append(d)
            b = (data[1][i, j][0, 0]-data[0][i, j][0, 0])/t
            errors["flow"] = max(errors["flow"], abs(mp.fdot(d, u)-b), abs(mp.fdot(g, v)-b))
        errors["gram"] = max(errors["gram"], tensor_error(grads), tensor_error(centered))
    require(max(errors.values()) < mp.mpf("1e-80"), "precision target")
    return dict(t=str(Fraction(1, denominator)), v=direction,
                spectral_bound_before_scale=mp.nstr(20*norm, 9),
                max_normalized_errors={k: mp.nstr(v, 5) for k, v in errors.items()})


def main():
    require(sys.argv[1:] in ([], ["--record"]), "usage: verify.py [--record]")
    with mp.workdps(PREC):
        rows = [run_case(t, v) for t in TIMES for v in DIRECTIONS]
        out = dict(precision=PREC, scale_denominator=DENOM,
                   scale=mp.nstr(1/mp.mpf(DENOM), 10), results=rows)
    path = ROOT/"examples.json"
    if sys.argv[1:]:
        with path.open("xb") as stream:
            stream.write((json.dumps(out, indent=2)+"\n").encode())
    saved = json.loads(path.read_text(encoding="utf-8"))
    require(saved["scale_denominator"] == DENOM and saved["precision"] == PREC, "metadata")
    require(len(saved["results"]) == len(rows), "record count")
    for a, b in zip(saved["results"], rows):
        require(a["t"] == b["t"] and tuple(a["v"]) == b["v"], "case identity")
        require(a["spectral_bound_before_scale"] == b["spectral_bound_before_scale"], "bound")
        require(max(map(float, a["max_normalized_errors"].values())) < 1e-80, "record error")
    print(len(rows), "cases. Absolute error threshold on normalized fields 1e-80.")
    print("Scale", out["scale"], "  Worst normalized errors")
    for k in rows[0]["max_normalized_errors"]:
        print(k, max(float(r["max_normalized_errors"][k]) for r in rows))


if __name__ == "__main__":
    main()
