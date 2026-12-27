"""Exact bilinear forms on binary64 arrays. No rounded eigenvalues or inverses."""
from pathlib import Path
import sys
from math import lcm
from functools import lru_cache
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import np, require, reconstruct, sources, HERE
from morph_linear.contrasts import triple

N = 65
PIX = N*N
K = PIX*352
EDGES = 2*59*63
DEN = 1 << 30


def integerize(z):
    require(z.dtype == np.float64 and z.shape[1:] == (N, N) and
            np.isfinite(z).all(), "grid format")
    pairs = [float(a).as_integer_ratio() for a in z.flat]
    T = max(den for num, den in pairs)
    return np.array([num*(T//den) for num, den in pairs], dtype=object).reshape(z.shape), T


def cross(z, q):
    return z.reshape(len(z), -1)@q.reshape(len(q), -1).T


def projected(Z):
    # N^2 * 352 times the global, unweighted, affine residual.
    i = np.arange(-32, 33, dtype=object)[:, None]
    totals = lambda v: v.sum(axis=(-2, -1), keepdims=True)
    return K*Z - 352*totals(Z) - i*totals(i*Z) - i.T*totals(i.T*Z)


def risk(Z, T):
    z = projected(Z)
    s = sum(z[:, i:i+63, j:j+63] for i in range(3) for j in range(3))
    v = s[:, 4:, :]-s[:, :-4, :]
    h = s[:, :, 4:]-s[:, :, :-4]
    require(v.shape[1:] == (59, 63) and h.shape[1:] == (63, 59), "edge count")
    return ((cross(z, z), PIX*(K*T)**2),
            (cross(v, v)+cross(h, h), EDGES*(9*K*T)**2))


@lru_cache(None)
def axes():
    # Window sufficient statistics; no reuse of the R125 compressed matrices.
    q = np.array([[60//min(i+j+1, N-i-j, 5) for j in range(5)]
                  for i in range(61)], dtype=object)
    j = np.arange(5, dtype=object)
    s = q.sum(axis=1)
    t = q@j
    det = s*(q@(j*j))-t*t
    require(min(det) > 0, "degenerate local plane")
    m = lcm(*s, *(s*det))
    return q, q*(s[:, None]*j-t[:, None]), m//s, m//(s*det), m


def reduce_axis(z, weights, axis):
    x = z.swapaxes(axis, -1)
    v = sum(x[..., k:k+61]*weights[:, k] for k in range(5))
    return v.swapaxes(axis, -1)


def detail(Z, T):
    q, u, mean, slope, m = axes()
    a = reduce_axis(Z, q, 1)
    b = reduce_axis(Z, u, 1)
    g = cross(Z, Z)*(60*m)**2
    for v, wy, wx in ((reduce_axis(a, q, 2), mean, mean),
                      (reduce_axis(b, q, 2), slope, mean),
                      (reduce_axis(a, u, 2), mean, slope)):
        g -= cross(v, v*wy[:, None]*wx[None, :])
    return g, PIX*(T*60*m)**2


def triangle(g, denom):
    require(type(denom) is int and denom > 0 and np.array_equal(g, g.T)
            and all(type(v) is int for v in g.flat), "rational matrix")
    return dict(den=denom, lower=[g[i, j] for i in range(len(g)) for j in range(i+1)])


def data_row(mat, z, upper, witness):
    key = mat["case"]
    if witness["basis"] == "pixels":
        p = witness["nums"]
        require(len(p) == PIX and all(type(v) is int and abs(v) < 2**53 for v in p),
                "pixel quantization")
        z = np.concatenate((z, np.asarray(p, dtype=np.float64).reshape(1, N, N)/DEN))
    Z, T = integerize(z)
    values = (*risk(Z, T), detail(Z, T))
    g, den = values[2]
    ref = mat["gram"]
    require(np.array_equal(g[:6, :6]*ref["denominator"],
                           np.array(ref["entries"], dtype=object)*den), ("R125 W", key))
    # Diagnostic only. The signs are checked with exact fractions, not tolerance.
    actual = triple(z).reshape(3, len(z), -1)@z.reshape(len(z), -1).T
    for i, (G, D) in enumerate(values):
        e = np.max(np.abs(actual[i]-np.asarray(G/D, dtype=float)))
        require(e < 1.e-11, ("float vs integer", key, i, e))
    return dict(case=key, input_sha=mat["input_sha"], grids_sha=mat["grids_sha"],
                A_upper_m=upper, matrices=[triangle(*v) for v in values])


def package(rows):
    return dict(sources=sources()[-1], rows=rows)


if __name__ == "__main__":
    wit = json.loads((HERE/"witness.json").read_bytes())
    require(wit["den"] == DEN, "denominator")
    out = []
    for (mat, _, _, z, _, _, upper), w in zip(reconstruct(), wit["rows"], strict=True):
        require(w["case"] == mat["case"], "order")
        out.append(data_row(mat, z, upper, w))
    require(len(out) == 26 and package(out) == json.loads((HERE/"constraints.json").read_bytes()),
            "source replay mismatch")
    print("26 cases, inputs, grids, bounds, RMS, W, Q0, Q1 matched")
