"""Single-grid simultaneous slopes. No truth, extra observation or labels."""
import math
import numpy as np
from blind_linear_risk import engine, waves
from guarded_detail.operators import SIZE, base, check, dual, factor, stress, need
from morph_linear import energy
from morph_linear.contrasts import build, phase_cov, summary, triple
from morph_linear.local_metric import gram, inner
from morph_linear.screen import interval
from . import split

FIXED = ("outer", "low", "east_boost")
DELTA = .010
PHASE = .005
PAD = 1.e-10
MIX = np.column_stack([1.-np.arange(9)/8, np.arange(9)/8])
MODES = ("fixed", "solo", "axes", "cone")


def observations(y, b, d):
    score = inner(triple(d), y)
    score[:2] -= inner(dual(d), b)
    return score


def linear(y, lo, hi):
    d = build(y, FIXED)
    q = triple(d)
    v = np.stack([np.sum(L(q)**2, axis=(-2, -1)) for L in (factor, stress)])
    e, n = zip(*(summary(name) for name in FIXED), strict=True)
    cost = math.log(4*3*len(FIXED)/DELTA)
    beta, p = engine.schedule(FIXED, e, np.stack(n, axis=-1), cost)
    return d, engine.envelope(beta, p, v, lo, hi)


def phases(y, b, lo, hi):
    coeff = waves.coefficients(triple(y-b))
    coeff[2] = waves.coefficients(gram(y))
    z = waves.coefficients(y)
    score = np.einsum("jv,mjv->mj", z, coeff)
    v = np.einsum("ji,tmjik,jk->tmj", z, phase_cov(), z)
    var = np.maximum(engine.line(v, lo), engine.line(v, hi))
    limit = np.sqrt(2*math.log(4*3*waves.DIM/PHASE)*np.maximum(var, 0.))
    keep = score-limit > PAD
    ds, penalties, indices = [], [], []
    for mask in (keep.all(axis=0), keep[2]):
        k = np.flatnonzero(mask)
        indices.append(k.tolist())
        if not len(k):
            ds.append(np.zeros(SIZE))
            penalties.append(np.zeros(3))
            continue
        # Avoid materializing a potentially large (2048,2,65,65) temporary.
        part = np.zeros(SIZE)
        for start in range(0, len(k), 32):
            ix = k[start:start+32]
            part += np.einsum("kv,kvij->ij", z[ix], waves.phi(waves.K[ix], waves.J[ix]))
        ds.append(part/len(k))
        penalties.append(limit[:, k].mean(axis=1))
    return np.stack(ds), np.stack(penalties, axis=1), indices


def prepare(y):
    check(y)
    b = base(y)
    lo, hi = interval(y)
    a, u = linear(y, lo, hi)
    w, v, ix = phases(y, b, lo, hi)
    d = np.concatenate([a, w])
    slopes = observations(y, b, d)-np.column_stack([u, v])-PAD
    lower = max(0., energy.lower(y, lo, hi)-energy.CORRECTION)
    upper = energy.upper_rms(y, lo, hi)
    need(np.isfinite([lower, upper]).all() and upper > 0., "energy bounds")
    meta = dict(interval=[lo, hi], waves=ix, names=[*FIXED, "all", "amp"],
                energy=lower, A_upper_m=upper, group_delta=.05)
    return b, d, slopes, meta


def extend(y, data, mode, trained):
    need(mode in MODES, "unknown certificate")
    b, d, slopes, meta = data
    if mode == "fixed":
        return data
    raw, cov, params, leak = trained
    mixes = MIX
    additions = (mixes@raw.reshape(2, -1)).reshape(-1, *SIZE)
    penalty = split.cert(cov, *meta["interval"], mixes, mode == "axes")
    new = observations(y, b, additions)-penalty-PAD
    labels = ["split_%d" % int(8*t) for t in mixes[:, 1]]
    info = dict(meta, names=meta["names"]+labels, fit=params.tolist(), leak=leak)
    return b, np.concatenate([d, additions]), np.column_stack([slopes, new]), info
