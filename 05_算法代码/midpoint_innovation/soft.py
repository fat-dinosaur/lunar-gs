"""Simultaneous bounds for two continuous shrinkage directions."""
from functools import lru_cache
from math import log
import numpy as np
from scipy.fft import dct, dctn, idctn
from scipy.linalg import eigvalsh
from guarded_detail.operators import SIZE, N, dual, need, factor, stress, remove
from blind_linear_risk import engine
from morph_linear.contrasts import ACTIVE, EDGE, COST_PAD, summary, triple, inner

AX = (-2, -1)
i, j = np.indices(SIZE)
r = np.hypot(i, j)
I, J = np.where((i*j > 0) & (r >= 10.) & (r <= 44.))
BANDS = ((np.arange(len(I)), 2.5), (np.flatnonzero(r[I, J] >= 20.), 1.8))
COST = log(4*3*(len(ACTIVE)+len(BANDS))/.022)


@lru_cache(None)
def table():
    """Only store the symmetric parts in coefficient space. No y in this cache."""
    phi = dct(np.eye(N), axis=0, norm="ortho")
    m = np.empty((2, 3, len(I), len(I)))
    var = np.empty((2, len(I)))
    for start in range(0, len(I), 32):
        sl = slice(start, start+32)
        v = phi[I[sl], :, None]*phi[J[sl], None, :]
        q = triple(v)
        for e, op in enumerate((factor, stress)):
            var[e, sl] = (op(v)**2).sum(axis=AX)
            # Row i is (Sigma Q V_i)^T V^T, transpose of the desired matrix.
            m[e, :, sl] = dctn(op(op(q)), axes=AX, norm="ortho")[..., I, J]
    beta = np.empty((2, 3, len(BANDS)))
    for e in (0, 1):
        for k in range(3):
            a = m[e, k]
            a[:] = (a+a.T)*.5
            for b, (idx, _) in enumerate(BANDS):
                last = len(idx)-1
                top = eigvalsh(a[np.ix_(idx, idx)], subset_by_index=(last, last))[0]
                beta[e, k, b] = max(1.e-12, 1.5*top)
    sd = np.sqrt(var.max(0))
    for arr in (m, beta, sd):
        arr.flags.writeable = False
    return m, beta, sd


def observed(y, d, b):
    a = inner(triple(d), y)
    a[:2] -= inner(dual(d), b)
    return a


def penalties(d, beta, p, lo, hi):
    q = triple(d)
    var = np.stack([(op(q)**2).sum(axis=AX) for op in (factor, stress)])
    return engine.envelope(beta, p, var, lo, hi)


def shrink(y, lo, hi):
    mats, beta, sd = table()
    z = dctn(remove(y), norm="ortho")[I, J]
    coeff = np.zeros((len(BANDS), *SIZE))
    p = np.empty_like(beta)
    counts = []
    for j, (idx, limit) in enumerate(BANDS):
        val = np.sign(z[idx])*np.maximum(0., abs(z[idx])-limit*sd[idx])
        active = idx[val != 0.]
        counts.append(len(active))
        coeff[j, I[idx], J[idx]] = val
        for e in (0, 1):
            for k in range(3):
                t = beta[e, k, j]
                sub = mats[e, k][np.ix_(active, active)]
                h = np.eye(len(active))-sub/t
                ld = 2*np.log(np.diag(np.linalg.cholesky(h))).sum()
                p[e, k, j] = t*(COST-ld)
    d = idctn(coeff, axes=AX, norm="ortho")
    return d, penalties(d, beta, p, lo, hi), counts


def augment(y, b, d, slopes, lo, hi):
    """Reprice all four fixed columns. The separately charged phase stays intact."""
    e, n = zip(*(summary(name) for name in ACTIVE), strict=True)
    beta, p = engine.schedule(ACTIVE, e, np.stack(n, axis=-1), COST)
    for j, name in enumerate(ACTIVE):
        if name in EDGE or name == "col":
            beta[:, :, j] *= 2.
            t = beta[:, :, j]
            p[:, :, j] = t*(COST-np.log1p(-e[j]/t[:, :, None]).sum(-1))
    a = d[:-1]
    fixed = observed(y, a, b)-penalties(a, beta, p, lo, hi)-COST_PAD
    extra, u, counts = shrink(y, lo, hi)
    added = observed(y, extra, b)-u-COST_PAD
    out = np.column_stack((fixed, slopes[:, -1], added))
    need(np.isfinite(out).all(), "augmented contrasts")
    return np.concatenate((d, extra)), out, counts
