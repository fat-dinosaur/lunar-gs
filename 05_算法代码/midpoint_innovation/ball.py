"""A fixed linear reference, a noncentral outside ball and a posteriori transport."""
from functools import lru_cache
from math import log, log1p
import numpy as np
from guarded_detail.operators import N, PIXELS, remove, need, blur_columns
from morph_linear import energy as en
from morph_linear.local_metric import C, U, gram, inner

PAD = 1.e-10
RHO = .60


def axis_fit():
    i = np.arange(N)
    mask = abs(i[:, None] - i) <= 3
    h = mask / mask.sum(1, keepdims=True)
    r = i - (h @ i)[:, None]
    z = mask * r
    return h, (np.diag(z) / (z*z).sum(1))[:, None] * z


M, D = axis_fit()


def reference(z):
    """Unweighted local plane at the centre of a clipped 7 by 7 window."""
    return (M+D) @ z @ M.T + M @ z @ D.T


def terms(endpoint):
    """Kronecker representation of sym(Sigma W P), row-major pixels."""
    k = blur_columns(np.eye(N))
    ll = (.65/330)**2 * (k @ k)
    rr = k @ k
    if endpoint:
        rr = (2.25*330/201670) * (rr @ rr)
    eye = np.eye(N)
    a, b = [], []
    for w, u in ((eye, eye), (-(C+U), C), (-C, U)):
        for p, v in ((M+D, M), (M, D)):
            x, y = ll @ w @ p / (2*PIXELS), rr @ u @ v
            a.extend((x, x.T))
            b.extend((y, y.T))
    return np.array(a), np.array(b)


def trace_bounds(a, b):
    """Exact traces in real arithmetic. Materialize N output rows at a time."""
    tr = np.trace(a, axis1=1, axis2=2) @ np.trace(b, axis1=1, axis2=2)
    z, w = a.reshape(len(a), -1), b.reshape(len(b), -1)
    fro2 = np.sum((z @ z.T) * (w @ w.T))
    row = 0.
    for i in range(N):
        rows = (a[:, i, :].T @ w).reshape(N, N, N)
        row = max(row, float(abs(rows).sum(axis=(0, 2)).max()))
    return float(tr), float(fro2), row


@lru_cache(None)
def fixed():
    tab = np.array([trace_bounds(*terms(e)) for e in (0, 1)])
    scale = min(en.LEVEL, (RHO-.001)/tab[:, 2].max())
    c = (-log1p(-RHO)-RHO)/RHO**2
    # Lower bound on log det(I + s Sigma WP) divided by s.
    bonus = tab[:, 0] - c*scale*tab[:, 1]
    need(np.isfinite(bonus).all() and 0 < scale <= en.LEVEL and
         np.min(tab[:, 1:]) > 0 and scale*tab[:, 2].max() < RHO, "logdet")
    return scale, tuple(bonus), tab.tolist()


def moving(y, lo, hi):
    """Return a=Py modulo planes and a lower bound for x^T W(x-a)."""
    need(0 <= lo <= hi <= 1, "covariance range")
    s, (b0, b1), _ = fixed()
    u = remove(y)
    a = reference(u)
    z = u - .5*a
    sigma = en.SIG0 + hi*en.DIFF
    den = 1. + 2*s*en.DIAG*sigma

    def pre(v):
        return np.fft.ifft2(np.fft.fft2(v)/den).real

    r = pre(z)
    for _ in range(3):
        lhs = r + 2*s*np.fft.ifft2(sigma*np.fft.fft2(gram(r))).real
        r = r + pre(z-lhs)
    wr = gram(r)
    v = abs(np.fft.fft2(wr, norm="ortho"))**2
    intercept = (inner(wr, 2*z-r) - 2*s*np.sum(v*sigma) - .25*inner(a, gram(a))
                 - (.5*np.log(den).sum()+log(4./(en.COST-en.METER)))/s
                 + b0 + hi*(b1-b0))
    slope = b1-b0 - 2*s*np.sum(v*en.DIFF) - np.sum(en.DIAG*en.DIFF/den)
    lower = float(min(intercept, intercept+(lo-hi)*slope)-PAD)
    need(np.isfinite(lower), "ball")
    return a, lower


def optimize(r2, p2, h2, pw, hw, aw, w2, ell):
    """Choose a ray and a nonnegative multiplier for each query, using small Grams.

    h=p-a, r2=clipped squared radius. Any choice is valid, including
    approximate or clipped. End with the distance formula, not a divided difference.
    """
    valid = w2 > 1.e-18
    den = np.where(valid, w2, 1.)
    u = ell - .5*aw
    aa = r2 - u*u/den
    bb = .25*np.maximum(0., h2[:, None]-hw*hw/den)
    eta = np.sqrt(np.minimum(1., bb/np.where(aa > 0, aa, 1.)))
    eta = np.where(aa > 0, np.maximum(eta, 1.e-6), 1.)
    # Include 0 (inactive branch), the smooth critical point and the endpoint.
    ans = -.25*p2 + np.maximum(0., np.sqrt(r2)-.5*np.sqrt(h2))**2
    ray = np.zeros(len(ans), dtype=int)
    size = np.zeros_like(ans)
    ids = np.arange(len(ans))
    for level in (eta, 1.):
        size0 = np.where(valid, np.clip((2*level*u-hw)/den, 0., 100.), 0.)
        rr = np.maximum(0., h2[:, None]+size0*(2*hw+size0*w2))
        pp = np.maximum(0., p2[:, None]+size0*(2*pw+size0*w2))
        val = size0*ell - .25*pp + np.maximum(0., np.sqrt(r2)-.5*np.sqrt(rr))**2
        j = val.argmax(axis=1)
        better = val[ids, j] > ans
        ray[better] = j[better]
        size[better] = size0[ids, j][better]
        ans = np.maximum(ans, val[ids, j])
    return ans-PAD, ray, size


def transport(b, d, mix, ell, weights, a, lower):
    """Query all p=b+D weights/2, and return a small witness for each."""
    z = np.concatenate([remove(b)[None], a[None], d])
    w = gram(z).reshape(len(z), -1) @ z.reshape(len(z), -1).T
    w = (w+w.T)*.5
    r2 = max(0., lower+.25*w[1, 1])
    p = np.column_stack([np.ones(len(weights)), np.zeros(len(weights)), .5*weights])
    h = p.copy()
    h[:, 1] = -1.
    v = np.column_stack([np.zeros((len(mix), 2)), mix])
    pv, hv, vv = p@w, h@w, v@w
    ans, idx, size = optimize(r2, np.maximum(0., (pv*p).sum(1)),
                              np.maximum(0., (hv*h).sum(1)),
                              pv@v.T, hv@v.T, vv[:, 1], (vv*v).sum(1), mix@ell)
    return ans, mix[idx]*size[:, None]


def check_witness(p, d, ell, witness, a, lower):
    """Recheck selected p and witness on the original grid."""
    def norm2(z):
        return max(0., float(inner(z, gram(z))))
    need(np.min(witness) >= 0, "negative multiplier")
    q = remove(p) + np.einsum("i,ijk->jk", witness, d)
    r = np.sqrt(max(0., lower+.25*norm2(a)))
    return float(witness@ell-.25*norm2(q)+max(0., r-.5*np.sqrt(norm2(q-a)))**2-PAD)
