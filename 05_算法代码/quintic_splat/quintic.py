"""QS01 positive projected quintic moment kernels, NumPy float64.

P and dP have shape (rows, columns, 2). q is fixed; dP is the variation
of P at fixed material nodes. No intersection, continuous Jacobian or color
derivative is consumed. The indexed grid must sample one visible sheet.
"""
from dataclasses import dataclass
from math import comb
import numpy as np

A = 9/16
POWER = tuple((d-j, j) for d in range(1, 6) for j in range(d+1))
RHO = 1/32
# PT07, table m=3, denominator d followed by numerators.
TABLE = (
    (215040, 259, 1948, 50283, 110245, 49765, 2466, 37, 37),
    (1075200, 742, 185, 163005, 556755, 328940, 25203, 185, 185),
    (1075200, 189, 1270, 85795, 518605, 420255, 48716, 185, 185),
)
_HEAD = np.array([np.array(row[1:])/row[0] for row in TABLE])
_COEFF = np.vstack((_HEAD, _HEAD[::-1, ::-1]))
_NEIGH = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
                   (2, 0), (-2, 0), (0, 2), (0, -2),
                   (1, 1), (1, -1), (-1, 1), (-1, -1)])


class Rejected(ValueError):
    """Numerical or support rejection, not a certificate of infeasibility."""


def need(ok, reason):
    if not ok:
        raise Rejected(reason)


@dataclass
class Kernel:
    index: tuple
    w: np.ndarray
    dw: np.ndarray
    diagnostics: dict

    def apply(self, material):
        return read(self, material)


def read(kernel, material):
    """Enforce constant reproduction in the final floating-point reduction."""
    c = np.asarray(material, dtype=float)[kernel.index]
    need(c.shape == kernel.w.shape and np.isfinite(c).all(), "material samples")
    offset = c[np.argmax(kernel.w)]
    return np.array([offset+kernel.w@(c-offset), kernel.dw@(c-offset)])


def bernstein(t, degree):
    return np.array([comb(degree, i)*t**i*(1-t)**(degree-i) for i in range(degree+1)])


def axis(p):
    """C2 mixture near integer seams. Return lattice indices, weights and d/dp."""
    j = int(np.floor(p))
    u = p-j
    if RHO <= u <= 1-RHO:
        branches = [(j, 1., 0.)]
    else:
        k = j if u < RHO else j+1
        t = (p-k+RHO)/(2*RHO)
        smooth = lambda z: z**3*(10+z*(-15+6*z))
        ds = 30*t**2*(1-t)**2/(2*RHO)
        branches = [(k-1, smooth(1-t), -ds), (k, smooth(t), ds)]
    w, d = np.zeros(7+len(branches)), np.zeros(7+len(branches))
    for i, (k, prob, dp) in enumerate(branches):
        v = bernstein(p-k, 5)@_COEFF
        dv = 5*bernstein(p-k, 4)@np.diff(_COEFF, axis=0)
        w[i:i+8] += prob*v
        d[i:i+8] += dp*v+prob*dv
    idx = branches[0][0]-3+np.arange(len(w))
    need(np.all(w > 0), "nonpositive axis coefficient")
    return idx, w, d


def powers(z, dz):
    """Monomials in graded order; trailing dimension is the feature."""
    x, y = z.T
    dx, dy = dz.T
    v = [np.ones_like(x)]
    dv = [np.zeros_like(x)]
    for k in range(1, 6):
        for j in range(k+1):
            old = (k-1)*k//2+min(j, k-1)
            a, da = (y, dy) if j == k else (x, dx)
            v.append(a*v[old])
            dv.append(a*dv[old]+da*v[old])
    return np.stack(v[1:], axis=1), np.stack(dv[1:], axis=1)


def stencil(a, short):
    # Center, four unit, four two-step, four diagonal coefficients.
    if short:
        return np.array([1+2*a]+[-a/2]*4)
    return np.array([1+2*a+a/2+20*a*a/8]+[-a/2-a/6-a*a]*4
                    +[a/24+a*a/8]*4+[a*a/4]*4)


def features(z, dz, index, a=A, short=False):
    j, i = index
    coeff = stencil(a, short)
    dx, dy = _NEIGH[:len(coeff)].T
    # Sample only the union of required projection positions.
    width = z.shape[1]
    ids = (j[:, None]+dy)*width+i[:, None]+dx
    unique, pick = np.unique(ids, return_inverse=True)
    p = np.unravel_index(unique, z.shape[:2])
    B, dB = powers(z[p], dz[p])

    def apply(v):
        return np.einsum("j,ijk->ik", coeff, v[pick.reshape(ids.shape)])
    return apply(B), apply(dB), len(unique)


def soft(scores):
    m = np.max(scores)
    r = np.exp(scores-m)
    return r/r.sum(), m+np.log(r.sum())


def entropy(logr, dl, F, dF):
    """Damped Newton on log partition and one implicit tangent solve."""
    lam = np.zeros(20)
    for iteration in range(81):
        w, obj = soft(logr+F@lam)
        mu = w@F
        C = F-mu
        H = (C.T*w)@C
        err = np.max(abs(mu))
        if err <= 1.e-13:
            break
        step = np.linalg.solve(H, mu)
        gain = mu@step
        need(gain > 0 and np.isfinite(gain), "dual not descending")
        for half in range(44):
            scale = 2.**(-half)
            trial = lam-scale*step
            wt, val = soft(logr+F@trial)
            if val <= obj-1.e-4*scale*gain or (
                    gain < 1.e-10 and np.max(abs(wt@F)) < .85*err):
                lam = trial
                break
        else:
            raise Rejected("dual line search")
    else:
        raise Rejected("dual step budget")
    score = dl+dF@lam
    dlam = np.linalg.solve(H, -w@dF-C.T@(w*score))
    score += F@dlam
    return w, w*(score-w@score), H, iteration


def correct(prior, dr, F, dF):
    """One weighted projection with an equality-constrained analytic JVP."""
    M = np.column_stack([np.ones(len(F)), F])
    dM = np.column_stack([np.zeros(len(F)), dF])
    H = (M.T*prior)@M
    rhs = -prior@M
    rhs[0] += 1.
    beta = np.linalg.solve(H, rhs)
    tilt = 1+M@beta
    need(np.all(tilt > 0.), "projection left positive cone")
    w = prior*tilt
    frozen = dr*tilt+prior*(dM@beta)
    dbeta = np.linalg.solve(H, -w@dM-frozen@M)
    return w, frozen+prior*(M@dbeta), H, 1


def blended_support(z, dz):
    j, i = np.array(z.shape[:2])//2

    def approx(v):
        return np.column_stack([v[j, i+1]-v[j, i-1], v[j+1, i]-v[j-1, i]])*.5
    B = approx(z)
    p = np.linalg.solve(B, -z[j, i])
    dp = np.linalg.solve(B, -dz[j, i]-approx(dz)@p)
    need(np.all(np.isfinite(p)) and max(abs(p)) < max(z.shape[:2]), "phase outside grid")
    ix, a, da = axis(p[0])
    iy, b, db = axis(p[1])
    cols, rows = np.meshgrid(ix+i, iy+j)
    r = np.outer(b, a)
    dr = np.outer(b, da)*dp[0]+np.outer(db, a)*dp[1]
    return (rows.ravel(), cols.ravel()), r.ravel(), dr.ravel()


def fit(P, dP, q, h, *, method="entropy5", a=A, mask=None):
    """Return a sparse kernel and its derivative, or raise Rejected.

    mask controls candidate eligibility, never availability of halo coordinates.
    The explicit blend5 is defined only for a=9/16 and complete supports.
    """
    P, dP, q = [np.asarray(x, dtype=float) for x in (P, dP, q)]
    need(P.ndim == 3 and P.shape[-1] == 2 and P.shape == dP.shape and
         min(P.shape[:2]) >= 7 and q.shape == (2,), "projection dimensions")
    need(np.isfinite(P).all() and np.isfinite(dP).all() and np.isfinite(q).all()
         and h > 0 and a > 0 and np.isfinite([h, a]).all(), "projection inputs")
    need(method in ("entropy5", "short5", "blend5"), "unknown method")
    if mask is not None:
        need(mask.shape == P.shape[:2] and mask.dtype == np.bool_, "eligibility mask")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _fit((P-q)/h, dP/h, h, method, a, mask)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise Rejected("linear algebra or nonfinite arithmetic") from exc


def _fit(z, dz, h, method, a, mask):
    blend = method == "blend5"
    if blend:
        need(a == A, "blend5 variance")
        index, r, dr = blended_support(z, dz)
    else:
        active = (z*z).sum(axis=2) < 36.
        if mask is not None:
            active &= mask
        index = np.nonzero(active)
        x, dx = z[index], dz[index]
        v, dv = (x*x).sum(axis=1), 2*(x*dx).sum(axis=1)
        r = -v/(2*a)+4*np.log1p(-v/36.)
        dr = -dv/(2*a)-4*dv/(36.-v)
    need(len(index[0]) >= 21, "too few centers")
    halo = 1 if method == "short5" else 2
    edge = min(min(int(t.min()), size-1-int(t.max())) for t, size in zip(index, z.shape))
    need(edge > halo, "outer ring")
    if blend and mask is not None:
        need(mask[index].all(), "incomplete blend window")
    F, dF, used = features(z, dz, index, a, short=method == "short5")
    w, dw, H, steps = (correct if blend else entropy)(r, dr, F, dF)
    need(np.all(w > 0.) and np.isfinite(dw).all(), "nonpositive or nonfinite weight")
    res = max(abs(w.sum()-1), np.max(abs(w@F)))
    tangent = h*max(abs(dw.sum()), np.max(abs(dw@F+w@dF)))
    cond = np.linalg.cond(H)
    need(np.isfinite(cond) and cond < 1.e14, "ill-conditioned system")
    need(res <= 1.e-12, "moment residual")
    need(tangent <= 1.e-8, "tangent residual")
    return Kernel(index, w, dw, dict(active=len(w), projected=used, min_weight=float(w.min()),
                  residual=float(res), tangent=float(tangent), condition=float(cond),
                  sensitivity=float(h*np.linalg.norm(dw, 1)), steps=steps, margin=edge-halo))
