"""QS01b. Strictly positive reserve on the active screen support."""
import numpy as np
if __package__:
    from . import quintic as qs
else:
    import quintic as qs

EPS = 2.**-20


def design(P, dP, q, h):
    z, dz = (P-q)/h, dP/h
    index = np.nonzero((z*z).sum(axis=2) < 36.)
    qs.need(len(index[0]) >= 21, "too few centers")
    margin = min(min(int(t.min()), size-1-int(t.max())) for t, size in zip(index, z.shape))-2
    qs.need(margin > 0, "outer ring")
    x, dx = z[index], dz[index]
    s, ds = (x*x).sum(axis=1), 2*(x*dx).sum(axis=1)
    a = qs.A
    logr = -s/(2*a)+4*np.log1p(-s/36.)
    dl = -ds/(2*a)-4*ds/(36.-s)
    F, dF, used = qs.features(z, dz, index)
    return index, logr, dl, F, dF, used, margin


def _solve(P, dP, q, h):
    index, logr, dl, F, dF, used, margin = design(P, dP, q, h)
    r, _ = qs.soft(logr)
    qs.need(np.min(r) > 0., "prior underflow")
    dr = r*(dl-r@dl)
    c = EPS/(1.-EPS)
    Ft = F+c*(r@F)
    dFt = dF+c*(dr@F+r@dF)
    v, dv, H, steps = qs.entropy(logr, dl, Ft, dFt)
    w = EPS*r+(1.-EPS)*v
    dw = EPS*dr+(1.-EPS)*dv
    qs.need(min(w) > 0 and np.isfinite(dw).all(), "nonpositive or nonfinite weight")
    res = max(abs(w.sum()-1), np.max(abs(w@F)))
    tangent = h*max(abs(dw.sum()), np.max(abs(dw@F+w@dF)))
    cond = np.linalg.cond(H)
    qs.need(np.isfinite(cond) and cond < 1.e14, "ill-conditioned system")
    qs.need(res <= 1.e-12, "moment residual")
    qs.need(tangent <= 1.e-8, "tangent residual")
    return qs.Kernel(index, w, dw, dict(active=len(w), projected=used, min_weight=float(w.min()),
                     residual=float(res), tangent=float(tangent), condition=float(cond),
                     sensitivity=float(h*np.linalg.norm(dw, 1)), steps=steps, margin=margin,
                     rounded_v=int(np.sum(v == 0))))


def fit(P, dP, q, h):
    """Exactly the same camera-free inputs as quintic.fit, fixed variance 9/16."""
    P, dP, q = [np.asarray(x, dtype=float) for x in (P, dP, q)]
    qs.need(P.ndim == 3 and P.shape[-1] == 2 and P.shape == dP.shape and
            min(P.shape[:2]) >= 7 and q.shape == (2,), "projection dimensions")
    qs.need(np.isfinite(P).all() and np.isfinite(dP).all() and np.isfinite(q).all()
            and h > 0 and np.isfinite(h), "projection inputs")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _solve(P, dP, q, h)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise qs.Rejected("linear algebra or nonfinite arithmetic") from exc
