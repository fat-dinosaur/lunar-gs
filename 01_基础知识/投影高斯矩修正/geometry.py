"""PT01 local coefficients. NumPy float64, component axes last, fixed image q."""
import numpy as np


def _array(value, rank):
    z = np.asarray(value, dtype=float)
    if z.shape[-rank:] != (2,)*rank or not np.isfinite(z).all():
        raise ValueError("expected finite 2D coordinate axes")
    return z


def _symmetric(a):
    if not np.allclose(a, a.swapaxes(-1, -2), rtol=1e-11, atol=1e-13):
        raise ValueError("expected symmetric last two axes")


def _mv(a, v):
    return np.einsum("...ij,...j->...i", a, v)


def _gamma(inv, h):
    return np.einsum("...ij,...jab->...iab", inv, h)


def _trace(g):
    return np.einsum("...aai->...i", g)


def _lap(h):
    return np.einsum("...iaa->...i", h)


def coefficients(J, H, *, S=None, grad_S=None):
    """J[i,a]=P_i,a, H[i,a,b]=P_i,ab. S[a,b], grad_S[a,b,k]=d_k S[a,b].

    Default ground covariance is I. Supply grad_S for spatially varying S.
    Compose image center as P + sigma**2 * center. Relative mass multiplies
    abs(det J). No branch, visibility or uniform conditioning check is possible here.
    """
    j, h = _array(J, 2), _array(H, 3)
    _symmetric(h)
    if S is None and grad_S is not None:
        raise ValueError("give S together with grad_S")
    s = np.eye(2) if S is None else _array(S, 2)
    _symmetric(s)
    if (np.linalg.eigvalsh(s) <= 0).any():
        raise ValueError("S must be positive definite")
    div = np.zeros(2)
    if grad_S is not None:
        ds = _array(grad_S, 3)
        _symmetric(np.moveaxis(ds, -1, -3))
        div = np.einsum("...ijj->...i", ds)
    inv = np.linalg.inv(j)
    loggrad = _trace(_gamma(inv, h))
    mean = .5*np.einsum("...iab,...ab->...i", h, s)
    ground = mean+_mv(j, div)
    drift = _mv(inv, mean)+_mv(s, loggrad)+div
    return dict(raw_drift=drift, center=_mv(j, drift), grad_log_area=loggrad,
                equal_ground_center=ground, equal_ground_weight=1./abs(np.linalg.det(j)))


def height_terms(J, H, third, Pt, Jt, Ht, grad_c, hess_c):
    """Isotropic raw bias and its height derivative at fixed q.

    All fields evaluated at X. Pt, Jt, Ht are partial derivatives at fixed x.
    third[i,a,b,k]=P_i,abk. The total rate of the center here follows X.
    At a fixed raster source recompute instead with the partial rate.
    """
    j, h, k = _array(J, 2), _array(H, 3), _array(third, 4)
    pt, jt, ht = _array(Pt, 1), _array(Jt, 2), _array(Ht, 3)
    g, hc = _array(grad_c, 1), _array(hess_c, 2)
    for z in (h, ht, k, hc):
        _symmetric(z)
    inv = np.linalg.inv(j)
    v = -_mv(inv, pt)
    gamma = _gamma(inv, h)
    drift = .5*_lap(gamma)+_trace(gamma)

    def rate(dj, dh):
        dg = _gamma(inv, dh-np.einsum("...ij,...jab->...iab", dj, gamma))
        db = .5*_lap(dg)+_trace(dg)
        return db, _mv(dj, drift)+_mv(j, db)

    dj = jt+np.einsum("...iab,...b->...ia", h, v)
    dh = ht+np.einsum("...iabk,...k->...iab", k, v)
    db, path_rate = rate(dj, dh)
    return dict(velocity=v, raw_drift=drift, path_drift_rate=db,
                center=_mv(j, drift), path_center_rate=path_rate, source_center_rate=rate(jt, ht)[1],
                bias2=np.sum(g*drift, axis=-1),
                height_bias2=np.sum(_mv(hc, v)*drift+g*db, axis=-1))
