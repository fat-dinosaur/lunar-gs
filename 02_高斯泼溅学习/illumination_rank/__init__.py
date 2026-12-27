"""Single-pair local diagnostics. Only point-grid data and declared geometry enter here."""
from dataclasses import dataclass
from itertools import product
import numpy as np

__all__ = ["Prediction", "margin", "predict", "responses", "components"]


@dataclass(frozen=True, slots=True)
class Prediction:
    depth_m: float
    action_m: float
    H: float
    S: float
    kappa: float
    gamma3: float
    eta: float
    fit: float
    radius: float
    zero_axis: bool


def _unit(directions):
    v = np.asarray(directions, dtype=float)
    if (v.shape != (2, 3) or not np.isfinite(v).all() or min(v[:, 2]) <= 0. or
            np.max(abs(np.linalg.norm(v, axis=1)-1.)) > 1.e-7):
        raise ValueError("expected two upward unit vectors")
    return v


def responses(suns, observers):
    """Log-response derivatives wrt EN slope. Q outer: dc0 + [0,1]*db + [0,1]*de."""
    s, v = _unit(suns), _unit(observers)
    D = s[:, 2]+v[:, 2]
    L = -s[:, :2]/s[:, 2, None]
    B = (s[:, :2]+v[:, :2])/D[:, None]
    span = (np.sqrt(D[0])-np.sqrt(D[1]))/(np.sqrt(D[0])+np.sqrt(D[1]))
    return L[1]-L[0], B[1]-B[0], span*B[1]


def _center(x):
    x = np.asarray(x, dtype=float).reshape(-1)
    return x-x.mean()


def components(xy, log_gradient, width_m, center_m, suns, observers):
    """Build centered log-ratio tangent columns for a positive (down) unit-depth pit."""
    xy, grad = map(np.asarray, (xy, log_gradient))
    c = np.asarray(center_m, dtype=float)
    w = float(width_m)
    if (xy.ndim != 2 or xy.shape[1] != 2 or grad.shape != xy.shape or c.shape != (2,)
            or not np.isfinite(w) or w <= 0.):
        raise ValueError("need EN points, gradients and finite shape")
    v = _unit(observers)
    da = v[1, :2]/v[1, 2]-v[0, :2]/v[0, 2]
    r = (xy-c)/w
    phi = np.exp(-.5*np.sum(r*r, axis=1))
    G = -phi*(grad@da)
    a, b, e = (phi*(r@z)/w for z in responses(suns, observers))
    return _center(G+a), _center(b), _center(e)


def _faces(y, a, b, e):
    """Squared distance to t*(a+[0,1]*b+[0,1]*e), represented by 9 clipped quadratics."""
    U = np.column_stack((b, e))
    rows = []
    # -1 free, 0 lower edge, 1 upper edge.
    for modes in product((0, 1, -1), repeat=2):
        base = a+U@np.maximum(modes, 0)
        L = U[:, np.array(modes) < 0]
        p, q = y, -base
        left, right = 0., np.inf
        if L.shape[1]:
            Z, _, rank, _ = np.linalg.lstsq(L, np.column_stack((p, q)), rcond=None)
            if rank < L.shape[1]:
                continue  # projected parallelogram is covered by boundary segments
            p, q = p-L@Z[:, 0], q-L@Z[:, 1]
            for offset, slope in Z:
                # offset + slope*t >= 0, -offset + (1-slope)*t >= 0.
                for u, v in ((offset, slope), (-offset, 1.-slope)):
                    if v > 0.:
                        left = max(left, -u/v)
                    elif v < 0.:
                        right = min(right, -u/v)
                    elif u < 0.:
                        right = -1.
        if left <= right:
            rows.append((left, right, p, q))
    return rows


def _sq(x):
    return float(x@x)


def _loss(faces, t):
    return min(_sq(p+t*q) for lo, hi, p, q in faces if lo <= t <= hi)


def _minimum(faces):
    candidates = []
    for lo, hi, p, q in faces:
        z = _sq(q)
        t = max(lo, min(hi, -(p@q)/z)) if z > 0. else lo
        candidates.append((_sq(p+t*q), float(t)))
    return min(candidates)


def margin(y, a, b, e=None):
    """Centered observations and centered per-metre columns. Distances use RMS."""
    if e is None:
        e = np.zeros_like(a)
    A = np.stack([np.asarray(x, dtype=float).ravel() for x in (y, a, b, e)], axis=1)
    if not len(A) or not np.isfinite(A).all():
        raise ValueError("nonempty finite columns required")
    # Orthogonal compression keeps every candidate distance.
    y, a, b, e = (np.linalg.qr(A, mode="r")/np.sqrt(len(A))).T
    zero = np.zeros_like(y)
    kappa = np.sqrt(_loss(_faces(zero, a, b, e), 1.))
    gamma = np.sqrt(_loss(_faces(zero, 2.*a-b-e, 4.*b, 4.*e), 1.))
    U = np.column_stack((b, e))
    eta = np.linalg.norm(a-U@np.linalg.lstsq(U, a, rcond=None)[0])
    faces = _faces(y, a, b, e)
    loss, d = _minimum(faces)
    tol = 64*np.finfo(float).eps*max(np.linalg.norm(z) for z in (a, b, e))
    blind = bool(kappa <= tol)
    if d == 0. or blind:
        radius2, action = loss, 0.
    else:
        # Convex f: f(t) decreases and f(3t) increases across [d/3,d].
        left, right = d/3., d
        for _ in range(52):
            t = .5*(left+right)
            if _loss(faces, t) > _loss(faces, 3.*t):
                left = t
            else:
                right = t
        t = .5*(left+right)
        radius2 = max(loss, min(_sq(y), max(_loss(faces, t), _loss(faces, 3.*t))))
        action = 1.5*t
    support2 = max(0., _sq(y)-loss)
    return Prediction(float(d), float(action), float(np.sqrt(max(0., radius2-loss))),
                      float(np.sqrt(support2)), float(kappa), float(gamma), float(eta),
                      float(np.sqrt(loss)), float(np.sqrt(radius2)), blind)


def predict(images, *, width_m, center_m, suns, observers, pitch_m=.5):
    """Two positive co-gridded flat-plane images (row north, col east), NOT native pushbroom."""
    im = np.asarray(images, dtype=float)
    if (im.ndim != 3 or im.shape[0] != 2 or min(im.shape[1:]) < 3 or
            not np.isfinite(im).all() or np.min(im) <= 0. or
            not np.isfinite(pitch_m) or pitch_m <= 0.):
        raise ValueError("invalid single pair or spacing")
    def axis(n):
        return pitch_m*(np.arange(n)-(n-1)/2)
    xy = np.stack(np.meshgrid(axis(im.shape[2]), axis(im.shape[1])), axis=-1).reshape(-1, 2)
    z = np.log(im)
    z -= z[:, :1, :1].copy()
    north, east = np.gradient(z.mean(axis=0), pitch_m, edge_order=2)
    g = np.column_stack((east.ravel(), north.ravel()))
    vectors = components(xy, g, width_m, center_m, suns, observers)
    return margin(_center(z[1]-z[0]), *vectors)
