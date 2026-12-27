"""Single-pair E030-A predictor. No simulator, truth, filesystem or calibration inputs."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import convolve1d, laplace, map_coordinates

from unknown_law import Geometry, layout, prepare
from unknown_law.geometry import DEPTH

__all__ = ["layout", "prepare", "solve", "Geometry", "Prediction"]

# Frozen depth lattice. Evaluate vector cubics through local, not global, stencils.
D = np.arange(-1024, 3073, dtype=np.float64)/1024.
K0 = int(np.flatnonzero(DEPTH == 0)[0])
I0 = 1024
N = 41**2
_KERNEL = np.array([1., 4., 6., 4., 1.])/16.


def _stencil(x):
    base = np.clip(np.floor(x).astype(int)-1, 0, len(DEPTH)-4)
    rows = base[..., None]+np.arange(4)
    t = x-base
    w = np.stack((-(t-1)*(t-2)*(t-3), 3*t*(t-2)*(t-3),
                  -3*t*(t-1)*(t-3), t*(t-1)*(t-2)), axis=-1)/6.
    return rows, w


_ROWS, _W = _stencil((D+1.)*8.)
_BASE = _ROWS[:, 0]
_CELLS = np.arange(30)[:, None]+np.arange(4)
# Squared Frobenius norm of the 2-D separable half-sample reflection operator.
_FILTER = convolve1d(np.eye(41), _KERNEL, axis=0, mode="reflect")
TRACE = float(np.sum(_FILTER**2)**2)
for _z in (_W, _ROWS, _CELLS, _BASE, _KERNEL, _FILTER, D):
    _z.flags.writeable = False


@dataclass(frozen=True, slots=True)
class Prediction:
    depth_m: float
    score: float
    raw_m: float
    weight: float
    flat_mse: float
    fit_mse: float
    exponent: float | None
    kappa: float
    eta: float
    edge: bool


def _measure(images, geo, *, compensate=True):
    if (type(images) is not np.ndarray or images.dtype != np.float64 or
            images.shape != (2, 96, 96) or not np.isfinite(images).all() or images.min() <= 0.):
        raise ValueError("expected one positive finite float64 pair")
    if type(geo) is not Geometry or any(type(a) is not np.ndarray or
            a.dtype != np.float64 or a.shape != size or not np.isfinite(a).all()
            for a, size in ((geo.rc, (2, 2, 33, N)), (geo.lambert, (33, N)),
                            (geo.law_axis, (33, N)), (geo.sums, (2, 33, N)))):
        raise ValueError("use numerical geometry from prepare")
    if geo.rc.min() < 3. or geo.rc.max() > 92. or geo.sums.min() <= 0.:
        raise ValueError("invalid support or photometry")
    values = []
    for im, rc in zip(images, geo.rc, strict=True):
        z = np.log(im)
        z -= z[48, 48]
        if compensate:
            z -= laplace(z, mode="reflect")/32.
        values.append(map_coordinates(z, rc, order=3, mode="constant", cval=np.nan))
    return values[1]-values[0]


def _contrast(a, smooth):
    # Anchoring before averaging makes the spatially constant case exactly zero.
    x = a-a[:, :1]
    if smooth:
        x = convolve1d(x.reshape(-1, 41, 41), _KERNEL, axis=-1, mode="reflect")
        x = convolve1d(x, _KERNEL, axis=-2, mode="reflect").reshape(-1, N)
    return x-x.mean(axis=1, keepdims=True)


def _vectors(y, geo, smooth=True):
    return _contrast(y-geo.lambert, smooth), _contrast(geo.law_axis, smooth)


def _quadratic(m):
    # Three arrays of local 4x4 blocks (uu,uv,vv), never 4097x1681 residuals.
    blocks = m[_CELLS[:, :, None], _CELLS[:, None, :]]
    return np.einsum("ni,nij,nj->n", _W, blocks[_BASE], _W)


def _curve(u, v):
    gram = np.vstack((u, v))
    gram = (gram @ gram.T)/N
    n = len(DEPTH)
    aa = _quadratic(gram[:n, :n])
    ab = _quadratic(gram[:n, n:])
    bb = np.maximum(_quadratic(gram[n:, n:]), 0.)
    # h=d*lambda projects onto the signed segment [min(0,d), max(0,d)].
    # Work with the bounded fraction to avoid dividing the axis by tiny d.
    t = np.divide(ab, bb, out=np.zeros_like(ab), where=bb > 1.e-24).clip(0., 1.)
    t[I0] = 0.
    losses = np.maximum(aa-t*(2.*ab-t*bb), 0.)
    return losses, t


def _tangent(u, v):
    # Symmetric 4th-order derivative in metres. Columns are minus the residual
    # derivatives at exponent 0 and 1. Their difference is the law direction.
    row = np.array([1., -8., 0., 8., -1.])/(12.*.125)
    window = slice(K0-2, K0+3)
    a = -row @ u[window]
    b = row @ v[window]
    norm2 = b@b
    t = -(a@b)/norm2 if norm2/N > 1.e-24 else 0.
    return (float(np.linalg.norm(a+np.clip(t, 0., 1.)*b)/41.),
            float(np.linalg.norm(a+t*b)/41.))


def _predict(u, v):
    losses, t = _curve(u, v)
    # Prefer zero, then smaller |depth|, then the lower depth for an exact tie.
    ties = np.flatnonzero(losses == losses.min())
    i = int(ties[np.argmin(abs(D[ties]))])
    r, b = _W[i] @ u[_ROWS[i]], _W[i] @ v[_ROWS[i]]
    flat = float(u[K0]@u[K0]/N)
    error = r-t[i]*b
    fit = float(error@error/N)
    if fit >= flat:  # zero is always admissible, even after roundoff.
        i, fit = I0, flat
    gain = flat-fit
    denom = gain+2.*fit/(TRACE-3.)
    w = gain/denom if denom > 0. else 0.
    exponent = None if i == I0 or b@b/N <= 1.e-24 else float(t[i])
    kappa, eta = _tangent(u, v)
    return Prediction(float(w*D[i]), float(np.sqrt(gain*w)), float(D[i]), w,
                      flat, fit, exponent, kappa, eta, i in (0, len(D)-1))


def solve(images, geometry):
    """One pair -> depth (m, positive down) and nonzero support (log RMS, larger stronger)."""
    return _predict(*_vectors(_measure(images, geometry), geometry))
