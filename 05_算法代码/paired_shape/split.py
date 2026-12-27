"""Candidates selected with a fixed spectral subset of this same grid."""
from functools import lru_cache
import numpy as np
from scipy.linalg import qr
from scipy.optimize import least_squares
from guarded_detail.operators import N, J, SIZE, factor, stress, need
from morph_linear.contrasts import triple
from scipy.special import ndtr, ndtri

R, C = np.indices(SIZE)-N//2
CORE = (np.maximum(abs(R), abs(C)) <= 24).ravel()


@lru_cache(None)
def basis(radius):
    k, l = np.where(((R > 0) | ((R == 0) & (C > 0))) & (R**2+C**2 <= radius**2))
    a = (2*np.pi/N)*((k-32)[:, None, None]*R+(l-32)[:, None, None]*C)
    bands = np.concatenate([np.cos(a), np.sin(a)]).reshape(2*len(k), -1)*np.sqrt(2)/N
    q, r = qr(bands@J[1:].T, mode="economic")
    null, t = qr(np.concatenate([J, bands])[:, CORE].T, mode="economic")
    need(min(abs(t.diagonal())) > 1.e-8 and min(abs(r.diagonal())) > 1.e-8,
         "ill-conditioned low band")
    return bands, q, null


def select_shape(y, radius):
    bands, q, _ = basis(radius)
    def code(x):
        v = bands@x.ravel()
        return v-q@(q.T@v)

    z = code(y)
    view = (z@bands).reshape(SIZE)
    i, j = np.unravel_index(view[21:44, 21:44].argmin(), (23, 23))
    # A single elliptic hollow with a raised shoulder, fitted only on training frequencies.
    def profile(p):
        i, j, a, b, rho, mag, rise = p
        u, v = (R-i)/a, (C-j)/b
        r = np.sqrt(np.maximum(u*u+v*v+2*rho*u*v, 1.e-18))
        return -mag*np.maximum(1.-r*r, 0.)**2+rise*np.exp(-.5*((r-1.)/.118)**2)

    p0 = [i-11, j-11, 10., 10., 0., 3., .6]
    lim = ([-12., -12., 4., 4., -.55, 0., 0.], [12., 12., 18., 18., .55, 12., 3.])
    res = least_squares(lambda p: code(profile(p))-z, p0, bounds=lim, max_nfev=40)
    return profile(res.x), res.x


def reserve(shape, radius):
    bands, _, null = basis(radius)
    d = np.zeros(SIZE)
    v = shape.ravel()[CORE]
    d.ravel()[CORE] = v-null@(null.T@v)
    return d


MASS = .015 / (4*3)
RADIUS = 6


def quantile(theta, alpha=MASS):
    """Upper tail of sup along a planar arc of length theta in [0, pi]."""
    left, right = np.zeros_like(theta), np.full_like(theta, 10.)
    for _ in range(50):
        mid = (left+right)*.5
        bad = ndtr(-mid) + theta/(2*np.pi)*np.exp(-mid**2/2) > alpha
        left, right = np.where(bad, mid, left), np.where(bad, right, mid)
    return right + 1.e-10


def angular_bound(v):
    """Lower bound on cos(angle), simultaneous for an affine interval of 2x2 Grams."""
    num = v[..., 0, 1].min(axis=0)
    diag = v.diagonal(axis1=-2, axis2=-1)
    lower = diag.min(axis=0)
    upper = diag.max(axis=0)
    chosen = np.where((num >= 0.)[:, None], upper, lower)
    den = np.sqrt(np.maximum(0., chosen.prod(axis=-1)))
    cos = np.divide(num, den, out=-np.ones_like(num), where=den > 1.e-18)
    return np.arccos(np.clip(cos-1.e-10, -1., 1.))


def axes(y):
    t, params = select_shape(y, RADIUS)
    high = 2*t-np.roll(t, 2, axis=1)-np.roll(t, -2, axis=1)
    d = np.stack([reserve(u, RADIUS) for u in (t, high)])
    q = triple(d)
    leak = abs(q.reshape(6, -1) @ basis(RADIUS)[0].T).max()
    need(leak < 1.e-13, "selector leakage")
    cov = []
    for op in (factor, stress):
        a = op(q).reshape(3, 2, -1)
        cov.append(a@a.swapaxes(-2, -1))
    return d, np.stack(cov), params, float(leak)


def cert(cov, lo, hi, mixes, separate):
    window = np.stack([cov[0]+t*(cov[1]-cov[0]) for t in (lo, hi)])
    if separate:
        var = window.diagonal(axis1=-1, axis2=-2).max(axis=0)
        return (-ndtri(MASS/2)+1.e-10)*np.sqrt(np.maximum(var, 0.))@mixes.T
    z = quantile(angular_bound(window))
    var = np.einsum("mi,taij,mj->tam", mixes, window, mixes).max(axis=0)
    return z[:, None]*np.sqrt(np.maximum(var, 0.))
