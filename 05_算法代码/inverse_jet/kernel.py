"""Screen-space Gaussian splats from forward projections and height JVPs.

Grid order is [y, x], vectors are (x, y). No inverse map or depth query.
"""

from dataclasses import dataclass
from math import factorial
from typing import NamedTuple

import numpy as np


class CoverageError(ValueError):
    """No reliable mass remains after clipping and visibility selection."""


class Sample(NamedTuple):
    value: float
    dot: float
    mass: float


@dataclass(frozen=True)
class Footprint:
    """Sparse, unnormalised weights reusable with different scalar fields."""

    shape: tuple[int, int]
    ids: np.ndarray
    w: np.ndarray
    dw: np.ndarray

    def sample(self, material, visible=None, *, min_mass=1e-14):
        if not np.isfinite(min_mass) or min_mass < 0:
            raise ValueError("min_mass must be nonnegative and finite")
        c = np.asarray(material)
        if c.shape != self.shape:
            raise ValueError("expected a scalar material per centre")
        ids, w, dw = self.ids, self.w, self.dw
        if visible is not None:
            keep = np.asarray(visible)
            if keep.shape != self.shape or keep.dtype != np.bool_:
                raise ValueError("visibility must be a boolean grid")
            keep = keep.ravel()[ids]
            ids, w, dw = ids[keep], w[keep], dw[keep]
        z = w.sum()
        if not np.isfinite(z) or z <= min_mass:
            raise CoverageError(f"insufficient Gaussian mass {z}")
        c = np.asarray(c.ravel()[ids], dtype=float)
        if not np.isfinite(c).all():
            raise ValueError("invalid active material")
        # A fixed offset avoids cancellation for nearly constant materials.
        offset = c[np.argmax(w)]
        centred = c - offset
        mean = (w @ centred) / z
        dot = (dw @ (centred - mean)) / z
        if not np.isfinite([mean + offset, dot]).all():
            raise FloatingPointError("invalid normalised sample")
        return Sample(float(mean + offset), float(dot), float(z))


def _partial(field, h, axis, degree, width=5):
    """Local Lagrange derivative, including one-sided boundary rows."""
    a = np.moveaxis(field, axis, 0)
    i = np.arange(len(a))
    first = np.clip(i - width // 2, 0, len(a) - width)
    idx = first[:, None] + np.arange(width)
    offsets = np.arange(width)[None, :] - np.arange(width)[:, None]
    moments = offsets[:, None, :] ** np.arange(width)[None, :, None]
    target = np.eye(width)[:, degree] * factorial(degree)
    # One system for each possible position in a shifted stencil.
    weights = np.stack([np.linalg.solve(m, target) for m in moments])
    delta = a[idx] - a[:, None]
    result = np.einsum("ij,ij...->i...", weights[i - first], delta) / h**degree
    return np.moveaxis(result, 0, axis)


@dataclass(frozen=True)
class Jets:
    shape: tuple[int, int]
    h: float
    P: np.ndarray
    dP: np.ndarray
    A: np.ndarray  # J inverse
    dJ: np.ndarray
    H: np.ndarray
    dH: np.ndarray
    T: np.ndarray
    dT: np.ndarray


def prepare(projection, projection_dot, h):
    """Cache spatial derivatives of P and dP/dt from two [ny,nx,2] arrays."""
    p, dp = map(lambda a: np.asarray(a, dtype=float), (projection, projection_dot))
    if p.shape != dp.shape or p.ndim != 3 or p.shape[-1] != 2 or min(p.shape[:2]) < 5:
        raise ValueError("expected matching [ny>=5,nx>=5,2] projections and JVPs")
    if not (np.isfinite(p).all() and np.isfinite(dp).all() and np.isfinite(h) and h > 0):
        raise ValueError("expected finite projections and positive grid spacing")
    field = np.stack((p, dp), axis=2)
    # Tensor components with the same number of x and y indices coincide.
    parts = {(0, 0): field}
    for dy in range(4):
        if dy:
            parts[0, dy] = _partial(field, h, 0, dy)
        for dx in range(1, 4 - dy):
            parts[dx, dy] = _partial(parts[0, dy], h, 1, dx)

    def tensor(order):
        blocks = [parts[order - k.bit_count(), k.bit_count()] for k in range(2**order)]
        a = np.stack(blocks, axis=-1).reshape((-1, 2, 2) + (2,) * order)
        return a[:, 0], a[:, 1]

    J, dJ = tensor(1)
    if np.any(np.linalg.cond(J) > 1e10):
        raise ValueError("singular or ill-conditioned projected stencil")
    return Jets(p.shape[:2], h, *tensor(0), np.linalg.inv(J), dJ, *tensor(2), *tensor(3))


def _mv(matrix, vector):
    return np.einsum("nij,nj->ni", matrix, vector)


def _bilinear(H, x, y):
    return np.einsum("nijk,nj,nk->ni", H, x, y)


def _trilinear(T, x, y, z):
    return np.einsum("nijkl,nj,nk,nl->ni", T, x, y, z)


def _inverse(jets, ids, r, order):
    """Local inverse displacement, its correction and their analytic JVPs."""
    A, dJ = jets.A[ids], jets.dJ[ids]
    u = _mv(A, r)
    du = _mv(A, -jets.dP[ids] - _mv(dJ, u))
    if order == 1:
        return u, du, np.zeros_like(u), np.zeros_like(du)
    H, dH = jets.H[ids], jets.dH[ids]
    a = -0.5 * _mv(A, _bilinear(H, u, u))
    da = -_mv(A, _mv(dJ, a) + 0.5 * _bilinear(dH, u, u) + _bilinear(H, u, du))
    if order == 2:
        return u, du, a, da
    T, dT = jets.T[ids], jets.dT[ids]
    b = -_mv(A, _bilinear(H, u, a) + _trilinear(T, u, u, u) / 6)
    db = -_mv(
        A,
        _mv(dJ, b) + _bilinear(dH, u, a) + _bilinear(H, du, a)
        + _bilinear(H, u, da) + _trilinear(dT, u, u, u) / 6
        + 0.5 * _trilinear(T, u, u, du),
    )
    return u, du, a + b, da + db


def _dot(x, y):
    return np.einsum("ni,ni->n", x, y)


def _fade(x, dx, lower, upper):
    s = np.clip((x - lower) / (upper - lower), 0.0, 1.0)
    return (1 - s)**2 * (1 + 2 * s), -6 * s * (1 - s) * dx / (upper - lower)


class Screen:
    """Projected-centre spatial index. Rebuild when P or the tangent changes."""

    def __init__(self, jets, kappa, lip, length=1.0):
        if not (np.isfinite([kappa, lip, length]).all() and kappa > 0 and lip > 0
                and length >= jets.h):
            raise ValueError("need kappa, lip > 0 and length >= h")
        radius = kappa * jets.h * lip * np.sqrt(12 * np.log(np.e * length / jets.h))
        self._index(jets, kappa * jets.h, radius)

    def _index(self, jets, sigma, radius):
        self.jets, self.sigma, self.radius = jets, sigma, radius
        self.side = 1.25 * radius
        self.bins = {}
        cells = np.floor(jets.P / self.side).astype(np.int64)
        for i, (x, y) in enumerate(cells):
            self.bins.setdefault((x, y), []).append(i)

    def footprint(self, q, order=3):
        """Compute a sparse kernel for one fixed screen position."""
        return self._footprint(q, order, guard=True)

    def _footprint(self, q, order, guard):
        q = np.asarray(q, dtype=float)
        if q.shape != (2,) or not np.isfinite(q).all() or order not in (1, 2, 3):
            raise ValueError("need finite (qx,qy) and order in 1,2,3")
        x, y = np.floor(q / self.side).astype(np.int64)
        ids = np.array([i for a in (-1, 0, 1) for b in (-1, 0, 1)
                        for i in self.bins.get((x + a, y + b), ())], dtype=np.intp)
        j = self.jets
        r = q - j.P[ids]
        use = _dot(r, r) < self.side**2
        ids, r = ids[use], r[use]
        W, dW = _fade(_dot(r, r) / self.radius**2, -2 * _dot(r, j.dP[ids]) / self.radius**2,
                      1.0, 1.25**2)
        u, du, a, da = _inverse(j, ids, r, order)
        if guard and order > 1:
            uu = _dot(u, u)
            safe = np.where(uu > 0, uu, 1.0)
            g = _dot(a, a) / safe
            dg = 2 * (_dot(a, da) - g * _dot(u, du)) / safe
            G, dG = _fade(g, dg, 1/16, 1/4)
            W, dW = W * G, dW * G + W * dG
        v, dv = u + a, du + da
        w = np.exp(-0.5 * _dot(v, v) / self.sigma**2)
        dw = w * (dW - W * _dot(v, dv) / self.sigma**2)
        w = w * W
        if not np.isfinite(w).all() or not np.isfinite(dw).all():
            raise FloatingPointError("invalid Gaussian weight")
        keep = (w > 0) | (dw != 0)
        return Footprint(j.shape, ids[keep], w[keep], dw[keep])
