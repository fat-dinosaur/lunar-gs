"""Synthetic, single-sheet rectangular pixels; no image or other renderer as input."""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


@dataclass(frozen=True)
class Camera:
    s: float
    azimuth: float = 0.
    H: float = 30.

    @property
    def f(self):
        return self.H*(1.+self.s**2)


def triangles(nx, ny, diagonal):
    grid = np.arange(nx*ny).reshape(ny, nx)
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, :-1].ravel(), grid[1:, 1:].ravel()
    if diagonal == "up":
        first, second = (a, b, d), (a, d, c)
    elif diagonal == "down":
        first, second = (a, b, c), (b, d, c)
    else:
        raise ValueError("unknown diagonal")
    return np.concatenate((np.stack(first, 1), np.stack(second, 1)))


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _project(x, y, h, cam):
    X, Y = np.meshgrid(x, y)
    rad = math.radians(cam.azimuth)
    co, si = math.cos(rad), math.sin(rad)
    u = (X*co+Y*si).ravel()
    v = (Y*co-X*si).ravel()
    D = cam.f+cam.s*u-h
    if np.min(D) <= 0. or h.max() >= cam.H:
        raise ValueError("camera does not lie above this front-facing chart")
    p = cam.f*np.stack((u+cam.s*h, math.hypot(1., cam.s)*v), axis=1)/D[:, None]
    R = np.stack((u+cam.s*cam.H, v), axis=1)
    return p, R, D


def _clip(vertices, axis, cut, sign):
    """Convex half-plane clip in detector space, carrying screen barycentrics."""
    if not vertices:
        return []
    output = []
    start = vertices[-1]
    inside = (start[axis]-cut)*sign >= 0.
    for end in vertices:
        follows = (end[axis]-cut)*sign >= 0.
        if inside != follows:
            t = (cut-start[axis])/(end[axis]-start[axis])
            point = [a+t*(b-a) for a, b in zip(start, end, strict=True)]
            point[axis] = cut
            output.append(point)
        if follows:
            output.append(end)
        start, inside = end, follows
    return output


def _fragments(projected_faces, rect):
    """Emit the visible clipped triangle fans and their area in square pixels."""
    l, r, b, t = rect
    if not (r > l and t > b):
        raise ValueError("positive rectangular area required")
    lo, hi = np.array([l, b]), np.array([r, t])
    amin, amax = projected_faces.min(1), projected_faces.max(1)
    inside = np.all((amin >= lo) & (amax <= hi), axis=1)
    present = np.all((amax > lo) & (amin < hi), axis=1)
    full = np.flatnonzero(inside)
    partial = np.flatnonzero(present & ~inside)
    eye = np.eye(3)
    ids, fans = [], []
    for i in partial:
        polygon = np.column_stack((projected_faces[i], eye)).tolist()
        for axis, cut, sign in ((0, l, 1), (0, r, -1), (1, b, 1), (1, t, -1)):
            polygon = _clip(polygon, axis, cut, sign)
        for j in range(1, len(polygon)-1):
            ids.append(i)
            fans.append([polygon[0], polygon[j], polygon[j+1]])
    ids = np.concatenate((full, np.asarray(ids, dtype=np.int64)))
    direct = np.broadcast_to(eye, (len(full), 3, 3))
    partial_array = np.asarray(fans, dtype=float).reshape(-1, 3, 5)
    bary = np.concatenate((direct, partial_array[:, :, 2:]))
    p = np.concatenate((projected_faces[full], partial_array[:, :, :2]))
    area = .5*cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    good = area > 0.
    size = (r-l)*(t-b)
    if not np.any(good) or abs(area[good].sum()/size-1.) > 1.e-10:
        raise ValueError("partial or absent pixel coverage")
    return ids[good], bary[good], area[good]/size


@lru_cache(maxsize=12)
def _rule(n):
    """Duffy square-to-simplex quadrature normalized to unit mass."""
    z, w = np.polynomial.legendre.leggauss(n)
    u, v = (a.ravel() for a in np.meshgrid(.5*(1.+z), .5*(1.+z)))
    return np.stack((1.-u, u*(1.-v), u*v), axis=1), .5*u*np.outer(w, w).ravel()


def _gradient(R, field):
    """Piecewise gradient on nondegenerate chart triangles."""
    a, b = R[:, 1]-R[:, 0], R[:, 2]-R[:, 0]
    r, t = field[:, 1]-field[:, 0], field[:, 2]-field[:, 0]
    return np.stack((r*b[:, 1]-t*a[:, 1], t*a[:, 0]-r*b[:, 0]), axis=1)/cross(a, b)[:, None]


def _pixel(projected, tri, R, depth, clearance, material, rect, n):
    index, transfer, share = _fragments(projected, rect)
    corners = tri[index]
    g = _gradient(R[corners], material[corners])
    # Height rate at a fixed ray: -grad(c) dot (X-O) / clearance, times the vertical speed.
    factor = -np.einsum("tk,tik->ti", g, R[corners])/clearance[index, None]
    invD = 1./depth[corners]
    rho = np.max((invD.max(1)-invD.min(1))/(invD.max(1)+invD.min(1)))
    bary, weights = _rule(n)
    dc = np.empty_like(factor)
    dh = np.empty_like(factor)
    for j in range(0, len(index), 1024):
        chunk = slice(j, j+1024)
        screen = np.einsum("qi,tij->tqj", bary, transfer[chunk])
        unnormalized = screen*invD[chunk, None, :]
        world = unnormalized/unnormalized.sum(2, keepdims=True)
        multiplier = np.einsum("tqi,ti->tq", world, factor[chunk])
        dc[chunk] = np.einsum("tqi,q->ti", world, weights)
        dh[chunk] = np.einsum("tqi,tq,q->ti", world, multiplier, weights)

    def scatter(coefficients):
        return np.bincount(corners.ravel(), (coefficients*share[:, None]).ravel(), minlength=len(depth))

    dc = scatter(dc)
    dh = scatter(dh)
    # Analytic truncation bounds for the image and any direction with |speed| <= 1.
    degree = 2*n-2
    radiance_error = 2.*np.max(abs(material))*(1.+rho)*rho**degree/(1.-rho)
    tail = rho**(degree-1)*(degree-(degree-1)*rho)/(1.-rho)**2
    derivative_error = 2.*np.max(abs(factor))*(1.+rho)**2*tail
    details = dict(fragments=len(index), coverage=float(share.sum()), rho=float(rho),
                   quadrature_image_bound=float(radiance_error),
                   quadrature_height_bound=float(derivative_error))
    return float(material @ dc), dh, dc, details


def render(x, y, height, material, camera, rectangles, *, diagonal="up", order=6):
    """Inputs are ascending chart axes, nodal [y,x] scalars, camera, and (left,right,bottom,top) boxes.

    Return image [P], dense local Jacobians [P,ny,nx], and per-pixel checks.
    All grid nodes share a single chart. Geometry and material need only be sampled
    once for the entire camera set. No nearest-layer fallback on invalid charts.
    """
    x, y, h, c = [np.asarray(value, dtype=np.float64) for value in (x, y, height, material)]
    if (x.ndim != 1 or y.ndim != 1 or min(len(x), len(y)) < 2 or
            not (np.all(np.diff(x) > 0.) and np.all(np.diff(y) > 0.)) or
            h.shape != c.shape or c.shape != (len(y), len(x)) or order < 2 or
            not all(np.all(np.isfinite(z)) for z in (x, y, h, c))):
        raise ValueError("check axes, chart, and quadrature order")
    faces = triangles(len(x), len(y), diagonal)
    h, c = h.ravel(), c.ravel()
    p, R, depth = _project(x, y, h, camera)
    dh = _gradient(R[faces], h[faces])
    clearance = camera.H-h[faces[:, 0]]+np.einsum("ij,ij->i", dh, R[faces[:, 0]])
    if np.min(clearance) <= 0.:
        raise ValueError("folded or tangent projected triangle")
    projected = p[faces]
    rows = [_pixel(projected, faces, R, depth, clearance, c, rect, order) for rect in rectangles]
    values, dh, dc, diag = zip(*rows, strict=True)
    shape = (len(rows), len(y), len(x))
    return dict(image=np.array(values), dh=np.stack(dh).reshape(shape),
                dc=np.stack(dc).reshape(shape), diagnostics=diag)
