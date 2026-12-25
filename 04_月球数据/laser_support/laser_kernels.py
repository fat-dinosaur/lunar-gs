"""Continuous P1 disk weights and extrema on unit ES cells (NW-SE diagonal)."""
from functools import lru_cache

import numpy as np
from scipy.special import erf

_GLX, _GLW = np.polynomial.legendre.leggauss(8)


def _angles(r, fx, fy):
    """Every intersection of the circle with a horizontal, vertical or diagonal line."""
    pieces = [np.arange(0., 2*np.pi, np.pi/4)]
    for origin, norm, phase in ((fx, 1., 0.), (fy, 1., np.pi/2),
                                (fy-fx, np.sqrt(2.), 3*np.pi/4)):
        reach = norm*r
        k = np.arange(np.ceil(origin-reach), np.floor(origin+reach)+1)
        angle = np.arccos(np.clip((k-origin)/reach, -1., 1.))
        pieces.extend([phase+angle, phase-angle])
    a = np.sort(np.r_[np.mod(np.concatenate(pieces), 2*np.pi), 2*np.pi])
    return a[np.r_[True, np.diff(a) > 1.e-13]]


def _vertical_integral(lo, hi, row_y, sigma):
    """Mass and first local y moment for a vertical interval, clipped in advance."""
    if sigma is None:
        mass = hi-lo
        return mass, mass*(.5*(lo+hi)-row_y)
    t = np.sqrt(.5)/sigma
    mass = (np.sqrt(np.pi/2)*sigma)*(erf(hi*t)-erf(lo*t))
    moment = sigma**2*(np.exp(-(lo*t)**2)-np.exp(-(hi*t)**2))
    return mass, moment-row_y*mass


@lru_cache(maxsize=192)
def stencil(r, fx, fy, gaussian):
    """Integrate the four nodal basis functions by vertical slicing.

    All geometry in cell units. x=r*sin(theta) removes the end singularity.
    The cache key includes the exact continuous radius and subpixel phase.
    """
    if not np.isfinite(r) or r <= 0.:
        raise ValueError("positive representable radius required")
    theta = np.arcsin(np.clip(np.cos(_angles(r, fx, fy)), -1., 1.))
    cuts = np.sort(np.r_[theta, np.linspace(-np.pi/2, np.pi/2, 17)])
    cuts = cuts[np.r_[True, np.diff(cuts) > 1.e-13]]
    half = .5*np.diff(cuts)[:, None]
    theta = (cuts[:-1, None]+half*(1+_GLX)).ravel()
    x, y = r*np.sin(theta), r*np.cos(theta)
    wx = (half*_GLW).ravel()*y
    sigma = r/3 if gaussian else None
    mass = np.pi*r*r
    if gaussian:
        wx *= np.exp(-.5*(x/sigma)**2)
        mass = 2*np.pi*sigma*sigma*(-np.expm1(-4.5))

    c = np.floor(fx+x).astype(int)
    u = fx+x-c
    first = np.floor(fy-y).astype(int)
    counts = np.floor(fy+y).astype(int)-first+1
    i = np.repeat(np.arange(len(x)), counts)
    row = first[i]+np.arange(len(i))-np.repeat(np.cumsum(counts)-counts, counts)
    base = row-fy
    bottom = np.maximum(base, -y[i])
    top = np.minimum(base+1., y[i])
    uu = u[i]
    mid = np.clip(base+uu, bottom, top)
    # In the upper triangle v<=u the weights are (1-u,u-v,0,v).
    # In the lower triangle v>=u they are (1-v,0,v-u,u).
    w1, v1 = _vertical_integral(bottom, mid, base, sigma)
    w2, v2 = _vertical_integral(mid, top, base, sigma)
    values = [(1-uu)*w1+w2-v2, uu*w1-v1, v2-uu*w2, v1+uu*w2]
    left, upper = c.min(), row.min()
    width = c.max()-left+2
    idx = (row-upper)*width+c[i]-left
    weights = np.zeros((row.max()-upper+2)*width)
    for shift, phi in zip((0, 1, width, width+1), values):
        weights += np.bincount(idx+shift, weights=phi*wx[i]/mass, minlength=weights.size)
    error = abs(weights.sum()-1.)
    if not (error < 2.e-10 and weights.min() >= -1.e-11):
        raise ArithmeticError("P1 quadrature mass or positivity failure")
    weights = np.maximum(weights, 0.)
    nonzero = np.flatnonzero(weights)
    w = weights[nonzero]/weights.sum()
    return nonzero//width+upper, nonzero%width+left, w, float(error)


def center_stencil(n, x, y):
    """Three nonzero weights at most. Caller must still check all four corners."""
    ix = np.clip(np.floor(x).astype(int), 0, n-2)
    iy = np.clip(np.floor(y).astype(int), 0, n-2)
    u, v = x-ix, y-iy
    idx = (iy*n+ix)[:, None]+[0, 1, n, n+1]
    weights = np.column_stack((1-np.maximum(u, v), np.maximum(u-v, 0.),
                               np.maximum(v-u, 0.), np.minimum(u, v)))
    return idx, weights


class Extrema:
    """Extrema of the continuous P1 graph on closed disks, not nodal extrema."""

    def __init__(self, n, circles):
        vertex, arc = [], []
        self.arc_start, self.node_start, self.has_nodes = [], [], []
        ia = iv = 0
        for i, (cx, cy, r) in enumerate(circles):
            x = np.arange(np.ceil(cx-r), np.floor(cx+r)+1, dtype=int)
            y = np.arange(np.ceil(cy-r), np.floor(cy+r)+1, dtype=int)
            iy, ix = np.nonzero((x-cx)**2+(y[:, None]-cy)**2 <= r*r+1.e-12)
            if len(ix):
                vertex.append(y[iy]*n+x[ix])
                self.has_nodes.append(i)
                self.node_start.append(iv)
                iv += len(ix)
            a = _angles(r, cx-np.floor(cx), cy-np.floor(cy))
            mid = (a[:-1]+a[1:])*.5
            mx, my = np.cos(mid), np.sin(mid)
            col, row = np.floor(cx+r*mx), np.floor(cy+r*my)
            dx, dy = cx-col, cy-row
            upper = dx+r*mx >= dy+r*my
            self.arc_start.append(ia)
            ia += len(mid)
            arc.append(np.vstack([row*n+col, upper, dx, dy, r*np.cos(a[:-1]), r*np.sin(a[:-1]),
                                  r*np.cos(a[1:]), r*np.sin(a[1:]), mx, my,
                                  np.cos(np.diff(a)*.5), np.full_like(mx, r)]))
        self.nodes = np.concatenate(vertex) if vertex else None
        if arc:
            geom = np.concatenate(arc, axis=1)
            self.idx = geom[0].astype(int)
            self.upper, self.geometry = geom[1].astype(bool), geom[2:]
        self.n = n

    def apply(self, z):
        """z is a flat height or detrended grid. Invalid circles masked by caller."""
        if not self.arc_start:
            return np.empty(0), np.empty(0)
        i, n = self.idx, self.n
        a, b, c, d = z[i], z[i+1], z[i+n], z[i+n+1]
        gx = np.where(self.upper, b-a, d-c)
        gy = np.where(self.upper, d-b, c-a)
        dx, dy, x0, y0, x1, y1, mx, my, angular, r = self.geometry
        intercept = a+gx*dx+gy*dy
        start, end = gx*x0+gy*y0, gx*x1+gy*y1
        norm = np.hypot(gx, gy)
        dot = gx*mx+gy*my
        limit = norm*(angular-1.e-14)
        # Interior stationary points of a linear function on an arc are +/- gradient.
        lo = np.where(-dot >= limit, -r*norm, np.minimum(start, end))
        hi = np.where(dot >= limit, r*norm, np.maximum(start, end))
        lo = np.minimum.reduceat(intercept+lo, self.arc_start)
        hi = np.maximum.reduceat(intercept+hi, self.arc_start)
        if self.nodes is not None:
            values = z[self.nodes]
            j = self.has_nodes
            lo[j] = np.minimum(lo[j], np.minimum.reduceat(values, self.node_start))
            hi[j] = np.maximum(hi[j], np.maximum.reduceat(values, self.node_start))
        return lo, hi
