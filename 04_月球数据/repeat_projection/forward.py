"""Piecewise-affine scanning planes for both registered NAC pairs, in metres and pixels."""
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np

from ._source import geometry as geo

_BLOCK = 16384
_GUARD = .01
_STEP = 16


class Projection(NamedTuple):
    sample: np.ndarray
    line: np.ndarray
    margin: np.ndarray
    valid: np.ndarray


def _ck_lines(path, obj, cam):
    """Original CK3 knot times inside this exposure, converted to native line coordinates."""
    sp = geo.sp
    a, b = [sp.sce2c(-85, cam.et(v)) for v in (-.5, cam.nl-.5)]
    times = []
    handle = sp.dafopr(path)
    try:
        sp.dafbfs(handle)
        while sp.daffna():
            span, ids = sp.dafus(sp.dafgs(), 2, 6)
            if ids[0] != obj or span[1] < a or span[0] > b:
                continue
            geo.require(tuple(ids[2:4]) == (3, 1) and span[0] <= a and span[1] >= b,
                        "expected one full CK3 segment with angular velocities")
            lo, hi = map(int, ids[-2:])
            intervals, count = sp.dafgda(handle, hi-1, hi)
            n = int(count)
            geo.require(intervals == 1 and count == n and hi-lo+1 == 8*n+(n-1)//100+3,
                        "CK3 layout")
            t = sp.dafgda(handle, lo+7*n, lo+8*n-1)
            geo.require(t[0] == span[0] and t[-1] == span[1] and np.all(np.diff(t) > 0),
                        "bad CK3 times")
            times.append(t[(a < t) & (t < b)])
    finally:
        sp.dafcls(handle)
    geo.require(len(times) == 1, "ambiguous CK3")
    return np.array([(sp.sct2e(-85, t)-cam.et0)/cam.period for t in times[0]])


def _nodes(cams, cam):
    bus = cams.paths[geo.MANIFEST["dates"][cams.day]["lrosc"]["local_ck"]["file"]]
    head = cams.paths[geo.KERNELS[cams.day]["lrolc"][0]]
    joins = np.unique(np.r_[_ck_lines(bus, -85000, cam), _ck_lines(head, cam.id, cam)])
    regular = np.arange(-.5, cam.nl-.5+1., _STEP)
    geo.require(regular[-1] == cam.nl-.5, "unexpected sensor length")
    # Replace a nearby regular point rather than producing an ill-conditioned short cell.
    inner = np.rint((joins+.5)/_STEP).astype(int)
    near = (abs(regular[inner]-joins) < .5) & (inner > 0) & (inner < len(regular)-1)
    nodes = np.sort(np.r_[np.delete(regular, np.unique(inner[near])), joins])
    geo.require(nodes[0] == -.5 and nodes[-1] == cam.nl-.5 and np.diff(nodes).min() > 1e-4,
                "degenerate time grid")
    return nodes, joins


def _dot(coeff, x, y, z):
    return coeff[0] + coeff[1]*x + coeff[2]*y + coeff[3]*z


class Camera:
    """Construct through pair() for exact boundary checks or build() for detached use."""

    def __init__(self, site, cams, cam):
        self.site, self.pid = site, cam.pid
        self.nl, self.span = cam.nl, cam.span
        self.f, self.pitch, self.k, self.bore = cam.f, cam.pitch, cam.k, cam.bore
        self._exact = cam
        self.knots, self.joins = _nodes(cams, cam)
        self._p0 = geo.world(*geo.coordinates(site, 0., 0.))
        obs, rot = map(np.asarray, zip(*(cam.pose(float(v)) for v in self.knots)))
        self._obs = obs
        local = np.einsum("ni,nij->nj", self._p0-obs, rot)
        # (camera axis, constant or xyz, line node). Rotation stored by columns.
        self._m = np.concatenate((local[:, None], rot), axis=1).T.copy()
        std = geo.SOURCE["sites"][site]["latitude"]
        radius = 11000. + 2100. + 250./np.cos(np.deg2rad(std))
        delta = np.diff(self._m[0], axis=1)
        sign = np.sign(self._m[0, 0, -1]-self._m[0, 0, 0])
        slope = (sign*delta[0]-radius*np.linalg.norm(delta[1:], axis=0))/np.diff(self.knots)
        self.slope_floor = float(slope.min())
        geo.require(self.slope_floor > 0, "scan planes not uniformly monotone")
        for table in self._tables:
            table.flags.writeable = False

    @property
    def _tables(self):
        return self._m, self._obs, self._p0, self.knots, self.joins

    @property
    def table_bytes(self):
        return sum(t.nbytes for t in self._tables)

    def _index(self, line):
        return np.clip(np.searchsorted(self.knots, line, side="right")-1, 0, len(self.knots)-2)

    def pose(self, line):
        """1-D native lines -> centres (N,3) m and interpolated camera axes (N,3,3)."""
        t = np.asarray(line, dtype=float)
        geo.require(t.ndim == 1 and np.all((t >= -.5) & (t <= self.nl-.5)), "invalid lines")
        i = self._index(t)
        w = ((t-self.knots[i])/(self.knots[i+1]-self.knots[i]))[:, None]
        obs = (1.-w)*self._obs[i]+w*self._obs[i+1]
        axes = self._m[:, 1:].T
        return obs, (1.-w[:, :, None])*axes[i]+w[:, :, None]*axes[i+1]

    def _solve(self, p):
        x, y, z = (p-self._p0).T
        f, g, h = self._m
        first = _dot(f[:, 0], x, y, z)
        last = _dot(f[:, -1], x, y, z)
        bracket = first*last <= 0.
        t = self.nl*first/(first-last)-.5
        # The piecewise-affine scan equation has a unique root when bracketed.
        for _ in range(3):
            i = self._index(t)
            a = _dot(f[:, i], x, y, z)
            b = _dot(f[:, i+1], x, y, z)
            w = a/(a-b)
            t = self.knots[i]+w*(self.knots[i+1]-self.knots[i])
            if ((a*b <= 0.) | ~bracket).all():
                break
        ok = bracket & (a*b <= 0.) & (w >= 0.) & (w <= 1.) & (t >= -.5) & (t <= self.nl-.5)
        # Never use a column extrapolation as a science pixel. Retain diagnostics.
        yc = (1.-w)*_dot(g[:, i], x, y, z)+w*_dot(g[:, i+1], x, y, z)
        zc = (1.-w)*_dot(h[:, i], x, y, z)+w*_dot(h[:, i+1], x, y, z)
        obs = (1.-w[:, None])*self._obs[i]+w[:, None]*self._obs[i+1]
        near = np.einsum("ij,ij->i", obs-p, p) > 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            yu = self.f*yc/zc
            u = 2*yu/(1.+np.sqrt(1.-4*self.k*yu*yu))/self.pitch+self.bore-1.
        ok &= (zc > 0.) & near & np.isfinite(u)
        lo, hi = self.span
        m = np.minimum(np.minimum(u-(lo-.5), hi-.5-u), np.minimum(t+.5, self.nl-.5-t))
        return np.where(ok, u, np.nan), np.where(ok, t, np.nan), np.where(ok, m, np.nan)

    def _chunk(self, east, north, height, pad):
        p = geo.world(*geo.coordinates(self.site, east, north), height)
        u, v, margin = self._solve(p)
        if self._exact is None:
            valid = margin >= pad+_GUARD
        else:
            # Resolve only boundary cases and any unsolved in-domain rows with the original.
            for j in np.flatnonzero((abs(margin-pad) <= _GUARD) | ~np.isfinite(margin)):
                ref = geo.locate(self._exact, p[j])
                u[j], v[j], margin[j] = (np.nan,)*3 if ref is None else ref
            lo, hi = self.span
            valid = ((u >= lo-.5) & (u < hi-.5) & (v >= -.5) & (v < self.nl-.5)
                     & (margin >= pad))
        return u, v, margin, valid

    def project(self, east, north, height=0., *, min_margin=0.):
        """Broadcast metres to Projection(sample, line, margin, valid), all same shape.

        A solved but off-detector point retains its extrapolated column and signed margin.
        Outside the registered box or unsolved -> NaN, False. Never index without valid.
        """
        pad = float(min_margin)
        geo.require(np.isfinite(pad) and pad >= 0., "min_margin must be finite and nonnegative")
        arrays = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (east, north, height)))
        n = arrays[0].size
        out = [np.full(n, np.nan) for _ in range(3)]+[np.zeros(n, dtype=bool)]
        for start in range(0, n, _BLOCK):
            e, b, h = [a.flat[start:start+_BLOCK] for a in arrays]
            ok = (abs(e) <= 250.) & (abs(b) <= 2100.) & (abs(h) <= 11000.)
            if not ok.any():
                continue
            if ok.all():
                ix = slice(start, start+len(e))
                values = self._chunk(e, b, h, pad)
            else:
                ix = start+np.flatnonzero(ok)
                values = self._chunk(e[ok], b[ok], h[ok], pad)
            for a, v in zip(out, values):
                a[ix] = v
        return Projection(*(a.reshape(arrays[0].shape) for a in out))


@contextmanager
def pair(site, epoch):
    """PID-keyed native cameras; exclusive SPICE context, exact checks at mask edges."""
    geo.require(site in ("primary", "reserve") and epoch in ("A", "B"), "unknown pair")
    with geo.pair(site, epoch) as raw:
        values = tuple(Camera(site, raw, c) for c in raw.values())
        try:
            yield {c.pid: c for c in values}
        finally:
            for c in values:
                c._exact = None


def build(site, epoch):
    """Return detached arrays. Reject an extra .01 px band, including at min_margin."""
    with pair(site, epoch) as cameras:
        return cameras
