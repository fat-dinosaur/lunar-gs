"""E007 pushbroom projection over a radial height sweep.

Local coordinates are true equirectangular metres at the reference sphere.
Signs: native line can increase northward. A positive bias ADDs to the native
line at which the sample is observed. No detector flipping is permitted.
"""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEOMETRY = ROOT / "04_月球数据" / "lalt_orbit"
sys.path.insert(0, str(GEOMETRY))
import runtime as orbit  # noqa: E402


def sites():
    with (GEOMETRY / "track_windows.csv").open(encoding="utf-8", newline="") as f:
        return [dict(key=r["date"] + "_" + r["row"], lon_E=float(r["lon_E"]),
                     lat_N=float(r["lat_N"]), anchor=bool(int(r["anchor"])))
                for r in csv.DictReader(f)]


class Grid:
    def __init__(self, lon_E, lat_N):
        self.lon, self.lat = lon_E, lat_N
        self.point = orbit.world(lon_E, lat_N)
        self.axes = orbit.esu(self.point)
        self.r = orbit.R
        self.lat0 = np.deg2rad(lat_N)
        self.cl, self.sl = np.cos(self.lat0), np.sin(self.lat0)
        if self.cl < 0.01:
            raise ValueError("outside the development projection")

    def radial(self, east, south):
        """Unit rays in the rotated east, south, up chart around the Moon centre."""
        dl = np.asarray(east)/(self.r*self.cl)
        lat = self.lat0 - np.asarray(south)/self.r
        a = np.cos(lat)
        b = np.sin(lat)
        c = a*np.cos(dl)
        return a*np.sin(dl), self.sl*c-self.cl*b, self.cl*c+self.sl*b

    def exact(self, east, south, h):
        """Direct absolute angles for independent checks with the SPICE solver."""
        return orbit.world(self.lon + np.rad2deg(np.asarray(east)/(self.r*self.cl)),
                           self.lat - np.rad2deg(np.asarray(south)/self.r), h)


class Lines:
    """Tabulate local scan planes and solve for a fractional line, then sample."""
    def __init__(self, grid, cam, half=245):
        self.grid, self.cam = grid, cam
        self.center = cam.project(grid.point)
        first = max(0, int(np.floor(self.center[1])) - half)
        last = min(cam.nl-1, int(np.ceil(self.center[1])) + half)
        self.first, self.last = first, last
        origin, rot = map(np.asarray, zip(*(cam.pose(i) for i in range(first, last+1))))
        # dot with each focal-frame axis after translating origin to the grid centre
        b = np.einsum("ni,nij->nj", grid.point-origin, rot)
        self.m = np.concatenate((b[:, None, :], grid.axes.T @ rot), axis=1)
        self.mid = (last-first)//2
        self.size = last-first
        self.sample_span = tuple(cam.span)

    def project(self, ray, h, *, diagnostics=False):
        """Interpolate only adjoining line poses. Invalid points yield NaN, never clips."""
        r = self.grid.r + np.asarray(h)
        e, s, u = ray[0]*r, ray[1]*r, ray[2]*r-self.grid.r
        m = self.m

        def eval_row(c):
            return c[..., 0] + c[..., 1]*e + c[..., 2]*s + c[..., 3]*u

        # Initial line from the chord over the strip, one update and a final bracket.
        a0 = eval_row(m[0, :, 0])
        b0 = eval_row(m[-1, :, 0])
        with np.errstate(invalid="ignore", divide="ignore"):
            t = self.size * a0 / (a0-b0)
            for _ in range(2):
                j = np.floor(np.where(np.isfinite(t), t, 0.)).astype(np.int32)
                j = np.clip(j, 0, self.size-1)
                a = eval_row(m[j, :, 0])
                b = eval_row(m[j+1, :, 0])
                w = a/(a-b)
                t = j+w
            y = (1-w)*eval_row(m[j, :, 1])+w*eval_row(m[j+1, :, 1])
            z = (1-w)*eval_row(m[j, :, 2])+w*eval_row(m[j+1, :, 2])
            cam = self.cam
            yu = cam.f * y/z
            sample = 2*yu / (1+np.sqrt(1-4*cam.k*yu*yu)) / cam.pitch + cam.bore-1
            line = t+self.first
        ok = ((w >= -1e-7) & (w <= 1+1e-7) & (z > 0.) & np.isfinite(sample)
              & np.isfinite(line) & (a0*b0 <= 0))
        if not diagnostics:
            lo, hi = self.sample_span
            ok &= (sample >= lo-.5) & (sample < hi-.5)
        return np.where(ok, sample, np.nan), np.where(ok, line, np.nan)

    def direct(self, east, south, h):
        return self.cam.project(self.grid.exact(east, south, h))

    def slopes(self, h, plane_es=(0., 0.)):
        """Apparent motion per radial metre in the image rectified to a plane."""
        def uv(d):
            e, s, dz = d
            return np.asarray(self.direct(e, s, h+dz+plane_es[0]*e+plane_es[1]*s))
        j = np.stack([(uv(d)-uv(-d))*.25 for d in np.eye(3)*2.], axis=-1)
        return np.linalg.solve(j[:, :2], j[:, 2]), j[:, :2]


def build(cams, lon_E, lat_N):
    g = Grid(lon_E, lat_N)
    return tuple(Lines(g, cams[pid]) for pid in orbit.PIDS)
