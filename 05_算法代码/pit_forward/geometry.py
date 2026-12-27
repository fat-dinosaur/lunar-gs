"""Orthographic EN metres on a reference sphere and ray intersections, E029."""
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import numpy as np
import repeat_projection as rp
from repeat_projection._source import geometry as geo
from .model import require, profile

R = 1737400.
N = 96
SITE = geo.SOURCE["sites"]["primary"]
LON, LAT = np.deg2rad(SITE["center"])
STD = np.deg2rad(SITE["latitude"])
CL, SL, CP, SP = np.cos(LON), np.sin(LON), np.cos(LAT), np.sin(LAT)
# Columns in MOON_ME_DE421. Row vectors transform to ENU by right multiplication.
BASIS = np.array([[-SL, -SP*CL, CP*CL], [CL, -SP*SL, CP*SL], [0., CP, SP]])
ANCHOR = R*BASIS[:, 2]


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def _rotation(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _map(x, y, angle):
    # Undo the virtual camera rotation before converting to catalogue coordinates.
    x, y = np.asarray(x, float), np.asarray(y, float)
    c, s = _rotation(angle)[:2, 0]
    x, y = c*x+s*y, -s*x+c*y
    r2 = R**2-x*x-y*y
    u = np.sqrt(np.where(r2 > 0., r2, np.nan))
    dist, polar = CP*u-SP*y, SP*u+CP*y
    return R*np.cos(STD)*np.arctan2(x, dist), R*(np.arctan2(polar, np.hypot(x, dist))-LAT)


@dataclass(frozen=True, eq=False)
class View:
    pid: str
    sample0: int
    line0: int
    sun: np.ndarray
    view: np.ndarray
    rotation_deg: float
    camera: rp.Camera
    image: np.ndarray

    def project(self, x, y, z=0.):
        e, n = _map(x, y, self.rotation_deg)
        return self.camera.project(e, n, z)

    def local(self, x, y, z=0.):
        u, v, _, ok = self.project(x, y, z)
        c, r = u-self.sample0, v-self.line0
        return c, r, ok & (c >= 0.) & (c <= N-1) & (r >= 0.) & (r <= N-1)


@lru_cache(maxsize=1)
def _nominal():
    path = Path(__file__).resolve().parents[2]/"04_月球数据"/"repeat_geometry"/"nominal.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        row, = [r for r in csv.DictReader(f) if r["site"] == "primary" and
                float(r["east"]) == 0. and float(r["north"]) == 0.]
    require(row["k"] == "52" and not row["failures"], "reference geometry")
    return row


class _Frame(NamedTuple):
    camera: rp.Camera
    sample0: int
    line0: int
    sun: np.ndarray
    view: np.ndarray


@lru_cache(maxsize=2)
def _frames(epoch):
    require(epoch in ("A", "B"), "epoch")
    cams = rp.build("primary", epoch)
    start = 0 if epoch == "A" else 2
    require(tuple(cams) == tuple(SITE["pids"][start:start+2]), "camera order")
    row, frames = _nominal(), []
    for j, cam in enumerate(cams.values()):
        key = epoch+str(j+1)+"_"
        u, v, _, valid = cam.project(0., 0.)
        require(valid and np.hypot(u-float(row[key+"u"]), v-float(row[key+"v"])) < .001,
                "centre disagrees with nominal")
        sun = _unit(np.array([float(row[key+"sun_"+d]) for d in "enu"]))
        center = cam.pose(np.array([float(v)]))[0][0]
        view = _unit((center-ANCHOR)@BASIS)
        require(sun[2] > .55 and view[2] > .92, "wrong geometry for slope bound")
        for k, cosine in (("inc", sun[2]), ("em", view[2]), ("phase", sun@view)):
            require(abs(np.rad2deg(np.arccos(cosine))-float(row[key+k])) < .001,
                    "inconsistent nominal lighting or pose")
        sun.flags.writeable = view.flags.writeable = False
        frames.append(_Frame(cam, int(np.floor(u+.5))-N//2, int(np.floor(v+.5))-N//2, sun, view))
    return tuple(frames)


def _angles(epoch, j, rotate):
    return (42. if epoch == "B" and rotate else 0.,
            85. if epoch == "A" and j == 1 and rotate else 0.)


def _pixels(frame, sub):
    # (line, sample, subline, subsample) in zero-based detector coordinates.
    side = (np.arange(N)[:, None]+(np.arange(sub)+.5)/sub-.5)
    return np.broadcast_arrays(frame.sample0+side[None, :, None, :],
                               frame.line0+side[:, None, :, None])


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


class _Beam(NamedTuple):
    sphere: np.ndarray
    direction: np.ndarray
    far: np.ndarray
    derivative_floor: float


@lru_cache(maxsize=8)
def _beam(epoch, j, sub):
    frame = _frames(epoch)[j]
    ray = rp.rays(frame.camera, *_pixels(frame, sub))
    require(ray.valid.all(), "invalid subpixel")
    c, d = ray.origin, ray.direction
    b = _dot(c, d)
    a = _dot(d, d)
    q = _dot(c, c)-R**2
    disc = b*b-a*q
    require(np.all((b < 0.) & (q > 0.) & (disc > 0.)), "missing near sphere")
    t = q/(-b+np.sqrt(disc))
    p = (c+t[..., None]*d)@BASIS
    direction = d@BASIS
    # Bracket from the reference sphere to the deepest possible shell.
    delta = 2.4*(2*R-2.4)
    require(np.min(disc-a*delta) > 0., "deep shell")
    far = delta/(np.sqrt(disc)+np.sqrt(disc-a*delta))
    mu = np.sqrt(disc-a*delta)/(R-2.4)
    floor = float(np.min(mu-.6/np.sqrt(np.e)*R/(R-2.4)*np.sqrt(a)))
    require(floor > .5 and np.max(abs(np.linalg.norm(p, axis=-1)-R)) < 3.e-9,
            "ray uniqueness or shell closure")
    for arr in (p, direction, far):
        arr.flags.writeable = False
    return _Beam(p, direction, far, floor)


class _Hit(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    zx: np.ndarray
    zy: np.ndarray
    residual: float
    iterations: int


def _hit(beam, angle, truth):
    # Solve in nominal coordinates and rotate the horizontal components rigidly.
    p0, d, far, floor = beam
    if angle:
        rot = _rotation(angle)
        p0, d = p0@rot.T, d@rot.T
    t = np.zeros_like(far)
    for step in range(8):
        p = p0+t[..., None]*d
        r = np.sqrt(_dot(p, p))
        scale = R/r
        x, y = p[..., 0]*scale, p[..., 1]*scale
        z, zx, zy = profile(x, y, truth.depth, truth.shape)
        f = (r-R)-z
        error = float(np.max(abs(f)))
        if error <= 3.e-9:
            return _Hit(x, y, z, zx, zy, error, step)
        dr = _dot(p, d)/r
        dx = scale*(d[..., 0]-x/R*dr)
        dy = scale*(d[..., 1]-y/R*dr)
        df = dr-zx*dx-zy*dy
        require(np.max(df) <= -floor+1.e-12, "surface derivative")
        t = np.clip(t-f/df, 0., far)
    raise ArithmeticError("ray did not meet the synthetic surface")
