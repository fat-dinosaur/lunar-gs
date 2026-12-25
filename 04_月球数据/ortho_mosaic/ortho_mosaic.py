"""Deterministic mosaics of E002-format local height surfaces. No image access."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from radial import FATAL, GROSS, NO_SUPPORT, eligible, intersect, ray_pixels

R0, PLANE = 1737400., 1735500.
FRAME = "MOON_ME_DE421"
POLICY = Path(__file__).resolve().parents[2]/"06_实验与结果/protocols/A11_holdout.json"


def _unit(u):
    u = np.asarray(u, float)
    if (u.shape[-1:] != (3,) or not u.size or not np.isfinite(u).all()
            or np.max(abs(np.linalg.norm(u, axis=-1)-1.)) > 1.e-10):
        raise ValueError("finite lunar unit directions required")
    return u


def enu_axes(center):
    up = _unit(center)
    if up.shape != (3,) or abs(up[2]) > .999:
        raise ValueError("expected one nonpolar centre")
    east = np.cross([0., 0., 1.], up)
    east /= np.linalg.norm(east)
    return np.column_stack([east, np.cross(up, east), up])


def directions(center, en_m, radius_m=PLANE):
    """Tangent (east,north) metres -> ME directions. No surface height required."""
    en = np.asarray(en_m, float)
    if (en.shape[-1:] != (2,) or not np.isfinite(en).all()
            or not 0 < radius_m < np.inf):
        raise ValueError("finite tangent offsets and positive planning radius required")
    axes = enu_axes(center)
    xyz = radius_m*axes[:, 2]+en @ axes[:, :2].T
    return xyz/np.linalg.norm(xyz, axis=-1, keepdims=True)


def regular_grid(center, n, pitch=.6):
    if not isinstance(n, int) or n < 1 or not 0 < pitch < np.inf:
        raise ValueError("invalid grid")
    east = (np.arange(n)-(n-1)/2)*pitch
    return directions(center, np.stack(np.meshgrid(east, -east), axis=-1))


@dataclass(frozen=True)
class Scope:
    """One planned block. The supplied support must include camera and context guards."""
    role: str
    block: str
    box_deg: tuple  # west, east, south, north

    def __post_init__(self):
        if self.role not in ("fit", "synthetic") or not self.block:
            raise ValueError("only fit and synthetic inputs in this version")
        w, e, s, n = self.box_deg
        if not (0 <= w < e < 360 and -90 < s < n < 90):
            raise ValueError("invalid support")
        if self.role == "fit":
            raw = POLICY.read_bytes()
            if hashlib.sha256(raw).hexdigest() != "8fcd42c9a64593e5cadb9e60367faf368f298ed757692df9c8374a265ad581af":
                raise ValueError("review changed development limits")
            fit, = [r for r in json.loads(raw)["regions"] if r["role"] == "development"]
            if not (fit["lon"][0] < w < e < fit["lon"][1] and fit["lat"][0] < s < n < fit["lat"][1]):
                raise ValueError("support outside fit")

    def require(self, unit):
        x, y, z = np.moveaxis(_unit(unit), -1, 0)
        lon = np.degrees(np.arctan2(y, x)) % 360
        lat = np.degrees(np.arctan2(z, np.hypot(x, y)))
        w, e, s, n = self.box_deg
        if not ((lon > w) & (lon < e) & (lat > s) & (lat < n)).all():
            raise ValueError("outside preapproved block")


@dataclass(frozen=True)
class Tile:
    key: str
    scope: Scope
    pair: object
    model: dict
    z_m: object  # None explicitly represents a missing surface with known geometry

    def __post_init__(self):
        m = self.model
        if (not isinstance(self.key, str) or not self.key or m["frame"] != FRAME
                or m["reference_radius_m"] != R0 or not np.isfinite(m["radius_m"])
                or not m["radius_m"] > 0):
            raise ValueError("incompatible model")
        origin, axes = np.asarray(m["origin_m"], float), np.asarray(m["axes"], float)
        if origin.shape != (3,) or axes.shape != (3, 3):
            raise ValueError("invalid origin or axes")
        up = origin/m["radius_m"]
        self.scope.require(up)
        expected = enu_axes(up)*[1., -1., 1.]
        basis = np.asarray(self.pair.basis, float)
        if (not np.allclose(axes, expected, rtol=0, atol=1.e-9) or basis.shape != (2, 2)
                or not np.allclose(basis @ basis.T, np.eye(2), rtol=0, atol=1.e-10)
                or np.linalg.det(basis) < 0 or not np.isfinite(self.pair.shear)):
            raise ValueError("expected ESU columns and proper rectification basis")
        # Enclose the data footprint itself in the declared block. The upstream
        # reader separately owns raw CDR, kernel and interpolation-halo approval.
        corners = np.array(np.meshgrid([-18.9, 18.9], [-18.9, 18.9], [-12., 12.])).reshape(3, -1).T
        p = origin+self.pair.ground(corners) @ axes.T
        self.scope.require(p/np.linalg.norm(p, axis=1, keepdims=True))
        z = (np.full((64, 64), np.nan) if self.z_m is None else
             np.ma.asarray(self.z_m, dtype=float).filled(np.nan).copy())
        if z.shape != (64, 64):
            raise ValueError("expected a 64x64 height surface")
        z.setflags(write=False)
        object.__setattr__(self, "z_m", z)
        object.__setattr__(self, "origin", origin.copy())
        object.__setattr__(self, "axes", axes.copy())


class Mosaic:
    def __init__(self, tiles, expected_keys):
        self.tiles = sorted(tiles, key=lambda tile: tile.key)
        self.keys = tuple(tile.key for tile in self.tiles)
        self.scope = self.tiles[0].scope if self.tiles else None
        if (not self.tiles or len(set(self.keys)) != len(self.keys)
                or self.keys != tuple(sorted(expected_keys))
                or any(t.scope != self.scope for t in self.tiles)):
            raise ValueError("incomplete plan, duplicate keys, or mixed scopes")

    def query(self, directions_me):
        """All returned arrays follow the query shape. owner indexes sorted keys."""
        unit = _unit(directions_me)
        self.scope.require(unit)
        u = unit.reshape(-1, 3)
        n = len(u)
        expected = np.zeros(n, np.int32)
        valid = np.zeros(n, np.int32)
        flags = np.zeros(n, np.uint8)
        owner = np.full(n, -1, np.int32)
        nearest, dist = np.full(n, np.nan), np.full(n, np.inf)
        numerator, total = np.zeros(n), np.zeros(n)
        low, high = np.full(n, np.inf), np.full(n, -np.inf)
        for k, tile in enumerate(self.tiles):
            q0, v, a, uz = ray_pixels(u, tile.origin, tile.axes, tile.pair)
            j = np.flatnonzero(eligible(q0, v))
            if not len(j):
                continue
            expected[j] += 1
            distance = np.round(np.linalg.norm(u[j]-tile.axes[:, 2], axis=1)*R0, 8)
            nearer = distance < dist[j]
            target = j[nearer]
            dist[target] = distance[nearer]
            owner[target] = k
            z, status = intersect(tile.z_m, q0[j], v[j])
            flags[j] |= status
            h = ((a+z)/uz[j])-R0
            nearest[target] = h[nearer]
            good = status == 0
            idx = j[good]
            valid[idx] += 1
            # Pure geometry. Support and weights do not depend on the height residual.
            w = np.prod(np.cos(np.pi*(q0[idx]-31.5)/40.)**2, axis=1)
            numerator[idx] += w*h[good]
            total[idx] += w
            low[idx] = np.minimum(low[idx], h[good])
            high[idx] = np.maximum(high[idx], h[good])
        flags[expected == 0] |= NO_SUPPORT
        spread = np.where(valid > 1, high-low, np.nan)
        flags[spread > 2.] |= GROSS
        ok = ((flags & FATAL) == 0) & (valid == expected) & (total > 0)
        nearest[~ok] = np.nan
        cosine = np.divide(numerator, total, out=np.full(n, np.nan), where=ok)
        result = dict(nearest_m=nearest, cosine_m=cosine, flags=flags, owner=owner, ok=ok,
                      planned=expected, contributors=valid, spread_m=spread)
        return {key: arr.reshape(unit.shape[:-1]) for key, arr in result.items()}


def disk_nodes(radius_m, nr=4, ntheta=128):
    """Uniform tangent disk, area-weighted radial Legendre nodes, angular midpoints."""
    if (not 0 < radius_m < np.inf or not isinstance(nr, int) or nr < 1
            or not isinstance(ntheta, int) or ntheta < 3):
        raise ValueError("invalid disk")
    x, w = np.polynomial.legendre.leggauss(nr)
    r = radius_m*(1+x)/2
    phi = (np.arange(ntheta)+.5)*(2*np.pi/ntheta)
    en = (r[:, None, None]*np.stack([np.cos(phi), np.sin(phi)], axis=1)).reshape(-1, 2)
    area = np.repeat(r*w, ntheta)
    return en, area/area.sum()


def footprint(mosaic, directions_me, weights):
    """Quadrature on the same lunar rays for both methods. No partial rescaling."""
    unit, w = _unit(directions_me), np.asarray(weights, float)
    if (unit.ndim != 2 or w.shape != unit.shape[:-1] or (w <= 0).any() or not np.isfinite(w.sum())):
        raise ValueError("one finite positive area weight per direction required")
    w = w/w.sum()
    res = mosaic.query(unit)
    complete = bool(res["ok"].all())
    out = dict(n=int(w.size), n_valid=int(res["ok"].sum()), complete=complete,
               mass=float(w[res["ok"]].sum()), flags=int(np.bitwise_or.reduce(res["flags"].ravel())))
    for method in ("nearest_m", "cosine_m"):
        out[method] = float(np.sum(res[method]*w)) if complete else None
    return out


def footprints(mosaic, directions_me, weights):
    """One record per disk. Shared (K,) or per-disk (N,K) weights are supported."""
    unit = _unit(directions_me)
    if unit.ndim != 3:
        raise ValueError("expected (N,K,3) directions")
    w = np.asarray(weights, float)
    if w.shape == (unit.shape[1],):
        w = np.broadcast_to(w, unit.shape[:-1])
    if w.shape != unit.shape[:-1]:
        raise ValueError("expected shared or per-disk weights")
    return [footprint(mosaic, u, a) for u, a in zip(unit, w, strict=True)]


def footprint_enu(mosaic, center, en_m, weights, radius_m=PLANE):
    return footprint(mosaic, directions(center, en_m, radius_m), weights)
