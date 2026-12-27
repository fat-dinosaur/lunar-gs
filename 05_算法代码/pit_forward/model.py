"""Synthetic profiles and radiometry. No camera, geometry files or inverse solver."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Shape:
    w: float
    cx: float
    cy: float


@dataclass(frozen=True)
class Truth:
    depth: float
    shape: Shape


def _rng(group, stream):
    require(type(group) is int and 0 <= group < 2**32, "expected uint32 group as Python int")
    return np.random.Generator(np.random.PCG64([29, group, stream]))


def truth(group, world):
    require(world in ("P", "M", "F"), "world must be P, M or F")
    x = _rng(group, 0)
    shape = Shape(float(x.uniform(4., 7.)), float(x.uniform(-1., 1.)), float(x.uniform(-1., 1.)))
    return Truth(float(_rng(group, 1).uniform(.8, 2.4)) if world == "P" else 0., shape)


def profile(x, y, depth, shape):
    x, y, depth = np.broadcast_arrays(*(np.asarray(a, float) for a in (x, y, depth)))
    dx, dy = x-shape.cx, y-shape.cy
    s = 1./(shape.w*shape.w)
    z = -depth*np.exp(-.5*s*(dx*dx+dy*dy))
    return z, -z*s*dx, -z*s*dy


def _cosines(zx, zy, sun, view):
    x, y = np.asarray(zx, float), np.asarray(zy, float)
    norm = np.sqrt(1.+x*x+y*y)
    return tuple((v[2]-x*v[0]-y*v[1])/norm for v in (sun, view))


def reflectance(zx, zy, sun, view, law):
    require(law in ("lambert", "ls"), "unknown law")
    i, e = _cosines(zx, zy, sun, view)
    ok = (i > 0.) & (e > 0.)
    if law == "lambert":
        return np.where(ok, i, 0.)
    return np.divide(i, i+e, where=ok, out=np.zeros_like(i))


@lru_cache(maxsize=8)
def spectrum(group):
    rnd = _rng(group, 2)
    # One log-uniform wavelength within each fixed log band, one random direction.
    length = 3.*8.**((np.arange(24)+rnd.random(24))/24.)
    az = rnd.uniform(0., 2*np.pi, 24)
    phase = rnd.uniform(0., 2*np.pi, 24)
    k = 2*np.pi/length
    waves = np.column_stack((k*np.cos(az), k*np.sin(az), phase))
    waves.flags.writeable = False
    return waves


def texture(group, x, y):
    out = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)))
    for kx, ky, phase in spectrum(group):
        out += np.sin(kx*x+ky*y+phase)
    return 1.+(.20/24.)*out


def _material(group, world, x, y, law, a1):
    rho = .4*texture(group, x, y)
    if world == "M":
        p = truth(group, "P")
        _, zx, zy = profile(x, y, p.depth, p.shape)
        sun, view = a1
        rho *= reflectance(zx, zy, sun, view, law)/reflectance(0., 0., sun, view, law)
    require(np.all((rho > 0.) & (rho < 1.)), "invalid albedo, no clipping")
    return rho


def _noise(group, epoch, index, n):
    return _rng(group, 3+2*int(epoch == "B")+index).standard_normal((n, n))
