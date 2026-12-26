"""E003 procedural paired worlds. This module has no reconstruction dependencies.

The reference frame is local, in metres: x right, y down the map, z up.
Angles are degrees. Positive view angles put the observer on the +x side.
The sun's azimuth increases from +x towards +y. Only unshadowed, single-hit
geometries are admitted. See protocols/terrain for bounds and evaluation.
"""
from dataclasses import dataclass
from functools import cached_property
import math
from numbers import Integral, Real

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


DESIGN_SUN_DEG = (52., -27.)  # elevation, azimuth
MAX_SLOPE = 0.87  # global upper bound on ||grad z||, not an empirical maximum


def _integer(value, name, lo=0, hi=2**64 - 1):
    if isinstance(value, bool) or not isinstance(value, Integral) or not lo <= int(value) <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return int(value)


def _number(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, Real) or not lo <= value <= hi:
        raise ValueError(f"{name} must be a finite real in [{lo}, {hi}]")
    return float(value)


def _array(value, name, *, finite=True):
    a = np.asarray(value)
    mixed_bool = isinstance(value, (list, tuple)) and any(
        isinstance(v, (bool, np.bool_)) for v in np.asarray(value, dtype=object).flat)
    if mixed_bool or np.ma.isMaskedArray(value) or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real and unmasked")
    a = np.asarray(a, dtype=np.float64)
    if finite and not np.isfinite(a).all():
        raise ValueError(f"non-finite {name}")
    return a


def _kind(kind):
    if not isinstance(kind, str) or kind not in ("P", "M", "F"):
        raise ValueError("kind must be P, M or F")


def _stream(seed, index):
    # Domain separation also when callers reuse the scene number for noise.
    s = np.random.SeedSequence(int(seed), spawn_key=(index,))
    return np.random.Generator(np.random.PCG64(s))


def _grid(n, spacing):
    axis = (np.arange(n, dtype=np.float64) - (n - 1) / 2) * spacing
    return np.meshgrid(axis, axis)


def _sun(offset):
    elevation, azimuth = np.add(DESIGN_SUN_DEG, offset)
    if not 44 <= elevation <= 90 or abs(offset[1]) > 180:
        raise ValueError("require elevation 44..90 and azimuth offset within +/-180 degrees")
    e, a = np.deg2rad([elevation, azimuth])
    return np.array([math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)])


def _cosine(gx, gy, sun):
    # No ambient floor, shadow clipping or per-view reflectance fitting.
    mu = (sun[2] - sun[0]*gx - sun[1]*gy) / np.sqrt(1 + gx*gx + gy*gy)
    if not np.all(mu > 0):
        raise ArithmeticError("unilluminated point in the shadow-free domain")
    return mu


@dataclass(frozen=True)
class Sensor:
    """Box integration, Gaussian detector blur in pixels, then read noise."""
    subpixels: int = 3
    detector_sigma_px: float = 0.65
    noise_sd: float = 0.015

    def __post_init__(self):
        object.__setattr__(self, "subpixels", _integer(self.subpixels, "subpixels", 1, 12))
        sigma = _number(self.detector_sigma_px, "detector_sigma_px", 0, 3)
        object.__setattr__(self, "detector_sigma_px", sigma)
        object.__setattr__(self, "noise_sd", _number(self.noise_sd, "noise_sd", 0, 1))


class _Background:
    """Finite random waves + compact, disjoint rock profiles on jittered cells."""
    cell = 2.5

    def __init__(self, seed):
        rng = _stream(seed, 0)
        self.exponent = rng.uniform(.70, .95)
        wavelength = np.geomspace(1.6, 26., 10)
        k = 2*np.pi / wavelength
        heading, phase = rng.uniform(0, 2*np.pi, (2, len(k)))
        amplitude = wavelength**self.exponent
        amplitude *= .18 / (k * amplitude).sum()
        self.waves = tuple(zip(k*np.cos(heading), k*np.sin(heading), phase, amplitude))

        rng = _stream(seed, 1)
        self.shift = rng.uniform(0, self.cell, 2)
        # Even the largest rock stays within its own cell. Repeat outside
        # the field of view, so the same continuous terrain covers all rays.
        self.centers = rng.uniform(.8, self.cell - .8, (2, 64, 64))
        self.radii = rng.uniform(.32, .8, (64, 64))
        self.ratios = rng.uniform(.05, .12, (64, 64)) * (rng.random((64, 64)) < .35)

    def __call__(self, x, y):
        ix, fx = np.divmod(x + self.shift[0], self.cell)
        iy, fy = np.divmod(y + self.shift[1], self.cell)
        ij = (iy.astype(int) % 64, ix.astype(int) % 64)
        dx, dy = fx - self.centers[0][ij], fy - self.centers[1][ij]
        radius, ratio = self.radii[ij], self.ratios[ij]
        cap = np.maximum(1 - (dx*dx + dy*dy)/radius**2, 0.)
        h = ratio * radius * cap**3
        slope = -6 * ratio * cap**2 / radius
        gx, gy = slope*dx, slope*dy

        for kx, ky, phase, amplitude in self.waves:
            t = kx*x + ky*y + phase
            h += amplitude * np.cos(t)
            derivative = -amplitude * np.sin(t)
            gx += kx * derivative
            gy += ky * derivative
        return h, gx, gy


def _ramp(t):
    u = np.clip(t, 0., 1.)
    return u*u*(3 - 2*u), 6*u*(1 - u)


class _Crater:
    """Elliptic flat floor, smooth inner wall and directionally degraded rim."""

    def __init__(self, seed, diameter):
        rng = _stream(seed, 2)
        self.center = tuple(map(float, rng.uniform(-1.6, 1.6, 2)))
        self.drop = diameter * rng.uniform(.065, .10)
        self.floor = rng.uniform(.03, .14)
        self.width = rng.uniform(.28, .48)
        self.rim = rng.uniform(.055, .12)
        self.skew = rng.uniform(.30, .60)
        stretch = rng.uniform(1.025, 1.10)
        angle = rng.uniform(0, 2*np.pi)
        c, s = math.cos(angle), math.sin(angle)
        # Linear transformation into unit-rim coordinates, area pi R^2.
        self.axes = 2 / diameter * np.array([[c/stretch, s/stretch],
                                            [-s*stretch, c*stretch]])

    def __call__(self, x, y):
        dx, dy = x - self.center[0], y - self.center[1]
        (px, py), (qx, qy) = self.axes
        p, q = px*dx + py*dy, qx*dx + qy*dy
        r = np.hypot(p, q)
        wall, dw = _ramp((r - self.floor)/(1 - self.floor))
        apron, da = _ramp((r - 1)/self.width)
        rim = self.rim * (1 + self.skew*p)
        z = wall - 1 + rim*wall*(1 - apron)
        dr = dw/(1 - self.floor)*(1 + rim*(1 - apron)) - rim*wall*da/self.width
        k = np.divide(dr, r, out=np.zeros_like(r), where=r > 0)
        dp = k*p + self.rim*self.skew*wall*(1 - apron)
        dq = k*q
        return self.drop*z, self.drop*(dp*px + dq*qx), self.drop*(dp*py + dq*qy)


@dataclass(frozen=True)
class Terrain:
    """Scoring-side world only. Pass a single observed stack to the estimator."""
    seed: int
    diameter_m: float = 8.
    n: int = 64
    gsd: float = .5

    @classmethod
    def make(cls, seed, diameter_m=8., *, n=64, gsd_m=.5):
        return cls(seed, diameter_m, n, gsd_m)

    def __post_init__(self):
        object.__setattr__(self, "seed", _integer(self.seed, "seed"))
        object.__setattr__(self, "n", _integer(self.n, "n", 32, 128))
        object.__setattr__(self, "gsd", _number(self.gsd, "gsd_m", .25, .75))
        diameter = _number(self.diameter_m, "diameter_m", 4., 16.)
        object.__setattr__(self, "diameter_m", diameter)
        if self.diameter_m < 8*self.gsd or (self.n/2 - 8)*self.gsd < 1.6 + 1.1*self.radius:
            raise ValueError("need 8 pixels across and a complete measurement ring inside the margin")

    @cached_property
    def _base(self):
        return _Background(self.seed)

    @cached_property
    def _pit(self):
        return _Crater(self.seed, float(self.diameter_m))

    @cached_property
    def _texture(self):
        rng = _stream(self.seed, 3)
        return tuple(np.tanh(1.6*rng.normal(size=(m, m))) for m in (256, 96))

    @property
    def center(self):
        return self._pit.center

    @property
    def center_rc(self):
        return tuple((self.n - 1)/2 + t/self.gsd for t in reversed(self.center))

    @property
    def radius(self):
        return self.diameter_m / 2

    @property
    def background(self):
        return self._base(*_grid(self.n, self.gsd))[0]

    @property
    def crater(self):
        """Injected height perturbation (m), excluding all background relief."""
        return self._pit(*_grid(self.n, self.gsd))[0]

    def surface(self, kind, x, y):
        """Continuous ground truth (z, dz/dx, dz/dy) at map coordinates in m."""
        _kind(kind)
        x, y = np.broadcast_arrays(_array(x, "x"), _array(y, "y"))
        base = self._base(x, y)
        if kind != "P":
            return base
        return tuple(b + p for b, p in zip(base, self._pit(x, y)))

    def ground(self, kind="P"):
        return self.surface(kind, *_grid(self.n, self.gsd))[0]

    def _rays(self, kind, u, y, angle):
        # Newton iterations, then a globally contractive fixed-point fallback.
        theta = math.radians(_number(angle, "angle", -30., 30.))
        c, s = math.cos(theta), math.sin(theta)
        x = u / c
        for step in range(48):
            h, gx, gy = self.surface(kind, x, y)
            error = x*c - s*h - u
            if np.max(np.abs(error)) <= 1.e-11:
                return x, gx, gy
            if step < 6:
                x = x - error/(c - s*gx)
            else:
                x = (u + s*h)/c
        raise ArithmeticError("orthographic intersection residual exceeds 1e-11 m")

    def intersect(self, kind, u, y, angle):
        """Map x (m) for a ray at detector coordinates u,y (m, zero at center)."""
        u, y = np.broadcast_arrays(_array(u, "u"), _array(y, "y"))
        return self._rays(kind, u, y, angle)[0]

    def _optics(self, kind, x, y, gx, gy, light):
        # Nonnegative cubic B-spline weights form a partition of unity.
        def sample(coeff, spacing):
            uv = (y.ravel()/spacing, x.ravel()/spacing)
            return map_coordinates(coeff, uv, order=3, mode="grid-wrap",
                                   prefilter=False).reshape(x.shape)

        fine, coarse = self._texture
        a = .335 + .105*(.75*sample(fine, .5) + .25*sample(coarse, 1.5))
        mu = _cosine(gx, gy, light)
        if kind == "M":
            design = _sun((0., 0.))
            _, dx, dy = self._pit(x, y)
            target = a * _cosine(gx + dx, gy + dy, design)
            denominator = _cosine(gx, gy, design)
            a = target / denominator
            # Evaluate a*mu in this order so the design sun gives exact
            # equality without letting roundoff encode the P/M label.
            radiance = target * (mu / denominator)
        else:
            radiance = a * mu
        if not np.all((a > 0.) & (a < 1.)):
            raise ArithmeticError("albedo outside (0,1)")
        return a, radiance

    def albedo(self, kind, x, y):
        """Intrinsic albedo at material coordinates, fixed for all illuminations."""
        x, y = np.broadcast_arrays(_array(x, "x"), _array(y, "y"))
        _, gx, gy = self.surface(kind, x, y)
        return self._optics(kind, x, y, gx, gy, _sun((0., 0.)))[0]

    def observe(self, kind, angles_deg, *, sensor=Sensor(), noise_seed=None,
                sun_offsets_deg=None):
        """Return distinct clean and noisy float64 [views, rows, columns] arrays.

        One (delta elevation, delta azimuth) pair per view, or None for static
        light. Noise is indexed by frame order and pixel, shared across kinds
        if noise_seed and shape agree. Only noisy and camera data go to fits.
        """
        _kind(kind)
        if not isinstance(sensor, Sensor):
            raise ValueError("sensor must be a Sensor")
        seed = self.seed if noise_seed is None else _integer(noise_seed, "noise_seed")
        angles = _array(angles_deg, "angles_deg")
        if angles.ndim != 1 or not angles.size or np.max(np.abs(angles)) > 30:
            raise ValueError("angles_deg must be a nonempty vector in [-30,30]")
        shape = (angles.size, 2)
        offsets = np.zeros(shape) if sun_offsets_deg is None else _array(
            sun_offsets_deg, "sun_offsets_deg")
        if offsets.shape != shape:
            raise ValueError("need a pair of sun offsets per frame")
        lights = [_sun(offset) for offset in offsets]

        n, k = self.n, sensor.subpixels
        u, y = _grid(n*k, self.gsd/k)
        clean = np.empty((angles.size, n, n))
        for i, (angle, light) in enumerate(zip(angles, lights)):
            x, gx, gy = self._rays(kind, u, y, angle)
            _, radiance = self._optics(kind, x, y, gx, gy, light)
            pixels = radiance.reshape(n, k, n, k).mean(axis=(1, 3))
            clean[i] = gaussian_filter(pixels, sensor.detector_sigma_px, mode="reflect")
        noise = _stream(seed, 4).normal(0, sensor.noise_sd, clean.shape)
        return clean, np.clip(clean + noise, 0., 1.)

    def regions(self):
        """E001 circular measurement masks, in order rim then floor."""
        x, y = _grid(self.n, self.gsd)
        r = np.hypot(x - self.center[0], y - self.center[1])/self.radius
        return (r >= .86) & (r <= 1.10), r <= .25

    def measure(self, h, minimum=.75):
        """Signed rim-to-floor contrast in metres. Missing support returns NaN."""
        _number(minimum, "minimum", 0., 1.)
        h = _array(h, "height", finite=False)
        if h.shape != (self.n, self.n):
            raise ValueError("expected one map grid")
        medians = []
        for mask in self.regions():
            values = h[mask & np.isfinite(h)]
            if not values.size or values.size < minimum * mask.sum():
                return float("nan")
            medians.append(np.median(values))
        return float(medians[0] - medians[1])
