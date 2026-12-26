"""Synthetic local terrain, independent of any reconstruction model.

x right, y down in the map, z up, distances in metres. A pixel at signed
view angle a measures u = (x cos a - z sin a)/gsd + (W-1)/2. A flat
photometric impostor is defined by a *fixed* albedo map at the design sun.
No lunar reflectance or calibrated instrument claim is made here.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def grid(n, gsd):
    u = (np.arange(n, dtype=np.float64) - (n - 1) / 2) * gsd
    return np.meshgrid(u, u)


def sun(elevation, azimuth=-27.0):
    e, az = np.deg2rad((elevation, azimuth))
    return np.array([np.cos(e)*np.cos(az), np.cos(e)*np.sin(az), np.sin(e)])


@dataclass
class Patch:
    n: int
    gsd: float
    radius: float
    depth: float
    albedo: np.ndarray
    illumination: np.ndarray
    subpixels: int
    sigma: float
    center: tuple[float, float]

    @classmethod
    def make(cls, cfg, seed: int, diameter: float):
        # Stationary rough markings outside and inside the target. The
        # center is off-grid to prevent special symmetry at pixel centers.
        n = int(cfg["n"])
        rng = np.random.default_rng(seed)
        tex = gaussian_filter(rng.normal(size=(3*n, 3*n)), 0.8, mode="wrap")
        tex /= tex.std()
        albedo = np.clip(0.50 * (1.0 + cfg["texture_sd"] * tex), 0.25, 0.67)
        center = tuple(cfg["gsd_m"] * rng.uniform(-0.65, 0.65, size=2))
        return cls(n, cfg["gsd_m"], diameter/2, cfg["depth_ratio"] * diameter,
                   albedo, sun(cfg["sun_elevation_deg"]), int(cfg["subpixels"]),
                   cfg["detector_sigma_px"], center)

    def relief(self, x, y):
        # A C1 compact bowl and a smooth ejecta rim, not an observed crater.
        dx, dy = x - self.center[0], y - self.center[1]
        q2 = (dx**2+dy**2) / self.radius**2
        r = np.sqrt(q2)
        b = np.maximum(1-q2, 0)
        annulus = 0.09 * np.exp(-0.5*((r-1)/0.14)**2)
        h = self.depth * (annulus - b**2)
        grad = self.depth / self.radius**2 * (
            4*b - (r-1)*annulus/(0.14**2 * np.maximum(r, 1.e-12)))
        return h, grad*dx, grad*dy

    def ground(self, kind="P"):
        x, y = grid(self.n, self.gsd)
        if kind not in ("P", "F", "M"):
            raise ValueError(kind)
        return self.relief(x, y)[0] if kind == "P" else np.zeros_like(x)

    def intersect(self, kind, u, y, angle):
        a = np.deg2rad(angle)
        c, s = math.cos(a), math.sin(a)
        if abs(angle) > 38 or self.depth / self.radius > 0.32:
            raise ValueError("outside the single intersection regime")
        x = u / c
        if kind != "P" or angle == 0:
            return x
        for _ in range(12):
            h, gx, _ = self.relief(x, y)
            residual = x*c - h*s - u
            if np.max(np.abs(residual)) < 1.e-10:
                return x
            if np.min(c - gx*s) < 0.1:
                raise ArithmeticError("fold in local orthographic map")
            x -= residual/(c - gx*s)
        raise ArithmeticError("projection did not converge")

    def _shade(self, x, y, light):
        _, hx, hy = self.relief(x, y)
        return np.maximum(0., light[2] - hx*light[0] - hy*light[1]) / np.sqrt(1+hx**2+hy**2)

    def render(self, kind, angle, light=None):
        if kind not in ("P", "M", "F"):
            raise ValueError(kind)
        light = self.illumination if light is None else np.asarray(light)
        n, k = self.n, self.subpixels
        u, y = grid(n*k, self.gsd/k)
        x = self.intersect(kind, u, y, angle)
        origin = (self.albedo.shape[0]-1)/2
        a = map_coordinates(self.albedo, (y/self.gsd + origin, x/self.gsd + origin),
                            order=1, mode="grid-wrap", prefilter=False)
        if kind == "P":
            radiance = a * self._shade(x, y, light)
        elif kind == "M":
            fixed = a * self._shade(x, y, self.illumination) / self.illumination[2]
            if fixed.max() > 1.0 or fixed.min() < 0:
                raise ValueError("invalid mimic reflectance")
            radiance = fixed*light[2]
        else:
            radiance = a*light[2]
        # Finite pixel integration then an explicitly defined detector blur.
        integrated = radiance.reshape(n, k, n, k).mean(axis=(1, 3))
        return gaussian_filter(integrated, self.sigma, mode="reflect")

    def image_stack(self, kind, angles, *, noise_sd=0., noise_seed=0, light=None):
        frames = np.stack([self.render(kind, a, light) for a in angles])
        if noise_sd:
            frames += np.random.default_rng(noise_seed).normal(0, noise_sd, frames.shape)
        return frames

    def regions(self):
        x, y = grid(self.n, self.gsd)
        r = np.hypot(x-self.center[0], y-self.center[1]) / self.radius
        return (r >= 0.86) & (r <= 1.10), r <= 0.25

    def measure(self, h, minimum=0.75):
        """Median ring elevation minus median floor. Return NaN on sparse support."""
        if h.shape != (self.n, self.n):
            raise ValueError("height grid size")
        vals = []
        for region in self.regions():
            v = h[region & np.isfinite(h)]
            if not v.size or v.size < minimum*int(region.sum()):
                return float("nan")
            vals.append(np.median(v))
        return float(vals[0] - vals[1])
