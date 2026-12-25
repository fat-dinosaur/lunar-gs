"""Continuous chart, reflectance and radiance adapted from lalt_sim at ab3f32c."""
import math
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from next_sim.recipes import CFG, require as check

R = CFG["truth"]["R"]


def world(lon, lat, height=0.):
    a, b = np.deg2rad([lon, lat])
    return (R+height)*np.array([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)])


def esu(point):
    up = point/np.linalg.norm(point)
    east = np.array([-up[1], up[0], 0.])
    east /= np.linalg.norm(east)
    return np.column_stack([east, np.cross(east, up), up])


def scalar(a, b):
    return np.einsum("...j,...j->...", a, b)


class Surface:
    """Coordinates are equirectangular on the reference sphere, z is radial."""

    def relief(self, x, y):
        e, s = self.cfg["grade"]
        tx, ty = np.tanh(x/2000), np.tanh(y/2000)
        h = 2000*(e*tx+s*ty)
        g, f = e*(1-tx*tx), s*(1-ty*ty)
        if self.cfg["bowl"]:
            cx, cy, w, d = self.cfg["bowl"]
            a, b = x-cx, y-cy
            v = d*np.exp(-.5*(a*a+b*b)/w**2)
            h -= v
            g += v*a/w**2
            f += v*b/w**2
        for amp, dx, dy, phase in self.waves:
            t = dx*x+dy*y+phase
            h += amp*np.sin(t)
            u = amp*np.cos(t)
            g += u*dx
            f += u*dy
        return h, g, f

    def height(self, x, y):
        return self.base+(self.relief(x, y)[0]-self.origin)

    def coords(self, x, y):
        return self.lon+np.rad2deg(x/self.scale), self.lat-np.rad2deg(y/R)

    def residual(self, p):
        """F = radius - R - H(lon,lat). Return F and its Cartesian gradient."""
        X, Y, Z = np.moveaxis(p, -1, 0)
        q = np.sqrt(X*X+Y*Y)
        r = np.sqrt(q*q+Z*Z)
        x = self.scale*(np.arctan2(Y, X)-self.lon0)
        y = R*(self.lat0-np.arctan2(Z, q))
        h, gx, gy = self.relief(x, y)
        alpha = gx*self.scale/q
        beta = gy*R/r
        # East = (-Y/q, X/q, 0), South = (XZ/(qr), YZ/(qr), -q/r)
        w = (q-beta*Z)/(q*r)
        grad = np.stack((X*w+alpha*Y/q, Y*w-alpha*X/q, (Z+beta*q)/r), axis=-1)
        return (r-R-self.base)-(h-self.origin), grad, x, y

    def intersect(self, centers, rays):
        """Newton solve on the near side. A bounded shell contains all possible hits."""
        b = scalar(centers, rays)
        r0 = R+self.base
        c = scalar(centers, centers)-r0*r0
        t = -b-np.sqrt(b*b-c)
        check(np.min(t) > 1000, "not an exterior camera")
        for _ in range(7):
            p = centers+t[..., None]*rays
            err, gradient, x, y = self.residual(p)
            slope = scalar(rays, gradient)
            check(np.max(slope) < -.55, "grazing ray")
            residual = float(np.max(np.abs(err)))
            if residual < CFG["checks"]["radial_max_m"]:
                check(np.max(np.abs(x)) < 15000 and np.max(np.abs(y)) < 3000, "outside chart")
                return p, gradient, x, y, residual
            t -= err/slope
        raise ArithmeticError("surface did not converge")

class Albedo:
    """Seeded reflectance field shared by both cameras, unrelated to noise draws."""
    def __init__(self, recipe):
        rng = np.random.default_rng([recipe["seed"], 173])
        self.layers = [(k, w, rng.standard_normal((513, 8193), dtype=np.float32))
                       for k, w in zip((3.7, 8.5, 19., 49.), (.55, .43, .27, .16))]
        self.repeat = recipe["repeat"]
        self.phase = rng.uniform(0, 2*np.pi)

    def __call__(self, x, y):
        contrast = np.zeros_like(x)
        for step, w, grid in self.layers:
            contrast += w*map_coordinates(grid, (y/step+256, x/step+4096), order=3,
                                          mode="grid-wrap", prefilter=False)
        if self.repeat:
            # Near-periodic painted ridges create plausible wrong east disparities.
            t = self.phase+x*(2*np.pi/44.)
            contrast = (.45*contrast + .52*np.sin(t) + .23*np.sin(3*t-.4)
                        + .11*np.cos(2*t+y/8.))
        return .115*(1.+.52*np.tanh(contrast))


def radiance(p, vec, rays, suns, reflectance, surface):
    """Sun and observer cosines for the analytic radial normal."""
    to_sun = suns-p
    to_sun /= np.sqrt(scalar(to_sun, to_sun))[..., None]
    normal = vec/np.sqrt(scalar(vec, vec))[..., None]
    cosine_i, cosine_o = scalar(normal, to_sun), -scalar(normal, rays)
    up = p/np.sqrt(scalar(p, p))[..., None]
    sun_up, camera_up = scalar(to_sun, up), -scalar(rays, up)
    # All patches face the Sun. In the annulus the slope bound is strict enough
    # that the outgoing ray climbs faster than the surface until leaving the shell.
    for u in (sun_up, camera_up):
        lower = float(np.min(u))
        check(lower > 0 and lower > 1.05*surface.lip*np.sqrt(1-lower**2), "shadow possible")
    check(min(cosine_i.min(), cosine_o.min()) > 0, "invalid illumination")
    return reflectance*(.55*cosine_i+.45*2*cosine_i/(cosine_i+cosine_o))
