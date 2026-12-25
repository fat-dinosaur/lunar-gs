"""Affine pushbroom patches -> oblique orthographic images with parallel rows.

Input ground coordinates E,S,U are in metres. CDR pixel centres start at 0.
Nothing in the rectification depends on measured terrain heights.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass(frozen=True)
class Pair:
    b: np.ndarray                # [2,2]
    A: np.ndarray                # [2,2,3]
    basis: np.ndarray            # rows e and f
    angles_deg: np.ndarray
    shear: float

    @classmethod
    def from_cameras(cls, b, A):
        b, a = np.asarray(b, float), np.asarray(A, float)
        if b.shape != (2, 2) or a.shape != (2, 2, 3) or not (
                np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("two finite affine cameras required")
        B = a[:, :, :2]
        if np.any(np.linalg.cond(B) > 1.e6):
            raise ValueError("unstable intersection with the tangent plane")
        k = np.linalg.solve(B, a[:, :, 2:])[:, :, 0]
        diff = k[1] - k[0]
        baseline = np.linalg.norm(diff)
        if baseline < 1.e-6:
            raise ValueError("height is unobservable for parallel rays")
        e = diff/baseline
        f = np.array([-e[1], e[0]])
        angles = -np.degrees(np.arctan(k @ e))
        s = float(np.mean(k @ f))
        return cls(b, a, np.stack((e, f)), angles, s)

    @property
    def cosine(self):
        return np.cos(np.deg2rad(self.angles_deg))

    def local(self, esu):
        """East, south, up -> x, sheared y, up. y' = f dot (E,S) + s U."""
        esu = np.asarray(esu, float)
        xy = esu[..., :2] @ self.basis.T
        xy[..., 1] += self.shear*esu[..., 2]
        return np.concatenate((xy, esu[..., 2:]), axis=-1)

    def ground(self, xyz):
        xyz = np.asarray(xyz, float)
        xy = xyz[..., :2].copy()
        xy[..., 1] -= self.shear*xyz[..., 2]
        return np.concatenate((xy @ self.basis, xyz[..., 2:]), axis=-1)

    def uv(self, xyz, i, n, gsd):
        """Orthographic sample and line of rectified-frame ground point."""
        x, y, z = np.moveaxis(np.asarray(xyz, float), -1, 0)
        a = np.deg2rad(self.angles_deg[i])
        return np.stack((x*np.cos(a) - z*np.sin(a), y), axis=-1)/gsd+(n-1)/2

    def native(self, uv, i, n, gsd):
        """Rectified pixels to native CDR pixel centres. Homography is affine."""
        xy = (np.asarray(uv, float)-(n-1)/2)*[gsd/self.cosine[i], gsd]
        return self.b[i] + (xy @ self.basis) @ self.A[i, :, :2].T

    def ortho_patch(self, strip, first_line, i, n, gsd):
        """Spline prefilter uses only finite interior plus an 18 px halo."""
        uv = np.indices((n, n), dtype=float)[::-1].transpose(1, 2, 0)
        sl = self.native(uv, i, n, gsd)-[0, first_line]
        lo = np.floor(sl.min((0, 1))).astype(int)-18
        hi = np.ceil(sl.max((0, 1))).astype(int)+19
        if (lo < 0).any() or (hi > np.shape(strip)[::-1]).any():
            raise ValueError("strip does not contain requested patch and halo")
        support = np.asarray(strip[lo[1]:hi[1], lo[0]:hi[0]], float)
        if not np.isfinite(support).all():
            raise ValueError("bad pixels in spline support")
        cr = (sl-lo).transpose(2, 0, 1)[::-1]
        return map_coordinates(support, cr, order=3, mode="mirror")

    def check(self, n, gsd, limit):
        """Eight local prism vertices. Both coordinate chains are affine."""
        x = gsd*(n-1)/2
        corners = np.array([[i*x, j*x, k*limit] for i in (-1, 1)
                            for j in (-1, 1) for k in (-1, 1)])
        esu = self.ground(corners)
        max_err, radius = 0., float(np.linalg.norm(esu[:, :2], axis=1).max())
        for i in (0, 1):
            sl = self.native(self.uv(corners, i, n, gsd), i, n, gsd)
            direct = self.b[i]+esu@self.A[i].T
            max_err = max(max_err, float(np.abs(sl-direct).max()))
            radius = max(radius, np.hypot(x/self.cosine[i], x))
        if max_err > 1.e-8:
            raise ValueError("rectification identity failed")
        return dict(roundtrip_px=max_err, radius_m=float(radius),
                    basis=self.basis.tolist(), shear=self.shear,
                    angles_deg=self.angles_deg.tolist())


def radiometry(image, percentiles, limits):
    image = np.asarray(image, float)
    lo, hi = np.percentile(image, percentiles)
    if not (np.isfinite(lo+hi) and hi > lo and 0 < limits[0] < limits[1] < 1):
        raise ValueError("degenerate histogram or invalid interval")
    data = (image-lo)/(hi-lo)*(limits[1]-limits[0])+limits[0]
    return (np.clip(data, 0, 1).astype(np.float32),
            dict(low_iof=float(lo), high_iof=float(hi),
                 fraction_clipped=float(((data < 0) | (data > 1)).mean())))


def sample(z, xy):
    """Bilinear surface samples, conservatively requiring all four corners."""
    u, v = np.moveaxis(np.asarray(xy, float), -1, 0)
    inside = (u >= 0) & (v >= 0) & (u < z.shape[1]-1) & (v < z.shape[0]-1)
    x, y = (np.floor(np.where(inside, k, 0)).astype(int) for k in (u, v))
    corners = np.stack([z[y, x], z[y, x+1], z[y+1, x], z[y+1, x+1]]).astype(float)
    ok = inside & np.isfinite(corners).all(axis=0)
    a, b = u-x, v-y
    q = (corners[0]*(1-a)+corners[1]*a)*(1-b) + (corners[2]*(1-a)+corners[3]*a)*b
    return np.where(ok, q, np.nan)


def surface_radius(pair, h, directions, origin, axes, gsd, margin, limit):
    """Intersect rays of prescribed lon/lat with the *predicted* surface.

    directions is a unit selenocentric ray (N,3). For radial coordinate t,
    dot(t*direction-origin, up) = z. The fixed point updates z from h.
    No reference elevation is required, even as an initial approximation.
    """
    axes, origin = np.asarray(axes, float), np.asarray(origin, float)
    u = np.asarray(directions, float) @ axes
    a = origin @ axes
    if (u.ndim != 2 or u.shape[1] != 3 or not np.isfinite(u).all()
            or not np.allclose(np.linalg.norm(u, axis=1), 1, rtol=0, atol=1.e-10)
            or np.any(u[:, 2] < .999) or h.ndim != 2 or h.shape[0] != h.shape[1]):
        raise ValueError("local unit rays and square height map required")

    def coords(z):
        esu = u*((a[2]+z)/u[:, 2])[:, None]-a
        return pair.local(esu)[:, :2]/gsd+(h.shape[0]-1)/2

    initial = coords(0.)
    target = np.all((initial >= margin) & (initial <= h.shape[0]-1-margin), axis=1)
    z = np.zeros(len(initial))
    valid = target.copy()
    for _ in range(12):
        xy = coords(z)
        nxt = sample(h, xy)
        valid &= np.isfinite(nxt) & (np.abs(nxt) <= limit)
        change = np.abs(nxt-z)
        z = np.where(valid, nxt, 0.)
    valid &= (change < 1.e-7) & np.all((xy >= margin) & (xy <= h.shape[0]-1-margin), axis=1)
    return target, np.where(valid, (a[2]+z)/u[:, 2], np.nan)
