"""E007. Radial heights over a regular east/south equirectangular grid."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

if __package__:
    from .laser_kernels import Extrema, center_stencil, stencil
else:
    from laser_kernels import Extrema, center_stencil, stencil


@dataclass(frozen=True)
class Grid:
    n: int
    lon_deg: float
    lat_deg: float
    step_m: float = 2.
    radius_m: float = 1737400.

    def __post_init__(self):
        if not isinstance(self.n, (int, np.integer)) or self.n < 3 or self.n % 2 == 0:
            raise ValueError("n must be odd and >=3")
        if not np.isfinite([self.lon_deg, self.lat_deg, self.step_m, self.radius_m]).all():
            raise ValueError("nonfinite grid parameters")
        if self.step_m <= 0 or self.radius_m <= 0:
            raise ValueError("grid scale and radius must be positive")
        angle = self.half_m/self.radius_m
        if abs(self.lat_deg)+np.degrees(angle) >= 90. or angle >= np.pi*self.cos0:
            raise ValueError("grid reaches pole or wraps longitude")

    @property
    def cos0(self):
        return np.cos(np.radians(self.lat_deg))

    @property
    def half_m(self):
        return (self.n//2)*self.step_m

    def es(self):
        axis = (np.arange(self.n)-self.n//2)*self.step_m
        return np.meshgrid(axis, axis)

    def lonlat(self):
        e, s = self.es()
        return ((self.lon_deg+np.degrees(e/(self.radius_m*self.cos0))) % 360.,
                self.lat_deg-np.degrees(s/self.radius_m))

    def to_es(self, lon_deg, lat_deg):
        delta = (np.asarray(lon_deg)-self.lon_deg+180.) % 360.-180.
        return (np.radians(delta)*(self.radius_m*self.cos0),
                np.radians(self.lat_deg-np.asarray(lat_deg))*self.radius_m)


def eight_offsets(distance_m=50., rotation_deg=0.):
    """Positive angles turn east towards south. Offset length is Euclidean."""
    if not np.isfinite([distance_m, rotation_deg]).all() or distance_m < 0.:
        raise ValueError("invalid offsets")
    theta = np.radians(rotation_deg % 360.+45.*np.arange(8))
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    unit[np.abs(unit) < 1.e-15] = 0.
    return distance_m*unit


def _plane(z, good, design):
    """OLS on all valid nodes, independent of footprint selection."""
    m = int(good.sum())
    result = dict(ok=False, count=m, intercept_m=np.nan, slope_e=np.nan, slope_s=np.nan,
                  amplitude_m=np.nan, ptp_m=np.nan, rms_m=np.nan, p95_minus_p05_m=np.nan)
    if m < 3:
        return result, None
    a, b = (design, z) if m == z.size else (design[good], z[good])
    coeff, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != 3:
        return result, None
    residual = b-a@coeff
    span = float(np.ptp(residual))
    q05, q95 = np.percentile(residual, (5., 95.))
    result.update(ok=True, intercept_m=float(coeff[0]), slope_e=float(coeff[1]),
                  slope_s=float(coeff[2]), amplitude_m=span/2., ptp_m=span,
                  rms_m=float(np.sqrt(np.mean(residual**2))), p95_minus_p05_m=float(q95-q05))
    return result, z-design@coeff


class Plan:
    """Precompute continuous footprint integrations and extrema, independent of heights."""

    def __init__(self, grid, diameter_m=(40., 30., 50.), *, offsets_es_m=None,
                 guard_m=50., sigma_mode="moment"):
        self.grid = grid
        d = np.atleast_1d(np.array(diameter_m, dtype=float, copy=True))
        if d.ndim != 1 or not d.size or not np.isfinite(d).all() or (d <= 0.).any():
            raise ValueError("diameter_m must be positive, scalar or 1D")
        if not np.isfinite(guard_m) or guard_m < 0. or sigma_mode not in ("moment", "fwhm"):
            raise ValueError("invalid guard_m or sigma_mode")
        shifts = eight_offsets() if offsets_es_m is None else np.asarray(offsets_es_m, float)
        if shifts.shape == (0,):
            shifts = np.empty((0, 2))
        if shifts.ndim != 2 or shifts.shape[1] != 2 or not np.isfinite(shifts).all():
            raise ValueError("offsets_es_m must be finite (K-1, 2)")
        xy = np.vstack(([0., 0.], shifts))
        self.guard = max(float(guard_m), float(np.hypot(*xy.T).max()))
        self.mode = sigma_mode
        self.sigma = d/(4. if sigma_mode == "moment" else np.sqrt(8.*np.log(2.)))
        self.radii = np.column_stack((.5*d, 3.*self.sigma))
        self.envelope = self.radii+self.guard
        if not np.isfinite(self.envelope).all() or (self.radii <= 0).any():
            raise ValueError("unrepresentable footprint")
        self.d, self.xy = d, xy
        self.tol = 1.e-9*max(1., grid.step_m*np.sqrt(2.))
        self.edge = grid.half_m-np.abs(xy).max(axis=1)
        self.build = self.envelope[:, 1]+self.tol < grid.half_m
        self.design = np.column_stack([np.ones(grid.n**2), *(a.ravel() for a in grid.es())])
        self._compile()
        for a in (self.xy, self.d, self.sigma, self.radii, self.envelope, self.build):
            a.flags.writeable = False

    def _compile(self):
        g, n, mid = self.grid.step_m, self.grid.n, self.grid.n//2
        x, y = (mid+np.clip(self.xy, -self.grid.half_m, self.grid.half_m)/g).T
        self.center_idx, self.center_w = center_stencil(n, x, y)
        circles, values, cols, indptr = [], [], [], [0]
        self.max_mass_error = 0.
        for radii in self.radii[self.build]:
            for j, radius in enumerate(radii/g):
                for cx, cy in zip(x, y):
                    circles.append((cx, cy, radius))
                    ix, iy = int(np.floor(cx)), int(np.floor(cy))
                    rows, col, w, err = stencil(radius, cx-ix, cy-iy, bool(j))
                    self.max_mass_error = max(self.max_mass_error, err)
                    values.append(w)
                    cols.append((iy+rows)*n+ix+col)
                    indptr.append(indptr[-1]+len(w))
        self.local = Extrema(n, circles)
        self.weights = None
        if circles:
            self.weights = csr_matrix((np.concatenate(values), np.concatenate(cols), indptr),
                                      shape=(len(circles), n*n))
        env = [(mid, mid, r/g) for r in self.envelope[self.build].ravel()]
        self.guarded = Extrema(n, env)
        self.shifted = Extrema(n, [(mid, mid, self.guard/g)] if env and self.guard else [])

    def _clearance(self, good):
        # One missing node removes the four adjacent closed cells. Intersect the
        # valid interior with the open square between the outermost grid nodes.
        if good.all():
            return self.edge.copy()
        bad = self.design[~good, 1:]
        delta = np.maximum(np.abs(bad[None, :, :]-self.xy[:, None, :])-self.grid.step_m, 0.)
        return np.minimum(self.edge, np.hypot(delta[..., 0], delta[..., 1]).min(axis=1))

    def apply(self, height_m, valid):
        """Missing support invalidates all predictions for the affected diameter."""
        h, mask = np.ma.asarray(height_m, dtype=float), np.ma.filled(valid, False)
        if h.shape != (self.grid.n, self.grid.n) or mask.shape != h.shape or mask.dtype.kind != 'b':
            raise ValueError("expected grid-shaped heights and boolean valid")
        good = (mask & np.isfinite(h.data) & ~np.ma.getmaskarray(h)).ravel()
        z = np.where(good, h.data.ravel(), 0.)
        if np.any(z <= -self.grid.radius_m):
            raise ValueError("nonpositive radial distance")
        clearance = self._clearance(good)
        full = clearance[None, None, :] > self.radii[:, :, None]+self.tol
        guarded = clearance[0] > self.envelope+self.tol
        ok = self.build & guarded.all(axis=1) & full.all(axis=(1, 2))
        reason = np.where(ok, "", np.where(self.build, "missing", "edge"))
        if not good.any():
            reason[:] = "empty"
        plane, residual = _plane(z, good, self.design)
        shape = (len(ok), len(self.xy))
        result = dict(diameter_m=self.d.copy(), offsets_es_m=self.xy.copy(),
                      sigma_mode=self.mode, sigma_m=self.sigma.copy(),
                      effective_guard_m=self.guard, support_radius_m=self.envelope[:, 1].copy(),
                      clearance_m=clearance, center_full=np.broadcast_to(clearance > self.tol, shape).copy(),
                      disc_full=full[:, 0], gaussian_full=full[:, 1],
                      guarded_disc_full=guarded[:, 0], guarded_gaussian_full=guarded[:, 1],
                      ok=ok, reason=reason, plane=plane, center_m=np.full(shape, np.nan),
                      shifted_center_min_m=np.full(len(ok), np.nan),
                      shifted_center_max_m=np.full(len(ok), np.nan))
        names = ("disc", "gaussian")
        for name in names:
            for suffix in ("_m", "_min_m", "_max_m", "_residual_amplitude_m"):
                result[name+suffix] = np.full(shape, np.nan)
            for suffix in ("_min_m", "_max_m"):
                result["guarded_"+name+suffix] = np.full(len(ok), np.nan)
        if not ok.any():
            return result
        centers = (z[self.center_idx]*self.center_w).sum(axis=1)
        result["center_m"][ok] = centers
        if self.guard:
            lower, upper = self.shifted.apply(z)
            result["shifted_center_min_m"][ok] = lower[0]
            result["shifted_center_max_m"][ok] = upper[0]
        else:
            result["shifted_center_min_m"][ok] = result["shifted_center_max_m"][ok] = centers[0]
        k = shape[1]
        keep = ok[self.build]

        def local(values):
            return values.reshape(-1, 2, k)[keep]

        means = local(self.weights@z)
        lo, hi = map(local, self.local.apply(z))
        if np.any((means < lo-1.e-8) | (means > hi+1.e-8) | ~np.isfinite(means)):
            raise ArithmeticError("mean outside P1 range")
        outer_lo, outer_hi = (v.reshape(-1, 2)[keep] for v in self.guarded.apply(z))
        if residual is not None:
            rmin, rmax = self.local.apply(residual)
            amplitude = local(.5*(rmax-rmin))
        for j, name in enumerate(names):
            result[name+"_m"][ok] = means[:, j]
            result[name+"_min_m"][ok] = lo[:, j]
            result[name+"_max_m"][ok] = hi[:, j]
            result["guarded_"+name+"_min_m"][ok] = outer_lo[:, j]
            result["guarded_"+name+"_max_m"][ok] = outer_hi[:, j]
            if residual is not None:
                result[name+"_residual_amplitude_m"][ok] = amplitude[:, j]
        return result

    def apply_many(self, height_m, valid):
        h, mask = np.ma.asarray(height_m), np.ma.filled(valid, False)
        if h.ndim != 3 or h.shape[1:] != (self.grid.n,)*2 or mask.shape != h.shape or mask.dtype.kind != "b":
            raise ValueError("expected B x N x N heights and boolean valid")
        return [self.apply(a, b) for a, b in zip(h, mask)]


def score_many(grid, height_m, valid, diameter_m, *, offsets_es_m=None,
               guard_m=50., sigma_mode="moment"):
    """Pair B grids with B continuous diameters, sharing exact repeats only.

    Results stay in input order with D=1. No B-by-B cross product or rounding.
    Grids must share N and step. Longitude and latitude do not affect chart weights.
    """
    h, mask = np.ma.asarray(height_m), np.ma.filled(valid, False)
    d = np.asarray(diameter_m, dtype=float)
    if h.ndim != 3 or h.shape[1:] != (grid.n,)*2 or mask.shape != h.shape or mask.dtype.kind != "b":
        raise ValueError("expected B x N x N heights and boolean valid")
    if d.shape != (len(h),) or not np.isfinite(d).all() or np.any(d <= 0.):
        raise ValueError("one positive diameter per height grid required")
    groups = {}
    for i, diameter in enumerate(d):
        groups.setdefault(diameter, []).append(i)
    results = [None]*len(h)
    for diameter, rows in groups.items():
        plan = Plan(grid, diameter, offsets_es_m=offsets_es_m, guard_m=guard_m, sigma_mode=sigma_mode)
        for i in rows:
            results[i] = plan.apply(h[i], mask[i])
    return results
