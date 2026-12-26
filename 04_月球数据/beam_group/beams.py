"""E008 single-shot predictions on E007 grids. Directions are east/south in metres."""
from itertools import combinations

import numpy as np
from scipy.sparse import csr_matrix

import laser_support as e007
from laser_support import Grid
if hasattr(e007, "__path__"):
    from laser_support.laser_kernels import center_stencil, stencil
else:  # E007 API.md also supports direct module import.
    from laser_support import center_stencil, stencil
from .envelope import Cover
from .overlay import Overlay


def _array(x, name, shape, scalar=False):
    a = np.array(x, dtype=float, copy=True)
    if a.ndim == 0 and scalar:
        a = np.full(shape, a.item())
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite {name} of shape {shape}")
    return a


def _weights(grid, centers, radius, kernel, build):
    n, g = grid.n, grid.step_m
    cx, cy = (n//2+centers/g).T
    idx, vals, ptr = [], [], [0]
    err = 0.
    if kernel == "center":
        cols, weights = center_stencil(n, np.where(build, cx, 0.), np.where(build, cy, 0.))
        return csr_matrix((weights.ravel(), cols.ravel(), np.arange(len(cx)+1)*4),
                          shape=(len(cx), n*n)), err
    for x, y, r, possible in zip(cx, cy, radius, build):
        if possible:
            ix, iy = int(np.floor(x)), int(np.floor(y))
            rows, col, w, error = stencil(r/g, x-ix, y-iy, kernel == "gaussian")
            if min(iy+rows.min(), ix+col.min()) < 0 or max(iy+rows.max(), ix+col.max()) >= n:
                raise ArithmeticError("footprint outside grid")
            idx.extend((iy+rows)*n+ix+col)
            vals.extend(w)
            err = max(err, error)
        ptr.append(len(vals))
    return csr_matrix((vals, idx, ptr), shape=(len(cx), n*n)), err


class BeamPlan:
    """Known relative layout, unknown common translation/rotation and bounded beam errors."""

    def __init__(self, grid: Grid, centers_es_m, diameter_m, *, translation_m=0.,
                 rotation_deg=0., independent_m=0., pivot_es_m=(0., 0.),
                 kernel="disc", pairs=None, divisions=5, overlay=True):
        self.grid = grid
        centers = np.asarray(centers_es_m, float)
        if centers.ndim != 2 or len(centers) < 2:
            raise ValueError("at least two beam centers required")
        m = len(centers)
        self.p = _array(centers, "centers_es_m", (m, 2))
        self.pivot = _array(pivot_es_m, "pivot_es_m", (2,))
        self.arm = self.p-self.pivot
        self.d = _array(diameter_m, "diameter_m", (m,), True)
        self.u = _array(independent_m, "independent_m", (m,), True)
        self.t, self.deg = _array([translation_m, rotation_deg], "pose limits", (2,))
        if (self.d <= 0.).any() or (self.u < 0.).any() or self.t < 0. or not 0. <= self.deg <= 180.:
            raise ValueError("positive diameters, nonnegative margins and angle in [0,180] required")
        if kernel not in ("disc", "center", "gaussian"):
            raise ValueError("kernel must be disc, center or gaussian")
        if not isinstance(divisions, (int, np.integer)) or divisions < 1:
            raise ValueError("positive integer divisions required")
        self.kernel = kernel
        self.r = self.d*dict(disc=.5, gaussian=.75, center=0.)[kernel]
        if pairs is None:
            pairs = list(combinations(range(m), 2))
        ij = np.asarray(pairs)
        if (ij.ndim != 2 or ij.shape[1] != 2 or len(ij) == 0 or ij.dtype.kind not in "iu"
                or (ij < 0).any() or (ij >= m).any() or (ij[:, 0] == ij[:, 1]).any()):
            raise ValueError("pairs must contain distinct valid indices in each row")
        self.ij = ij.astype(int, copy=True)
        i, j = self.ij.T
        self.baseline = np.linalg.norm(self.p[j]-self.p[i], axis=1)
        alpha = np.radians(self.deg)
        extra = self.u+2.*np.linalg.norm(self.arm, axis=1)*np.sin(alpha/2.)
        self.reach = self.r+self.t+extra
        self.tol = 1.e-9*max(1., grid.step_m*np.sqrt(2.))
        self.edge = grid.half_m-abs(self.p).max(axis=1)
        self.build = self.edge > self.reach+self.tol
        if not np.isfinite(self.reach).all():
            raise ValueError("nonfinite reach")
        self.weights, self.mass_error = _weights(grid, self.p, self.r, kernel, self.build)
        self.cover = Cover(grid, self.p, self.arm, self.r, self.t, alpha, self.u,
                           self.ij, divisions, self.build, self.tol)
        self.overlay = (Overlay(grid, self.p, self.r, self.t, extra, self.ij, self.build)
                        if overlay else None)
        for arr in (self.p, self.d, self.u, self.pivot, self.arm, self.reach, self.r,
                    self.ij, self.baseline, self.edge, self.build):
            arr.flags.writeable = False

    def _input(self, height_m, valid):
        h, mask = np.ma.asarray(height_m, dtype=float), np.ma.filled(valid, False)
        if h.shape != (self.grid.n,)*2 or mask.shape != h.shape or mask.dtype.kind != "b":
            raise ValueError("expected matching grid heights and boolean validity")
        good = mask & ~np.ma.getmaskarray(h) & np.isfinite(h.data)
        z = np.where(good, h.data, 0.).ravel()
        if np.any(z <= -self.grid.radius_m):
            raise ValueError("nonpositive radial distance")
        clearance = self.edge.copy()
        if not good.all():
            row, col = np.nonzero(~good)
            bad = (np.column_stack((col, row))-self.grid.n//2)*self.grid.step_m
            dist = np.maximum(abs(bad-self.p[:, None, :])-self.grid.step_m, 0.)
            clearance = np.minimum(clearance, np.hypot(dist[..., 0], dist[..., 1]).min(axis=1))
        return z, good.ravel(), clearance

    def _prediction(self, z, good, clearance, xy, weights, err):
        full = clearance > self.reach+self.tol
        reason = np.where(full, "", np.where(self.build, "missing", "edge"))
        if not good.any():
            reason[:] = "empty"
        i, j = self.ij.T
        values = np.where(full, weights@z, np.nan)
        if not np.isfinite(values[full]).all():
            raise ArithmeticError("nonfinite prediction")
        return dict(ok=bool(full.all()), full=full, reason=reason, kernel=self.kernel,
                    diameter_m=self.d.copy(), centers_es_m=xy.copy(), pairs=self.ij.copy(),
                    value_m=values, delta_m=values[j]-values[i], pair_ok=full[i] & full[j],
                    baseline_m=self.baseline.copy(), in_band=(self.baseline >= 20.) & (self.baseline <= 100.),
                    clearance_m=clearance, required_m=self.reach.copy(), mass_error=err)

    def pose(self, height_m, valid, *, shift_es_m=(0., 0.), angle_deg=0., errors_es_m=None):
        """Evaluate one feasible, shared pose. Do not reselect support after moving."""
        t = _array(shift_es_m, "shift_es_m", (2,))
        u = np.zeros_like(self.p) if errors_es_m is None else _array(errors_es_m, "errors_es_m", self.p.shape)
        if (not np.isfinite(angle_deg) or abs(angle_deg) > self.deg
                or np.linalg.norm(t) > self.t*(1.+1.e-14)
                or (np.linalg.norm(u, axis=1) > self.u*(1.+1.e-14)).any()):
            raise ValueError("pose exceeds allowed motion")
        a = np.radians(angle_deg)
        c, s = np.cos(a), np.sin(a)
        xy = self.p+self.arm@np.array([[c-1., s], [-s, c-1.]])+t+u
        z, good, clearance = self._input(height_m, valid)
        weights, err = _weights(self.grid, xy, self.r, self.kernel, self.build)
        return self._prediction(z, good, clearance, xy, weights, err)

    def apply(self, height_m, valid):
        """Nominal integrated values and continuous outer bounds in metres."""
        z, good, clearance = self._input(height_m, valid)
        out = self._prediction(z, good, clearance, self.p, self.weights, self.mass_error)
        full, pair_ok = out["full"], out["pair_ok"]
        point, separate, shared = self.cover.apply(z, good, full)
        if self.overlay is not None:
            both = self.overlay.apply(z, full)
            shared[:, ::2] = np.maximum(shared[:, ::2], both[:, ::2])
            shared[:, 1::2] = np.minimum(shared[:, 1::2], both[:, 1::2])
        # With no free motion the computed support has a single attainable
        # value. Avoid reporting spatial relief as pose uncertainty.
        if self.t == 0.:
            for bounds, values in ((point, out["value_m"]), (separate, out["delta_m"]),
                                   (shared, out["delta_m"])):
                bounds[:, 2:] = values[:, None]
                if self.deg == 0. and not self.u.any():
                    bounds[:, :2] = values[:, None]
        # Pad each spot before endpoint subtraction. Use the same two-spot
        # padding for the directly bounded difference. No observation enters it.
        pad = 1.e-9*(1.+np.max(abs(z)))*np.array([-1., 1., -1., 1.])
        point += pad
        separate += 2.*pad
        shared += 2.*pad
        point[~full], separate[~pair_ok], shared[~pair_ok] = np.nan, np.nan, np.nan
        for key, bounds, nominal in (("point", point, out["value_m"]),
                                     ("separate", separate, out["delta_m"]),
                                     ("shared", shared, out["delta_m"])):
            if (np.any(nominal[:, None] < bounds[:, ::2])
                    or np.any(nominal[:, None] > bounds[:, 1::2])
                    or not np.isfinite(bounds[np.isfinite(nominal)]).all()):
                raise ArithmeticError(f"{key} envelope misses nominal value")
            out[key+"_m"] = bounds[:, :2]
            out["translation_"+key+"_m"] = bounds[:, 2:]
        return out

    def apply_many(self, heights, masks):
        h, m = np.ma.asarray(heights), np.ma.filled(masks, False)
        if h.ndim != 3 or h.shape[1:] != (self.grid.n,)*2 or m.shape != h.shape or m.dtype.kind != "b":
            raise ValueError("expected B x N x N heights and boolean masks")
        return [self.apply(x, y) for x, y in zip(h, m)]
