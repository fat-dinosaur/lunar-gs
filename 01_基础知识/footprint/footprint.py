"""A11-H1 radial footprint operators. Metres throughout, arrays indexed [row, column].

No I/O, observation data, fitting or worker pools. See README for geometry and bounds.
"""
import math

import numpy as np
from scipy.special import erf


def _vec(x, n, name):
    v = np.asarray(x, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(name)
    return v


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def _length(a):
    return np.hypot(a[..., 0], a[..., 1])


def _edges(p):
    return np.roll(p, -1, axis=1)


def _distance(a, b):
    d = b-a
    t = np.clip(-_dot(a, d)/_dot(d, d), 0., 1.)
    return _length(a+t[..., None]*d)


def major_diameter_m(range_m, full_angle_rad, incidence_cos):
    """Frozen small-angle convention. Incidence relative to the local radial normal."""
    length, angle, c = _vec([range_m, full_angle_rad, incidence_cos], 3, "diameter parameters")
    if not (length > 0 and 0 < angle < 1 and 0 < c <= 1):
        raise ValueError("invalid range, full angle or incidence cosine")
    return float(length*angle/c)


class FootprintGrid:
    """A fixed triangulation of chart positions and radial heights.

    q = origin + step @ [col,row] = horizontal + shear * local_up.
    step may be a pair of signed spacings or a 2x2 matrix. Axes ENU or ESU.
    height_kind='up' gives local vertical displacement from anchor_xyz_m.
    height_kind='radial' gives radius minus datum_m, at the same grid nodes.
    projection='radial' uses rays on the anchor tangent plane; 'ortho' uses horizontal.
    """

    def __init__(self, z, *, anchor_xyz_m, origin_xy_m, step_xy_m, axes="ENU",
                 valid=None, shear_xy=(0., 0.), height_kind="up", datum_m=1737400.,
                 projection="radial"):
        z = np.asarray(z, dtype=float)
        if z.ndim != 2 or min(z.shape) < 2:
            raise ValueError("grid must be at least 2x2")
        if axes not in ("ENU", "ESU") or projection not in ("radial", "ortho"):
            raise ValueError("axes or projection")
        self.axes, self.projection = axes, projection
        self.datum = float(datum_m)
        anchor = _vec(anchor_xyz_m, 3, "anchor_xyz_m")
        self.radius = R = math.hypot(*anchor)
        if not (0 < R < math.inf and 0 < self.datum < math.inf):
            raise ValueError("datum and anchor radii must be positive")
        self.up = anchor/R
        az = math.hypot(*anchor[:2])
        if az <= 1.e-12*R:
            raise ValueError("undefined east at pole")
        self.east = np.array([-anchor[1], anchor[0], 0.])/az
        self.second = np.cross(self.up, self.east)*(1 if axes == "ENU" else -1)

        step = np.asarray(step_xy_m, dtype=float)
        if step.shape == (2,):
            step = np.diag(step)
        if step.shape != (2, 2) or not np.isfinite(step).all():
            raise ValueError("step_xy_m")
        det = float(_cross(step[0], step[1]))
        if abs(det) <= 1.e-10*np.max(abs(step))**2:
            raise ValueError("singular grid")
        self.flip = det < 0.
        sx, sy = _vec(shear_xy, 2, "shear_xy")
        x0, y0 = _vec(origin_xy_m, 2, "origin_xy_m")
        good = np.isfinite(z)
        if valid is not None:
            mask = np.asarray(valid)
            if mask.shape != z.shape or mask.dtype.kind != "b":
                raise ValueError("valid must be a boolean node mask matching z")
            good &= mask
        r, c = np.ogrid[:z.shape[0], :z.shape[1]]
        qx = x0 + step[0, 0]*c + step[0, 1]*r
        qy = y0 + step[1, 0]*c + step[1, 1]*r
        vals = np.where(good, z, 0.)
        if height_kind == "up":
            u = vals
        elif height_kind == "radial":
            rho = self.datum+vals
            # Near-surface branch of |anchor + q + u*(-shear,1)| = rho.
            B = R-sx*qx-sy*qy
            C = qx*qx+qy*qy+(R-rho)*(R+rho)
            delta = B*B-(1+sx*sx+sy*sy)*C
            if np.any(good & ((delta <= 0) | (B <= 0) | (rho <= 0))):
                raise ValueError("invalid radial/shear branch")
            u = -C/np.where(good, B+np.sqrt(np.maximum(0., delta)), 1.)
        else:
            raise ValueError("height_kind")
        if np.any(good & (R+u <= 0)):
            raise ValueError("grid crosses the anchor horizon")
        x, y = qx-sx*u, qy-sy*u
        h = (np.hypot(np.hypot(x, y), R+u)-self.datum if height_kind == "up" else vals)
        if projection == "radial":
            scale = R/np.where(good, R+u, R)
            x, y = x*scale, y*scale
        self.p = p = np.stack((x, y), axis=2)
        self.h = h
        if not np.isfinite(p[good]).all() or not np.isfinite(h[good]).all():
            raise ValueError("nonfinite geometry")
        self.cells = cells = good[:-1, :-1] & good[:-1, 1:] & good[1:, 1:] & good[1:, :-1]
        # Four valid corners required. Do not bridge holes. Upper-left to lower-right diagonal.
        a, b, d = [t-p[:-1, :-1] for t in (p[:-1, 1:], p[1:, 1:], p[1:, :-1])]
        self.fold = bool(np.any(cells & ((_cross(a, b)/det <= 1.e-10) |
                                         (_cross(b, d)/det <= 1.e-10))))
        self.reach = max(float(_length(t)[cells].max(initial=0.)) for t in (a, b, d))
        self.tol = 1.e-9*max(1., self.reach)
        # Directed boundary of all valid cells, including inner holes.
        pad = np.pad(cells, 1)
        boundary = []
        for neighbor, dr, dc, er, ec in [
                (pad[:-2, 1:-1], 0, 0, 0, 1), (pad[1:-1, 2:], 0, 1, 1, 1),
                (pad[2:, 1:-1], 1, 1, 1, 0), (pad[1:-1, :-2], 1, 0, 0, 0)]:
            i, j = np.nonzero(cells & ~neighbor)
            boundary.append(np.stack((p[i+dr, j+dc], p[i+er, j+ec]), axis=1))
        self.boundary = np.concatenate(boundary, axis=0)
        if self.flip:
            self.boundary = self.boundary[:, ::-1]

    def xy_from_direction(self, direction_xyz):
        """Gnomonic coordinates. The magnitude of direction_xyz is immaterial."""
        if self.projection != "radial":
            raise ValueError("a direction alone cannot determine an orthographic point")
        v = _vec(direction_xyz, 3, "direction_xyz")
        k = float(v @ self.up)
        if k <= 0:
            raise ValueError("direction beyond horizon")
        return tuple(float(self.radius*(v @ e)/k) for e in (self.east, self.second))

    def _coverage(self, center, radius):
        if self.fold:
            return "fold_or_degenerate"
        if not len(self.boundary):
            return "empty"
        a, b = (self.boundary-center).transpose(1, 0, 2)
        if np.any(_distance(a, b) <= radius+self.tol):
            return "boundary_or_missing"
        side = _cross(a, b)
        winding = (np.count_nonzero((a[:, 1] <= 0) & (b[:, 1] > 0) & (side > 0))
                   - np.count_nonzero((b[:, 1] <= 0) & (a[:, 1] > 0) & (side < 0)))
        return "" if winding == 1 else "outside_or_multiple"

    def _mesh(self, center, radius):
        # Bound the triangle search using maximum displacement from each first corner.
        sel = np.all(abs(self.p[:-1, :-1]-center) <= radius+self.reach+self.tol, axis=2)
        i, j = np.nonzero(self.cells & sel)
        dy = np.array([0, 0, 1, 0, 1, 1])
        dx = np.array([0, 1, 1, 0, 1, 0])
        ii, jj = i[:, None]+dy, j[:, None]+dx
        p = self.p[ii, jj].reshape(-1, 3, 2)-center
        h = self.h[ii, jj].reshape(-1, 3)
        if self.flip:
            p, h = p[:, ::-1], h[:, ::-1]
        return _Mesh(p, h, self.tol)


class _Mesh:
    def __init__(self, p, h, tol):
        self.p, self.h, self.tol = p, h, tol
        a, b = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
        det = _cross(a, b)
        f, g = h[:, 1]-h[:, 0], h[:, 2]-h[:, 0]
        self.grad = np.column_stack((b[:, 1]*f-a[:, 1]*g, a[:, 0]*g-b[:, 0]*f))/det[:, None]
        self.intercept = h[:, 0]-_dot(self.grad, p[:, 0])

    def translated(self, xy):
        other = object.__new__(_Mesh)
        other.p, other.h, other.tol = self.p-xy, self.h, self.tol
        other.grad = self.grad
        other.intercept = self.intercept+_dot(self.grad, xy)
        return other

    def center(self):
        d = _edges(self.p)-self.p
        side = _cross(self.p, d)/_length(d)
        i = np.argmax(side.min(axis=1))
        if side[i].min() < -self.tol:
            raise ArithmeticError("center gap")
        return float(self.intercept[i])

    def intersecting(self, r):
        q = _edges(self.p)
        inside = np.all(_cross(self.p, q) >= 0, axis=1)
        mask = inside | (_distance(self.p, q).min(axis=1) <= r+self.tol)
        return self.p[mask], self.grad[mask], self.intercept[mask]


def _segments(p, r):
    """Three oriented edges per triangle. Clip each line to the closed disk."""
    q = _edges(p)
    d = q-p
    dd = _dot(d, d)
    mid = -_dot(p, d)/dd
    gap = r*r-_cross(p, d)**2/dd
    half = np.sqrt(np.maximum(0., gap)/dd)
    t = np.where(gap >= 0, np.clip(mid-half, 0., 1.), 0.)
    u = np.where(gap >= 0, np.clip(mid+half, 0., 1.), 0.)
    a = np.where((t == 1)[..., None], q, p+t[..., None]*d)
    b = np.where((u == 1)[..., None], q, p+u[..., None]*d)
    return q, a, b, t, u


def _extrema(mesh, radius):
    """Exact candidate extrema of continuous radial P1 heights in the closed disk."""
    p, g, c = mesh.intersecting(radius)
    q, a, b, t, u = _segments(p, radius)
    L = _length(g)
    maximum = float(L.max())
    minimum = math.inf
    peak = -math.inf
    # In chord interiors, extrema occur at endpoints. Include every vertex in the disk.
    for pts, take in [(p, _length(p) <= radius+mesh.tol), (a, u > t), (b, u > t)]:
        vals = (c[:, None]+_dot(g[:, None, :], pts))[take]
        minimum = min(minimum, float(vals.min(initial=math.inf)))
        peak = max(peak, float(vals.max(initial=-math.inf)))
    # Interior extrema on the circular arc.
    direction = g/np.where(L > 0, L, 1.)[:, None]
    d = q-p
    for sign in (-1, 1):
        tangent = sign*radius*direction
        ok = np.all(_cross(d, tangent[:, None, :]-p) >= -mesh.tol*_length(d), axis=1)
        vals = (c + sign*radius*L)[ok]
        minimum = min(minimum, float(vals.min(initial=math.inf)))
        peak = max(peak, float(vals.max(initial=-math.inf)))
    if not (math.isfinite(minimum) and math.isfinite(peak) and minimum <= peak):
        raise ArithmeticError("extrema")
    # Outward numerical allowance. No claim of interval arithmetic.
    eps = mesh.tol*(1.+maximum)
    span = float(_length(d).max())
    return [minimum-eps, peak+eps], maximum, span


def _radial_factors(q):
    """Integrals from 0 to 1 of s exp(-q s²) and s² exp(-q s²)."""
    z = np.maximum(q, 1.e-3)
    root = np.sqrt(z)
    f0 = np.where(q < 1.e-3, .5+q*(-.25+q*(1/12+q*(-1/48+q/240))), -.5*np.expm1(-z)/z)
    f1 = np.where(q < 1.e-3, 1/3+q*(-.2+q*(1/14+q*(-1/54+q/264))),
                  (math.sqrt(math.pi)*.5*erf(root)/root-np.exp(-z))/(2*z))
    return f0, f1


# Positive half of the 16-point Gauss-Legendre rule on [-1,1].
_GL = ((.09501250983763744, .1894506104550685), (.2816035507792589, .1826034150449236),
       (.4580167776572274, .16915651939500254), (.6178762444026438, .14959598881657673),
       (.755404408355003, .12462897125553387), (.8656312023878318, .09515851168249278),
       (.9445750230732326, .06225352393864789), (.9894009349916499, .02715245941175409))


def _normal_moment(k):
    return 2.**(k/2)*math.gamma(.5*(k+1))/math.sqrt(math.pi)


def _chord_gaussian(a, b, c, g, sigma):
    cross = _cross(a, b)
    d = b-a
    length = _length(d)/sigma
    # Hermite derivative bound via the absolute moments of a standard normal.
    coef = math.factorial(16)**4/(33*math.factorial(32)**3)
    amp = abs(c)+_length(g)*(3*sigma)
    envelope = (_normal_moment(32)*length**32*amp +
                32*_normal_moment(31)*length**31*abs(_dot(g, d)))/34
    err = coef*np.sum(abs(cross)*envelope)
    mass, height = np.zeros_like(c), np.zeros_like(c)
    for x, w in _GL:
        for t in (.5-.5*x, .5+.5*x):
            v = a+t*d
            f0, f1 = _radial_factors(_dot(v, v)/(2*sigma*sigma))
            mass += (.5*w)*f0
            height += (.5*w)*(c*f0 + _dot(g, v)*f1)
    return np.sum(cross*mass), np.sum(cross*height), err


def _arcs(a, b, c, g, w0, w1):
    # Oriented arc swept by the two directions, angle in (-pi, pi).
    angle = np.arctan2(_cross(a, b), _dot(a, b))
    diff = b/_length(b)[:, None]-a/_length(a)[:, None]
    return w0*np.sum(angle), np.sum(w0*c*angle+w1*_cross(g, diff))


def _mean(mesh, r, center, gaussian=False):
    """Green's formula for signed sectors. Split large arrays to limit workspace."""
    p, gradient, intercept = mesh.intersecting(r)
    if gaussian:
        sigma = r/3
        f0, f1 = _radial_factors(np.array(4.5))
    else:
        f0, f1 = .5, 1/3
    w0, w1 = r*r*f0, r**3*f1
    mass, height, bound = 0., 0., 0.
    for start in range(0, len(p), 8192):
        s = slice(start, start+8192)
        v = p[s]
        q, a, b, t, u = _segments(v, r)
        chord = u > t
        ids = np.nonzero(chord)[0]
        g, c = gradient[s][ids], intercept[s][ids]-center
        x, y = a[chord], b[chord]
        if gaussian:
            m, h, err = _chord_gaussian(x, y, c, g, sigma)
            bound += err
        else:
            m0 = _cross(x, y)/2
            m, h = m0.sum(), np.sum(m0*(c+_dot(x+y, g)/3))
        mass += m
        height += h
        for left, right, use in [(v, a, t > 0), (b, q, u < 1)]:
            idx = np.nonzero(use)[0]
            if len(idx):
                m, h = _arcs(left[use], right[use], intercept[s][idx]-center, gradient[s][idx], w0, w1)
                mass += m
                height += h
    denom = math.tau*w0
    relative = abs(mass/denom-1)
    value = center+height/denom
    if relative > 1.e-8 or not np.isfinite([value, relative, bound]).all():
        raise ArithmeticError("mass_or_numerics")
    return float(value), float(relative), float(bound/denom)


def _sample(mesh, radius, limit):
    center = mesh.center()
    disc, dm, _ = _mean(mesh, radius, center)
    gauss, gm, err = _mean(mesh, limit, center, True)
    return dict(center_m=center, disc_m=disc, gaussian_m=gauss,
                mass_relative_error=dict(disc=dm, gaussian=gm), gaussian_gl_bound_m=err)


def integrate(grid, *, center_xy_m, diameter_m, guard_m=0., offsets_xy_m=(),
              sigma_mode="moment", curvature_bound_per_m=None):
    """Integrate a radial P1 surface over one nominal and optional translated footprints.

    Guard is a continuous planar displacement radius. Requested offsets outside it expand
    the validation envelope. No clipping, filling, alignment or elevation input here.
    """
    center = _vec(center_xy_m, 2, "center_xy_m")
    d, guard = _vec([diameter_m, guard_m], 2, "diameter_m, guard_m")
    if d <= 0 or guard < 0 or sigma_mode not in ("moment", "fwhm"):
        raise ValueError("diameter, guard or sigma_mode")
    if curvature_bound_per_m is not None and not (0 <= curvature_bound_per_m < math.inf):
        raise ValueError("curvature_bound_per_m")
    offsets = [_vec(v, 2, "offset") for v in offsets_xy_m]
    guard = max([float(guard)]+[float(_length(v)) for v in offsets])
    radius = float(.5*d)
    sigma = float(d/(4 if sigma_mode == "moment" else math.sqrt(8*math.log(2))))
    limit = 3*sigma
    support = limit+guard
    if not (0 < radius and math.isfinite(support)):
        raise ValueError("degenerate support")
    result = dict(ok=False, reason="", center_m=None, disc_m=None, gaussian_m=None,
                  offsets=[], bounds_m=None, sigma_m=sigma, support_radius_m=support,
                  effective_guard_m=guard, projection=grid.projection, axes=grid.axes, datum_m=grid.datum)
    reason = grid._coverage(center, support)
    if reason:
        result["reason"] = reason
        return result
    mesh = grid._mesh(center, support)
    try:
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            nominal = _sample(mesh, radius, limit)
            shifted = [dict(xy_m=xy.tolist(), **_sample(mesh.translated(xy), radius, limit))
                       for xy in offsets]
            ext = {r: _extrema(mesh, r) for r in {radius, limit, radius+guard, support}}
            center_bounds = _extrema(mesh, guard)[0] if guard else [nominal["center_m"]]*2
            bounds = dict(shifted_center=center_bounds, disc=ext[radius][0], gaussian=ext[limit][0],
                          guarded_disc=ext[radius+guard][0], guarded_gaussian=ext[support][0])
            for name, r in (("disc", radius), ("gaussian", limit)):
                lo, hi = ext[r+guard][0]
                delta = guard*ext[r+guard][1]
                if name == "gaussian":
                    delta += nominal["gaussian_gl_bound_m"]
                delta += mesh.tol*(1.+ext[r+guard][1])
                z = nominal[name+"_m"]
                if not ext[r][0][0] <= z <= ext[r][0][1]:
                    raise ArithmeticError("mean outside extrema")
                bounds[name+"_shifted_mean"] = [max(lo, z-delta), min(hi, z+delta)]
            span = ext[support][2]
    except ArithmeticError as exc:
        result["reason"] = "numerical_failure: "+str(exc)
        return result
    bias = None if curvature_bound_per_m is None else float(curvature_bound_per_m*span**2/6)
    result.update(ok=True, offsets=shifted, bounds_m=bounds, max_edge_m=span,
                  max_slope=ext[support][1], interpolation_bound_m=bias, **nominal)
    return result
