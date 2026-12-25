"""All trustworthy intersections of a lunar ray with a sheared bilinear DEM."""
import numpy as np

NO_SUPPORT = 1
NODATA = 2
NO_ROOT = 4
MULTIPLE = 8
SINGULAR = 16
GROSS = 32                  # advisory only
FATAL = NO_SUPPORT | NODATA | NO_ROOT | MULTIPLE | SINGULAR


def ray_pixels(directions, origin, axes, pair, pitch=.6):
    """q(z) = q0 + v*z, where z is local radial-up height, not radius."""
    u = directions @ axes
    a = origin @ axes
    if (u[:, 2] < .999).any():
        raise ValueError("non-local rays")
    k = u/u[:, 2, None]
    q0 = pair.local(a[2]*k-a)[:, :2]/pitch+31.5
    v = pair.local(k)[:, :2]/pitch
    return q0, v, a[2], u[:, 2]


def _segments(q0, v, limit):
    """Split every pixel line at every integer row and column crossing."""
    lo, hi = q0-limit*abs(v), q0+limit*abs(v)
    stops = [np.full(len(q0), -limit, float), np.full(len(q0), limit, float)]
    for j in (0, 1):
        first = np.floor(lo[:, j])+1
        for offset in range(int(np.ceil((hi-lo)[:, j].max()))):
            edge = first+offset
            active = (edge < hi[:, j]) & (v[:, j] != 0.)
            stops.append(np.divide(edge-q0[:, j], v[:, j],
                                   out=np.full(len(q0), limit, float), where=active))
    nodes = np.sort(np.clip(np.stack(stops, axis=1), -limit, limit), axis=1)
    rows, idx = np.nonzero(np.diff(nodes, axis=1) > 1.e-11)
    return rows, nodes[rows, idx], nodes[rows, idx+1]


def _roots(a, b, c, length):
    """Stable quadratic and linear roots on [0,1], rejecting grazing contacts."""
    eps = 1.e-12
    linear = abs(a) <= eps
    flat = linear & (abs(b) <= eps)
    disc = b*b-4*a*c
    real = (~linear) & (disc >= -eps)
    q = -.5*(b+np.copysign(np.sqrt(np.maximum(disc, 0.)), b))
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = np.where(linear & ~flat, -c/b, np.where(real, q/a, np.nan))
        t1 = np.where(real & (q != 0), c/q, np.nan)
    t = np.stack([t0, t1], axis=1)
    inside = np.isfinite(t) & (t >= -1.e-8) & (t <= 1+1.e-8)
    t = np.where(inside, np.clip(t, 0., 1.), np.nan)
    error = abs((a[:, None]*t+b[:, None])*t+c[:, None])
    grazing = abs(2*a[:, None]*t+b[:, None]) <= 1.e-7*length[:, None]
    singular = (flat & (abs(c) <= 1.e-9)) | (inside & (grazing | (error > 1.e-8))).any(1)
    return t, singular


def intersect(z, q0, v, limit=12.):
    """Solve z=H(q0+v*z) on the complete trusted interval, one result per ray.

    q0 and v must be preselected by eligible(). Any unobserved segment
    prevents a uniqueness claim, even if another segment has a root.
    """
    n = len(q0)
    heights, flags = np.full(n, np.nan), np.zeros(n, np.uint8)
    if n == 0:
        return heights, flags
    if not eligible(q0, v, limit).all():
        raise ValueError("ray leaves trusted square")
    r, lo, hi = _segments(q0, v, limit)
    uv = q0[r]+v[r]*lo[:, None]
    duv = v[r]*(hi-lo)[:, None]
    x, y = np.clip(np.floor(uv+.5*duv).astype(int), 12, 50).T
    p = np.stack([z[y, x], z[y, x+1], z[y+1, x], z[y+1, x+1]])
    ok = (np.isfinite(p) & (abs(p) <= limit)).all(axis=0)
    flags[r[~ok]] = NODATA
    ll, lr, ul, ur = np.where(ok, p, 0.)
    ix, iy = uv.T-[x, y]
    dx, dy = duv.T
    cross = ur-lr-ul+ll
    a = cross*dx*dy
    b = (lr-ll)*dx+(ul-ll)*dy+cross*(ix*dy+iy*dx)-(hi-lo)
    c = ll+(lr-ll)*ix+(ul-ll)*iy+cross*ix*iy-lo
    t, singular = _roots(a, b, c, hi-lo)
    # Cells meeting on a grid line can return the very same root twice.
    roots = lo[:, None]+(hi-lo)[:, None]*t
    roots[~ok] = np.nan
    rmin = np.full(n, np.inf)
    rmax = np.full(n, -np.inf)
    for col in roots.T:
        finite = np.isfinite(col)
        np.minimum.at(rmin, r[finite], col[finite])
        np.maximum.at(rmax, r[finite], col[finite])
    flags[r[singular & ok]] |= SINGULAR
    flags[(flags == 0) & ~np.isfinite(rmin)] |= NO_ROOT
    flags[rmax-rmin > 1.e-7] |= MULTIPLE
    good = flags == 0
    heights[good] = rmin[good]
    return heights, flags


def eligible(q0, v, limit=12.):
    """Fixed before inspecting heights. All swept pixels lie in the 40x40 core."""
    return (np.abs(q0-31.5)+limit*np.abs(v) <= 19.5).all(axis=1)
