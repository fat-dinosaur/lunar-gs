"""Independent detector-domain synthetic reference. No import of the fitted model."""
from functools import lru_cache
import math

import numpy as np


def field(spec, x, y):
    value = spec[0]+spec[1]*x+spec[2]*y
    for amp, kx, ky, offset in spec[3:]:
        value = value+amp*np.sin(kx*x+ky*y+offset)
    return value


def slope(spec, x, y, co, si):
    out = spec[1]*co+spec[2]*si
    for amp, kx, ky, offset in spec[3:]:
        out = out+amp*(kx*co+ky*si)*np.cos(kx*x+ky*y+offset)
    return out


def transect_fields(specs, angle, v):
    a = math.radians(angle)
    co, si = math.cos(a), math.sin(a)

    def sample(kind, u, derivative=False):
        x, y = co*u-si*v, si*u+co*v
        if derivative:
            return slope(specs[kind], x, y, co, si)
        return field(specs[kind], x, y)
    return sample


@lru_cache(maxsize=4)
def nodes(n):
    return np.polynomial.legendre.leggauss(n)


def observation(sample, s, edges, *, n=64, height_step=0., H=30., focal=None):
    """Integrate in detector coordinates using an explicit physical ray and bisection."""
    f = H*(1+s*s) if focal is None else focal
    z, w = nodes(n)
    p = edges[:-1, None]+.5*(z+1)*np.diff(edges)[:, None]
    # World along-slit coordinate of a ray at level h: -sH+(H-h)q.
    q = (s+p/f)/(1.-s*p/f)

    def residual(x):
        height = sample("h", x)
        if height_step:
            height = height+height_step*sample("g", x)
        return x+s*H-(H-height)*q

    lo, hi = np.full_like(p, -8.), np.full_like(p, 8.)
    if np.any(residual(lo) >= 0.) or np.any(residual(hi) <= 0.):
        raise ValueError("reference outside certified chart")
    for _ in range(56):
        mid = (lo+hi)*.5
        left = residual(mid) > 0.
        hi = np.where(left, mid, hi)
        lo = np.where(left, lo, mid)
    x = (lo+hi)*.5
    denom = 1.+q*(sample("h", x, True)+height_step*sample("g", x, True))
    if np.any(denom <= 0.) or np.max(abs(residual(x))) > 2.e-12:
        raise ArithmeticError("reference ray not isolated")
    dx = -q*sample("g", x)/denom
    mean = (.5*w*sample("c", x)).sum(axis=1)
    derivative = (.5*w*sample("c", x, True)*dx).sum(axis=1)
    return mean, derivative


def reference(sample, s, edges):
    fine, grad = observation(sample, s, edges)
    coarse, d0 = observation(sample, s, edges, n=32)
    discrepancy = float(max(np.max(abs(fine-coarse)), np.max(abs(grad-d0))))
    step = 1.e-4
    plus, minus = [observation(sample, s, edges, n=32, height_step=t)[0] for t in (step, -step)]
    fd = float(np.max(abs(grad-(plus-minus)/(2*step))))
    return fine, grad, dict(integration_discrepancy=discrepancy, reference_fd_error=fd)


def smoothness(spec):
    """Global analytic upper bounds on [-10,10]^2, not inferred from grid data."""
    waves = [(abs(a), math.hypot(kx, ky)) for a, kx, ky, _ in spec[3:]]
    top = abs(spec[0])+10*(abs(spec[1])+abs(spec[2]))+sum(a for a, _ in waves)
    lip = math.hypot(*spec[1:3])+sum(a*k for a, k in waves)
    curvature = sum(a*k*k for a, k in waves)
    return top, lip, curvature


def bounds(plan, mapping, s, h1, g1, *, H=30., pixel_width=1.):
    """A priori smooth-field estimates, with measured *discrete* cell slopes."""
    gridstep = float(mapping.u.diff().abs().max())
    radius = float(mapping.u.abs().max())
    k = 1.+s*s
    f = H*k
    h, Lh, Bh = smoothness(plan["h"])
    g, _, Bg = smoothness(plan["g"])
    _, Lc, Bc = smoothness(plan["c"])
    h = max(h, np.max(abs(h1)))
    g = max(g, np.max(abs(g1)))
    Dmin, Dmax = f-abs(s)*radius-h, f+abs(s)*radius+h
    numerator = abs(s)*f+k*radius
    margin = f*(f-k*h-numerator*Lh)/Dmax**2
    if Dmin <= 0 or margin <= 0:
        raise ValueError("no smooth certificate")
    u = mapping.u.numpy()
    D = f+s*u-h1
    lh = np.max(abs(np.diff(h1)/np.diff(u)))
    lg = np.max(abs(np.diff(g1)/np.diff(u)))
    # The exact derivative on each chord is its secant times D0*D1 / D(u)^2.
    P = f*(u+s*h1)/D
    cell_min = np.min((np.diff(P)/np.diff(u))*np.minimum(D[:-1], D[1:])/np.maximum(D[:-1], D[1:]))
    if cell_min <= 0:
        raise ValueError("nonpositive chord derivative")
    width = pixel_width/cell_min
    mz = f*numerator/Dmin**2
    mzz = 2*f*numerator/Dmin**3
    mxz = f*k/Dmin**2+abs(s)*mzz
    # Exact-real interpolation estimate; floating-point moments are checked separately.
    unit = .5*mapping.moment2+gridstep**2/8
    eh, eg, ec = Bh*unit, Bg*unit, Bc*unit
    qmax = mz*g
    dq = mzz*g*eh + mz*eg
    tv = width*((mxz+mzz*lh)*g + mz*lg)
    image = ec+Lc*mz*eh/margin
    deriv = (ec*(2*qmax+tv)+width*Lc*dq+2*Lc*qmax*mz*eh/margin)/pixel_width
    return dict(image_bound=float(image), derivative_bound=float(deriv),
                slope_min=float(margin), chord_slope_min=float(cell_min),
                moment2=mapping.moment2, moment_error=mapping.moment_error, max_l1=mapping.max_l1)
