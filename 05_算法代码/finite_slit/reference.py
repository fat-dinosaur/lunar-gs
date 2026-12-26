"""Analytic test inputs and independent detector-domain reference. No rasterizer imports."""
from functools import lru_cache
import math
import numpy as np


def trig(spec):
    def field(x, y, gradient=False):
        val = spec[0]+spec[1]*x+spec[2]*y
        gx, gy = spec[1], spec[2]
        for a, k, l, phi in spec[3:]:
            phase = k*x+l*y+phi
            val += a*np.sin(phase)
            if gradient:
                gx = gx+a*k*np.cos(phase)
                gy = gy+a*l*np.cos(phase)
        return (val, gx, gy) if gradient else val
    return field


def cubic(y):
    u = np.clip(y+.5, 0., 1.)
    return u*u*(3.-2.*u), 6.*u*(1.-u)


def probe(material, *, linear=False):
    """Fields h,c,g for E012. Linear means the exact two-row interpolant."""
    def b(x, y, gradient=False):
        result = (y+.5, 1.) if linear else cubic(y)
        if gradient:
            return result[0], 0., result[1]
        return result[0]

    def h(x, y, gradient=False):
        if gradient:
            return tuple(.37*t for t in b(x, y, True))
        return .37*b(x, y)

    def c(x, y, gradient=False):
        if material == "cx":
            value = .5+.03*x
            return (value, .03, 0.) if gradient else value
        base, _, dy = b(x, y, True)
        value = .2+.7*base
        slope = .7*dy
        if material != "cy":
            # Same two sample rows, and same detector means for both opposite worlds.
            sign = {"plus": 1., "minus": -1.}[material]
            denom = 30.-.37*base
            inside = .55+sign*.7*30.*y/denom
            ds = sign*.7*30.*(denom+.37*y*dy)/denom**2
            u = np.clip((abs(y)-.405)/.095, 0., 1.)
            # Set the exact endpoint branch before evaluating the polynomial.
            u = np.where(abs(y) >= .5, 1., u)
            w = u**3*(10.-15.*u+6.*u*u)
            dw = 30.*u**2*(1.-u)**2*np.sign(y)/.095
            slope = ds*(1.-w)+slope*w+(value-inside)*dw
            value = inside*(1.-w)+value*w
        return (value, 0., slope) if gradient else value
    return h, c, b


@lru_cache(maxsize=4)
def nodes(n):
    return np.polynomial.legendre.leggauss(n)


def rays(fields, s, beta, rectangle, n, epsilon=0., H=30.):
    """Intersect each camera ray with the continuous height graph, then average radiance."""
    h, color, g = fields
    left, right, bottom, top = rectangle
    a, weights = nodes(n)
    p = .5*(right+left)+.5*(right-left)*a[None, :]
    q = .5*(top+bottom)+.5*(top-bottom)*a[:, None]
    f = H*(1.+s*s)
    w = 1.-s*p/f
    du = (s+p/f)/w
    dv = math.hypot(1., s)*q/(f*w)
    co, si = math.cos(math.radians(beta)), math.sin(math.radians(beta))
    dx, dy = du*co-dv*si, du*si+dv*co

    def xy(z):
        return (H-z)*dx-s*H*co, (H-z)*dy-s*H*si

    def residual(z):
        x, y = xy(z)
        return z-h(x, y)-(epsilon*g(x, y) if epsilon else 0.)

    lo, hi = np.full_like(dx, -1.2), np.full_like(dx, 1.2)
    if np.any(residual(lo) >= 0.) or np.any(residual(hi) <= 0.):
        raise ValueError("unbracketed reference")
    for _ in range(54):
        mid = .5*(lo+hi)
        left_half = residual(mid) > 0.
        lo, hi = np.where(left_half, lo, mid), np.where(left_half, mid, hi)
    z = .5*(lo+hi)
    x, y = xy(z)
    _, hx, hy = h(x, y, True)
    speed, gx, gy = g(x, y, True)
    value, cx, cy = color(x, y, True)
    det = 1.+(hx+epsilon*gx)*dx+(hy+epsilon*gy)*dy
    if np.any(det <= 0.):
        raise ValueError("tangent reference")
    derivative = -(cx*dx+cy*dy)*speed/det
    weight = np.outer(weights, weights)*.25
    return np.array([(value*weight).sum(), (derivative*weight).sum()]), float(np.max(abs(residual(z))))


def reference(fields, s, beta, rect):
    high, res = rays(fields, s, beta, rect, 32)
    low, _ = rays(fields, s, beta, rect, 16)
    plus, minus = [rays(fields, s, beta, rect, 16, eps)[0][0] for eps in [1.e-4, -1.e-4]]
    return dict(value=float(high[0]), rate=float(high[1]), residual=res,
                refinement=float(np.max(abs(high-low))), fd_error=float(abs((plus-minus)/2.e-4-high[1])))


def bounds(spec):
    """Sup norms of field, gradient and Hessian on [-2,2]^2; triangle gradients use axis differences."""
    top = abs(spec[0])+2.*(abs(spec[1])+abs(spec[2]))
    gx, gy, curvature = abs(spec[1]), abs(spec[2]), 0.
    for a, x, y, _ in spec[3:]:
        top += abs(a)
        gx += abs(a*x)
        gy += abs(a*y)
        curvature += abs(a)*(x*x+y*y)
    return top, math.hypot(gx, gy), curvature


def estimates(plan, s, rectangle, pitch, H=30.):
    """Conservative exact-real assertion conditional on analytic regularity."""
    Z, Lh, Bh = bounds(plan["h"])
    G, Lg, Bg = bounds(plan["g"])
    _, Lc, Bc = bounds(plan["c"])
    s = abs(s)
    k, r = 1.+s*s, math.hypot(1., s)
    f = H*k
    K = f*f*r**3
    p0, p1, q0, q1 = rectangle
    width, height = p1-p0, q1-q0
    A = width*height
    p, q = max(abs(p0), abs(p1)), max(abs(q0), abs(q1))
    radius = 2.*math.sqrt(2.)
    R = H*s+radius
    D, Dmax = f-s*radius-Z, f+s*radius+Z
    margin = H-Z-R*Lh
    w = 1.-s*p/f
    ray = math.hypot(s+p/f, r*q/f)/w
    ray_lip = math.sqrt((k/(f*w*w))**2 + (s*r*q/(f*f*w*w))**2 + (r/(f*w))**2)
    footprint = math.hypot(p+Z*(s+p/f), (H+Z)*r*q/f)/w
    if min(D, margin, w, 1.-ray*Lh, 2.-footprint) <= 0.:
        raise ValueError("no a priori visibility or coverage guarantee")
    Jmin = K*margin/Dmax**3
    eh, ec, eg = (a*pitch**2/4 for a in (Bh, Bc, Bg))
    inv = ray/(1.-ray*Lh)
    value_bound = ec+Lc*inv*eh
    collar = f*k*R/D**2*eh
    band = (width+2*collar)*(height+2*collar)-max(width-2*collar, 0.)*max(height-2*collar, 0.)
    symmetric_area = band/Jmin
    perimeter = 2.*(width+height)*(H+Z)*ray_lip/(1.-ray*Lh)
    area = A/Jmin
    Q = K*R*G/D**3
    div = K*((2.*G+R*Lg)/D**3+3.*G*R*(s+Lh)/D**4)
    change = K*R*(eg/D**3+3.*G*eh/D**4)
    rate_bound = (ec*(perimeter*Q+area*div)+area*Lc*change+symmetric_area*Lc*Q)/A
    return dict(height_rate_bound=rate_bound, image_bound=value_bound,
                clearance=margin, footprint_radius=footprint, min_jacobian=Jmin)
