"""R304. Lengths in mm. Inputs are relative to the rectified principal point."""
from itertools import product
from math import atan2, cos, hypot, isfinite, pi, sin

# R287/images.json, metadata. A formal pinhole, not a per-exposure pose.
F = 2073.606492738691
B = 301.56027102057065
K = F*B


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def add(a, b):
    return tuple(x+y for x, y in zip(a, b, strict=True))


def mul(k, a):
    return tuple(k*x for x in a)


def unit(a):
    r = hypot(*a)
    if not (isfinite(r) and r > 0):
        raise ValueError("direction")
    return mul(1/r, a)


def point(p, d, b=B):
    if not (len(p) == 2 and d > 0 and b > 0 and all(map(isfinite, (*p, d, b)))):
        raise ValueError("positive depth and finite ray required")
    return mul(b/d, (*p, F))


def segment(p, q, d1, d2, b=B):
    return sub(point(q, d2, b), point(p, d1, b))


def up(theta):
    """theta measured in radians from -z towards -x."""
    return (-sin(theta), 0., -cos(theta))


def rotate_y(a, theta):
    c, s = cos(theta), sin(theta)
    x, y, z = a
    return c*x+s*z, y, -s*x+c*z


def cap(v, centre, alpha):
    """Exact extrema of n.v for a cap of half-angle alpha radians."""
    if not (0 <= alpha <= pi):
        raise ValueError("angular radius")
    n = unit(centre)
    h = dot(n, v)
    if alpha == 0:
        return h, h
    length = hypot(*v)
    phi = atan2(hypot(*sub(v, mul(h, n))), h)
    return length*cos(min(pi, phi+alpha)), length*cos(max(0, phi-alpha))


def strip(eps, gamma):
    """Vertices of |e_i|<=eps and |e2-e1|<=gamma, including both degeneracies."""
    if not (isfinite(eps) and 0 <= gamma <= 2*eps):
        raise ValueError("disparity uncertainty")
    return sorted({(a*eps, a*eps) for a in (-1, 1)} |
                  {(a*eps, a*(eps-gamma)) for a in (-1, 1)} |
                  {(a*(eps-gamma), a*eps) for a in (-1, 1)})


def bounds(p, q, d1, d2, eps, gamma, centres, n0, alpha=0., baselines=(B, B)):
    """Vertex sign certificate with a conservative allowance for extrema along sloping edges.

    p,q: principal-point-relative coordinates in px. centres: vertices of
    the allowed common position bias polygon in px. Requires valid matches,
    externally supplied bounds, and the conditional model in GUARD.md.
    Numerical output uses floating point. Do not certify rounded equality.
    """
    vertices = strip(eps, gamma)
    lo, hi = baselines
    if not (lo > 0 and hi >= lo and isfinite(hi) and d1 > eps and d2 > eps and len(centres)):
        raise ValueError("invalid support")
    rows = []
    for c, (e1, e2) in product(centres, vertices):
        v = segment(add(p, c), add(q, c), d1+e1, d2+e2, 1.)
        a, b = cap(v, n0, alpha)
        rows.extend([lo*a, lo*b, hi*a, hi*b])
    low, high = min(rows), max(rows)
    rho = (2*eps-gamma)**2/(4*(d1-eps)*(d2-eps))
    return dict(vertices_mm=[low, high], rho=rho,
                outer_mm=[low+rho*min(low, 0), high+rho*max(high, 0)])


def independent_boxes(p, q, d1, d2, ux, uy, rx, n0, alpha=0., b=B):
    """Independent bounds on left x, left y, right x at both endpoints."""
    if not all(map(isfinite, (ux, uy, rx))) or min(ux, uy, rx) < 0 or min(d1, d2) <= ux+rx:
        raise ValueError("pixel bounds")
    def corners(r, d):
        return [point(add(r, (x, y)), d+x-z, b)
                for x, y, z in product((-ux, ux), (-uy, uy), (-rx, rx))]
    a = [cap(sub(t, s), n0, alpha) for s, t in product(corners(p, d1), corners(q, d2))]
    return min(x for x, _ in a), max(y for _, y in a)
